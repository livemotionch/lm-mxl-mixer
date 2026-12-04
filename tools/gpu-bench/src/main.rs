//! wgpu (Vulkan) against the CUDA driver for what decides the mixer's GPU
//! backend (docs/gpu-backend.md §4): per output frame, upload the inputs
//! from MXL-like grains (a shared mapping in /dev/shm), draw, download the
//! outputs into grains. The drawing is a v210 mix of two inputs per output
//! (memory bound, the CPU's exact formula, checked); on CUDA it is a
//! device-to-device copy of the same size (no CUDA compiler on the host).
//!
//! ```sh
//! gpu-bench 1080 16 7 200     # height, inputs, outputs, frames
//! ```

mod vk;

use std::ffi::c_void;
use std::time::Instant;

const SHADER: &str = r#"
@group(0) @binding(0) var<storage, read> a: array<u32>;
@group(0) @binding(1) var<storage, read> b: array<u32>;
@group(0) @binding(2) var<storage, read_write> o: array<u32>;
struct P { level: i32, words: u32 }
@group(0) @binding(3) var<uniform> p: P;

fn mixf(d: u32, s: u32, l: i32) -> u32 {
    let di = i32(d);
    return u32(di + (((i32(s) - di) * l + 16384) >> 15u));
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let i = id.x + id.y * nw.x * 256u;
    if (i >= p.words) { return; }
    let d = a[i];
    let s = b[i];
    var r = 0u;
    for (var k = 0u; k < 3u; k++) {
        let sh = 10u * k;
        r |= mixf((d >> sh) & 0x3FFu, (s >> sh) & 0x3FFu, p.level) << sh;
    }
    o[i] = r;
}
"#;

const LEVEL: i32 = 12345;

/// Grains in one shared mapping of a /dev/shm file, as MXL has them.
struct Shm {
    ptr: *mut u8,
    len: usize,
}

impl Shm {
    fn new(len: usize) -> Shm {
        let path = format!("/dev/shm/gpu-bench-{}", std::process::id());
        let c = std::ffi::CString::new(path.clone()).unwrap();
        unsafe {
            let fd = libc::open(c.as_ptr(), libc::O_RDWR | libc::O_CREAT, 0o600);
            assert!(fd >= 0, "open {path}");
            assert_eq!(libc::ftruncate(fd, len as i64), 0, "ftruncate (shm too small?)");
            let ptr = libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, fd, 0);
            assert!(ptr != libc::MAP_FAILED);
            libc::close(fd);
            libc::unlink(c.as_ptr());
            Shm { ptr: ptr as *mut u8, len }
        }
    }
    fn slice(&self, off: usize, n: usize) -> &mut [u8] {
        assert!(off + n <= self.len);
        unsafe { std::slice::from_raw_parts_mut(self.ptr.add(off), n) }
    }
}

struct Stats(Vec<f64>);

impl Stats {
    fn show(&mut self, name: &str, budget_ms: f64) {
        self.0.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let n = self.0.len();
        let avg = self.0.iter().sum::<f64>() / n as f64;
        let p99 = self.0[(n * 99 / 100).min(n - 1)];
        println!(
            "  {name:<58} avg {avg:>6.2} ms  p99 {p99:>6.2}  max {:>6.2}  ({:>3.0}% of {budget_ms} ms)",
            self.0[n - 1],
            avg / budget_ms * 100.0
        );
    }
}

fn time(frames: usize, mut f: impl FnMut()) -> Stats {
    for _ in 0..5 {
        f();
    }
    Stats(
        (0..frames)
            .map(|_| {
                let t = Instant::now();
                f();
                t.elapsed().as_secs_f64() * 1e3
            })
            .collect(),
    )
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let h: usize = args.get(1).and_then(|a| a.parse().ok()).unwrap_or(1080);
    let n_in: usize = args.get(2).and_then(|a| a.parse().ok()).unwrap_or(16);
    let n_out: usize = args.get(3).and_then(|a| a.parse().ok()).unwrap_or(7);
    let frames: usize = args.get(4).and_then(|a| a.parse().ok()).unwrap_or(200);
    let w = h * 16 / 9;
    // v210: 48 pixels in 128 bytes per line (lines padded to 128 bytes).
    let fb = w.div_ceil(48) * 128 * h;
    let words = fb / 4;
    let gb = |n: usize| (n * fb) as f64 * 50.0 / 1e9;
    println!(
        "{h}p v210 {:.2} MB a frame; {n_in} inputs up ({:.1} GB/s at 50p), {n_out} outputs down ({:.1} GB/s)",
        fb as f64 / 1e6,
        gb(n_in),
        gb(n_out)
    );
    // Two grains per input (alternating, as a ring), two per output.
    let shm = Shm::new((2 * n_in + 2 * n_out) * fb);
    let grain_in = |i: usize, g: usize| (2 * i + g) * fb;
    let grain_out = |o: usize, g: usize| (2 * n_in + 2 * o + g) * fb;
    let mut x = 1234567u32;
    for i in 0..2 * n_in {
        let s = shm.slice(i * fb, fb);
        for c in s.chunks_exact_mut(4) {
            let mut wd = 0u32;
            for k in 0..3 {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                wd |= (64 + x % 877) << (10 * k);
            }
            c.copy_from_slice(&wd.to_le_bytes());
        }
    }
    let budget = 20.0;
    {
        let mut v = vec![0u8; fb];
        let mut g = 0;
        let mut s = time(frames, || {
            for i in 0..n_in {
                v.copy_from_slice(shm.slice(grain_in(i, g), fb));
            }
            g ^= 1;
        });
        println!("CPU (one thread):");
        s.show(&format!("memcpy of {n_in} grains"), budget);
    }
    wgpu_bench(&shm, fb, words, n_in, n_out, frames, budget, &grain_in, &grain_out);
    if let Err(e) = vk::bench(&shm, fb, n_in, n_out, frames, budget, &grain_in, &grain_out) {
        println!("{e}");
    }
    match cuda_bench(&shm, fb, n_in, n_out, frames, budget, &grain_in, &grain_out) {
        Ok(()) => {}
        Err(e) => println!("CUDA: {e}"),
    }
}

#[allow(clippy::too_many_arguments)]
fn wgpu_bench(
    shm: &Shm,
    fb: usize,
    words: usize,
    n_in: usize,
    n_out: usize,
    frames: usize,
    budget: f64,
    grain_in: &dyn Fn(usize, usize) -> usize,
    grain_out: &dyn Fn(usize, usize) -> usize,
) {
    let inst = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN,
        ..Default::default()
    });
    let adapter = pollster::block_on(inst.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    }));
    let Ok(adapter) = adapter else {
        println!("wgpu: no Vulkan adapter");
        return;
    };
    println!("wgpu: {:?}", adapter.get_info());
    let mut limits = wgpu::Limits::downlevel_defaults();
    limits.max_storage_buffer_binding_size = 128 << 20;
    limits.max_buffer_size = 128 << 20;
    let (dev, q) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: limits,
        ..Default::default()
    }))
    .unwrap();
    use wgpu::BufferUsages as U;
    let buf = |usage| {
        dev.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: fb as u64,
            usage,
            mapped_at_creation: false,
        })
    };
    let din: Vec<wgpu::Buffer> = (0..n_in).map(|_| buf(U::STORAGE | U::COPY_DST)).collect();
    let dout: Vec<wgpu::Buffer> = (0..n_out).map(|_| buf(U::STORAGE | U::COPY_SRC)).collect();
    // Two sets of read-back buffers (pipelining).
    let rb: Vec<Vec<wgpu::Buffer>> = (0..2).map(|_| (0..n_out).map(|_| buf(U::MAP_READ | U::COPY_DST)).collect()).collect();
    let mut pbytes = Vec::new();
    pbytes.extend_from_slice(&LEVEL.to_le_bytes());
    pbytes.extend_from_slice(&(words as u32).to_le_bytes());
    pbytes.extend_from_slice(&[0u8; 8]);
    let pbuf = dev.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 16,
        usage: U::UNIFORM | U::COPY_DST,
        mapped_at_creation: false,
    });
    q.write_buffer(&pbuf, 0, &pbytes);
    let sm = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(SHADER.into()),
    });
    let pl = dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &sm,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let bgs: Vec<wgpu::BindGroup> = (0..n_out)
        .map(|o| {
            dev.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &pl.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: din[(2 * o) % n_in].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: din[(2 * o + 1) % n_in].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: dout[o].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: pbuf.as_entire_binding() },
                ],
            })
        })
        .collect();
    let groups = (words as u32).div_ceil(256);
    let (gx, gy) = if groups > 65535 { (65535 / 8 * 8, groups.div_ceil(65535 / 8 * 8)) } else { (groups, 1) };
    let upload = |g: usize| {
        for i in 0..n_in {
            q.write_buffer(&din[i], 0, shm.slice(grain_in(i, g), fb));
        }
    };
    let draw = |enc: &mut wgpu::CommandEncoder| {
        let mut cp = enc.begin_compute_pass(&Default::default());
        cp.set_pipeline(&pl);
        for bg in &bgs {
            cp.set_bind_group(0, bg, &[]);
            cp.dispatch_workgroups(gx, gy, 1);
        }
    };
    let copy_back = |enc: &mut wgpu::CommandEncoder, set: usize| {
        for o in 0..n_out {
            enc.copy_buffer_to_buffer(&dout[o], 0, &rb[set][o], 0, fb as u64);
        }
    };
    let read_out = |set: usize, g: usize| {
        for o in 0..n_out {
            let s = rb[set][o].slice(..);
            shm.slice(grain_out(o, g), fb).copy_from_slice(&s.get_mapped_range());
            rb[set][o].unmap();
        }
    };
    let map = |set: usize| {
        for o in 0..n_out {
            rb[set][o].slice(..).map_async(wgpu::MapMode::Read, |r| r.unwrap());
        }
    };
    let wait = || {
        dev.poll(wgpu::PollType::Wait).unwrap();
    };

    // Correctness: one frame, output 0 against the CPU's formula.
    {
        upload(0);
        let mut enc = dev.create_command_encoder(&Default::default());
        draw(&mut enc);
        copy_back(&mut enc, 0);
        q.submit([enc.finish()]);
        map(0);
        wait();
        read_out(0, 0);
        let (a, b, o) = (shm.slice(grain_in(0, 0), fb), shm.slice(grain_in(1 % n_in, 0), fb), shm.slice(grain_out(0, 0), fb));
        let mut bad = 0;
        for i in 0..words {
            let r = |s: &[u8]| u32::from_le_bytes(s[4 * i..4 * i + 4].try_into().unwrap());
            let (d, s) = (r(a), r(b));
            let mut e = 0u32;
            for k in 0..3 {
                let sh = 10 * k;
                let di = ((d >> sh) & 0x3FF) as i32;
                let si = ((s >> sh) & 0x3FF) as i32;
                e |= ((di + (((si - di) * LEVEL + 16384) >> 15)) as u32) << sh;
            }
            if e != r(o) {
                bad += 1;
            }
        }
        println!("  kernel check: {bad} of {words} words differ from the CPU");
    }

    let mut g = 0;
    time(frames, || {
        upload(g);
        q.submit([]);
        wait();
        g ^= 1;
    })
    .show(&format!("upload {n_in} (write_buffer: memcpy + copy)"), budget);
    time(frames, || {
        let mut enc = dev.create_command_encoder(&Default::default());
        draw(&mut enc);
        q.submit([enc.finish()]);
        wait();
    })
    .show(&format!("draw {n_out} outputs (v210 mix kernel)"), budget);
    time(frames, || {
        let mut enc = dev.create_command_encoder(&Default::default());
        copy_back(&mut enc, 0);
        q.submit([enc.finish()]);
        map(0);
        wait();
        read_out(0, g);
        g ^= 1;
    })
    .show(&format!("download {n_out} (copy + map + memcpy)"), budget);
    time(frames, || {
        upload(g);
        let mut enc = dev.create_command_encoder(&Default::default());
        draw(&mut enc);
        copy_back(&mut enc, 0);
        q.submit([enc.finish()]);
        map(0);
        wait();
        read_out(0, g);
        g ^= 1;
    })
    .show("whole frame, in series (latency)", budget);
    // Pipelined: frame k is uploaded and drawn while k-1 is read back.
    let mut k = 0usize;
    let mut last: Option<wgpu::SubmissionIndex> = None;
    time(frames, || {
        let set = k % 2;
        upload(g);
        let mut enc = dev.create_command_encoder(&Default::default());
        draw(&mut enc);
        copy_back(&mut enc, set);
        let idx = q.submit([enc.finish()]);
        map(set);
        if let Some(prev) = last.take() {
            dev.poll(wgpu::PollType::WaitForSubmissionIndex(prev)).unwrap();
            read_out(1 - set, g);
        }
        last = Some(idx);
        k += 1;
        g ^= 1;
    })
    .show("whole frame, pipelined (period; +1 frame latency)", budget);
    wait();
    if let Some(_) = last {
        read_out((k - 1) % 2, g);
    }
}

// The CUDA driver API, loaded at run time (libcuda from the host driver).
type CuResult = i32;
type Ptr = u64;
type Stream = *mut c_void;

struct Cuda {
    _lib: libloading::Library,
    malloc: unsafe extern "C" fn(*mut Ptr, usize) -> CuResult,
    register: unsafe extern "C" fn(*mut c_void, usize, u32) -> CuResult,
    htod: unsafe extern "C" fn(Ptr, *const c_void, usize, Stream) -> CuResult,
    dtoh: unsafe extern "C" fn(*mut c_void, Ptr, usize, Stream) -> CuResult,
    dtod: unsafe extern "C" fn(Ptr, Ptr, usize, Stream) -> CuResult,
    stream_create: unsafe extern "C" fn(*mut Stream, u32) -> CuResult,
    sync: unsafe extern "C" fn(Stream) -> CuResult,
}

fn ck(r: CuResult, what: &str) -> Result<(), String> {
    if r == 0 {
        Ok(())
    } else {
        Err(format!("{what}: CUDA error {r}"))
    }
}

impl Cuda {
    fn load() -> Result<Cuda, String> {
        unsafe {
            let lib = libloading::Library::new("libcuda.so.1").map_err(|e| e.to_string())?;
            macro_rules! f {
                ($n:literal) => {
                    *lib.get($n).map_err(|e| e.to_string())?
                };
            }
            let init: unsafe extern "C" fn(u32) -> CuResult = f!(b"cuInit");
            let dev_get: unsafe extern "C" fn(*mut i32, i32) -> CuResult = f!(b"cuDeviceGet");
            let retain: unsafe extern "C" fn(*mut *mut c_void, i32) -> CuResult = f!(b"cuDevicePrimaryCtxRetain");
            let set: unsafe extern "C" fn(*mut c_void) -> CuResult = f!(b"cuCtxSetCurrent");
            let name: unsafe extern "C" fn(*mut i8, i32, i32) -> CuResult = f!(b"cuDeviceGetName");
            ck(init(0), "cuInit")?;
            let mut d = 0;
            ck(dev_get(&mut d, 0), "cuDeviceGet")?;
            let mut ctx = std::ptr::null_mut();
            ck(retain(&mut ctx, d), "cuDevicePrimaryCtxRetain")?;
            ck(set(ctx), "cuCtxSetCurrent")?;
            let mut buf = [0i8; 128];
            ck(name(buf.as_mut_ptr(), 128, d), "cuDeviceGetName")?;
            println!("CUDA: {}", std::ffi::CStr::from_ptr(buf.as_ptr()).to_string_lossy());
            Ok(Cuda {
                malloc: f!(b"cuMemAlloc_v2"),
                register: f!(b"cuMemHostRegister_v2"),
                htod: f!(b"cuMemcpyHtoDAsync_v2"),
                dtoh: f!(b"cuMemcpyDtoHAsync_v2"),
                dtod: f!(b"cuMemcpyDtoDAsync_v2"),
                stream_create: f!(b"cuStreamCreate"),
                sync: f!(b"cuStreamSynchronize"),
                _lib: lib,
            })
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn cuda_bench(
    shm: &Shm,
    fb: usize,
    n_in: usize,
    n_out: usize,
    frames: usize,
    budget: f64,
    grain_in: &dyn Fn(usize, usize) -> usize,
    grain_out: &dyn Fn(usize, usize) -> usize,
) -> Result<(), String> {
    let cu = Cuda::load()?;
    unsafe {
        let alloc = |n: usize| -> Result<Vec<Ptr>, String> {
            (0..n)
                .map(|_| {
                    let mut p = 0;
                    ck((cu.malloc)(&mut p, fb), "cuMemAlloc").map(|_| p)
                })
                .collect()
        };
        let din = alloc(n_in)?;
        let dout = alloc(n_out)?;
        let mut s_up: Stream = std::ptr::null_mut();
        let mut s_dn: Stream = std::ptr::null_mut();
        ck((cu.stream_create)(&mut s_up, 1), "cuStreamCreate")?;
        ck((cu.stream_create)(&mut s_dn, 1), "cuStreamCreate")?;
        let p = |off: usize| shm.ptr.add(off) as *mut c_void;
        let up = |g: usize, s: Stream| -> Result<(), String> {
            for i in 0..n_in {
                ck((cu.htod)(din[i], p(grain_in(i, g)), fb, s), "HtoD")?;
            }
            Ok(())
        };
        let draw = |s: Stream| -> Result<(), String> {
            for o in 0..n_out {
                ck((cu.dtod)(dout[o], din[(2 * o) % n_in], fb, s), "DtoD")?;
            }
            Ok(())
        };
        let down = |g: usize, s: Stream| -> Result<(), String> {
            for o in 0..n_out {
                ck((cu.dtoh)(p(grain_out(o, g)), dout[o], fb, s), "DtoH")?;
            }
            Ok(())
        };
        let sync = |s: Stream| ck((cu.sync)(s), "sync");
        for registered in [false, true] {
            if registered {
                // The whole mapping, as the mixer would register MXL's.
                ck((cu.register)(shm.ptr as *mut c_void, shm.len, 0), "cuMemHostRegister on the /dev/shm mapping")?;
                println!("  -- grains registered (cuMemHostRegister): DMA straight from and into the grains");
            } else {
                println!("  -- grains pageable (not registered)");
            }
            let mut g = 0;
            let mut err = None;
            let mut run = |f: &mut dyn FnMut(usize) -> Result<(), String>| {
                let r = f(g);
                g ^= 1;
                if let Err(e) = r {
                    err.get_or_insert(e);
                }
            };
            time(frames, || run(&mut |g| { up(g, s_up)?; sync(s_up) })).show(&format!("upload {n_in}"), budget);
            time(frames, || run(&mut |_| { draw(s_up)?; sync(s_up) })).show(&format!("draw {n_out} (device copies, stand-in)"), budget);
            time(frames, || run(&mut |g| { down(g, s_dn)?; sync(s_dn) })).show(&format!("download {n_out}"), budget);
            time(frames, || run(&mut |g| { up(g, s_up)?; draw(s_up)?; down(g, s_up)?; sync(s_up) }))
                .show("whole frame, in series (latency)", budget);
            // Overlap: frame k up + draw on one stream while k-1 goes down
            // on the other (full duplex).
            time(frames, || {
                run(&mut |g| {
                    up(g, s_up)?;
                    draw(s_up)?;
                    down(1 - g, s_dn)?;
                    sync(s_up)?;
                    sync(s_dn)
                })
            })
            .show("whole frame, pipelined on 2 streams (period)", budget);
            if let Some(e) = err {
                return Err(e);
            }
        }
    }
    Ok(())
}
