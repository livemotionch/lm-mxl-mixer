//! Vulkan through `ash`: the device, buffers, the compositor's pipelines
//! (WGSL compiled to SPIR-V by naga at start), push descriptors, and the
//! frame's work on three queues: uploads on a copy engine, drawing on the
//! compute queue, downloads on a second copy engine, ordered by a timeline
//! semaphore per queue (a drawing starts when its inputs are there, an
//! output goes down as soon as it is drawn). Without a separate copy queue
//! (lavapipe) all three are the compute queue, in submission order.

use std::cell::Cell;
use std::ffi::CStr;

use ash::vk;

/// The kernels (one WGSL module, three entry points).
const SHADER: &str = include_str!("compose.wgsl");

pub type Result<T> = std::result::Result<T, String>;

/// Timestamps per frame: start, uploads done, drawing done, downloads done.
pub const STAMPS: u32 = 4;

fn e(what: &'static str) -> impl Fn(vk::Result) -> String {
    move |r| format!("{what}: {r:?}")
}

/// A buffer and its memory; `ptr` is its mapping (host-visible buffers).
pub struct Buf {
    pub buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    pub size: u64,
    pub ptr: *mut u8,
}

/// What a buffer is for.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// Device memory: frames, scratch
    Device,
    /// Host-visible, written by the CPU (staging, parameters)
    Upload,
    /// Host-visible, read by the CPU (outputs), cached if the device has it
    Readback,
}

pub struct Pipelines {
    pub fill: vk::Pipeline,
    pub vpass: vk::Pipeline,
    pub layer: vk::Pipeline,
}

/// The three queues of a frame.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Q {
    Up = 0,
    Draw = 1,
    Down = 2,
}

/// One queue: its command pool and buffers (reused every frame), its
/// timeline semaphore and the value it signals next.
struct Stream {
    queue: vk::Queue,
    pool: vk::CommandPool,
    cbs: Vec<vk::CommandBuffer>,
    used: usize,
    sem: vk::Semaphore,
    value: u64,
    /// Its family writes timestamps
    stamps: bool,
}

pub struct Vk {
    _entry: ash::Entry,
    instance: ash::Instance,
    pub device: ash::Device,
    push: ash::khr::push_descriptor::Device,
    mem: vk::PhysicalDeviceMemoryProperties,
    set_layout: vk::DescriptorSetLayout,
    pub layout: vk::PipelineLayout,
    module: vk::ShaderModule,
    pub pipelines: Pipelines,
    streams: [Stream; 3],
    /// The command buffer being recorded and its queue
    cur: Cell<(vk::CommandBuffer, Q)>,
    /// Queue families buffers are shared between (empty: one family)
    families: Vec<u32>,
    /// Uploads and downloads have queues of their own
    pub overlap: bool,
    /// Timestamps of the frame's stages (`stamp`)
    queries: vk::QueryPool,
    /// Nanoseconds per timestamp tick
    tick_ns: f64,
    /// The adapter's name and driver
    pub name: String,
    /// A software device (lavapipe): tests only
    pub software: bool,
    /// Host memory imported as GPU buffers (`VK_EXT_external_memory_host`)
    /// and the alignment it needs
    host: Option<(ash::ext::external_memory_host::Device, usize)>,
    /// The device's UUID (`VkPhysicalDeviceIDProperties`; CUDA's equals it
    /// on NVIDIA): the GPU of a flow's GPU copy (mxl-gpu)
    pub uuid: [u8; 16],
    /// Memory exported by another API or process can be imported as a POSIX
    /// fd (`VK_KHR_external_memory_fd`, `OPAQUE_FD`): GPU copies of flows
    pub fd_import: bool,
    /// The alignment of a storage buffer binding's offset
    /// (`minStorageBufferOffsetAlignment`): a slot of a GPU copy is bound at
    /// its offset
    pub storage_align: u64,
}

/// The SPIR-V of the kernels.
pub fn spirv() -> Result<Vec<u32>> {
    let module = naga::front::wgsl::parse_str(SHADER).map_err(|e| e.emit_to_string(SHADER))?;
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::PUSH_CONSTANT,
    )
    .validate(&module)
    .map_err(|e| format!("shader: {e:?}"))?;
    naga::back::spv::write_vec(&module, &info, &naga::back::spv::Options::default(), None)
        .map_err(|e| format!("shader: {e}"))
}

impl Vk {
    /// The GPU: `pick` an index or part of a name (`MIXER_GPU`), else the
    /// first discrete, integrated or virtual one; a software device
    /// (lavapipe) only with `allow_software`.
    pub fn new(pick: Option<&str>, allow_software: bool) -> Result<Vk> {
        // SAFETY: plain Vulkan calls on objects made here, destroyed in Drop.
        unsafe {
            let entry = ash::Entry::load().map_err(|e| format!("no Vulkan loader: {e}"))?;
            let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_2);
            let instance = entry
                .create_instance(
                    &vk::InstanceCreateInfo::default().application_info(&app),
                    None,
                )
                .map_err(e("vkCreateInstance"))?;
            let devices = instance
                .enumerate_physical_devices()
                .map_err(e("devices"))?;
            let props: Vec<(vk::PhysicalDevice, vk::PhysicalDeviceProperties)> = devices
                .iter()
                .map(|&d| (d, instance.get_physical_device_properties(d)))
                .collect();
            let name_of = |p: &vk::PhysicalDeviceProperties| {
                p.device_name_as_c_str()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .into_owned()
            };
            let rank = |t: vk::PhysicalDeviceType| match t {
                vk::PhysicalDeviceType::DISCRETE_GPU => 0,
                vk::PhysicalDeviceType::INTEGRATED_GPU => 1,
                vk::PhysicalDeviceType::VIRTUAL_GPU => 2,
                vk::PhysicalDeviceType::CPU if allow_software => 3,
                _ => 9,
            };
            let chosen = match pick.filter(|p| !p.is_empty()) {
                Some(p) => match p.parse::<usize>() {
                    Ok(i) => props.get(i).copied(),
                    Err(_) => props
                        .iter()
                        .find(|(_, d)| name_of(d).to_lowercase().contains(&p.to_lowercase()))
                        .copied(),
                }
                .filter(|(_, d)| rank(d.device_type) < 9),
                None => props
                    .iter()
                    .filter(|(_, d)| rank(d.device_type) < 9)
                    .min_by_key(|(_, d)| rank(d.device_type))
                    .copied(),
            };
            let Some((pd, p)) = chosen else {
                let seen: Vec<String> = props
                    .iter()
                    .map(|(_, d)| format!("{} ({:?})", name_of(d), d.device_type))
                    .collect();
                instance.destroy_instance(None);
                return Err(format!(
                    "no usable GPU (devices: {})",
                    if seen.is_empty() {
                        "none".into()
                    } else {
                        seen.join(", ")
                    }
                ));
            };
            let software = p.device_type == vk::PhysicalDeviceType::CPU;
            let mut driver = vk::PhysicalDeviceDriverProperties::default();
            let mut ids = vk::PhysicalDeviceIDProperties::default();
            let mut p2 = vk::PhysicalDeviceProperties2::default()
                .push_next(&mut driver)
                .push_next(&mut ids);
            instance.get_physical_device_properties2(pd, &mut p2);
            let uuid = ids.device_uuid;
            let name = format!(
                "{} ({})",
                name_of(&p),
                driver
                    .driver_info_as_c_str()
                    .unwrap_or_default()
                    .to_string_lossy()
            );
            let exts = instance
                .enumerate_device_extension_properties(pd)
                .map_err(e("extensions"))?;
            let has = |n: &CStr| exts.iter().any(|x| x.extension_name_as_c_str() == Ok(n));
            if !has(ash::khr::push_descriptor::NAME) {
                instance.destroy_instance(None);
                return Err(format!("{name}: no VK_KHR_push_descriptor"));
            }
            let import = has(ash::ext::external_memory_host::NAME);
            let fd_import = has(ash::khr::external_memory_fd::NAME);
            let fams = instance.get_physical_device_queue_family_properties(pd);
            let family = fams
                .iter()
                .position(|f| f.queue_flags.contains(vk::QueueFlags::COMPUTE))
                .ok_or("no compute queue")? as u32;
            // A copy engine's family (transfer only), up to two queues of it.
            let copy = fams
                .iter()
                .position(|f| {
                    f.queue_flags.contains(vk::QueueFlags::TRANSFER)
                        && !f
                            .queue_flags
                            .intersects(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
                })
                .map(|i| i as u32)
                .filter(|_| std::env::var("MIXER_GPU_OVERLAP").as_deref() != Ok("0"));
            let prio = [1.0f32, 1.0];
            let mut qinfo = vec![vk::DeviceQueueCreateInfo::default()
                .queue_family_index(family)
                .queue_priorities(&prio[..1])];
            let copies = copy.map_or(0, |c| fams[c as usize].queue_count.min(2));
            if let Some(c) = copy {
                qinfo.push(
                    vk::DeviceQueueCreateInfo::default()
                        .queue_family_index(c)
                        .queue_priorities(&prio[..copies as usize]),
                );
            }
            let mut ext_names = vec![ash::khr::push_descriptor::NAME.as_ptr()];
            if import {
                ext_names.push(ash::ext::external_memory_host::NAME.as_ptr());
            }
            if fd_import {
                ext_names.push(ash::khr::external_memory_fd::NAME.as_ptr());
            }
            let mut f12 = vk::PhysicalDeviceVulkan12Features::default()
                .timeline_semaphore(true)
                .host_query_reset(true);
            let device = instance
                .create_device(
                    pd,
                    &vk::DeviceCreateInfo::default()
                        .queue_create_infos(&qinfo)
                        .enabled_extension_names(&ext_names)
                        .push_next(&mut f12),
                    None,
                )
                .map_err(e("vkCreateDevice"))?;
            let push = ash::khr::push_descriptor::Device::new(&instance, &device);
            let host = import.then(|| {
                let mut hp = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
                let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut hp);
                instance.get_physical_device_properties2(pd, &mut p2);
                let align = hp.min_imported_host_pointer_alignment as usize;
                (
                    ash::ext::external_memory_host::Device::new(&instance, &device),
                    align.max(1),
                )
            });
            let mem = instance.get_physical_device_memory_properties(pd);
            let stream = |fam: u32, index: u32| -> Result<Stream> {
                let pool = device
                    .create_command_pool(
                        &vk::CommandPoolCreateInfo::default()
                            .queue_family_index(fam)
                            .flags(vk::CommandPoolCreateFlags::TRANSIENT),
                        None,
                    )
                    .map_err(e("command pool"))?;
                let mut ti = vk::SemaphoreTypeCreateInfo::default()
                    .semaphore_type(vk::SemaphoreType::TIMELINE)
                    .initial_value(0);
                let sem = device
                    .create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut ti), None)
                    .map_err(e("semaphore"))?;
                Ok(Stream {
                    queue: device.get_device_queue(fam, index),
                    pool,
                    cbs: Vec::new(),
                    used: 0,
                    sem,
                    value: 0,
                    stamps: fams[fam as usize].timestamp_valid_bits > 0,
                })
            };
            let (up, down) = match copy {
                Some(c) => (stream(c, 0)?, stream(c, copies - 1)?),
                None => (stream(family, 0)?, stream(family, 0)?),
            };
            let streams = [up, stream(family, 0)?, down];
            let families = match copy {
                Some(c) => vec![family, c],
                None => Vec::new(),
            };

            let bindings: Vec<vk::DescriptorSetLayoutBinding> = (0..4)
                .map(|b| {
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(b)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .descriptor_count(1)
                        .stage_flags(vk::ShaderStageFlags::COMPUTE)
                })
                .collect();
            let set_layout = device
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default()
                        .flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR)
                        .bindings(&bindings),
                    None,
                )
                .map_err(e("set layout"))?;
            let ranges = [vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .offset(0)
                .size(8)];
            let layouts = [set_layout];
            let layout = device
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(&layouts)
                        .push_constant_ranges(&ranges),
                    None,
                )
                .map_err(e("pipeline layout"))?;
            let code = spirv()?;
            let module = device
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None)
                .map_err(e("shader module"))?;
            let pipeline = |entry: &CStr| -> Result<vk::Pipeline> {
                let stage = vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::COMPUTE)
                    .module(module)
                    .name(entry);
                let info = vk::ComputePipelineCreateInfo::default()
                    .stage(stage)
                    .layout(layout);
                device
                    .create_compute_pipelines(vk::PipelineCache::null(), &[info], None)
                    .map(|v| v[0])
                    .map_err(|(_, r)| format!("pipeline {entry:?}: {r:?}"))
            };
            let pipelines = Pipelines {
                fill: pipeline(c"fill")?,
                vpass: pipeline(c"vpass")?,
                layer: pipeline(c"layer")?,
            };
            let queries = device
                .create_query_pool(
                    &vk::QueryPoolCreateInfo::default()
                        .query_type(vk::QueryType::TIMESTAMP)
                        .query_count(STAMPS),
                    None,
                )
                .map_err(e("query pool"))?;
            let tick_ns = p.limits.timestamp_period as f64;
            let storage_align = p.limits.min_storage_buffer_offset_alignment.max(1);
            Ok(Vk {
                _entry: entry,
                instance,
                device,
                push,
                mem,
                set_layout,
                layout,
                module,
                pipelines,
                overlap: copy.is_some(),
                streams,
                cur: Cell::new((vk::CommandBuffer::null(), Q::Draw)),
                families,
                queries,
                tick_ns,
                name,
                software,
                host,
                uuid,
                fd_import,
                storage_align,
            })
        }
    }

    /// A buffer of `size` bytes (zeroed when it is host-visible).
    pub fn buffer(&self, size: u64, kind: Kind) -> Result<Buf> {
        let size = size.max(16);
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST;
        // SAFETY: objects of this device; freed in `free`.
        unsafe {
            let buffer = self
                .device
                .create_buffer(
                    &self.shared(vk::BufferCreateInfo::default().size(size).usage(usage)),
                    None,
                )
                .map_err(e("buffer"))?;
            let req = self.device.get_buffer_memory_requirements(buffer);
            use vk::MemoryPropertyFlags as M;
            let wants: &[M] = match kind {
                Kind::Device => &[M::DEVICE_LOCAL, M::empty()],
                Kind::Upload => &[M::HOST_VISIBLE | M::HOST_COHERENT],
                Kind::Readback => &[
                    M::HOST_VISIBLE | M::HOST_COHERENT | M::HOST_CACHED,
                    M::HOST_VISIBLE | M::HOST_COHERENT,
                ],
            };
            let ty = wants.iter().find_map(|&w| {
                (0..self.mem.memory_type_count).find(|&i| {
                    req.memory_type_bits & (1 << i) != 0
                        && self.mem.memory_types[i as usize].property_flags.contains(w)
                })
            });
            let Some(ty) = ty else {
                self.device.destroy_buffer(buffer, None);
                return Err(format!("no memory type for {size} bytes"));
            };
            let memory = match self.device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(ty),
                None,
            ) {
                Ok(m) => m,
                Err(r) => {
                    self.device.destroy_buffer(buffer, None);
                    return Err(format!("{} MB of GPU memory: {r:?}", size >> 20));
                }
            };
            self.device
                .bind_buffer_memory(buffer, memory, 0)
                .map_err(e("bind"))?;
            let ptr = if kind == Kind::Device {
                std::ptr::null_mut()
            } else {
                let p = self
                    .device
                    .map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
                    .map_err(e("map"))? as *mut u8;
                std::ptr::write_bytes(p, 0, size as usize);
                p
            };
            Ok(Buf {
                buffer,
                memory,
                size,
                ptr,
            })
        }
    }

    /// Whether host memory can be imported.
    pub fn can_import(&self) -> bool {
        self.host.is_some()
    }

    /// `len` bytes of host memory at `ptr` as a GPU buffer (no copy: the GPU
    /// reads and writes them there). `ptr` must be aligned to the device's
    /// import alignment; the range is rounded up to it (the memory up to
    /// there must be mapped: pages are). The memory must stay mapped while
    /// the buffer lives.
    pub fn import(&self, ptr: *const u8, len: usize) -> Result<Buf> {
        let Some((ext, align)) = &self.host else {
            return Err("no VK_EXT_external_memory_host".into());
        };
        if ptr as usize % align != 0 {
            return Err(format!("{ptr:p} is not aligned to {align}"));
        }
        let size = (len.div_ceil(*align) * align) as u64;
        let ht = vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT;
        // SAFETY: the caller keeps the memory mapped while the buffer lives.
        unsafe {
            let mut hp = vk::MemoryHostPointerPropertiesEXT::default();
            let r = (ext.fp().get_memory_host_pointer_properties_ext)(
                self.device.handle(),
                ht,
                ptr as *const _,
                &mut hp,
            );
            if r != vk::Result::SUCCESS {
                return Err(format!("host pointer: {r:?}"));
            }
            let mut ext_info = vk::ExternalMemoryBufferCreateInfo::default().handle_types(ht);
            let usage = vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::TRANSFER_DST;
            let buffer = self
                .device
                .create_buffer(
                    &self
                        .shared(vk::BufferCreateInfo::default().size(size).usage(usage))
                        .push_next(&mut ext_info),
                    None,
                )
                .map_err(e("buffer"))?;
            let req = self.device.get_buffer_memory_requirements(buffer);
            let Some(ty) = (0..self.mem.memory_type_count)
                .find(|&i| (hp.memory_type_bits & req.memory_type_bits) & (1 << i) != 0)
            else {
                self.device.destroy_buffer(buffer, None);
                return Err("no memory type for imported host memory".into());
            };
            let mut import = vk::ImportMemoryHostPointerInfoEXT::default()
                .handle_type(ht)
                .host_pointer(ptr as *mut _);
            let memory = match self.device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(size)
                    .memory_type_index(ty)
                    .push_next(&mut import),
                None,
            ) {
                Ok(m) => m,
                Err(r) => {
                    self.device.destroy_buffer(buffer, None);
                    return Err(format!("import: {r:?}"));
                }
            };
            self.device
                .bind_buffer_memory(buffer, memory, 0)
                .map_err(e("bind"))?;
            Ok(Buf {
                buffer,
                memory,
                size,
                ptr: std::ptr::null_mut(),
            })
        }
    }

    /// GPU memory another process exported as a POSIX fd (a CUDA VMM
    /// allocation: a flow's GPU copy, mxl-gpu) as a buffer of `size` bytes.
    /// Vulkan owns the fd once this succeeds; it is closed when it fails.
    pub fn import_fd(&self, fd: std::os::fd::OwnedFd, size: u64) -> Result<Buf> {
        use std::os::fd::IntoRawFd;
        if !self.fd_import {
            return Err("no VK_KHR_external_memory_fd".into());
        }
        let ht = vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD;
        // SAFETY: objects of this device; the fd is Vulkan's after a
        // successful import and closed here otherwise.
        unsafe {
            let mut ext_info = vk::ExternalMemoryBufferCreateInfo::default().handle_types(ht);
            let usage = vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::TRANSFER_DST;
            let buffer = self
                .device
                .create_buffer(
                    &self
                        .shared(vk::BufferCreateInfo::default().size(size).usage(usage))
                        .push_next(&mut ext_info),
                    None,
                )
                .map_err(e("buffer"))?;
            let req = self.device.get_buffer_memory_requirements(buffer);
            let Some(ty) = (0..self.mem.memory_type_count).find(|&i| {
                req.memory_type_bits & (1 << i) != 0
                    && self.mem.memory_types[i as usize]
                        .property_flags
                        .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
            }) else {
                self.device.destroy_buffer(buffer, None);
                return Err("no device-local memory type for an imported fd".into());
            };
            let raw = fd.into_raw_fd();
            let mut import = vk::ImportMemoryFdInfoKHR::default().handle_type(ht).fd(raw);
            let memory = match self.device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(size.max(req.size))
                    .memory_type_index(ty)
                    .push_next(&mut import),
                None,
            ) {
                Ok(m) => m,
                Err(r) => {
                    drop(<std::os::fd::OwnedFd as std::os::fd::FromRawFd>::from_raw_fd(raw));
                    self.device.destroy_buffer(buffer, None);
                    return Err(format!("import (OPAQUE_FD, {size} bytes): {r:?}"));
                }
            };
            if let Err(r) = self.device.bind_buffer_memory(buffer, memory, 0) {
                self.device.destroy_buffer(buffer, None);
                self.device.free_memory(memory, None);
                return Err(format!("bind imported memory: {r:?}"));
            }
            Ok(Buf {
                buffer,
                memory,
                size,
                ptr: std::ptr::null_mut(),
            })
        }
    }

    pub fn free(&self, b: Buf) {
        // SAFETY: the GPU is idle (every frame waits for its fence).
        unsafe {
            self.device.destroy_buffer(b.buffer, None);
            self.device.free_memory(b.memory, None);
        }
    }

    /// A buffer shared by the queues' families.
    fn shared<'a>(&'a self, info: vk::BufferCreateInfo<'a>) -> vk::BufferCreateInfo<'a> {
        if self.families.len() > 1 {
            info.sharing_mode(vk::SharingMode::CONCURRENT)
                .queue_family_indices(&self.families)
        } else {
            info
        }
    }

    /// A new frame: the command buffers of the last one are done (it was
    /// waited for), the timestamps are reset.
    pub fn frame(&mut self) -> Result<()> {
        // SAFETY: nothing of the last frame is in flight.
        unsafe {
            for st in &mut self.streams {
                self.device
                    .reset_command_pool(st.pool, vk::CommandPoolResetFlags::empty())
                    .map_err(e("reset pool"))?;
                st.used = 0;
            }
            self.device.reset_query_pool(self.queries, 0, STAMPS);
        }
        Ok(())
    }

    /// Start recording a command buffer for queue `q`.
    pub fn open(&mut self, q: Q) -> Result<()> {
        let st = &mut self.streams[q as usize];
        // SAFETY: the pool is ours; the buffer is recorded on this thread.
        unsafe {
            if st.used == st.cbs.len() {
                let cb = self
                    .device
                    .allocate_command_buffers(
                        &vk::CommandBufferAllocateInfo::default()
                            .command_pool(st.pool)
                            .command_buffer_count(1),
                    )
                    .map_err(e("command buffer"))?[0];
                st.cbs.push(cb);
            }
            let cb = st.cbs[st.used];
            st.used += 1;
            self.device
                .begin_command_buffer(
                    cb,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(e("begin"))?;
            self.cur.set((cb, q));
        }
        Ok(())
    }

    /// The value queue `q`'s semaphore has after its last submission.
    pub fn value(&self, q: Q) -> u64 {
        self.streams[q as usize].value
    }

    /// Submit what was recorded since `open`: after `waits` (queue, value),
    /// signalling its queue's next value (returned).
    pub fn submit(&mut self, waits: &[(Q, u64)]) -> Result<u64> {
        let (cb, q) = self.cur.get();
        let st = &self.streams[q as usize];
        let value = st.value + 1;
        let wait_sems: Vec<vk::Semaphore> = waits
            .iter()
            .map(|(w, _)| self.streams[*w as usize].sem)
            .collect();
        let wait_values: Vec<u64> = waits.iter().map(|(_, v)| *v).collect();
        let stages: Vec<vk::PipelineStageFlags> = waits
            .iter()
            .map(|_| vk::PipelineStageFlags::ALL_COMMANDS)
            .collect();
        let signal = [st.sem];
        let signal_values = [value];
        let cbs = [cb];
        let mut ti = vk::TimelineSemaphoreSubmitInfo::default()
            .wait_semaphore_values(&wait_values)
            .signal_semaphore_values(&signal_values);
        let info = vk::SubmitInfo::default()
            .wait_semaphores(&wait_sems)
            .wait_dst_stage_mask(&stages)
            .command_buffers(&cbs)
            .signal_semaphores(&signal)
            .push_next(&mut ti);
        // SAFETY: recorded on this thread; the semaphores are ours.
        unsafe {
            self.device.end_command_buffer(cb).map_err(e("end"))?;
            self.device
                .queue_submit(st.queue, &[info], vk::Fence::null())
                .map_err(e("submit"))?;
        }
        self.streams[q as usize].value = value;
        Ok(value)
    }

    /// Wait until every queue reached the value of its last submission.
    pub fn wait(&self) -> Result<()> {
        let sems: Vec<vk::Semaphore> = self.streams.iter().map(|s| s.sem).collect();
        let values: Vec<u64> = self.streams.iter().map(|s| s.value).collect();
        // SAFETY: our semaphores. Two seconds: a GPU that hangs is an error.
        unsafe {
            self.device
                .wait_semaphores(
                    &vk::SemaphoreWaitInfo::default()
                        .semaphores(&sems)
                        .values(&values),
                    2_000_000_000,
                )
                .map_err(e("wait"))
        }
    }

    /// Wait until queue `q` reached `value` (a submission's), at most
    /// `timeout_ns`.
    pub fn wait_for(&self, q: Q, value: u64, timeout_ns: u64) -> Result<()> {
        let sems = [self.streams[q as usize].sem];
        let values = [value];
        // SAFETY: our semaphore.
        unsafe {
            self.device
                .wait_semaphores(
                    &vk::SemaphoreWaitInfo::default()
                        .semaphores(&sems)
                        .values(&values),
                    timeout_ns,
                )
                .map_err(e("wait"))
        }
    }

    /// Timestamp `i` (< [`STAMPS`]) once everything before on the queue
    /// being recorded is done (if its family writes timestamps).
    pub fn stamp(&self, i: u32) {
        let (cb, q) = self.cur.get();
        if !self.streams[q as usize].stamps {
            return;
        }
        // SAFETY: recording; the pool has STAMPS queries, reset this frame.
        unsafe {
            self.device.cmd_write_timestamp(
                cb,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                self.queries,
                i,
            )
        }
    }

    /// The frame's timestamps in ms after the first (after `wait`); a
    /// timestamp not written is 0.
    pub fn stamps(&self) -> [f64; STAMPS as usize] {
        let mut out = [0.0; STAMPS as usize];
        let mut t = [[0u64; 2]; STAMPS as usize];
        // SAFETY: the frame was waited for.
        let ok = unsafe {
            self.device
                .get_query_pool_results(
                    self.queries,
                    0,
                    &mut t,
                    vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WITH_AVAILABILITY,
                )
                .is_ok()
        };
        if ok && t[0][1] != 0 {
            for i in 0..STAMPS as usize {
                if t[i][1] != 0 {
                    out[i] = t[i][0].saturating_sub(t[0][0]) as f64 * self.tick_ns / 1e6;
                }
            }
        }
        out
    }

    /// Everything before is done (and visible) before anything after.
    pub fn barrier(&self) {
        use vk::AccessFlags as A;
        use vk::PipelineStageFlags as S;
        let b = [vk::MemoryBarrier::default()
            .src_access_mask(A::SHADER_WRITE | A::TRANSFER_WRITE | A::HOST_WRITE)
            .dst_access_mask(
                A::SHADER_READ
                    | A::SHADER_WRITE
                    | A::TRANSFER_READ
                    | A::TRANSFER_WRITE
                    | A::HOST_READ,
            )];
        // SAFETY: recording.
        unsafe {
            self.device.cmd_pipeline_barrier(
                self.cur.get().0,
                S::COMPUTE_SHADER | S::TRANSFER | S::HOST,
                S::COMPUTE_SHADER | S::TRANSFER | S::HOST,
                vk::DependencyFlags::empty(),
                &b,
                &[],
                &[],
            );
        }
    }

    pub fn copy(&self, src: &Buf, src_off: u64, dst: &Buf, dst_off: u64, size: u64) {
        let r = [vk::BufferCopy {
            src_offset: src_off,
            dst_offset: dst_off,
            size,
        }];
        // SAFETY: recording; ranges inside both buffers (the callers size them).
        unsafe {
            self.device
                .cmd_copy_buffer(self.cur.get().0, src.buffer, dst.buffer, &r)
        }
    }

    /// Regions `(source offset, destination offset, length)` in one command.
    pub fn copy_regions(&self, src: &Buf, dst: &Buf, regions: &[(u64, u64, u64)]) {
        let r: Vec<vk::BufferCopy> = regions
            .iter()
            .map(|&(src_offset, dst_offset, size)| vk::BufferCopy {
                src_offset,
                dst_offset,
                size,
            })
            .collect();
        if r.is_empty() {
            return;
        }
        // SAFETY: recording; the regions are inside both buffers.
        unsafe {
            self.device
                .cmd_copy_buffer(self.cur.get().0, src.buffer, dst.buffer, &r)
        }
    }

    pub fn zero(&self, b: &Buf) {
        // SAFETY: recording.
        unsafe {
            self.device
                .cmd_fill_buffer(self.cur.get().0, b.buffer, 0, vk::WHOLE_SIZE, 0)
        }
    }

    /// One dispatch of `pipeline` over `groups` with the bindings (canvas,
    /// source, parameters, scratch; each from a byte offset, a multiple of
    /// `storage_align`) and the parameters at word `off`.
    pub fn dispatch(
        &self,
        pipeline: vk::Pipeline,
        bufs: [(&Buf, u64); 4],
        off: u32,
        groups: (u32, u32),
    ) {
        let infos: Vec<[vk::DescriptorBufferInfo; 1]> = bufs
            .iter()
            .map(|(b, at)| {
                [vk::DescriptorBufferInfo::default()
                    .buffer(b.buffer)
                    .offset(*at)
                    .range(vk::WHOLE_SIZE)]
            })
            .collect();
        let writes: Vec<vk::WriteDescriptorSet> = infos
            .iter()
            .enumerate()
            .map(|(i, info)| {
                vk::WriteDescriptorSet::default()
                    .dst_binding(i as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(info)
            })
            .collect();
        let pc = [off, 0u32];
        // SAFETY: recording; the pipeline's layout has these bindings.
        let cb = self.cur.get().0;
        unsafe {
            self.device
                .cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline);
            self.push.cmd_push_descriptor_set(
                cb,
                vk::PipelineBindPoint::COMPUTE,
                self.layout,
                0,
                &writes,
            );
            let bytes: &[u8] = std::slice::from_raw_parts(pc.as_ptr() as *const u8, 8);
            self.device.cmd_push_constants(
                cb,
                self.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytes,
            );
            self.device.cmd_dispatch(cb, groups.0, groups.1, 1);
        }
    }
}

impl Drop for Vk {
    fn drop(&mut self) {
        // SAFETY: everything below was made by this device and instance.
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_query_pool(self.queries, None);
            for st in &self.streams {
                self.device.destroy_command_pool(st.pool, None);
                self.device.destroy_semaphore(st.sem, None);
            }
            for p in [
                self.pipelines.fill,
                self.pipelines.vpass,
                self.pipelines.layer,
            ] {
                self.device.destroy_pipeline(p, None);
            }
            self.device.destroy_shader_module(self.module, None);
            self.device.destroy_pipeline_layout(self.layout, None);
            self.device
                .destroy_descriptor_set_layout(self.set_layout, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}
