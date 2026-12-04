//! Vulkan through `ash`: the device, buffers, the compositor's pipelines
//! (WGSL compiled to SPIR-V by naga at start), push descriptors and the
//! frame's command buffer.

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

pub struct Vk {
    _entry: ash::Entry,
    instance: ash::Instance,
    pub device: ash::Device,
    push: ash::khr::push_descriptor::Device,
    queue: vk::Queue,
    mem: vk::PhysicalDeviceMemoryProperties,
    set_layout: vk::DescriptorSetLayout,
    pub layout: vk::PipelineLayout,
    module: vk::ShaderModule,
    pub pipelines: Pipelines,
    pool: vk::CommandPool,
    pub cb: vk::CommandBuffer,
    fence: vk::Fence,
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
}

/// The SPIR-V of the kernels.
pub fn spirv() -> Result<Vec<u32>> {
    let module = naga::front::wgsl::parse_str(SHADER).map_err(|e| e.emit_to_string(SHADER))?;
    let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::PUSH_CONSTANT)
        .validate(&module)
        .map_err(|e| format!("shader: {e:?}"))?;
    naga::back::spv::write_vec(&module, &info, &naga::back::spv::Options::default(), None).map_err(|e| format!("shader: {e}"))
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
                .create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None)
                .map_err(e("vkCreateInstance"))?;
            let devices = instance.enumerate_physical_devices().map_err(e("devices"))?;
            let props: Vec<(vk::PhysicalDevice, vk::PhysicalDeviceProperties)> =
                devices.iter().map(|&d| (d, instance.get_physical_device_properties(d))).collect();
            let name_of = |p: &vk::PhysicalDeviceProperties| p.device_name_as_c_str().unwrap_or_default().to_string_lossy().into_owned();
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
                    Err(_) => props.iter().find(|(_, d)| name_of(d).to_lowercase().contains(&p.to_lowercase())).copied(),
                }
                .filter(|(_, d)| rank(d.device_type) < 9),
                None => props.iter().filter(|(_, d)| rank(d.device_type) < 9).min_by_key(|(_, d)| rank(d.device_type)).copied(),
            };
            let Some((pd, p)) = chosen else {
                let seen: Vec<String> = props.iter().map(|(_, d)| format!("{} ({:?})", name_of(d), d.device_type)).collect();
                instance.destroy_instance(None);
                return Err(format!("no usable GPU (devices: {})", if seen.is_empty() { "none".into() } else { seen.join(", ") }));
            };
            let software = p.device_type == vk::PhysicalDeviceType::CPU;
            let mut driver = vk::PhysicalDeviceDriverProperties::default();
            let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut driver);
            instance.get_physical_device_properties2(pd, &mut p2);
            let name = format!(
                "{} ({})",
                name_of(&p),
                driver.driver_info_as_c_str().unwrap_or_default().to_string_lossy()
            );
            let exts = instance.enumerate_device_extension_properties(pd).map_err(e("extensions"))?;
            let has = |n: &CStr| exts.iter().any(|x| x.extension_name_as_c_str() == Ok(n));
            if !has(ash::khr::push_descriptor::NAME) {
                instance.destroy_instance(None);
                return Err(format!("{name}: no VK_KHR_push_descriptor"));
            }
            let import = has(ash::ext::external_memory_host::NAME);
            let family = instance
                .get_physical_device_queue_family_properties(pd)
                .iter()
                .position(|f| f.queue_flags.contains(vk::QueueFlags::COMPUTE))
                .ok_or("no compute queue")? as u32;
            let prio = [1.0f32];
            let qinfo = [vk::DeviceQueueCreateInfo::default().queue_family_index(family).queue_priorities(&prio)];
            let mut ext_names = vec![ash::khr::push_descriptor::NAME.as_ptr()];
            if import {
                ext_names.push(ash::ext::external_memory_host::NAME.as_ptr());
            }
            let device = instance
                .create_device(pd, &vk::DeviceCreateInfo::default().queue_create_infos(&qinfo).enabled_extension_names(&ext_names), None)
                .map_err(e("vkCreateDevice"))?;
            let push = ash::khr::push_descriptor::Device::new(&instance, &device);
            let host = import.then(|| {
                let mut hp = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
                let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut hp);
                instance.get_physical_device_properties2(pd, &mut p2);
                let align = hp.min_imported_host_pointer_alignment as usize;
                (ash::ext::external_memory_host::Device::new(&instance, &device), align.max(1))
            });
            let queue = device.get_device_queue(family, 0);
            let mem = instance.get_physical_device_memory_properties(pd);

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
            let ranges = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).offset(0).size(8)];
            let layouts = [set_layout];
            let layout = device
                .create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts).push_constant_ranges(&ranges), None)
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
                let info = vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout);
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
            let pool = device
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .queue_family_index(family)
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                )
                .map_err(e("command pool"))?;
            let cb = device
                .allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1))
                .map_err(e("command buffer"))?[0];
            let fence = device.create_fence(&vk::FenceCreateInfo::default(), None).map_err(e("fence"))?;
            let queries = device
                .create_query_pool(
                    &vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(STAMPS),
                    None,
                )
                .map_err(e("query pool"))?;
            let tick_ns = p.limits.timestamp_period as f64;
            Ok(Vk {
                _entry: entry,
                instance,
                device,
                push,
                queue,
                mem,
                set_layout,
                layout,
                module,
                pipelines,
                pool,
                cb,
                fence,
                queries,
                tick_ns,
                name,
                software,
                host,
            })
        }
    }

    /// A buffer of `size` bytes (zeroed when it is host-visible).
    pub fn buffer(&self, size: u64, kind: Kind) -> Result<Buf> {
        let size = size.max(16);
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
        // SAFETY: objects of this device; freed in `free`.
        unsafe {
            let buffer = self
                .device
                .create_buffer(&vk::BufferCreateInfo::default().size(size).usage(usage), None)
                .map_err(e("buffer"))?;
            let req = self.device.get_buffer_memory_requirements(buffer);
            use vk::MemoryPropertyFlags as M;
            let wants: &[M] = match kind {
                Kind::Device => &[M::DEVICE_LOCAL, M::empty()],
                Kind::Upload => &[M::HOST_VISIBLE | M::HOST_COHERENT],
                Kind::Readback => &[M::HOST_VISIBLE | M::HOST_COHERENT | M::HOST_CACHED, M::HOST_VISIBLE | M::HOST_COHERENT],
            };
            let ty = wants.iter().find_map(|&w| {
                (0..self.mem.memory_type_count)
                    .find(|&i| req.memory_type_bits & (1 << i) != 0 && self.mem.memory_types[i as usize].property_flags.contains(w))
            });
            let Some(ty) = ty else {
                self.device.destroy_buffer(buffer, None);
                return Err(format!("no memory type for {size} bytes"));
            };
            let memory = match self
                .device
                .allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty), None)
            {
                Ok(m) => m,
                Err(r) => {
                    self.device.destroy_buffer(buffer, None);
                    return Err(format!("{} MB of GPU memory: {r:?}", size >> 20));
                }
            };
            self.device.bind_buffer_memory(buffer, memory, 0).map_err(e("bind"))?;
            let ptr = if kind == Kind::Device {
                std::ptr::null_mut()
            } else {
                let p = self.device.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()).map_err(e("map"))? as *mut u8;
                std::ptr::write_bytes(p, 0, size as usize);
                p
            };
            Ok(Buf { buffer, memory, size, ptr })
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
            let r = (ext.fp().get_memory_host_pointer_properties_ext)(self.device.handle(), ht, ptr as *const _, &mut hp);
            if r != vk::Result::SUCCESS {
                return Err(format!("host pointer: {r:?}"));
            }
            let mut ext_info = vk::ExternalMemoryBufferCreateInfo::default().handle_types(ht);
            let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
            let buffer = self
                .device
                .create_buffer(&vk::BufferCreateInfo::default().size(size).usage(usage).push_next(&mut ext_info), None)
                .map_err(e("buffer"))?;
            let req = self.device.get_buffer_memory_requirements(buffer);
            let Some(ty) = (0..self.mem.memory_type_count).find(|&i| (hp.memory_type_bits & req.memory_type_bits) & (1 << i) != 0) else {
                self.device.destroy_buffer(buffer, None);
                return Err("no memory type for imported host memory".into());
            };
            let mut import = vk::ImportMemoryHostPointerInfoEXT::default().handle_type(ht).host_pointer(ptr as *mut _);
            let memory = match self.device.allocate_memory(
                &vk::MemoryAllocateInfo::default().allocation_size(size).memory_type_index(ty).push_next(&mut import),
                None,
            ) {
                Ok(m) => m,
                Err(r) => {
                    self.device.destroy_buffer(buffer, None);
                    return Err(format!("import: {r:?}"));
                }
            };
            self.device.bind_buffer_memory(buffer, memory, 0).map_err(e("bind"))?;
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

    pub fn begin(&self) -> Result<()> {
        // SAFETY: the previous frame's submission was waited for.
        unsafe {
            self.device.reset_command_buffer(self.cb, vk::CommandBufferResetFlags::empty()).map_err(e("reset"))?;
            self.device
                .begin_command_buffer(self.cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))
                .map_err(e("begin"))?;
            self.device.cmd_reset_query_pool(self.cb, self.queries, 0, STAMPS);
            Ok(())
        }
    }

    /// Timestamp `i` (< [`STAMPS`]) once everything before is done.
    pub fn stamp(&self, i: u32) {
        // SAFETY: recording; the pool has STAMPS queries.
        unsafe {
            self.device
                .cmd_write_timestamp(self.cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, self.queries, i)
        }
    }

    /// The frame's timestamps in ms after the first (after the fence).
    pub fn stamps(&self) -> [f64; STAMPS as usize] {
        let mut t = [0u64; STAMPS as usize];
        // SAFETY: the frame was waited for; all STAMPS were written.
        let ok = unsafe {
            self.device
                .get_query_pool_results(self.queries, 0, &mut t, vk::QueryResultFlags::TYPE_64)
                .is_ok()
        };
        let mut out = [0.0; STAMPS as usize];
        if ok {
            for i in 0..STAMPS as usize {
                out[i] = t[i].saturating_sub(t[0]) as f64 * self.tick_ns / 1e6;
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
            .dst_access_mask(A::SHADER_READ | A::SHADER_WRITE | A::TRANSFER_READ | A::TRANSFER_WRITE | A::HOST_READ)];
        // SAFETY: recording.
        unsafe {
            self.device.cmd_pipeline_barrier(
                self.cb,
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
        unsafe { self.device.cmd_copy_buffer(self.cb, src.buffer, dst.buffer, &r) }
    }

    pub fn zero(&self, b: &Buf) {
        // SAFETY: recording.
        unsafe { self.device.cmd_fill_buffer(self.cb, b.buffer, 0, vk::WHOLE_SIZE, 0) }
    }

    /// One dispatch of `pipeline` over `groups` with the bindings (canvas,
    /// source, parameters, scratch) and the parameters at word `off`.
    pub fn dispatch(&self, pipeline: vk::Pipeline, bufs: [&Buf; 4], off: u32, groups: (u32, u32)) {
        let infos: Vec<[vk::DescriptorBufferInfo; 1]> = bufs
            .iter()
            .map(|b| [vk::DescriptorBufferInfo::default().buffer(b.buffer).offset(0).range(vk::WHOLE_SIZE)])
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
        unsafe {
            self.device.cmd_bind_pipeline(self.cb, vk::PipelineBindPoint::COMPUTE, pipeline);
            self.push.cmd_push_descriptor_set(self.cb, vk::PipelineBindPoint::COMPUTE, self.layout, 0, &writes);
            let bytes: &[u8] = std::slice::from_raw_parts(pc.as_ptr() as *const u8, 8);
            self.device.cmd_push_constants(self.cb, self.layout, vk::ShaderStageFlags::COMPUTE, 0, bytes);
            self.device.cmd_dispatch(self.cb, groups.0, groups.1, 1);
        }
    }

    /// Submit the frame's commands and wait for them.
    pub fn submit_and_wait(&self) -> Result<()> {
        // SAFETY: recorded on this thread; the fence is ours.
        unsafe {
            self.device.end_command_buffer(self.cb).map_err(e("end"))?;
            let cbs = [self.cb];
            self.device.reset_fences(&[self.fence]).map_err(e("reset fence"))?;
            self.device
                .queue_submit(self.queue, &[vk::SubmitInfo::default().command_buffers(&cbs)], self.fence)
                .map_err(e("submit"))?;
            // Two seconds: a GPU that hangs is an error, not a stall forever.
            self.device.wait_for_fences(&[self.fence], true, 2_000_000_000).map_err(e("wait"))
        }
    }
}

impl Drop for Vk {
    fn drop(&mut self) {
        // SAFETY: everything below was made by this device and instance.
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_fence(self.fence, None);
            self.device.destroy_query_pool(self.queries, None);
            self.device.destroy_command_pool(self.pool, None);
            for p in [self.pipelines.fill, self.pipelines.vpass, self.pipelines.layer] {
                self.device.destroy_pipeline(p, None);
            }
            self.device.destroy_shader_module(self.module, None);
            self.device.destroy_pipeline_layout(self.layout, None);
            self.device.destroy_descriptor_set_layout(self.set_layout, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}
