//! Raw Vulkan (ash) transfers, what wgpu doesn't expose: the grains'
//! mapping imported as GPU-visible memory (`VK_EXT_external_memory_host`,
//! DMA straight from and into the grains, no staging copy) and the GPU's
//! copy engines through transfer-only queues (uploads and downloads at
//! once).

use ash::vk;

use crate::{Shm, Stats};

pub fn bench(
    shm: &Shm,
    fb: usize,
    n_in: usize,
    n_out: usize,
    frames: usize,
    budget: f64,
    grain_in: &dyn Fn(usize, usize) -> usize,
    grain_out: &dyn Fn(usize, usize) -> usize,
) -> Result<(), String> {
    unsafe { run(shm, fb, n_in, n_out, frames, budget, grain_in, grain_out) }.map_err(|e| format!("Vulkan: {e}"))
}

fn e(r: vk::Result) -> String {
    format!("{r:?}")
}

#[allow(clippy::too_many_arguments)]
unsafe fn run(
    shm: &Shm,
    fb: usize,
    n_in: usize,
    n_out: usize,
    frames: usize,
    budget: f64,
    grain_in: &dyn Fn(usize, usize) -> usize,
    grain_out: &dyn Fn(usize, usize) -> usize,
) -> Result<(), String> {
    let entry = ash::Entry::load().map_err(|e| e.to_string())?;
    let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_2);
    let instance = entry
        .create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None)
        .map_err(e)?;
    let pd = instance
        .enumerate_physical_devices()
        .map_err(e)?
        .into_iter()
        .find(|&p| instance.get_physical_device_properties(p).device_type == vk::PhysicalDeviceType::DISCRETE_GPU)
        .ok_or("no discrete GPU")?;
    let mut host_props = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
    let name = {
        let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut host_props);
        instance.get_physical_device_properties2(pd, &mut props2);
        props2.properties.device_name_as_c_str().unwrap_or_default().to_string_lossy().into_owned()
    };
    let align = host_props.min_imported_host_pointer_alignment as usize;
    let families = instance.get_physical_device_queue_family_properties(pd);
    let transfer = families
        .iter()
        .position(|f| {
            f.queue_flags.contains(vk::QueueFlags::TRANSFER)
                && !f.queue_flags.intersects(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
        })
        .ok_or("no transfer-only queue family")?;
    let tq = families[transfer].queue_count.min(2);
    println!(
        "Vulkan (ash): {name}; host pointer alignment {align} B; transfer-only family {transfer} with {} queues",
        families[transfer].queue_count
    );
    if shm.ptr as usize % align != 0 || shm.len % align != 0 {
        return Err(format!("the mapping isn't aligned to {align}"));
    }
    // Downloads on the compute queue (where the drawing is), uploads on the
    // copy engine.
    let compute = families
        .iter()
        .position(|f| f.queue_flags.contains(vk::QueueFlags::COMPUTE) && !f.queue_flags.contains(vk::QueueFlags::GRAPHICS))
        .or_else(|| families.iter().position(|f| f.queue_flags.contains(vk::QueueFlags::COMPUTE)))
        .ok_or("no compute queue")?;
    let prio = [1.0f32];
    let qinfo = [
        vk::DeviceQueueCreateInfo::default().queue_family_index(transfer as u32).queue_priorities(&prio),
        vk::DeviceQueueCreateInfo::default().queue_family_index(compute as u32).queue_priorities(&prio),
    ];
    let exts = [ash::ext::external_memory_host::NAME.as_ptr()];
    let device = instance
        .create_device(pd, &vk::DeviceCreateInfo::default().queue_create_infos(&qinfo).enabled_extension_names(&exts), None)
        .map_err(e)?;
    let q_up = device.get_device_queue(transfer as u32, 0);
    let q_dn = device.get_device_queue(compute as u32, 0);
    let _ = tq;
    let host_ext = ash::ext::external_memory_host::Device::new(&instance, &device);
    let mem_props = instance.get_physical_device_memory_properties(pd);

    // Device buffers.
    let usage = vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
    let device_buf = |size: usize| -> Result<vk::Buffer, String> {
        let b = device.create_buffer(&vk::BufferCreateInfo::default().size(size as u64).usage(usage), None).map_err(e)?;
        let req = device.get_buffer_memory_requirements(b);
        let ty = (0..mem_props.memory_type_count)
            .find(|&i| {
                req.memory_type_bits & (1 << i) != 0
                    && mem_props.memory_types[i as usize].property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
            })
            .ok_or("no device-local memory")?;
        let m = device
            .allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty), None)
            .map_err(e)?;
        device.bind_buffer_memory(b, m, 0).map_err(e)?;
        Ok(b)
    };
    let din: Vec<vk::Buffer> = (0..n_in).map(|_| device_buf(fb)).collect::<Result<_, _>>()?;
    let dout: Vec<vk::Buffer> = (0..n_out).map(|_| device_buf(fb)).collect::<Result<_, _>>()?;

    // The grains' mapping, imported.
    let mut imported = None;
    for ht in [
        vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT,
        vk::ExternalMemoryHandleTypeFlags::HOST_MAPPED_FOREIGN_MEMORY_EXT,
    ] {
        let mut hp = vk::MemoryHostPointerPropertiesEXT::default();
        let r = (host_ext.fp().get_memory_host_pointer_properties_ext)(device.handle(), ht, shm.ptr as *const _, &mut hp);
        if r != vk::Result::SUCCESS {
            println!("  host pointer as {ht:?}: {r:?}");
            continue;
        }
        let mut ext_info = vk::ExternalMemoryBufferCreateInfo::default().handle_types(ht);
        let b = device
            .create_buffer(&vk::BufferCreateInfo::default().size(shm.len as u64).usage(usage).push_next(&mut ext_info), None)
            .map_err(e)?;
        let req = device.get_buffer_memory_requirements(b);
        let Some(ty) = (0..mem_props.memory_type_count).find(|&i| (hp.memory_type_bits & req.memory_type_bits) & (1 << i) != 0) else {
            println!("  host pointer as {ht:?}: no common memory type");
            continue;
        };
        let mut import = vk::ImportMemoryHostPointerInfoEXT::default().handle_type(ht).host_pointer(shm.ptr as *mut _);
        match device.allocate_memory(
            &vk::MemoryAllocateInfo::default().allocation_size(shm.len as u64).memory_type_index(ty).push_next(&mut import),
            None,
        ) {
            Ok(m) => {
                device.bind_buffer_memory(b, m, 0).map_err(e)?;
                println!("  grains imported as {ht:?}");
                imported = Some(b);
                break;
            }
            Err(r) => println!("  import as {ht:?}: {r:?}"),
        }
    }
    let host = imported.ok_or("the grains' mapping can't be imported")?;

    let pool = device
        .create_command_pool(
            &vk::CommandPoolCreateInfo::default()
                .queue_family_index(transfer as u32)
                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
            None,
        )
        .map_err(e)?;
    let pool_c = device
        .create_command_pool(
            &vk::CommandPoolCreateInfo::default()
                .queue_family_index(compute as u32)
                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
            None,
        )
        .map_err(e)?;
    let cbs = [
        device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)).map_err(e)?[0],
        device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool_c).command_buffer_count(1)).map_err(e)?[0],
    ];
    let fences: Vec<vk::Fence> = (0..2).map(|_| device.create_fence(&Default::default(), None).unwrap()).collect();
    let record = |cb: vk::CommandBuffer, up: Option<usize>, down: Option<usize>| -> Result<(), String> {
        device.reset_command_buffer(cb, Default::default()).map_err(e)?;
        device
            .begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))
            .map_err(e)?;
        if let Some(g) = up {
            for (i, b) in din.iter().enumerate() {
                let r = [vk::BufferCopy { src_offset: grain_in(i, g) as u64, dst_offset: 0, size: fb as u64 }];
                device.cmd_copy_buffer(cb, host, *b, &r);
            }
        }
        if let Some(g) = down {
            for (o, b) in dout.iter().enumerate() {
                let r = [vk::BufferCopy { src_offset: 0, dst_offset: grain_out(o, g) as u64, size: fb as u64 }];
                device.cmd_copy_buffer(cb, *b, host, &r);
            }
        }
        device.end_command_buffer(cb).map_err(e)
    };
    let submit = |q: vk::Queue, i: usize| -> Result<(), String> {
        device.reset_fences(&[fences[i]]).map_err(e)?;
        let c = [cbs[i]];
        device.queue_submit(q, &[vk::SubmitInfo::default().command_buffers(&c)], fences[i]).map_err(e)
    };
    let wait = |i: &[usize]| -> Result<(), String> {
        let f: Vec<vk::Fence> = i.iter().map(|&i| fences[i]).collect();
        device.wait_for_fences(&f, true, u64::MAX).map_err(e)
    };

    // Correctness: an input up and down again lands unchanged.
    {
        record(cbs[0], Some(0), None)?;
        submit(q_up, 0)?;
        wait(&[0])?;
        let mut err = None;
        let cb = cbs[1];
        device.reset_command_buffer(cb, Default::default()).map_err(e)?;
        device.begin_command_buffer(cb, &Default::default()).map_err(e)?;
        let r = [vk::BufferCopy { src_offset: 0, dst_offset: grain_out(0, 0) as u64, size: fb as u64 }];
        device.cmd_copy_buffer(cb, din[0], host, &r);
        device.end_command_buffer(cb).map_err(e)?;
        submit(q_dn, 1)?;
        wait(&[1])?;
        if shm.slice(grain_in(0, 0), fb) != shm.slice(grain_out(0, 0), fb) {
            err = Some("the round trip changed the frame");
        }
        println!("  round trip through the GPU: {}", err.unwrap_or("identical"));
    }

    let mut g = 0usize;
    let mut fail: Option<String> = None;
    let mut step = |f: &mut dyn FnMut(usize) -> Result<(), String>| {
        if let Err(x) = f(g) {
            fail.get_or_insert(x);
        }
        g ^= 1;
    };
    crate::time(frames, || step(&mut |g| { record(cbs[0], Some(g), None)?; submit(q_up, 0)?; wait(&[0]) }))
        .show(&format!("upload {n_in} (DMA from the grains)"), budget);
    crate::time(frames, || step(&mut |g| { record(cbs[1], None, Some(g))?; submit(q_dn, 1)?; wait(&[1]) }))
        .show(&format!("download {n_out} (DMA into the grains)"), budget);
    crate::time(frames, || step(&mut |g| { record(cbs[0], Some(g), Some(g))?; submit(q_up, 0)?; wait(&[0]) }))
        .show("up + down in series (add the draw: ~0.5 ms)", budget);
    crate::time(frames, || {
        step(&mut |g| {
            record(cbs[0], Some(g), None)?;
            record(cbs[1], None, Some(1 - g))?;
            submit(q_up, 0)?;
            submit(q_dn, 1)?;
            wait(&[0, 1])
        })
    })
    .show("up (frame k, copy engine) and down (k-1, compute queue) at once", budget);
    let _: Stats;
    device.device_wait_idle().ok();
    match fail {
        Some(f) => Err(f),
        None => Ok(()),
    }
}
