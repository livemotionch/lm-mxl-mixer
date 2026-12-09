//! Which compositor draws the frames (`MIXER_BACKEND`, docs/gpu-backend.md
//! §6): the CPU's, or the GPU's when there is a GPU that draws a test frame
//! as the CPU does.

use crate::compositor::cpu::CpuCompositor;
use crate::compositor::job::Compositor;
use crate::config::{Backend, Config};

/// The compositor the engine starts with.
pub struct Chosen {
    pub compositor: Box<dyn Compositor>,
    /// The GPU and its driver
    pub adapter: Option<String>,
    /// GPU copies of flows (docs/gpu-backend.md §13): `on`, or why not
    pub gpu_flows: String,
}

impl Chosen {
    pub fn cpu(config: &Config) -> Chosen {
        Chosen {
            compositor: Box::new(CpuCompositor::new(config.threads)),
            adapter: None,
            gpu_flows: "off (drawing on the CPU)".into(),
        }
    }
}

/// `cpu`: the CPU. `gpu`: the GPU, or an error (exit 78). `auto`: the GPU
/// when there is one and it passes the test frame, else the CPU.
pub fn choose(config: &Config) -> Result<Chosen, String> {
    match config.backend {
        Backend::Cpu => Ok(Chosen::cpu(config)),
        Backend::Gpu => gpu(config).map_err(|e| format!("MIXER_BACKEND=gpu: {e}")),
        Backend::Auto => match gpu(config) {
            Ok(c) => Ok(c),
            Err(e) => {
                tracing::info!("drawing on the CPU: {e}");
                Ok(Chosen::cpu(config))
            }
        },
    }
}

#[cfg(feature = "gpu")]
fn gpu(config: &Config) -> Result<Chosen, String> {
    // A software device (lavapipe) only when asked for (tests).
    let software = std::env::var("MIXER_GPU_SOFTWARE").as_deref() == Ok("1");
    let mut g = crate::gpu::GpuCompositor::new(config.gpu.as_deref(), software, config.threads)?;
    let (w, h) = (config.format.width as usize, config.format.height as usize);
    g.self_test(w, h)
        .map_err(|e| format!("{}: {e}", g.adapter()))?;
    let adapter = g.adapter().to_string();
    tracing::info!("drawing on the GPU: {adapter} (the test frame is the CPU's)");
    // GPU copies of flows (docs/gpu-backend.md §13): with libmxl-gpu.
    let gpu_flows = match config.gpu_flows {
        crate::config::GpuFlows::Off => "off (MIXER_GPU_FLOWS=off)".to_string(),
        crate::config::GpuFlows::Auto => match g.enable_flows(
            config.gpu_flows_host,
            crate::gpu::Waits::for_offset(
                config.read_offset,
                config.input_wait_ns,
                config.gpu_flows_wait_ns,
            ),
            config.gpu_flows_agent_drop.at_offset(config.read_offset),
        ) {
            Ok(()) => {
                tracing::info!("GPU copies of flows: inputs from them when there are, outputs published as GPU copies (host payload {:?})", config.gpu_flows_host);
                "on".to_string()
            }
            Err(e) => {
                tracing::info!("no GPU copies of flows: {e}");
                format!("off ({e})")
            }
        },
    };
    Ok(Chosen {
        compositor: Box::new(g),
        adapter: Some(adapter),
        gpu_flows,
    })
}

#[cfg(not(feature = "gpu"))]
fn gpu(_: &Config) -> Result<Chosen, String> {
    Err("this build has no GPU support".into())
}
