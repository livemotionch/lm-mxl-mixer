//! The boundary between the engine and a compositor backend
//! (docs/gpu-backend.md §2): once per output frame the engine hands a
//! [`FrameJob`], every drawing of the frame in order, its layers naming
//! their sources ([`SrcRef`]) instead of holding their bytes. A backend
//! ([`Compositor`]) draws them all and writes the outputs through an
//! [`OutputSink`]; the CPU's ([`super::cpu::CpuCompositor`]) straight into
//! the grains, a GPU's after uploading what is shown.
//!
//! What a frame shows is decided before (the control side, from the grain
//! index), so every backend draws the same frame.

use super::mixer10::{Layer, SourceInfo};
use super::render10::Source10;

/// A source by what it is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SrcRef {
    /// An input's current grain (by source index: the inputs come first)
    Input(usize),
    /// A still of the media pool (0-based)
    Still(usize),
    /// What a media player shows (0-based)
    Player(usize),
    /// A frame of a clip of the media pool (stingers)
    Clip { clip: usize, frame: usize },
    /// A scene drawn before in this frame (0-based)
    Scene(usize),
    /// The programme of an ME drawn before in this frame (0-based: ME 2 is 1)
    Me(usize),
}

impl SrcRef {
    /// Bytes in host memory the engine has ([`Sources`]), not drawn in the
    /// frame.
    pub fn is_host(self) -> bool {
        !matches!(self, SrcRef::Scene(_) | SrcRef::Me(_))
    }
}

/// A layer's source in a job: what it is and what the plan needs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JobSrc {
    pub at: SrcRef,
    pub width: usize,
    pub height: usize,
    pub has_key: bool,
    /// The fill is premultiplied by its key (2.2)
    pub premultiplied: bool,
}

impl JobSrc {
    /// `at`, which is `s`.
    pub fn of(at: SrcRef, s: &Source10) -> JobSrc {
        JobSrc {
            at,
            width: s.width,
            height: s.height,
            has_key: s.key.is_some(),
            premultiplied: s.premultiplied,
        }
    }

    /// A frame the backend draws (a scene, an ME's programme): the house
    /// size, no key.
    pub fn drawn(at: SrcRef, width: usize, height: usize) -> JobSrc {
        JobSrc {
            at,
            width,
            height,
            has_key: false,
            premultiplied: false,
        }
    }
}

impl SourceInfo for JobSrc {
    fn width(&self) -> usize {
        self.width
    }
    fn height(&self) -> usize {
        self.height
    }
    fn has_key(&self) -> bool {
        self.has_key
    }
}

/// Where a drawing goes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Target {
    /// A scene's frame (a source of what is drawn after it)
    Scene(usize),
    /// An ME's programme, ME 2 and up (re-entry into the MEs below)
    Me(usize),
    /// An output's grain (by its index in the outputs)
    Output(usize),
}

/// One drawing of the frame.
pub struct Drawing {
    pub target: Target,
    /// A scene's or an ME's frame is also this output
    pub output: Option<usize>,
    /// The colour under the layers; `None`: over what the target holds
    pub background: Option<[u16; 3]>,
    pub layers: Vec<Layer<JobSrc>>,
    /// When that target was drawn before in this frame: a copy of it with
    /// these layers over it (no background) instead of `layers` (ME 1's
    /// programme: its clean feed and the DSKs and FTB)
    pub over: Option<(Target, Vec<Layer<JobSrc>>)>,
}

/// Every drawing of an output frame, in order (scenes, a scene shown in
/// another first; MEs highest first; ME 1's clean feed before its
/// programme).
pub struct FrameJob {
    /// The output grain
    pub index: u64,
    pub width: usize,
    pub height: usize,
    /// The frame interval (s)
    pub interval: f64,
    /// Draw in parallel strips (the engine's decision for the frame)
    pub parallel: bool,
    pub drawings: Vec<Drawing>,
}

impl FrameJob {
    /// Each source the job shows from host memory, once.
    pub fn host_sources(&self) -> Vec<SrcRef> {
        let mut out = Vec::new();
        let mut add = |layers: &[Layer<JobSrc>]| {
            for l in layers {
                if let Some(s) = &l.source {
                    if s.at.is_host() && !out.contains(&s.at) {
                        out.push(s.at);
                    }
                }
            }
        };
        for d in &self.drawings {
            add(&d.layers);
            if let Some((_, top)) = &d.over {
                add(top);
            }
        }
        out
    }
}

/// The frames of the host sources this frame ([`SrcRef::is_host`]).
pub trait Sources {
    fn source(&self, at: SrcRef) -> Option<Source10<'_>>;

    /// What owns a source whose bytes never change while it is held (a
    /// still, what a player shows, a clip): a backend may keep its copy
    /// (on a GPU) as long as it holds this, and knows it by its address.
    /// `None`: the bytes change from frame to frame (an input's grain).
    fn owner(&self, _at: SrcRef) -> Option<std::sync::Arc<dyn std::any::Any + Send + Sync>> {
        None
    }

    /// The source's bytes in memory a GPU may import (a writable view of an
    /// input's grain), and what lives exactly as long as they stay mapped
    /// there. `None`: not importable (copied).
    fn importable(
        &self,
        _at: SrcRef,
    ) -> Option<(*const u8, std::sync::Arc<dyn std::any::Any + Send + Sync>)> {
        None
    }

    /// The flow and grain a source's bytes are (an input's grain read from
    /// its current reader): a GPU may take them from the flow's GPU copy
    /// (mxl-gpu, docs/gpu-backend.md §13) instead of host memory. `None`:
    /// from host memory only.
    fn flow_grain(&self, _at: SrcRef) -> Option<FlowGrain> {
        None
    }
}

/// Grain `index` of flow `flow` in the MXL domain `domain`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FlowGrain {
    pub domain: std::path::PathBuf,
    pub flow: uuid::Uuid,
    pub index: u64,
}

/// An output's flow, for a GPU that publishes its frames as the flow's GPU
/// copy too (mxl-gpu, docs/gpu-backend.md §13).
#[derive(Clone)]
pub struct OutputFlow {
    pub domain: std::path::PathBuf,
    pub flow: uuid::Uuid,
    /// Bytes of a grain's payload (the GPU copy's slots hold the same)
    pub grain_size: usize,
    /// The MXL instance writing the flow (whether core readers read it)
    pub instance: std::sync::Arc<crate::mxlio::Instance>,
}

/// Where the GPU took the frame's inputs from and what it published as GPU
/// copies (docs/gpu-backend.md §13), for the counters.
#[derive(Debug, Clone, Default)]
pub struct FlowReport {
    /// Inputs (source indices) drawn from their flow's GPU copy
    pub inputs_gpu: Vec<usize>,
    /// Inputs uploaded from host memory
    pub inputs_host: Vec<usize>,
    /// Of those, the inputs that would have been taken from a GPU copy (no
    /// copy yet, not there in time, overwritten while copied, gone)
    pub inputs_fallback: Vec<usize>,
    /// Inputs whose GPU copy is filled by their flow's writer (native, in
    /// step with its host grains), and by an agent
    pub inputs_native: Vec<usize>,
    pub inputs_agent: Vec<usize>,
    /// Inputs whose agent's copy did not hold the grain and was not waited
    /// for (read offset ≤ 1): from host memory
    pub inputs_unwaited: Vec<usize>,
    /// Inputs that stopped asking for their agent's copy (read offset ≤ 1,
    /// too few grains there in time): from host memory, not a fallback
    pub inputs_dropped: Vec<usize>,
    /// Drawn twice: a slot of a GPU copy drawn from no longer held its grain
    /// once the GPU was done (those inputs then from host memory)
    pub redrawn: bool,
    /// Outputs (indices) published as GPU copies
    pub outputs_gpu: Vec<usize>,
    /// Outputs whose host grain was committed without its payload (flagged
    /// invalid: no core reader reads the flow, `MIXER_GPU_FLOWS_HOST=on-demand`)
    pub outputs_skipped: Vec<usize>,
    /// The frame on the GPU (ms after its start): uploads done, drawing done,
    /// downloads done
    pub gpu_ms: [f64; 3],
    /// Bytes uploaded from host memory, and read on the GPU from GPU copies
    pub uploaded: u64,
    pub device_copied: u64,
}

/// The output grains of this frame: `write` opens output `output`'s grain,
/// hands its bytes to `f` and commits it.
///
/// A GPU fills the grains itself: `open` opens a grain and leaves it open
/// (its memory stays where it is) until `commit` or `cancel`. A sink
/// without that (`open` gives `Err`) is written with `write`.
pub trait OutputSink {
    fn write(&mut self, output: usize, f: &mut dyn FnMut(&mut [u8])) -> Result<(), String>;

    fn open(&mut self, _output: usize) -> Result<OpenOutput, String> {
        Err("not supported".into())
    }

    /// Commit a grain filled after `open`.
    fn commit(&mut self, _output: usize) -> Result<(), String> {
        Err("not open".into())
    }

    /// Give a grain opened with `open` up.
    fn cancel(&mut self, _output: usize) {}

    /// The output's flow (a GPU publishes its frames as the flow's GPU copy
    /// too). `None`: host grains only.
    fn flow(&self, _output: usize) -> Option<OutputFlow> {
        None
    }

    /// Whether the output's host grain is needed whatever core readers do
    /// (the preview tap reads PGM and PVW).
    fn host_needed(&self, _output: usize) -> bool {
        true
    }

    /// Commit the output's grain without its payload, flagged invalid (its
    /// GPU copy has the frame; no core reader reads the host flow).
    fn skip(&mut self, _output: usize) -> Result<(), String> {
        Err("not supported".into())
    }
}

/// An output's grain opened for writing.
pub struct OpenOutput {
    pub ptr: *mut u8,
    pub len: usize,
    /// Lives as long as the grain's memory stays mapped where it is (the
    /// writer): a GPU may import it while this lives
    pub mapped: std::sync::Arc<dyn std::any::Any + Send + Sync>,
}

/// What an output's drawing cost.
#[derive(Debug, Clone, Copy)]
pub struct OutputDrawn {
    pub output: usize,
    pub seconds: f64,
    pub parallel: bool,
    /// The grain was written
    pub ok: bool,
}

/// A compositor backend.
pub trait Compositor: Send {
    /// `cpu`, `gpu`
    fn name(&self) -> &'static str;
    /// Draw every drawing of `job`, the outputs through `sink`.
    fn render(
        &mut self,
        job: &FrameJob,
        sources: &dyn Sources,
        sink: &mut dyn OutputSink,
    ) -> Vec<OutputDrawn>;
    /// The outputs were opened or closed (their indices moved).
    fn outputs_changed(&mut self);
    /// It could not draw (a GPU lost, out of memory): the engine draws on
    /// the CPU from the next frame.
    fn failed(&self) -> bool {
        false
    }
    /// It takes inputs from GPU copies of their flows and publishes outputs
    /// as GPU copies (docs/gpu-backend.md §13).
    fn gpu_flows(&self) -> bool {
        false
    }
    /// The last frame's report (a GPU).
    fn report(&self) -> Option<FlowReport> {
        None
    }
}
