//! GPU copies of MXL flows (mxl-gpu, docs/gpu-backend.md §13): the inputs'
//! copies imported into Vulkan and read on the GPU, the outputs published as
//! copies the GPU writes.
//!
//! A flow's GPU copy is a ring of slots in VRAM (grain `i` in slot
//! `i % slots`, the host payload's layout), shared as a CUDA VMM allocation
//! (a POSIX fd Vulkan imports as `OPAQUE_FD`). Readers hold its demand, so
//! `mxl-gpu-agent` fills it from the host flow; a reader waits for grain `i`
//! (`wait_grain`), copies the slot on the GPU, and only after that copy
//! completed and `check_grain` says the slot still holds `i` is what was
//! copied valid. The mixer's outputs are native writers of their copies:
//! `begin_grain`, the GPU writes the slot, `commit_grain` after the GPU is
//! done.
//!
//! Nothing here blocks the media thread on another process: readers connect
//! in the background (libmxl-gpu), outputs' allocations and writers are made
//! on a thread of their own, and readers and writers are released on one
//! (releasing waits for the library's thread).

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::mpsc::{Receiver, TryRecvError};
use std::sync::Arc;
use std::time::Instant;

use mxl_gpu::{Api, CudaMemory, HostDemand, Reader, Status, Writer};
use uuid::Uuid;

use super::vk::{Buf, Vk};
use crate::compositor::job::{FlowGrain, OutputFlow};
use crate::config::GpuFlowsHost;

/// Slots of an output's GPU copy.
pub const OUTPUT_SLOTS: u32 = 8;

/// Frames a reader of an input's copy is kept while the input is not read
/// (its demand makes an agent upload the flow).
const KEEP_READER: u64 = 250;

/// Frames an output's copy is kept while the output is not drawn.
const KEEP_WRITER: u64 = 50;

/// Frames before a copy that failed (import, allocation) is tried again.
const RETRY: u64 = 500;

/// How long a reader waits for its filler's heartbeat (libmxl-gpu's
/// default 100 ms): a filler that stops is noticed within this.
const READER_OPTIONS: &str = r#"{"staleMs": 100}"#;

/// Host demand: core readers that read an output within this are served.
const HOST_WINDOW_NS: u64 = 1_000_000_000;

/// A copy's memory imported into Vulkan.
pub struct Ring {
    pub buf: Buf,
    generation: u64,
    slot_stride: u64,
    grain_size: u64,
}

/// The copy of an input's flow on this GPU.
struct InCopy {
    reader: Option<Reader>,
    ring: Option<Ring>,
    /// The frame it was last read in
    used: u64,
    /// Not imported again before this frame (it failed)
    retry_at: u64,
}

/// Where to read grain `index` of an input on the GPU: its slot.
#[derive(Clone)]
pub struct InGrain {
    pub key: (PathBuf, Uuid),
    pub offset: u64,
    generation: u64,
    index: u64,
}

/// An output's copy, once made.
struct OutReady {
    ring: Ring,
    writer: Writer,
    demand: Option<HostDemand>,
    _cuda: CudaMemory,
    /// The writer's MXL instance outlives the host demand's reader
    _instance: Arc<crate::mxlio::Instance>,
    grain_size: usize,
}

enum OutState {
    /// Being allocated and opened on another thread
    Opening(Receiver<Result<Opened, String>>),
    Ready(Box<OutReady>),
    Failed {
        retry_at: u64,
    },
}

struct OutCopy {
    state: OutState,
    used: u64,
}

/// What the opening thread hands back.
struct Opened {
    writer: Writer,
    cuda: CudaMemory,
    fd: std::os::fd::OwnedFd,
    alloc_size: u64,
    slot_stride: u64,
    grain_size: u64,
    demand: Option<HostDemand>,
}

/// An output's slot for this frame.
pub struct OutGrain {
    pub flow: Uuid,
    pub offset: u64,
    pub index: u64,
}

pub struct Flows {
    api: Api,
    uuid: [u8; 16],
    host: GpuFlowsHost,
    wait_ns: u64,
    inputs: HashMap<(PathBuf, Uuid), InCopy>,
    outputs: HashMap<Uuid, OutCopy>,
    /// Problems logged once per kind and flow
    logged: std::collections::HashSet<String>,
}

/// Release on another thread (the library joins its own).
fn release<T: Send + 'static>(t: T) {
    std::thread::spawn(move || drop(t));
}

impl Flows {
    /// libmxl-gpu loaded, for the GPU `uuid`.
    pub fn new(vk: &Vk, host: GpuFlowsHost, wait_ns: u64) -> Result<Flows, String> {
        if !vk.fd_import {
            return Err(format!("{}: no VK_KHR_external_memory_fd", vk.name));
        }
        let api = Api::load()?;
        Ok(Flows {
            api,
            uuid: vk.uuid,
            host,
            wait_ns,
            inputs: HashMap::new(),
            outputs: HashMap::new(),
            logged: Default::default(),
        })
    }

    fn log_once(&mut self, key: String, msg: impl FnOnce() -> String) {
        if self.logged.insert(key) {
            tracing::warn!("{}", msg());
        }
    }

    /// Between frames (the GPU idle): copies not used for a while go.
    pub fn collect(&mut self, vk: &Vk, frame: u64) {
        let gone: Vec<(PathBuf, Uuid)> = self
            .inputs
            .iter()
            .filter(|(_, c)| frame - c.used > KEEP_READER)
            .map(|(k, _)| k.clone())
            .collect();
        for k in gone {
            if let Some(mut c) = self.inputs.remove(&k) {
                tracing::info!("GPU copy of {}: not read any more, demand dropped", k.1);
                if let Some(r) = c.ring.take() {
                    vk.free(r.buf);
                }
                if let Some(r) = c.reader.take() {
                    release(r);
                }
            }
        }
        let gone: Vec<Uuid> = self
            .outputs
            .iter()
            .filter(|(_, c)| frame - c.used > KEEP_WRITER)
            .map(|(k, _)| *k)
            .collect();
        for k in gone {
            if let Some(c) = self.outputs.remove(&k) {
                self.drop_output(vk, k, c.state);
            }
        }
    }

    fn drop_output(&mut self, vk: &Vk, flow: Uuid, state: OutState) {
        match state {
            OutState::Ready(r) => {
                tracing::info!("GPU copy of output flow {flow}: closed");
                let OutReady {
                    ring,
                    writer,
                    demand,
                    _cuda,
                    _instance,
                    ..
                } = *r;
                vk.free(ring.buf);
                release((demand, writer, _cuda, _instance));
            }
            OutState::Opening(rx) => {
                // Released when it arrives.
                std::thread::spawn(move || drop(rx.recv()));
            }
            OutState::Failed { .. } => {}
        }
    }

    /// Where grain `g.index` of an input is on the GPU now, `bytes` of it
    /// (its frame): the slot of its flow's GPU copy, waiting for it until
    /// `deadline`. `None`: read it from host memory.
    pub fn input(&mut self, vk: &Vk, frame: u64, g: &FlowGrain, bytes: u64, deadline: Instant) -> Option<InGrain> {
        let key = (g.domain.clone(), g.flow);
        let c = self.inputs.entry(key.clone()).or_insert(InCopy {
            reader: None,
            ring: None,
            used: frame,
            retry_at: 0,
        });
        c.used = frame;
        if c.reader.is_none() {
            if frame < c.retry_at {
                return None;
            }
            match Reader::new(
                &self.api,
                &g.domain.to_string_lossy(),
                &g.flow.to_string(),
                &self.uuid,
                Some(READER_OPTIONS),
            ) {
                Ok(r) => {
                    tracing::info!("GPU copy of {}: wanted (demand held)", g.flow);
                    c.reader = Some(r);
                }
                Err(e) => {
                    c.retry_at = frame + RETRY;
                    let flow = g.flow;
                    self.log_once(format!("reader {flow}"), || format!("GPU copy of {flow}: no reader ({e})"));
                    return None;
                }
            }
        }
        for attempt in 0..2 {
            let c = self.inputs.get_mut(&key)?;
            if c.ring.is_none() {
                if frame < c.retry_at {
                    return None;
                }
                let reader = c.reader.as_ref()?;
                let m = reader.memory().ok()?;
                if m.handle_type != mxl_gpu::HANDLE_CUDA_VMM_POSIX_FD || m.device_uuid != self.uuid {
                    c.retry_at = frame + RETRY;
                    return None;
                }
                let (generation, slot_stride, grain_size, alloc_size) = (m.generation, m.slot_stride, m.grain_size, m.alloc_size);
                match vk.import_fd(m.fd, alloc_size) {
                    Ok(buf) => {
                        tracing::info!(
                            "GPU copy of {}: imported (generation {generation}, {} MB)",
                            g.flow,
                            alloc_size >> 20
                        );
                        c.ring = Some(Ring {
                            buf,
                            generation,
                            slot_stride,
                            grain_size,
                        });
                    }
                    Err(e) => {
                        c.retry_at = frame + RETRY;
                        let flow = g.flow;
                        self.log_once(format!("import {flow}"), || {
                            format!("GPU copy of {flow}: not imported ({e}); read from host memory")
                        });
                        return None;
                    }
                }
            }
            let c = self.inputs.get_mut(&key)?;
            let ring = c.ring.as_ref()?;
            if bytes > ring.grain_size || ring.grain_size > ring.slot_stride {
                // Another format than the host grain's (a re-created flow): wait
                // for a new filler.
                return None;
            }
            let timeout = deadline.saturating_duration_since(Instant::now()).as_nanos() as u64;
            match c.reader.as_ref()?.wait_grain(ring.generation, g.index, timeout) {
                Ok((offset, _)) => {
                    return Some(InGrain {
                        key,
                        offset,
                        generation: ring.generation,
                        index: g.index,
                    })
                }
                Err(Status::Stale) if attempt == 0 => {
                    // A new filler: its memory.
                    if let Some(r) = c.ring.take() {
                        vk.free(r.buf);
                    }
                }
                Err(_) => return None,
            }
        }
        None
    }

    /// After the GPU copied the slot of `g`: whether it still held the grain
    /// (only then is the copy valid).
    pub fn check(&self, g: &InGrain) -> bool {
        // The ring copied from is still the one imported, and its slot still
        // holds the grain.
        self.inputs.get(&g.key).is_some_and(|c| {
            c.ring.as_ref().is_some_and(|r| r.generation == g.generation)
                && c.reader.as_ref().is_some_and(|r| r.check_grain(g.generation, g.index).is_ok())
        })
    }

    /// The imported ring of an input's copy.
    pub fn ring(&self, key: &(PathBuf, Uuid)) -> Option<&Buf> {
        self.inputs.get(key)?.ring.as_ref().map(|r| &r.buf)
    }

    /// How long a frame waits for the inputs' copies.
    pub fn wait_ns(&self) -> u64 {
        self.wait_ns
    }

    /// Output `of`'s slot for grain `index` (`bytes` of it), begun; `None`
    /// while its copy is being made or failed.
    pub fn output(&mut self, vk: &Vk, frame: u64, of: &OutputFlow, index: u64, bytes: u64) -> Option<OutGrain> {
        let flow = of.flow;
        let c = self.outputs.entry(flow).or_insert(OutCopy {
            state: OutState::Failed { retry_at: 0 },
            used: frame,
        });
        c.used = frame;
        match &mut c.state {
            OutState::Failed { retry_at } if frame >= *retry_at => {
                c.state = OutState::Opening(open_output(&self.api, self.uuid, self.host, of));
                return None;
            }
            OutState::Failed { .. } => return None,
            OutState::Opening(rx) => match rx.try_recv() {
                Ok(Ok(o)) => match vk.import_fd(o.fd, o.alloc_size) {
                    Ok(buf) => {
                        tracing::info!(
                            "GPU copy of output flow {flow}: published ({} slots, {} MB, generation {})",
                            OUTPUT_SLOTS,
                            o.alloc_size >> 20,
                            o.writer.generation()
                        );
                        c.state = OutState::Ready(Box::new(OutReady {
                            ring: Ring {
                                buf,
                                generation: o.writer.generation(),
                                slot_stride: o.slot_stride,
                                grain_size: o.grain_size,
                            },
                            writer: o.writer,
                            demand: o.demand,
                            _cuda: o.cuda,
                            _instance: of.instance.clone(),
                            grain_size: of.grain_size,
                        }));
                    }
                    Err(e) => {
                        c.state = OutState::Failed { retry_at: frame + RETRY };
                        release((o.writer, o.cuda, o.demand));
                        self.log_once(format!("out import {flow}"), || {
                            format!("GPU copy of output flow {flow}: not imported ({e})")
                        });
                        return None;
                    }
                },
                Ok(Err(e)) => {
                    c.state = OutState::Failed { retry_at: frame + RETRY };
                    self.log_once(format!("out {flow}"), || {
                        format!("GPU copy of output flow {flow}: not published ({e})")
                    });
                    return None;
                }
                Err(TryRecvError::Empty) => return None,
                Err(TryRecvError::Disconnected) => {
                    c.state = OutState::Failed { retry_at: frame + RETRY };
                    return None;
                }
            },
            OutState::Ready(_) => {}
        }
        let OutState::Ready(r) = &self.outputs.get(&flow)?.state else {
            return None;
        };
        if bytes > r.ring.grain_size || r.grain_size != of.grain_size {
            // The format changed: made again.
            let c = self.outputs.remove(&flow)?;
            self.drop_output(vk, flow, c.state);
            return None;
        }
        match r.writer.begin_grain(index) {
            Ok(offset) => Some(OutGrain { flow, offset, index }),
            Err(e) => {
                self.log_once(format!("begin {flow}"), || {
                    format!("GPU copy of output flow {flow}: grain {index} not begun ({e})")
                });
                None
            }
        }
    }
}

/// Allocate and publish an output's copy on another thread.
fn open_output(api: &Api, uuid: [u8; 16], host: GpuFlowsHost, of: &OutputFlow) -> Receiver<Result<Opened, String>> {
    let (tx, rx) = std::sync::mpsc::channel();
    let (api, on_demand, of) = (api.clone(), host == GpuFlowsHost::OnDemand, of.clone());
    std::thread::spawn(move || {
        let r = (|| -> Result<Opened, String> {
            let ordinal = api
                .cuda_ordinal(&uuid)
                .map_err(|e| format!("CUDA has no GPU {}: {e}", hex(&uuid)))?;
            let (cuda, cfg) =
                CudaMemory::allocate(&api, ordinal, of.grain_size as u64, OUTPUT_SLOTS).map_err(|e| format!("allocate: {e}"))?;
            let fd = cfg.fd.try_clone().map_err(|e| format!("dup: {e}"))?;
            let (alloc_size, slot_stride, grain_size) = (cfg.raw.alloc_size, cfg.raw.slot_stride, cfg.raw.grain_size);
            let writer = Writer::new(&api, &of.domain.to_string_lossy(), &of.flow.to_string(), &cfg, true, 2_000_000_000)
                .map_err(|e| format!("writer: {e}"))?;
            // SAFETY: the writer's own instance and flow; the instance
            // outlives the demand (OutReady keeps it).
            let demand = if on_demand {
                match unsafe { HostDemand::new(&api, of.instance.raw_ptr(), &of.flow.to_string()) } {
                    Ok(d) => Some(d),
                    Err(e) => {
                        tracing::warn!("output flow {}: host demand unknown ({e}): host payload always", of.flow);
                        None
                    }
                }
            } else {
                None
            };
            Ok(Opened {
                writer,
                cuda,
                fd,
                alloc_size,
                slot_stride,
                grain_size,
                demand,
            })
        })();
        let _ = tx.send(r);
    });
    rx
}

impl Flows {
    /// The output's ring.
    pub fn out_ring(&self, flow: &Uuid) -> Option<&Buf> {
        match &self.outputs.get(flow)?.state {
            OutState::Ready(r) => Some(&r.ring.buf),
            _ => None,
        }
    }

    /// Whether output `flow`'s host payload is wanted this frame
    /// (`MIXER_GPU_FLOWS_HOST`): always, or while core readers read it.
    pub fn host_wanted(&self, flow: &Uuid) -> bool {
        if self.host == GpuFlowsHost::Always {
            return true;
        }
        match &self.outputs.get(flow).map(|c| &c.state) {
            Some(OutState::Ready(r)) => r.demand.as_ref().is_none_or(|d| d.wanted(HOST_WINDOW_NS)),
            _ => true,
        }
    }

    /// The GPU finished writing the slot: publish it.
    pub fn commit(&mut self, g: &OutGrain) -> bool {
        let Some(OutState::Ready(r)) = self.outputs.get(&g.flow).map(|c| &c.state) else {
            return false;
        };
        match r.writer.commit_grain(g.index) {
            Ok(()) => true,
            Err(e) => {
                let (flow, index) = (g.flow, g.index);
                self.log_once(format!("commit {flow}"), || {
                    format!("GPU copy of output flow {flow}: grain {index} not committed ({e})")
                });
                false
            }
        }
    }

    /// Everything, at the end (the GPU idle).
    pub fn close(&mut self, vk: &Vk) {
        for (_, mut c) in self.inputs.drain() {
            if let Some(r) = c.ring.take() {
                vk.free(r.buf);
            }
            if let Some(r) = c.reader.take() {
                release(r);
            }
        }
        let outs: Vec<(Uuid, OutCopy)> = self.outputs.drain().collect();
        for (k, c) in outs {
            self.drop_output(vk, k, c.state);
        }
    }
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// Which way an input's frame reaches the GPU (the choice, without the GPU:
/// tests).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Way {
    /// Its rows copied from the slot of its flow's GPU copy
    GpuCopy,
    /// Uploaded from host memory (no copy, or it failed)
    Host,
    /// Not uploaded (no drawing reads it)
    None,
}

/// The way of an input: `rows` whether any of its rows is read, `wanted`
/// whether it has a flow a GPU copy may hold, `slot` whether the copy's
/// slot holds its grain now (`wait_grain`), `checked` whether it still did
/// after the GPU copied it (`check_grain`; `None`: not copied).
pub fn way(rows: bool, wanted: bool, slot: bool, checked: Option<bool>) -> Way {
    match (rows, wanted && slot, checked) {
        (false, _, _) => Way::None,
        (true, true, Some(true)) => Way::GpuCopy,
        _ => Way::Host,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_way_of_an_input() {
        // Not read: not uploaded either way.
        assert_eq!(way(false, true, true, Some(true)), Way::None);
        // Only a copy that held the grain before and after the copy is drawn.
        assert_eq!(way(true, true, true, Some(true)), Way::GpuCopy);
        assert_eq!(way(true, true, true, Some(false)), Way::Host);
        assert_eq!(way(true, true, true, None), Way::Host);
        assert_eq!(way(true, true, false, None), Way::Host);
        assert_eq!(way(true, false, true, Some(true)), Way::Host);
    }
}
