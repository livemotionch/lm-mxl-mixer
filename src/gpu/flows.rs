//! GPU copies of MXL flows (mxl-gpu, docs/gpu-backend.md §13): the inputs'
//! copies imported into Vulkan and read on the GPU, the outputs published as
//! copies the GPU writes.
//!
//! A flow's GPU copy is a ring of slots in VRAM (grain `i` in slot
//! `i % slots`, the host payload's layout), shared as a CUDA VMM allocation
//! (a POSIX fd Vulkan imports as `OPAQUE_FD`). Readers hold its demand, so
//! `mxl-gpu-agent` fills it from the host flow, or the flow's writer fills it
//! itself (a native copy, in step with its host grains). A reader takes grain
//! `i` from its slot when it is there (`wait_grain`, how long depends on who
//! fills it: [`Waits`]), the GPU draws straight from the slot, and only after
//! that GPU work completed and `check_grain` says the slot still holds `i` is
//! what was drawn valid (else drawn again from host memory). The mixer's outputs are native writers of their copies:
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
use crate::config::{AgentDrop, GpuFlowsHost};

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

/// Frames of an agent's copy not judged after its reader was first known to
/// be an agent's (the agent starts uploading when the demand appears).
const AGENT_WARMUP: u64 = 50;

/// Grains of an agent's copy judged at once (`AgentDrop::Below`).
const AGENT_WINDOW: u32 = 50;

/// Frames between probes for a native writer of a dropped agent's copy.
const NATIVE_PROBE: u64 = 100;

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
    /// An agent's copy: grains judged so far (`AgentDrop::Below`)
    agent: Option<AgentHits>,
    /// To be dropped between frames (an agent's copy at a read offset ≤ 1)
    drop: bool,
    /// Dropped (no reader, no demand): probe for a native writer at this frame
    dropped: Option<u64>,
}

/// How many of an agent's grains were in the copy in time.
struct AgentHits {
    /// The frame it was first known to be an agent's
    since: u64,
    tries: u32,
    hits: u32,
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

/// How long a frame waits for an input's GPU copy, by who fills it
/// (mxl-gpu protocol §5.5, docs/gpu-backend.md §13).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Waits {
    /// A native copy (the flow's writer uploads itself, publishing grain `i`
    /// no later than its host grain): as long as for the host grain
    pub native_ns: u64,
    /// A copy an agent fills (published after the host grain plus its
    /// upload): not at all when the grain read is the one just committed
    /// (read offset ≤ 1), else `MIXER_GPU_FLOWS_WAIT_US`
    pub agent_ns: u64,
}

impl Waits {
    /// For the read offset `read_offset` (grains), the host path's wait
    /// `host_ns` (`MIXER_INPUT_WAIT_US`, taken at a read offset of 0 only)
    /// and `MIXER_GPU_FLOWS_WAIT_US` (`agent_ns`).
    pub fn for_offset(read_offset: u64, host_ns: u64, agent_ns: u64) -> Waits {
        Waits {
            native_ns: if read_offset == 0 { host_ns } else { 0 },
            agent_ns: if read_offset >= 2 { agent_ns } else { 0 },
        }
    }

    /// The same for every copy (tests, benches).
    pub fn all(ns: u64) -> Waits {
        Waits {
            native_ns: ns,
            agent_ns: ns,
        }
    }
}

/// What [`Flows::input`] found for an input.
#[derive(Default)]
pub struct Lookup {
    /// Its slot, holding the grain now
    pub grain: Option<InGrain>,
    /// Who fills the copy (`Some(true)`: its writer, native), once there is
    /// a reader
    pub native: Option<bool>,
    /// The grain was not there and not waited for (an agent's copy at a
    /// read offset ≤ 1)
    pub unwaited: bool,
    /// The input no longer asks for its agent's copy ([`AgentDrop`]): read
    /// from host memory
    pub dropped: bool,
}

pub struct Flows {
    api: Api,
    uuid: [u8; 16],
    host: GpuFlowsHost,
    waits: Waits,
    agent_drop: AgentDrop,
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
    pub fn new(
        vk: &Vk,
        host: GpuFlowsHost,
        waits: Waits,
        agent_drop: AgentDrop,
    ) -> Result<Flows, String> {
        if !vk.fd_import {
            return Err(format!("{}: no VK_KHR_external_memory_fd", vk.name));
        }
        let api = Api::load()?;
        Ok(Flows {
            api,
            uuid: vk.uuid,
            host,
            waits,
            agent_drop,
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
        // Agents' copies no longer asked for (the GPU is idle: nothing reads
        // their rings): the reader goes, and with it the demand; the agent
        // frees the copy after its grace time.
        for (k, c) in self.inputs.iter_mut().filter(|(_, c)| c.drop) {
            c.drop = false;
            c.agent = None;
            c.dropped = Some(frame + NATIVE_PROBE);
            if let Some(r) = c.ring.take() {
                vk.free(r.buf);
            }
            if let Some(r) = c.reader.take() {
                release(r);
            }
            tracing::info!("GPU copy of {}: an agent's, dropped (read from host memory; a native writer is probed for)", k.1);
        }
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
    /// (its frame): the slot of its flow's GPU copy, waited for until
    /// `start` plus the wait for who fills it ([`Waits`]). No slot: read it
    /// from host memory.
    pub fn input(
        &mut self,
        vk: &Vk,
        frame: u64,
        g: &FlowGrain,
        bytes: u64,
        start: Instant,
    ) -> Lookup {
        let mut found = Lookup::default();
        let key = (g.domain.clone(), g.flow);
        let c = self.inputs.entry(key.clone()).or_insert(InCopy {
            reader: None,
            ring: None,
            used: frame,
            retry_at: 0,
            agent: None,
            drop: false,
            dropped: None,
        });
        c.used = frame;
        if let Some(probe_at) = c.dropped {
            // An agent's copy no longer asked for: until the flow's writer
            // makes it itself (it holds `native`, protocol §1).
            if frame < probe_at || !native_held(&g.domain, &g.flow, &self.uuid) {
                if frame >= probe_at {
                    c.dropped = Some(frame + NATIVE_PROBE);
                }
                found.dropped = true;
                return found;
            }
            tracing::info!("GPU copy of {}: a native writer now, wanted again", g.flow);
            c.dropped = None;
            c.retry_at = 0;
        }
        let found = self.lookup(vk, frame, g, bytes, start, found, key.clone());
        if let (Some(native), Some(c)) = (found.native, self.inputs.get_mut(&key)) {
            if native {
                c.agent = None;
            } else {
                match self.agent_drop {
                    AgentDrop::Never => {}
                    AgentDrop::Always => c.drop = true,
                    AgentDrop::Below(min) => {
                        let a = c.agent.get_or_insert(AgentHits {
                            since: frame,
                            tries: 0,
                            hits: 0,
                        });
                        if frame >= a.since + AGENT_WARMUP {
                            a.tries += 1;
                            a.hits += found.grain.is_some() as u32;
                            if a.tries >= AGENT_WINDOW {
                                if a.hits * 100 < min * a.tries {
                                    tracing::info!(
                                        "GPU copy of {}: an agent's, {}/{} grains there in time (< {min} %)",
                                        g.flow,
                                        a.hits,
                                        a.tries
                                    );
                                    c.drop = true;
                                }
                                (a.tries, a.hits) = (0, 0);
                            }
                        }
                    }
                }
            }
        }
        found
    }

    /// [`Flows::input`] for an input that asks for its copy.
    #[allow(clippy::too_many_arguments)]
    fn lookup(
        &mut self,
        vk: &Vk,
        frame: u64,
        g: &FlowGrain,
        bytes: u64,
        start: Instant,
        mut found: Lookup,
        key: (PathBuf, Uuid),
    ) -> Lookup {
        let c = self.inputs.get_mut(&key).expect("entered by input");
        if c.reader.is_none() {
            if frame < c.retry_at {
                return found;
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
                    self.log_once(format!("reader {flow}"), || {
                        format!("GPU copy of {flow}: no reader ({e})")
                    });
                    return found;
                }
            }
        }
        for attempt in 0..2 {
            let Some(c) = self.inputs.get_mut(&key) else {
                return found;
            };
            if c.ring.is_none() {
                if frame < c.retry_at {
                    return found;
                }
                let Some(reader) = c.reader.as_ref() else {
                    return found;
                };
                let Ok(m) = reader.memory() else { return found };
                if m.handle_type != mxl_gpu::HANDLE_CUDA_VMM_POSIX_FD || m.device_uuid != self.uuid
                {
                    c.retry_at = frame + RETRY;
                    return found;
                }
                let (generation, slot_stride, grain_size, alloc_size) =
                    (m.generation, m.slot_stride, m.grain_size, m.alloc_size);
                if slot_stride % vk.storage_align != 0 {
                    // The GPU draws from a slot bound at its offset.
                    c.retry_at = frame + RETRY;
                    let flow = g.flow;
                    let align = vk.storage_align;
                    self.log_once(format!("align {flow}"), || {
                        format!("GPU copy of {flow}: slots of {slot_stride} bytes, not aligned to {align}; read from host memory")
                    });
                    return found;
                }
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
                        return found;
                    }
                }
            }
            let Some(c) = self.inputs.get_mut(&key) else {
                return found;
            };
            let (Some(ring), Some(reader)) = (c.ring.as_ref(), c.reader.as_ref()) else {
                return found;
            };
            if bytes > ring.grain_size || ring.grain_size > ring.slot_stride {
                // Another format than the host grain's (a re-created flow): wait
                // for a new filler.
                return found;
            }
            // Who fills it decides how long it is worth waiting for (§5.5).
            let native = reader.is_native();
            found.native = Some(native);
            let budget = if native {
                self.waits.native_ns
            } else {
                self.waits.agent_ns
            };
            let deadline = start + std::time::Duration::from_nanos(budget);
            let timeout = deadline
                .saturating_duration_since(Instant::now())
                .as_nanos() as u64;
            match reader.wait_grain(ring.generation, g.index, timeout) {
                Ok((offset, _)) => {
                    found.grain = Some(InGrain {
                        key,
                        offset,
                        generation: ring.generation,
                        index: g.index,
                    });
                    return found;
                }
                Err(Status::Stale) if attempt == 0 => {
                    // A new filler: its memory.
                    if let Some(r) = c.ring.take() {
                        vk.free(r.buf);
                    }
                }
                Err(Status::Timeout) => {
                    found.unwaited = budget == 0;
                    return found;
                }
                Err(_) => return found,
            }
        }
        found
    }

    /// After the GPU work that read the slot of `g` completed: whether it
    /// still held the grain (only then is what was read valid).
    pub fn check(&self, g: &InGrain) -> bool {
        // The ring copied from is still the one imported, and its slot still
        // holds the grain.
        self.inputs.get(&g.key).is_some_and(|c| {
            c.ring
                .as_ref()
                .is_some_and(|r| r.generation == g.generation)
                && c.reader
                    .as_ref()
                    .is_some_and(|r| r.check_grain(g.generation, g.index).is_ok())
        })
    }

    /// Whether the slot found for `g` is of the memory imported now (another
    /// input of the same flow may have imported it again since).
    pub fn current(&self, g: &InGrain) -> bool {
        self.inputs
            .get(&g.key)
            .and_then(|c| c.ring.as_ref())
            .is_some_and(|r| r.generation == g.generation)
    }

    /// The imported ring of an input's copy.
    pub fn ring(&self, key: &(PathBuf, Uuid)) -> Option<&Buf> {
        self.inputs.get(key)?.ring.as_ref().map(|r| &r.buf)
    }

    /// Output `of`'s slot for grain `index` (`bytes` of it), begun; `None`
    /// while its copy is being made or failed.
    pub fn output(
        &mut self,
        vk: &Vk,
        frame: u64,
        of: &OutputFlow,
        index: u64,
        bytes: u64,
    ) -> Option<OutGrain> {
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
                        c.state = OutState::Failed {
                            retry_at: frame + RETRY,
                        };
                        release((o.writer, o.cuda, o.demand));
                        self.log_once(format!("out import {flow}"), || {
                            format!("GPU copy of output flow {flow}: not imported ({e})")
                        });
                        return None;
                    }
                },
                Ok(Err(e)) => {
                    c.state = OutState::Failed {
                        retry_at: frame + RETRY,
                    };
                    self.log_once(format!("out {flow}"), || {
                        format!("GPU copy of output flow {flow}: not published ({e})")
                    });
                    return None;
                }
                Err(TryRecvError::Empty) => return None,
                Err(TryRecvError::Disconnected) => {
                    c.state = OutState::Failed {
                        retry_at: frame + RETRY,
                    };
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
            Ok(offset) => Some(OutGrain {
                flow,
                offset,
                index,
            }),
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
fn open_output(
    api: &Api,
    uuid: [u8; 16],
    host: GpuFlowsHost,
    of: &OutputFlow,
) -> Receiver<Result<Opened, String>> {
    let (tx, rx) = std::sync::mpsc::channel();
    let (api, on_demand, of) = (api.clone(), host == GpuFlowsHost::OnDemand, of.clone());
    std::thread::spawn(move || {
        let r = (|| -> Result<Opened, String> {
            let ordinal = api
                .cuda_ordinal(&uuid)
                .map_err(|e| format!("CUDA has no GPU {}: {e}", hex(&uuid)))?;
            let (cuda, cfg) =
                CudaMemory::allocate(&api, ordinal, of.grain_size as u64, OUTPUT_SLOTS)
                    .map_err(|e| format!("allocate: {e}"))?;
            let fd = cfg.fd.try_clone().map_err(|e| format!("dup: {e}"))?;
            let (alloc_size, slot_stride, grain_size) =
                (cfg.raw.alloc_size, cfg.raw.slot_stride, cfg.raw.grain_size);
            let writer = Writer::new(
                &api,
                &of.domain.to_string_lossy(),
                &of.flow.to_string(),
                &cfg,
                true,
                2_000_000_000,
            )
            .map_err(|e| format!("writer: {e}"))?;
            // SAFETY: the writer's own instance and flow; the instance
            // outlives the demand (OutReady keeps it).
            let demand = if on_demand {
                match unsafe { HostDemand::new(&api, of.instance.raw_ptr(), &of.flow.to_string()) }
                {
                    Ok(d) => Some(d),
                    Err(e) => {
                        tracing::warn!(
                            "output flow {}: host demand unknown ({e}): host payload always",
                            of.flow
                        );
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

/// Whether a writer of `flow` makes its copy on the GPU `uuid` itself: it
/// holds `native` (protocol §1; probed with `LOCK_EX|LOCK_NB` on an
/// `O_RDONLY` fd, dropped at once). No reader is made, no demand taken.
fn native_held(domain: &std::path::Path, flow: &Uuid, uuid: &[u8; 16]) -> bool {
    use std::os::fd::AsRawFd;
    let path = domain
        .join(".mxl-gpu")
        .join(flow.to_string())
        .join(format!("g-{}", hex(&uuid[..4])))
        .join("native");
    let Ok(f) = std::fs::File::open(path) else {
        return false;
    };
    // SAFETY: a valid fd, closed (the lock dropped) when `f` goes.
    let r = unsafe { libc::flock(f.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
    r != 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::EWOULDBLOCK)
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn how_long_copies_are_waited_for() {
        let (host, agent) = (5_000_000, 1_000_000);
        // Read offset 0: a native copy as long as the host grain; an agent's
        // copy, always later than the grain just committed, not at all.
        assert_eq!(
            Waits::for_offset(0, host, agent),
            Waits {
                native_ns: host,
                agent_ns: 0
            }
        );
        // 1: the host path doesn't wait; neither copy is waited for.
        assert_eq!(
            Waits::for_offset(1, host, agent),
            Waits {
                native_ns: 0,
                agent_ns: 0
            }
        );
        // 2 and up: slack for an agent's upload.
        assert_eq!(
            Waits::for_offset(2, host, agent),
            Waits {
                native_ns: 0,
                agent_ns: agent
            }
        );
        assert_eq!(
            Waits::for_offset(3, host, agent),
            Waits {
                native_ns: 0,
                agent_ns: agent
            }
        );
    }

    #[test]
    fn agents_copies_dropped_by_offset() {
        assert_eq!(AgentDrop::parse(None), Ok(AgentDrop::Below(80)));
        assert_eq!(AgentDrop::parse(Some("always")), Ok(AgentDrop::Always));
        assert_eq!(AgentDrop::parse(Some("never")), Ok(AgentDrop::Never));
        assert_eq!(AgentDrop::parse(Some("50%")), Ok(AgentDrop::Below(50)));
        assert!(AgentDrop::parse(Some("0")).is_err());
        assert!(AgentDrop::parse(Some("101")).is_err());
        // With slack an agent's copy is waited for, and kept.
        assert_eq!(AgentDrop::Always.at_offset(1), AgentDrop::Always);
        assert_eq!(AgentDrop::Below(80).at_offset(0), AgentDrop::Below(80));
        assert_eq!(AgentDrop::Always.at_offset(2), AgentDrop::Never);
    }

    #[test]
    fn native_writers_are_probed() {
        use std::os::fd::AsRawFd;
        let domain = std::env::temp_dir().join(format!("mixer-native-{}", std::process::id()));
        let flow = Uuid::new_v4();
        let uuid = [0xab, 0x01, 0x02, 0x03, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9];
        let dir = domain
            .join(".mxl-gpu")
            .join(flow.to_string())
            .join("g-ab010203");
        // No copy, then a copy without a native writer.
        assert!(!native_held(&domain, &flow, &uuid));
        std::fs::create_dir_all(&dir).unwrap();
        let native = std::fs::File::create(dir.join("native")).unwrap();
        assert!(!native_held(&domain, &flow, &uuid));
        // Held by a writer (another open file description): native, and the
        // probe leaves it held.
        assert_eq!(
            unsafe { libc::flock(native.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) },
            0
        );
        assert!(native_held(&domain, &flow, &uuid));
        assert!(native_held(&domain, &flow, &uuid));
        drop(native);
        assert!(!native_held(&domain, &flow, &uuid));
        std::fs::remove_dir_all(&domain).unwrap();
    }
}
