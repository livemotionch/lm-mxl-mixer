//! Configuration from the environment (the mxl-stack conventions; see the
//! README's table). Invalid values are an error: the process exits with 78.

use std::path::PathBuf;
use std::time::Duration;

use uuid::Uuid;

use crate::mxlio::flowdef::VideoFormat;

/// Audio of the programme output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum AudioMode {
    /// No audio receivers or sender
    Off,
    /// The audio of whatever is on the programme, crossfaded with the
    /// transitions (equal power; a dip goes through silence)
    Afv,
    /// One audio receiver passed to the programme audio sender untouched
    Passthrough,
}

#[derive(Debug, Clone)]
pub struct Config {
    pub format: VideoFormat,
    pub inputs: usize,
    pub mes: usize,
    pub keyers_per_me: usize,
    pub dsks: usize,
    /// Scenes (`scene-<n>`) of a first start
    pub scenes: usize,
    /// Still slots of the media pool
    pub stills: usize,
    /// Media players (`mp-<n>`)
    pub media_players: usize,
    /// Clip slots of the media pool (stingers)
    pub clips: usize,
    pub clean_feed: bool,
    pub me_outputs: bool,
    /// The sizes the environment sets (the first start's topology)
    pub env_sizes: crate::topology::EnvSizes,
    /// Prefix of every NMOS label of this instance
    pub label: String,
    pub nmos_label: String,
    pub nmos_port: u16,
    pub web_port: u16,
    pub output_domain_dir: PathBuf,
    pub scan_path: PathBuf,
    pub output_domain_id: Uuid,
    pub seed: String,
    pub cleanup_on_exit: bool,
    pub history_ns: u64,
    pub state_dir: PathBuf,
    pub shutdown_timeout: Duration,
    pub read_offset: u64,
    /// Wait for an input grain this long before falling back to an older
    /// one (only with a read offset of 0)
    pub input_wait_ns: u64,
    pub hold_max: Duration,
    pub threads: usize,
    /// `Some`: always (or never) draw in parallel strips
    pub parallel: Option<bool>,
    /// The compositor (`MIXER_BACKEND`)
    pub backend: Backend,
    /// Which GPU (`MIXER_GPU`: an index or part of its name)
    pub gpu: Option<String>,
    /// GPU copies of MXL flows (`MIXER_GPU_FLOWS`, docs/gpu-backend.md §13)
    pub gpu_flows: GpuFlows,
    /// The host payload of outputs published as GPU copies (`MIXER_GPU_FLOWS_HOST`)
    pub gpu_flows_host: GpuFlowsHost,
    /// How long a frame waits for inputs' GPU copies (`MIXER_GPU_FLOWS_WAIT_US`)
    pub gpu_flows_wait_ns: u64,
    /// When an input stops asking for an agent's copy (read offset ≤ 1)
    pub gpu_flows_agent_drop: AgentDrop,
    pub audio: AudioMode,
    pub audio_channels: usize,
    pub preview_publish_url: Option<String>,
    pub preview_path_prefix: String,
    pub preview_whep_url: Option<String>,
    pub preview_hls_url: Option<String>,
    pub mediamtx_api_url: Option<String>,
    pub preview_fps: u32,
    pub preview_kbps: u32,
    pub ffmpeg: String,
    pub tsl_targets: Vec<String>,
    pub tsl_screen: u16,
    pub log_level: String,
}

/// Which compositor draws the frames (docs/gpu-backend.md §6).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Backend {
    Cpu,
    Gpu,
    /// The GPU when there is one (and it draws the test frame as the CPU),
    /// else the CPU
    Auto,
}

/// GPU copies of MXL flows with the GPU compositor (mxl-gpu,
/// docs/gpu-backend.md §13).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum GpuFlows {
    /// When the GPU draws and libmxl-gpu loads: inputs from their flows'
    /// GPU copies when there are, every output also as a GPU copy
    Auto,
    /// Host memory only (as 2.5)
    Off,
}

impl GpuFlows {
    pub fn parse(v: Option<&str>) -> Result<GpuFlows, String> {
        match v {
            None | Some("auto") => Ok(GpuFlows::Auto),
            Some("off") => Ok(GpuFlows::Off),
            Some(v) => Err(format!("MIXER_GPU_FLOWS={v:?}: expected auto or off")),
        }
    }
}

/// The host payload of an output published as a GPU copy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum GpuFlowsHost {
    /// Every grain, as without GPU copies
    Always,
    /// Only while core MXL readers read the flow (and for the preview);
    /// otherwise the host grain is committed flagged invalid
    OnDemand,
}

impl GpuFlowsHost {
    pub fn parse(v: Option<&str>) -> Result<GpuFlowsHost, String> {
        match v {
            None | Some("always") => Ok(GpuFlowsHost::Always),
            Some("on-demand") => Ok(GpuFlowsHost::OnDemand),
            Some(v) => Err(format!(
                "MIXER_GPU_FLOWS_HOST={v:?}: expected always or on-demand"
            )),
        }
    }
}

/// Whether an input stops asking for an agent's GPU copy of its flow
/// (`MIXER_GPU_FLOWS_AGENT_DROP`, docs/gpu-backend.md §13). Only at a read
/// offset of 0 or 1: an agent's copy is never waited for there, and its
/// upload competes with the mixer's own uploads for the PCIe link.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum AgentDrop {
    /// Kept as long as the input is read (as 2.7.0)
    Never,
    /// Dropped as soon as the copy is known to be an agent's
    Always,
    /// Dropped when fewer than this percentage of the grains read (over a
    /// second, after the first) were in the copy in time
    Below(u32),
}

impl AgentDrop {
    pub fn parse(v: Option<&str>) -> Result<AgentDrop, String> {
        match v {
            None | Some("auto") => Ok(AgentDrop::Below(50)),
            Some("never") => Ok(AgentDrop::Never),
            Some("always") => Ok(AgentDrop::Always),
            Some(v) => match v.trim_end_matches('%').parse::<u32>() {
                Ok(p) if (1..=100).contains(&p) => Ok(AgentDrop::Below(p)),
                _ => Err(format!("MIXER_GPU_FLOWS_AGENT_DROP={v:?}: expected auto, never, always or a percentage (1-100)")),
            },
        }
    }

    /// What applies at the read offset `read_offset` (grains): with slack
    /// (2 and more) an agent's copy is waited for and always kept.
    pub fn at_offset(self, read_offset: u64) -> AgentDrop {
        if read_offset >= 2 {
            AgentDrop::Never
        } else {
            self
        }
    }
}

fn var(name: &str) -> Option<String> {
    std::env::var(name)
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
}

fn parse<T: std::str::FromStr>(name: &str, default: T) -> Result<T, String> {
    match var(name) {
        None => Ok(default),
        Some(v) => v.parse().map_err(|_| format!("{name}={v:?} is not valid")),
    }
}

fn boolean(name: &str, default: bool) -> Result<bool, String> {
    match var(name).as_deref().map(str::to_ascii_lowercase).as_deref() {
        None => Ok(default),
        Some("1" | "true" | "yes" | "on") => Ok(true),
        Some("0" | "false" | "no" | "off") => Ok(false),
        Some(v) => Err(format!("{name}={v:?}: expected true or false")),
    }
}

fn ranged(name: &str, default: usize, lo: usize, hi: usize) -> Result<usize, String> {
    let v: usize = parse(name, default)?;
    if v < lo || v > hi {
        return Err(format!("{name}={v}: must be {lo}–{hi}"));
    }
    Ok(v)
}

/// Whether the variable is set (to anything but blanks).
fn is_set(name: &str) -> bool {
    var(name).is_some()
}

impl Config {
    pub fn from_env() -> Result<Config, String> {
        let format = VideoFormat::parse(&var("MIXER_FORMAT").unwrap_or_else(|| "1080p50".into()))?;
        let scan_path =
            PathBuf::from(var("MXL_DOMAIN_SCAN_PATH").unwrap_or_else(|| "/Volumes/mxl".into()));
        let output_domain_dir = PathBuf::from(
            var("MXL_OUTPUT_DOMAIN_DIR")
                .unwrap_or_else(|| scan_path.join("vision-mixer").to_string_lossy().into()),
        );
        let seed = var("NMOS_SEED").unwrap_or_else(|| "lm-mxl-mixer".into());
        let output_domain_id = mxl_nmos::ids::derive_id(&seed, "mxl-output-domain");
        let parallel = match var("MIXER_PARALLEL").as_deref() {
            None | Some("auto") => None,
            Some("on" | "true") => Some(true),
            Some("off" | "false") => Some(false),
            Some(v) => return Err(format!("MIXER_PARALLEL={v:?}: expected auto, on or off")),
        };
        let backend = match var("MIXER_BACKEND").as_deref() {
            None | Some("auto") => Backend::Auto,
            Some("cpu") => Backend::Cpu,
            Some("gpu") if cfg!(feature = "gpu") => Backend::Gpu,
            Some("gpu") => {
                return Err(
                    "MIXER_BACKEND=gpu: this build has no GPU support (cargo feature gpu)".into(),
                )
            }
            Some(v) => return Err(format!("MIXER_BACKEND={v:?}: expected auto, cpu or gpu")),
        };
        let audio = match var("MIXER_AUDIO").as_deref() {
            None | Some("afv") => AudioMode::Afv,
            Some("passthrough") => AudioMode::Passthrough,
            Some("off") => AudioMode::Off,
            Some(v) => {
                return Err(format!(
                    "MIXER_AUDIO={v:?}: expected afv, passthrough or off"
                ))
            }
        };
        let default_threads =
            (std::thread::available_parallelism().map_or(2, |n| n.get()) / 2).clamp(1, 4);
        let label = var("MIXER_LABEL_PREFIX").unwrap_or_else(|| "VM".into());
        let l = crate::topology::LIMITS;
        let inputs = ranged("MIXER_INPUTS", 8, 1, l.inputs)?;
        if is_set("MIXER_KEY_INPUTS") {
            // 1.2: every input takes a fill + key (v210a); there are no key inputs of their own.
            tracing::warn!(
                "MIXER_KEY_INPUTS is not used any more: every input takes video with a key (v210a)"
            );
        }
        let mes = ranged("MIXER_MES", 1, 1, l.mes)?;
        let keyers_per_me = ranged("MIXER_KEYERS_PER_ME", 2, 0, l.keyers)?;
        let dsks = ranged("MIXER_DSKS", 2, 0, l.dsks)?;
        if is_set("MIXER_SUPERSOURCES") {
            // 2.0: SuperSources are scenes.
            tracing::warn!(
                "MIXER_SUPERSOURCES is not used any more: SuperSources are scenes (MIXER_SCENES)"
            );
        }
        let scenes = ranged("MIXER_SCENES", 1, 0, l.scenes)?;
        let stills = ranged("MIXER_STILLS", 20, 0, l.stills)?;
        let media_players = ranged("MIXER_MEDIA_PLAYERS", 2, 0, l.media_players)?;
        let clips = ranged("MIXER_CLIPS", 4, 0, l.clips)?;
        let set = |name: &str, v: usize| is_set(name).then_some(v);
        let env_sizes = crate::topology::EnvSizes {
            inputs: set("MIXER_INPUTS", inputs),
            mes: set("MIXER_MES", mes),
            keyers_per_me: set("MIXER_KEYERS_PER_ME", keyers_per_me),
            dsks: set("MIXER_DSKS", dsks),
            scenes: set("MIXER_SCENES", scenes),
            media_players: set("MIXER_MEDIA_PLAYERS", media_players),
            stills: set("MIXER_STILLS", stills),
            clips: set("MIXER_CLIPS", clips),
        };
        Ok(Config {
            format,
            inputs,
            mes,
            keyers_per_me,
            dsks,
            scenes,
            stills,
            media_players,
            clips,
            env_sizes,
            clean_feed: boolean("MIXER_CLEAN_FEED", true)?,
            me_outputs: boolean("MIXER_ME_OUTPUTS", true)?,
            nmos_label: var("NMOS_LABEL").unwrap_or_else(|| "Vision mixer".into()),
            label,
            nmos_port: parse("NMOS_PORT", 3332)?,
            web_port: parse("WEB_PORT", 8180)?,
            output_domain_dir,
            scan_path,
            output_domain_id,
            seed,
            cleanup_on_exit: boolean("MXL_CLEANUP_ON_EXIT", false)?,
            history_ns: parse::<u64>("MXL_HISTORY_MS", 200)?.clamp(40, 10_000) * 1_000_000,
            state_dir: PathBuf::from(var("MIXER_STATE_DIR").unwrap_or_else(|| "/config".into())),
            shutdown_timeout: Duration::from_secs(parse("SHUTDOWN_TIMEOUT_S", 10)?),
            read_offset: parse("MIXER_READ_OFFSET_GRAINS", 1)?,
            input_wait_ns: parse::<u64>("MIXER_INPUT_WAIT_US", 5000)? * 1000,
            hold_max: Duration::from_secs_f64(parse("MIXER_HOLD_MAX_S", 10.0)?),
            threads: ranged("MIXER_THREADS", default_threads, 1, 64)?,
            parallel,
            backend,
            gpu: var("MIXER_GPU"),
            gpu_flows: GpuFlows::parse(var("MIXER_GPU_FLOWS").as_deref())?,
            gpu_flows_host: GpuFlowsHost::parse(var("MIXER_GPU_FLOWS_HOST").as_deref())?,
            gpu_flows_wait_ns: parse::<u64>("MIXER_GPU_FLOWS_WAIT_US", 1000)?.min(20_000) * 1000,
            gpu_flows_agent_drop: AgentDrop::parse(var("MIXER_GPU_FLOWS_AGENT_DROP").as_deref())?,
            audio,
            audio_channels: ranged("MIXER_AUDIO_CHANNELS", 2, 1, 64)?,
            preview_publish_url: var("PREVIEW_PUBLISH_URL"),
            preview_path_prefix: var("PREVIEW_PATH_PREFIX")
                .unwrap_or_else(|| "vision-mixer".into()),
            preview_whep_url: var("PREVIEW_WHEP_URL"),
            preview_hls_url: var("PREVIEW_HLS_URL"),
            mediamtx_api_url: var("MEDIAMTX_API_URL"),
            preview_fps: ranged("PREVIEW_FPS", 25, 1, 60)? as u32,
            preview_kbps: ranged("PREVIEW_KBPS", 1500, 100, 20_000)? as u32,
            ffmpeg: var("PREVIEW_FFMPEG").unwrap_or_else(|| "ffmpeg".into()),
            tsl_targets: var("TSL_TARGETS")
                .map(|v| {
                    v.split(',')
                        .map(|s| s.trim().to_string())
                        .filter(|s| !s.is_empty())
                        .collect()
                })
                .unwrap_or_default(),
            tsl_screen: parse("TSL_SCREEN", 0)?,
            log_level: var("LOG_LEVEL").unwrap_or_else(|| "info".into()),
        })
    }

    /// The NMOS node's settings (`NMOS_*`).
    pub fn nmos_settings(&self) -> Result<mxl_nmos::Settings, String> {
        let mut s = mxl_nmos::Settings::new(self.nmos_label.clone(), self.nmos_port);
        s.description = "Vision mixer (lm-mxl-mixer)".into();
        s.service_name_prefix = "lm-mxl-mixer".into();
        s.apply_env().map_err(|e| e.to_string())?;
        if s.seed.is_none() {
            s.seed = Some(self.seed.clone());
        }
        Ok(s)
    }

    /// Frame interval in seconds.
    pub fn interval(&self) -> f64 {
        self.format.frame_ns() as f64 / 1e9
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_flows_settings() {
        assert_eq!(GpuFlows::parse(None), Ok(GpuFlows::Auto));
        assert_eq!(GpuFlows::parse(Some("auto")), Ok(GpuFlows::Auto));
        assert_eq!(GpuFlows::parse(Some("off")), Ok(GpuFlows::Off));
        assert!(GpuFlows::parse(Some("on")).is_err());
        assert!(GpuFlows::parse(Some("Auto")).is_err());
        assert_eq!(GpuFlowsHost::parse(None), Ok(GpuFlowsHost::Always));
        assert_eq!(
            GpuFlowsHost::parse(Some("always")),
            Ok(GpuFlowsHost::Always)
        );
        assert_eq!(
            GpuFlowsHost::parse(Some("on-demand")),
            Ok(GpuFlowsHost::OnDemand)
        );
        assert!(GpuFlowsHost::parse(Some("never")).is_err());
        assert!(GpuFlowsHost::parse(Some("ondemand")).is_err());
    }
}
