//! Real-time scheduling of the threads that draw a frame (`MIXER_RT_PRIORITY`).
//!
//! The engine thread and the compositor's strip workers run `SCHED_FIFO` at
//! the configured priority, so other work on the host (another container
//! starting or stopping, a burst of the registry's events) can't hold a
//! frame back past its grain: on the dev VM (load ~20 on 16 cores) such
//! bursts made a frame miss by more than a grain, and the engine skips the
//! grains it missed. The threads sleep between frames; the kernel's
//! real-time throttling (`sched_rt_runtime_us`, 95 % by default) still
//! leaves the host its share if drawing ever runs on.
//!
//! The image gives the binary `CAP_SYS_NICE` as a permitted file capability
//! only (`setcap cap_sys_nice+p`): with `SYS_NICE` granted to the container
//! it is in the permitted set, and [`start`] moves it into the effective set
//! so the uid-1000 process may set `SCHED_FIFO`. Without it the mixer runs
//! `SCHED_OTHER` as before (logged).

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::OnceLock;

/// The configured priority (`None`: off).
static PRIORITY: OnceLock<Option<i32>> = OnceLock::new();
static ENGINE: AtomicBool = AtomicBool::new(false);
static WORKERS: AtomicUsize = AtomicUsize::new(0);
static FAILED: AtomicUsize = AtomicUsize::new(0);

/// `MIXER_RT_PRIORITY`: `off` (or unset), or `SCHED_FIFO` 1–49.
pub fn parse(value: Option<&str>) -> Result<Option<i32>, String> {
    match value.map(str::trim) {
        None | Some("") | Some("off") | Some("0") => Ok(None),
        Some(v) => match v.parse::<i32>() {
            Ok(p) if (1..=49).contains(&p) => Ok(Some(p)),
            _ => Err(format!("MIXER_RT_PRIORITY {v}: off or 1 to 49")),
        },
    }
}

/// At start, before any drawing thread: the priority from the environment,
/// and `CAP_SYS_NICE` raised into the effective set when it is wanted.
pub fn start() -> Result<Option<i32>, String> {
    let priority = parse(std::env::var("MIXER_RT_PRIORITY").ok().as_deref())?;
    let _ = PRIORITY.set(priority);
    if priority.is_some() {
        match raise_sys_nice() {
            Ok(true) => tracing::info!("effective capabilities: sys_nice"),
            Ok(false) => tracing::warn!(
                "MIXER_RT_PRIORITY is set, but the container has no SYS_NICE: drawing runs SCHED_OTHER"
            ),
            Err(e) => tracing::warn!("raising CAP_SYS_NICE failed: {e}"),
        }
    }
    Ok(priority)
}

/// The calling thread runs `SCHED_FIFO` at the configured priority (a
/// drawing thread: the engine's or a compositor worker). Nothing when off.
pub fn apply(engine: bool) {
    let Some(Some(priority)) = PRIORITY.get().copied() else {
        return;
    };
    let param = libc::sched_param {
        sched_priority: priority,
    };
    // SAFETY: sets the calling thread's own policy.
    let rc = unsafe { libc::pthread_setschedparam(libc::pthread_self(), libc::SCHED_FIFO, &param) };
    if rc == 0 {
        if engine {
            ENGINE.store(true, Ordering::Relaxed);
            tracing::info!("engine thread: SCHED_FIFO {priority}");
        } else {
            WORKERS.fetch_add(1, Ordering::Relaxed);
        }
    } else if FAILED.fetch_add(1, Ordering::Relaxed) == 0 {
        tracing::warn!(
            "SCHED_FIFO {priority} refused ({}): drawing runs SCHED_OTHER",
            std::io::Error::from_raw_os_error(rc)
        );
    }
}

/// For the health and metrics: the priority, whether the engine thread and
/// how many compositor workers run real time.
pub fn status() -> (Option<i32>, bool, usize) {
    (
        PRIORITY.get().copied().flatten(),
        ENGINE.load(Ordering::Relaxed),
        WORKERS.load(Ordering::Relaxed),
    )
}

#[repr(C)]
struct CapHeader {
    version: u32,
    pid: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct CapData {
    effective: u32,
    permitted: u32,
    inheritable: u32,
}

/// `_LINUX_CAPABILITY_VERSION_3`: two 32-bit words per set.
const CAP_VERSION_3: u32 = 0x2008_0522;
const CAP_SYS_NICE: u32 = 23;

/// Moves `CAP_SYS_NICE` from the permitted into the effective set: `true`
/// when it is effective now, `false` when it isn't permitted.
fn raise_sys_nice() -> std::io::Result<bool> {
    let mut header = CapHeader {
        version: CAP_VERSION_3,
        pid: 0,
    };
    let mut data = [CapData::default(); 2];
    // SAFETY: capget with a v3 header and room for two data words.
    if unsafe { libc::syscall(libc::SYS_capget, &mut header, data.as_mut_ptr()) } != 0 {
        return Err(std::io::Error::last_os_error());
    }
    let bit = 1u32 << CAP_SYS_NICE;
    if data[0].permitted & bit == 0 {
        return Ok(false);
    }
    if data[0].effective & bit != 0 {
        return Ok(true);
    }
    data[0].effective |= bit;
    // SAFETY: capset with the sets just read, one bit added that is permitted.
    if unsafe { libc::syscall(libc::SYS_capset, &mut header, data.as_ptr()) } != 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn priority_setting() {
        assert_eq!(parse(None), Ok(None));
        assert_eq!(parse(Some("off")), Ok(None));
        assert_eq!(parse(Some("0")), Ok(None));
        assert_eq!(parse(Some(" 40 ")), Ok(Some(40)));
        assert_eq!(parse(Some("49")), Ok(Some(49)));
        assert!(parse(Some("50")).is_err());
        assert!(parse(Some("high")).is_err());
    }

    #[test]
    fn without_sys_nice_nothing_breaks() {
        // A test process has no CAP_SYS_NICE (not root): reported, not fatal.
        assert!(raise_sys_nice().is_ok());
    }
}
