//! Clips of the media pool: short videos with alpha (a stinger), uploaded
//! to the mixer and kept as frames at its format.
//!
//! An upload (ProRes 4444, QuickTime Animation, VP9 WebM with alpha, an
//! animated PNG or GIF, any video ffmpeg reads; opaque ones too; or a ZIP or
//! TAR of numbered frames, TGA, PNG, TIFF, DPX, …, at a rate given with the
//! upload, [`crate::sequence`]) is decoded
//! at the mixer's frame rate (frames dropped or repeated), scaled keeping
//! its shape (centred, transparent around it) and turned into v210a frames
//! (the fill and the alpha as the key, like a still) in one file,
//! `<state dir>/media/clip-<n>.v210a`, at most [`MAX_SECONDS`] long. The file
//! is mapped into memory (read ahead at load): the frames are in the page
//! cache, not in the process' heap, and a stinger plays without reading the
//! disk. A clip has a cut frame (where a stinger's background changes) and
//! an optional mix around it.

use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::compositor::v210;
use crate::media::{clean_name, rgba_to_v210a, Store, THUMB_H, THUMB_W};

/// The largest clip upload, bytes (an archive of uncompressed frames).
pub const MAX_UPLOAD: usize = 4 << 30;
/// The longest clip, seconds.
pub const MAX_SECONDS: f64 = 10.0;

/// What is known of a clip (kept next to it on disk).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClipInfo {
    pub name: String,
    /// Frames at the mixer's rate
    pub frames: u32,
    /// The uploaded video's picture size
    pub width: u32,
    pub height: u32,
    /// Some of it is transparent
    pub alpha: bool,
    /// The upload's size, bytes
    pub bytes: u64,
    /// Unix time of the upload, ms
    pub uploaded: u64,
    /// A stinger's background changes on this frame (0-based)
    #[serde(default)]
    pub cut_frame: u32,
    /// Frames the background mixes over from the cut frame (0: a cut)
    #[serde(default)]
    pub mix_frames: u32,
    /// Made from an image sequence (an archive of frames)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sequence: Option<SequenceInfo>,
}

/// An image sequence a clip was made from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SequenceInfo {
    /// Pictures in the archive
    pub files: u32,
    /// Their type (`tga`, `png`, …)
    pub format: String,
    /// The rate they were played at, `n/d`
    pub fps: String,
}

/// What a clip is decoded from: a video file, or the frames of an archive.
struct Source {
    args: Vec<std::ffi::OsString>,
    sequence: Option<(SequenceInfo, Vec<PathBuf>, (u32, u32))>,
    /// Frames unpacked from an archive (removed when done)
    dir: Option<PathBuf>,
}

impl Drop for Source {
    fn drop(&mut self) {
        if let Some(d) = &self.dir {
            let _ = std::fs::remove_dir_all(d);
        }
    }
}

/// A clip's frames: a read-only mapping of its v210a file.
pub struct Frames {
    ptr: *mut libc::c_void,
    len: usize,
    frame_bytes: usize,
}

// SAFETY: the mapping is read-only and lives as long as the value.
unsafe impl Send for Frames {}
unsafe impl Sync for Frames {}

impl Frames {
    /// Map `path` (whole frames of `frame_bytes`), read ahead.
    pub fn open(path: &Path, frame_bytes: usize) -> Result<Frames, String> {
        use std::os::fd::AsRawFd;
        let file = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let len = file.metadata().map_err(|e| e.to_string())?.len() as usize;
        if len == 0 || frame_bytes == 0 || len % frame_bytes != 0 {
            return Err(format!("{}: not whole frames of this format", path.display()));
        }
        // SAFETY: a fresh read-only shared mapping of a file we opened; the
        // file is replaced by rename only, never written in place.
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ,
                libc::MAP_SHARED | libc::MAP_POPULATE,
                file.as_raw_fd(),
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(format!("{}: {}", path.display(), std::io::Error::last_os_error()));
        }
        Ok(Frames { ptr, len, frame_bytes })
    }

    pub fn count(&self) -> usize {
        self.len / self.frame_bytes
    }

    /// Frame `i` (0-based), or the last one after the end.
    pub fn frame(&self, i: usize) -> Option<&[u8]> {
        let n = self.count();
        if n == 0 {
            return None;
        }
        let i = i.min(n - 1);
        // SAFETY: inside the mapping, which lives as long as `self`.
        Some(unsafe { std::slice::from_raw_parts((self.ptr as *const u8).add(i * self.frame_bytes), self.frame_bytes) })
    }
}

impl Drop for Frames {
    fn drop(&mut self) {
        // SAFETY: our own mapping, unmapped once.
        unsafe {
            libc::munmap(self.ptr, self.len);
        }
    }
}

/// `25 fps`, `29.97 fps`.
fn fps_text(n: u32, d: u32) -> String {
    let v = n as f64 / d.max(1) as f64;
    if (v - v.round()).abs() < 1e-6 {
        format!("{} fps", v.round())
    } else {
        format!("{v:.2} fps")
    }
}

/// A clip in the pool.
pub struct Clip {
    pub info: ClipInfo,
    pub frames: Arc<Frames>,
    /// PNG of its cut frame, at most 320 × 180
    pub thumb: Arc<[u8]>,
}

/// A clip shared with the engine.
pub type ClipRef = Arc<Clip>;

impl Store {
    fn clip_path(&self, slot: usize, ext: &str) -> PathBuf {
        self.dir.join(format!("clip-{}.{ext}", slot + 1))
    }

    fn frame_bytes(&self) -> usize {
        v210::frame_bytes(self.width, self.height, true)
    }

    /// Where a clip upload is written before [`Store::import_clip`].
    pub fn clip_upload_path(&self, slot: usize) -> PathBuf {
        self.clip_path(slot, "upload")
    }

    /// Turn the upload at [`Store::clip_upload_path`] into a clip in `slot`
    /// (0-based). The slot's earlier clip is replaced only when this works
    /// (its mapping stays valid while the engine still holds it).
    /// `fps`: the rate of an image sequence (default the mixer's); a video
    /// has its own.
    pub fn import_clip(&self, slot: usize, name: &str, fps: Option<(u32, u32)>) -> Result<Clip, String> {
        let upload = self.clip_upload_path(slot);
        let tmp = self.clip_path(slot, "v210a.tmp");
        let source = match self.source(slot, &upload, fps) {
            Ok(s) => s,
            Err(e) => {
                let _ = std::fs::remove_file(&upload);
                return Err(e);
            }
        };
        let r = self.decode_clip(&source, &tmp);
        let (frames, alpha, width, height) = match r {
            Ok(v) => v,
            Err(e) => {
                let _ = std::fs::remove_file(&upload);
                let _ = std::fs::remove_file(&tmp);
                return Err(e);
            }
        };
        let cut_frame = frames / 2;
        let thumb = self.clip_thumb(&source, &upload, cut_frame).unwrap_or_default();
        let info = ClipInfo {
            name: clean_name(name),
            frames,
            width,
            height,
            alpha,
            bytes: std::fs::metadata(&upload).map(|m| m.len()).unwrap_or(0),
            uploaded: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_millis() as u64)
                .unwrap_or(0),
            cut_frame,
            mix_frames: 0,
            sequence: source.sequence.as_ref().map(|s| s.0.clone()),
        };
        drop(source);
        let io = |e: std::io::Error| e.to_string();
        std::fs::rename(&tmp, self.clip_path(slot, "v210a")).map_err(io)?;
        std::fs::write(self.clip_path(slot, "png"), &thumb).map_err(io)?;
        self.save_clip_info(slot, &info)?;
        std::fs::rename(&upload, self.clip_path(slot, "src")).map_err(io)?;
        let frames = Frames::open(&self.clip_path(slot, "v210a"), self.frame_bytes())?;
        Ok(Clip {
            info,
            frames: Arc::new(frames),
            thumb: thumb.into(),
        })
    }

    /// What to decode: the video at `file`, or the frames of the archive at
    /// `file` (unpacked next to it) at `fps` (default: the mixer's rate).
    fn source(&self, slot: usize, file: &Path, fps: Option<(u32, u32)>) -> Result<Source, String> {
        let Some(kind) = crate::sequence::archive_kind(file) else {
            return Ok(Source {
                args: vec!["-i".into(), file.into()],
                sequence: None,
                dir: None,
            });
        };
        let (n, d) = fps.unwrap_or((self.rate_n, self.rate_d));
        let max_files = (MAX_SECONDS * n as f64 / d.max(1) as f64).floor() as u32;
        let dir = self.clip_path(slot, "frames");
        let mut source = Source {
            args: Vec::new(),
            sequence: None,
            dir: Some(dir.clone()),
        };
        let u = crate::sequence::unpack(file, kind, &dir, max_files).map_err(|e| {
            if e.starts_with("more than") {
                format!("{e}: longer than {MAX_SECONDS} s at {}", fps_text(n, d))
            } else {
                e
            }
        })?;
        source.args = vec!["-framerate".into(), format!("{n}/{d}").into(), "-start_number".into(), "0".into(), "-i".into(), u.pattern.clone().into()];
        source.sequence = Some((
            SequenceInfo {
                files: u.files,
                format: u.ext.clone(),
                fps: format!("{n}/{d}"),
            },
            u.paths,
            (n, d),
        ));
        Ok(source)
    }

    /// Decode `src` into v210a frames in `out`: (frames, alpha, its size).
    fn decode_clip(&self, src: &Source, out: &Path) -> Result<(u32, bool, u32, u32), String> {
        let (w, h) = (self.width, self.height);
        let vf = format!(
            "fps={}/{},scale={w}:{h}:force_original_aspect_ratio=decrease:flags=lanczos,format=rgba,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:color=black@0",
            self.rate_n, self.rate_d
        );
        let max = (MAX_SECONDS * self.rate_n as f64 / self.rate_d.max(1) as f64).ceil() as u32;
        let mut child = Command::new(&self.ffmpeg)
            .args(["-hide_banner", "-nostdin", "-v", "info"])
            .args(&src.args)
            .args(["-an", "-vf", &vf, "-f", "rawvideo", "-pix_fmt", "rgba", "pipe:1"])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("cannot run {}: {e}", self.ffmpeg))?;
        let mut stderr = child.stderr.take().expect("piped");
        let log = std::thread::spawn(move || {
            let mut s = String::new();
            let _ = stderr.read_to_string(&mut s);
            s
        });
        let mut stdout = child.stdout.take().expect("piped");
        let file = std::fs::File::create(out).map_err(|e| format!("{}: {e}", out.display()))?;
        let mut file = BufWriter::with_capacity(1 << 22, file);
        let mut rgba = vec![0u8; w * h * 4];
        let (mut frames, mut alpha) = (0u32, false);
        let mut too_long = false;
        let mut write_err = None;
        while stdout.read_exact(&mut rgba).is_ok() {
            if frames >= max {
                too_long = true;
                break;
            }
            let (f, a) = rgba_to_v210a(&rgba, w, h);
            alpha |= a;
            if let Err(e) = file.write_all(&f) {
                write_err = Some(e.to_string());
                break;
            }
            frames += 1;
        }
        if too_long || write_err.is_some() {
            let _ = child.kill();
        }
        drop(stdout);
        let status = child.wait().map_err(|e| e.to_string())?;
        let log = log.join().unwrap_or_default();
        file.flush().map_err(|e| e.to_string())?;
        if let Some(e) = write_err {
            return Err(e);
        }
        if too_long {
            return Err(format!("longer than {MAX_SECONDS} s ({max} frames)"));
        }
        if frames == 0 || !status.success() {
            let last = log.lines().rev().find(|l| !l.trim().is_empty()).unwrap_or("no frames");
            let what = if src.sequence.is_some() { "frames ffmpeg reads" } else { "a video ffmpeg reads" };
            return Err(format!("not {what} ({})", last.trim()));
        }
        let (sw, sh) = crate::media::source_size(&log).unwrap_or((w as u32, h as u32));
        Ok((frames, alpha, sw, sh))
    }

    /// A PNG thumbnail of frame `frame` (at the mixer's rate): of the video
    /// `file`, or the sequence's picture shown then.
    fn clip_thumb(&self, src: &Source, file: &Path, frame: u32) -> Result<Vec<u8>, String> {
        let t = frame as f64 * self.rate_d as f64 / self.rate_n.max(1) as f64;
        let vf = format!("scale={THUMB_W}:{THUMB_H}:force_original_aspect_ratio=decrease,format=rgba");
        let input: Vec<std::ffi::OsString> = match &src.sequence {
            Some((_, paths, (n, d))) => {
                let i = ((t * *n as f64 / *d as f64).floor() as usize).min(paths.len().saturating_sub(1));
                vec!["-i".into(), paths[i].clone().into()]
            }
            None => vec!["-ss".into(), format!("{t:.3}").into(), "-i".into(), file.into()],
        };
        let out = Command::new(&self.ffmpeg)
            .args(["-hide_banner", "-nostdin", "-v", "error"])
            .args(&input)
            .args(["-frames:v", "1", "-vf", &vf, "-f", "image2", "-c:v", "png", "pipe:1"])
            .stdin(Stdio::null())
            .output()
            .map_err(|e| e.to_string())?;
        if out.stdout.is_empty() {
            return Err("no thumbnail".into());
        }
        Ok(out.stdout)
    }

    /// The clips kept on disk (`slots` of them). Frames of another format
    /// are made again from the upload.
    pub fn load_clips(&self, slots: usize) -> Vec<Option<Clip>> {
        (0..slots)
            .map(|slot| {
                let info: ClipInfo = serde_json::from_slice(&std::fs::read(self.clip_path(slot, "json")).ok()?).ok()?;
                let thumb: Arc<[u8]> = std::fs::read(self.clip_path(slot, "png")).unwrap_or_default().into();
                let path = self.clip_path(slot, "v210a");
                let ok = std::fs::metadata(&path).is_ok_and(|m| m.len() as usize == info.frames as usize * self.frame_bytes());
                if !ok {
                    let tmp = self.clip_path(slot, "v210a.tmp");
                    let fps = info.sequence.as_ref().and_then(|s| crate::sequence::parse_fps(&s.fps));
                    let r = self.source(slot, &self.clip_path(slot, "src"), fps).and_then(|s| self.decode_clip(&s, &tmp));
                    match r {
                        Ok(_) => {
                            let _ = std::fs::rename(&tmp, &path);
                        }
                        Err(e) => {
                            tracing::warn!("media: clip {}: {e}", slot + 1);
                            return None;
                        }
                    }
                }
                match Frames::open(&path, self.frame_bytes()) {
                    Ok(frames) => {
                        let mut info = info;
                        // Made again at another rate: the cut stays inside.
                        info.frames = frames.count() as u32;
                        info.cut_frame = info.cut_frame.min(info.frames.saturating_sub(1));
                        info.mix_frames = info.mix_frames.min(info.frames - info.cut_frame);
                        Some(Clip {
                            info,
                            frames: Arc::new(frames),
                            thumb,
                        })
                    }
                    Err(e) => {
                        tracing::warn!("media: clip {}: {e}", slot + 1);
                        None
                    }
                }
            })
            .collect()
    }

    /// Remove a clip's files (a mapping the engine still holds stays valid).
    pub fn remove_clip(&self, slot: usize) {
        for ext in ["json", "v210a", "png", "src", "upload", "v210a.tmp"] {
            let _ = std::fs::remove_file(self.clip_path(slot, ext));
        }
        let _ = std::fs::remove_dir_all(self.clip_path(slot, "frames"));
    }

    /// Keep a clip's info (name, cut).
    pub fn save_clip_info(&self, slot: usize, info: &ClipInfo) -> Result<(), String> {
        let p = self.clip_path(slot, "json");
        let tmp = p.with_extension("json.tmp");
        std::fs::write(&tmp, serde_json::to_vec_pretty(info).unwrap_or_default())
            .and_then(|_| std::fs::rename(&tmp, &p))
            .map_err(|e| format!("{}: {e}", p.display()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn import_a_clip_with_ffmpeg() {
        if Command::new("ffmpeg").arg("-version").output().is_err() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let store = Store {
            dir: dir.path().join("media"),
            ffmpeg: "ffmpeg".into(),
            width: 96,
            height: 54,
            rate_n: 25,
            rate_d: 1,
        };
        std::fs::create_dir_all(&store.dir).unwrap();
        // 2 s at 10 fps with alpha (QuickTime Animation): 50 frames at 25.
        let src = store.dir.join("in.mov");
        let st = Command::new("ffmpeg")
            .args(["-v", "error", "-f", "lavfi", "-i", "color=red@0.5:s=64x36:r=10:d=2,format=rgba", "-c:v", "qtrle", "-y"])
            .arg(&src)
            .status()
            .unwrap();
        assert!(st.success());
        std::fs::rename(&src, store.clip_upload_path(0)).unwrap();
        let clip = store.import_clip(0, "sting.mov", None).unwrap();
        assert_eq!(clip.info.frames, 50);
        assert_eq!(clip.info.cut_frame, 25);
        assert!(clip.info.alpha);
        assert_eq!(clip.frames.count(), 50);
        assert_eq!(clip.frames.frame(99).unwrap().len(), v210::frame_bytes(96, 54, true));
        // Kept: loaded again.
        let loaded = store.load_clips(2);
        assert!(loaded[1].is_none());
        assert_eq!(loaded[0].as_ref().unwrap().info, clip.info);
        // Too long.
        let st = Command::new("ffmpeg")
            .args(["-v", "error", "-f", "lavfi", "-i", "color=blue:s=32x18:r=5:d=11", "-c:v", "qtrle", "-y"])
            .arg(store.dir.join("long.mov"))
            .status()
            .unwrap();
        assert!(st.success());
        std::fs::rename(store.dir.join("long.mov"), store.clip_upload_path(1)).unwrap();
        let err = store.import_clip(1, "long.mov", None).err().unwrap();
        assert!(err.contains("longer"), "{err}");
        store.remove_clip(0);
        assert!(store.load_clips(1)[0].is_none());
    }

    #[test]
    fn import_a_targa_sequence_at_half_rate() {
        if Command::new("ffmpeg").arg("-version").output().is_err() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let store = Store {
            dir: dir.path().join("media"),
            ffmpeg: "ffmpeg".into(),
            width: 96,
            height: 54,
            rate_n: 50,
            rate_d: 1,
        };
        std::fs::create_dir_all(&store.dir).unwrap();
        // 10 TGA frames with alpha, numbered without padding (f_1 .. f_10).
        let frames = dir.path().join("tga");
        std::fs::create_dir_all(&frames).unwrap();
        let st = Command::new("ffmpeg")
            .args(["-v", "error", "-f", "lavfi", "-i", "color=red@0.5:s=64x36:r=25:d=0.4,format=rgba", "-c:v", "targa", "-start_number", "1"])
            .arg(frames.join("f_%d.tga"))
            .status()
            .unwrap();
        assert!(st.success());
        let mut b = tar::Builder::new(std::fs::File::create(store.clip_upload_path(0)).unwrap());
        b.append_dir_all("sting", &frames).unwrap();
        b.finish().unwrap();
        drop(b);
        // At 25 fps in a 50p mixer: every frame twice.
        let clip = store.import_clip(0, "sting.tar", Some((25, 1))).unwrap();
        assert_eq!(clip.info.frames, 20);
        assert!(clip.info.alpha);
        assert_eq!((clip.info.width, clip.info.height), (64, 36));
        let seq = clip.info.sequence.clone().unwrap();
        assert_eq!((seq.files, seq.format.as_str(), seq.fps.as_str()), (10, "tga", "25/1"));
        assert!(clip.thumb.starts_with(b"\x89PNG"));
        assert!(!store.dir.join("clip-1.frames").exists(), "unpacked frames removed");
        // Made again from the archive (another format): same length.
        std::fs::remove_file(store.dir.join("clip-1.v210a")).unwrap();
        assert_eq!(store.load_clips(1)[0].as_ref().unwrap().info.frames, 20);
        // Too long at its rate: 10 frames at 0.5 fps are 20 s.
        let mut b = tar::Builder::new(std::fs::File::create(store.clip_upload_path(1)).unwrap());
        b.append_dir_all("sting", &frames).unwrap();
        b.finish().unwrap();
        drop(b);
        let err = store.import_clip(1, "slow.tar", Some((1, 2))).err().unwrap();
        assert!(err.contains("longer than"), "{err}");
    }
}
