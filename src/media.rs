//! The media pool: pictures uploaded to the mixer, kept as frames at its
//! format, and the media players that show them as sources (`mp-<n>`).
//!
//! A **still** is one picture (PNG, JPEG, TIFF, WebP: what ffmpeg reads) in
//! one of `MIXER_STILLS` slots. On upload it is scaled to the mixer's
//! format keeping its shape (centred, transparent around it) and turned into
//! a v210a frame: the fill in BT.709 video range and the picture's alpha as
//! the key plane, so a media player keys it with a linear key (a logo, a
//! lower third) or shows it full frame (a background). The upload, its
//! frame, a thumbnail and what is known of it are kept in
//! `<state dir>/media` and loaded again at start-up.
//!
//! A **media player** shows one still (or nothing: transparent black).
//! Clips (a sequence of frames, for a stinger transition) are the next step:
//! a clip slot holds frames the same way and a media player plays one.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::compositor::kernels10::argb_to_ycbcr10;
use crate::compositor::v210;

/// The largest upload, bytes.
pub const MAX_UPLOAD: usize = 64 << 20;
/// Thumbnail size (px).
pub const THUMB_W: u32 = 320;
pub const THUMB_H: u32 = 180;

/// What is known of a still (kept next to it on disk).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StillInfo {
    pub name: String,
    /// The uploaded picture's size
    pub width: u32,
    pub height: u32,
    /// The picture has transparent parts
    pub alpha: bool,
    /// The upload's size, bytes
    pub bytes: u64,
    /// Unix time of the upload, ms
    pub uploaded: u64,
}

/// A still in the pool: its frame at the mixer's format (v210a).
pub struct Still {
    pub info: StillInfo,
    pub frame: Arc<[u8]>,
    /// PNG, at most [`THUMB_W`] × [`THUMB_H`]
    pub thumb: Arc<[u8]>,
}

/// A media player's settings (saved).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PlayerConfig {
    /// The still it shows: a slot, 1-based
    pub still: Option<usize>,
}

/// The pool's place on disk and the frame size.
#[derive(Debug, Clone)]
pub struct Store {
    pub dir: PathBuf,
    pub ffmpeg: String,
    pub width: usize,
    pub height: usize,
    /// The mixer's frame rate (clips)
    pub rate_n: u32,
    pub rate_d: u32,
}

impl Store {
    /// The pool of this configuration (`MIXER_STATE_DIR/media`).
    pub fn of(config: &crate::config::Config) -> Store {
        Store {
            dir: config.state_dir.join("media"),
            ffmpeg: config.ffmpeg.clone(),
            width: config.format.width as usize,
            height: config.format.height as usize,
            rate_n: config.format.rate_n,
            rate_d: config.format.rate_d,
        }
    }

    fn path(&self, slot: usize, ext: &str) -> PathBuf {
        self.dir.join(format!("still-{}.{ext}", slot + 1))
    }

    /// The highest number with a file named `<prefix>-<n>.json` in the pool
    /// (`still`, `clip`): how far [`Store::load`] and `load_clips` look at
    /// start (the pool has no size of its own).
    pub fn highest(&self, prefix: &str) -> usize {
        std::fs::read_dir(&self.dir)
            .into_iter()
            .flatten()
            .flatten()
            .filter_map(|e| {
                let name = e.file_name().into_string().ok()?;
                let n = name
                    .strip_prefix(prefix)?
                    .strip_prefix('-')?
                    .strip_suffix(".json")?;
                n.parse::<usize>().ok()
            })
            .max()
            .unwrap_or(0)
    }

    /// Where an upload is written before [`Store::import`].
    pub fn upload_path(&self, slot: usize) -> PathBuf {
        self.path(slot, "upload")
    }

    /// Turn the upload at [`Store::upload_path`] into a still in `slot`
    /// (0-based): decoded, converted and kept. The slot's earlier files are
    /// replaced only when this works.
    pub fn import(&self, slot: usize, name: &str) -> Result<Still, String> {
        std::fs::create_dir_all(&self.dir).map_err(|e| format!("{}: {e}", self.dir.display()))?;
        let upload = self.upload_path(slot);
        let result = self.decode(&upload, name);
        match result {
            Ok(still) => {
                let keep = |ext: &str, data: &[u8]| -> Result<(), String> {
                    let p = self.path(slot, ext);
                    let tmp = p.with_extension(format!("{ext}.tmp"));
                    std::fs::write(&tmp, data)
                        .and_then(|_| std::fs::rename(&tmp, &p))
                        .map_err(|e| format!("{}: {e}", p.display()))
                };
                keep("v210a", &still.frame)?;
                keep("png", &still.thumb)?;
                keep(
                    "json",
                    &serde_json::to_vec_pretty(&still.info).unwrap_or_default(),
                )?;
                std::fs::rename(&upload, self.path(slot, "src"))
                    .map_err(|e| format!("{}: {e}", upload.display()))?;
                Ok(still)
            }
            Err(e) => {
                let _ = std::fs::remove_file(&upload);
                Err(e)
            }
        }
    }

    fn decode(&self, file: &Path, name: &str) -> Result<Still, String> {
        let bytes = std::fs::metadata(file).map(|m| m.len()).unwrap_or(0);
        let (rgba, width, height) = decode_rgba(&self.ffmpeg, file, self.width, self.height)?;
        let (frame, alpha) = rgba_to_v210a(&rgba, self.width, self.height);
        let thumb = thumbnail(&self.ffmpeg, file)?;
        let uploaded = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        Ok(Still {
            info: StillInfo {
                name: clean_name(name),
                width,
                height,
                alpha,
                bytes,
                uploaded,
            },
            frame: frame.into(),
            thumb: thumb.into(),
        })
    }

    /// The stills kept on disk in `slots` (0-based; index `i` of the result
    /// is slot `slots.start + i`). A frame made at another format is made
    /// again from the upload.
    pub fn load(&self, slots: std::ops::Range<usize>) -> Vec<Option<Still>> {
        slots
            .map(|slot| {
                let info: StillInfo =
                    serde_json::from_slice(&std::fs::read(self.path(slot, "json")).ok()?).ok()?;
                let want = v210::frame_bytes(self.width, self.height, true);
                let frame = std::fs::read(self.path(slot, "v210a"))
                    .ok()
                    .filter(|f| f.len() == want);
                let thumb = std::fs::read(self.path(slot, "png")).unwrap_or_default();
                match frame {
                    Some(frame) => Some(Still {
                        info,
                        frame: frame.into(),
                        thumb: thumb.into(),
                    }),
                    None => {
                        let src = self.path(slot, "src");
                        let r = decode_rgba(&self.ffmpeg, &src, self.width, self.height);
                        match r {
                            Ok((rgba, _, _)) => {
                                let (frame, _) = rgba_to_v210a(&rgba, self.width, self.height);
                                let _ = std::fs::write(self.path(slot, "v210a"), &frame);
                                Some(Still {
                                    info,
                                    frame: frame.into(),
                                    thumb: thumb.into(),
                                })
                            }
                            Err(e) => {
                                tracing::warn!("media: still {}: {e}", slot + 1);
                                None
                            }
                        }
                    }
                }
            })
            .collect()
    }

    /// Remove a still's files.
    pub fn remove(&self, slot: usize) {
        for ext in ["json", "v210a", "png", "src", "upload"] {
            let _ = std::fs::remove_file(self.path(slot, ext));
        }
    }

    /// Rename a still on disk.
    pub fn save_info(&self, slot: usize, info: &StillInfo) -> Result<(), String> {
        let p = self.path(slot, "json");
        std::fs::write(&p, serde_json::to_vec_pretty(info).unwrap_or_default())
            .map_err(|e| format!("{}: {e}", p.display()))
    }
}

/// A still's name: the file name without its folder, at most 64 characters.
pub fn clean_name(name: &str) -> String {
    let base = name.rsplit(['/', '\\']).next().unwrap_or(name).trim();
    let s: String = base.chars().filter(|c| !c.is_control()).take(64).collect();
    if s.is_empty() {
        "Still".into()
    } else {
        s
    }
}

/// Run ffmpeg; its stdout, or its error output as the error.
fn ffmpeg(ffmpeg: &str, args: &[&str]) -> Result<(Vec<u8>, String), String> {
    let out = Command::new(ffmpeg)
        .args(["-hide_banner", "-nostdin"])
        .args(args)
        .stdin(Stdio::null())
        .output()
        .map_err(|e| format!("cannot run {ffmpeg}: {e}"))?;
    let err = String::from_utf8_lossy(&out.stderr).to_string();
    if !out.status.success() || out.stdout.is_empty() {
        let last = err
            .lines()
            .rev()
            .find(|l| !l.trim().is_empty())
            .unwrap_or("not a picture");
        return Err(format!("not a picture ffmpeg reads ({})", last.trim()));
    }
    Ok((out.stdout, err))
}

/// The picture in `file` as RGBA at `w` × `h` (its shape kept, centred,
/// transparent around it) and its own size.
pub fn decode_rgba(
    bin: &str,
    file: &Path,
    w: usize,
    h: usize,
) -> Result<(Vec<u8>, u32, u32), String> {
    let vf = format!(
        "scale={w}:{h}:force_original_aspect_ratio=decrease:flags=lanczos,format=rgba,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:color=black@0"
    );
    let path = file.to_string_lossy();
    let (data, err) = ffmpeg(
        bin,
        &[
            "-v",
            "info",
            "-i",
            &path,
            "-frames:v",
            "1",
            "-vf",
            &vf,
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgba",
            "pipe:1",
        ],
    )?;
    if data.len() < w * h * 4 {
        return Err(format!(
            "ffmpeg gave {} bytes, expected {}",
            data.len(),
            w * h * 4
        ));
    }
    let (sw, sh) = source_size(&err).unwrap_or((w as u32, h as u32));
    Ok((data[..w * h * 4].to_vec(), sw, sh))
}

/// The input's picture size from ffmpeg's log (`Video: png, rgba(pc), 1920x1080`).
pub(crate) fn source_size(log: &str) -> Option<(u32, u32)> {
    let line = log
        .lines()
        .find(|l| l.contains("Stream #0") && l.contains("Video:"))?;
    line.split([',', ' ']).find_map(|t| {
        let (a, b) = t.split_once('x')?;
        Some((a.parse().ok()?, b.parse().ok()?))
    })
}

/// A PNG thumbnail of the picture in `file`.
pub fn thumbnail(bin: &str, file: &Path) -> Result<Vec<u8>, String> {
    let vf = format!("scale={THUMB_W}:{THUMB_H}:force_original_aspect_ratio=decrease,format=rgba");
    let path = file.to_string_lossy();
    Ok(ffmpeg(
        bin,
        &[
            "-v",
            "error",
            "-i",
            &path,
            "-frames:v",
            "1",
            "-vf",
            &vf,
            "-f",
            "image2",
            "-c:v",
            "png",
            "pipe:1",
        ],
    )?
    .0)
}

/// RGBA (straight alpha, sRGB treated as BT.709) to a v210a frame: the
/// fill in video range and the alpha as the key (64 transparent, 940
/// opaque). Chroma is the pair's average weighted by alpha (no fringe of
/// the colour under transparent pixels). Also whether anything is
/// transparent.
pub fn rgba_to_v210a(rgba: &[u8], w: usize, h: usize) -> (Vec<u8>, bool) {
    let stride = v210::line_bytes(w);
    let kstride = v210::key_line_bytes(w);
    let mut out = vec![0u8; v210::frame_bytes(w, h, true)];
    let (fill, key) = out.split_at_mut(stride * h);
    let mut alpha = false;
    let mut samples = vec![0u16; 2 * w + 2];
    let mut keys = vec![0u16; w];
    for y in 0..h {
        let row = &rgba[y * w * 4..(y + 1) * w * 4];
        let px = |x: usize| {
            let p = &row[x * 4..x * 4 + 4];
            let argb = 0xFF00_0000 | (p[0] as u32) << 16 | (p[1] as u32) << 8 | p[2] as u32;
            (argb_to_ycbcr10(argb), p[3] as u32)
        };
        let mut x = 0;
        while x < w {
            let (a, aa) = px(x);
            let (b, ba) = if x + 1 < w { px(x + 1) } else { (a, aa) };
            let wsum = aa + ba;
            let chroma = |i: usize| {
                if wsum == 0 {
                    ((a[i] as u32 + b[i] as u32) / 2) as u16
                } else {
                    ((a[i] as u32 * aa + b[i] as u32 * ba + wsum / 2) / wsum) as u16
                }
            };
            // UYVY: Cb Y0 Cr Y1.
            samples[2 * x] = chroma(1);
            samples[2 * x + 1] = a[0];
            samples[2 * x + 2] = chroma(2);
            samples[2 * x + 3] = b[0];
            for (k, al) in [(x, aa), (x + 1, ba)] {
                if k < w {
                    keys[k] = (64 + (al * 876 + 127) / 255) as u16;
                    alpha |= al < 255;
                }
            }
            x += 2;
        }
        v210::pack(
            &mut fill[y * stride..(y + 1) * stride],
            0,
            &samples[..2 * w],
        );
        v210::pack(&mut key[y * kstride..(y + 1) * kstride], 0, &keys);
    }
    (out, alpha)
}

/// A still shared with the engine.
pub type StillRef = Arc<Still>;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compositor::render10::Source10;

    #[test]
    fn rgba_becomes_fill_and_key() {
        let (w, h) = (8, 2);
        let mut rgba = vec![0u8; w * h * 4];
        for x in 0..w {
            // White opaque on the left half, red half-transparent on the right.
            let p = if x < 4 {
                [255, 255, 255, 255]
            } else {
                [255, 0, 0, 128]
            };
            rgba[x * 4..x * 4 + 4].copy_from_slice(&p);
            rgba[(w + x) * 4..(w + x) * 4 + 4].copy_from_slice(&[0, 0, 0, 0]);
        }
        let (frame, alpha) = rgba_to_v210a(&rgba, w, h);
        assert!(alpha);
        let s = Source10::new(&frame, w, h, true).unwrap();
        let row = s.row(0);
        assert_eq!(v210::sample(row, 1), 940); // Y of white
        assert_eq!(v210::sample(row, 0), 512); // Cb of white
        let red = argb_to_ycbcr10(0xFFFF_0000);
        assert_eq!(v210::sample(row, 9), red[0]);
        assert_eq!(v210::sample(row, 10), red[2]); // Cr of red
        let (k, ks) = s.key.unwrap();
        let mut keys = vec![0u16; w];
        v210::unpack_key(&k[..ks], 0, &mut keys);
        assert_eq!(&keys[..4], &[940; 4]);
        assert_eq!(keys[4] as u32, 64 + (128 * 876 + 127) / 255);
        v210::unpack_key(&k[ks..2 * ks], 0, &mut keys);
        assert_eq!(keys, vec![64; w]);
        // Fully opaque: no alpha.
        let (_, alpha) = rgba_to_v210a(&[9u8, 9, 9, 255].repeat(w * h), w, h);
        assert!(!alpha);
    }

    #[test]
    fn a_still_keys_with_its_alpha() {
        use crate::compositor::kernels10::BLACK10;
        use crate::compositor::mixer10::Mixer10;
        use crate::engine::scene::{KeyMode, KeyerConfig};
        let (w, h) = (96, 54);
        // Opaque blue in the left half, transparent on the right.
        let mut rgba = vec![0u8; w * h * 4];
        for y in 0..h {
            for x in 0..w / 2 {
                rgba[(y * w + x) * 4..(y * w + x) * 4 + 4].copy_from_slice(&[0, 0, 255, 255]);
            }
        }
        let (still, _) = rgba_to_v210a(&rgba, w, h);
        let white = argb_to_ycbcr10(0xFFFF_FFFF);
        let mut out = vec![0u8; v210::frame_bytes(w, h, false)];
        let cfg = KeyerConfig {
            mode: KeyMode::Linear,
            clip: 0.0,
            gain: 1.0,
            ..Default::default()
        };
        let layers = vec![
            crate::compositor::mixer10::Layer10::color(0xFFFF_FFFF, 1.0),
            cfg.layer(Source10::new(&still, w, h, true).unwrap(), 1.0, true),
        ];
        Mixer10::new().draw(&mut out, w, h, &layers, Some(BLACK10), None, 1.0);
        let stride = v210::line_bytes(w);
        let luma = |x: usize, y: usize| v210::sample(&out[y * stride..(y + 1) * stride], 2 * x + 1);
        assert_eq!(
            luma(10, 10),
            argb_to_ycbcr10(0xFF00_00FF)[0],
            "the still where it is opaque"
        );
        assert_eq!(
            luma(80, 10),
            white[0],
            "what is under it where it is transparent"
        );
    }

    #[test]
    fn names_and_log() {
        assert_eq!(clean_name("C:\\pics\\logo.png"), "logo.png");
        assert_eq!(clean_name("  "), "Still");
        let log = "Input #0, png_pipe, from 'x':\n  Stream #0:0: Video: png, rgba(pc, gbr/unknown/unknown), 640x360, 25 fps";
        assert_eq!(source_size(log), Some((640, 360)));
    }

    #[test]
    fn import_with_ffmpeg() {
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
        // A 4:3 red picture: pillarboxed (transparent at the sides).
        let st = Command::new("ffmpeg")
            .args([
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=red:s=40x30",
                "-frames:v",
                "1",
                "-y",
            ])
            .arg(store.upload_path(0).with_extension("png"))
            .status()
            .unwrap();
        assert!(st.success());
        std::fs::rename(
            store.upload_path(0).with_extension("png"),
            store.upload_path(0),
        )
        .unwrap();
        let still = store.import(0, "/tmp/red.png").unwrap();
        assert_eq!(
            (still.info.width, still.info.height, still.info.alpha),
            (40, 30, true)
        );
        assert_eq!(still.info.name, "red.png");
        assert!(still.thumb.starts_with(b"\x89PNG"));
        let loaded = store.load(0..2);
        assert!(loaded[1].is_none());
        let l = loaded[0].as_ref().unwrap();
        assert_eq!(l.info, still.info);
        assert_eq!(l.frame, still.frame);
        // A file that isn't a picture: an error, the slot kept.
        std::fs::write(store.upload_path(0), b"hello").unwrap();
        assert!(store.import(0, "x.txt").is_err());
        assert!(store.load(0..1)[0].is_some());
        store.remove(0);
        assert!(store.load(0..1)[0].is_none());
    }
}
