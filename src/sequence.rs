//! Image sequences for clips: a ZIP or TAR of numbered frames (TGA, PNG,
//! TIFF, DPX, EXR, …), as graphics departments deliver stingers.
//!
//! The archive's pictures are taken in natural name order (`f_2` before
//! `f_10`; folders, hidden files and `__MACOSX` ignored, every frame of the
//! same type) and written out as `000000.<ext>`, `000001.<ext>`, … so ffmpeg
//! reads them as one image sequence at the rate given (a sequence has no
//! rate of its own: the production's, or e.g. 25 fps in a 50p show, each
//! frame then shown twice).

use std::cmp::Ordering;
use std::io::Read;
use std::path::{Path, PathBuf};

/// Picture types a sequence may be made of.
pub const IMAGE_EXTS: [&str; 11] = [
    "tga", "png", "tif", "tiff", "dpx", "exr", "jpg", "jpeg", "bmp", "webp", "sgi",
];
/// The largest picture in an archive, bytes.
const MAX_ENTRY: u64 = 256 << 20;
/// The most an archive may unpack to, bytes.
const MAX_TOTAL: u64 = 24 << 30;

/// An archive's kind, from its first bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Archive {
    Zip,
    Tar,
}

/// Whether `path` is a ZIP or TAR archive.
pub fn archive_kind(path: &Path) -> Option<Archive> {
    let mut head = [0u8; 512];
    let n = std::fs::File::open(path)
        .and_then(|mut f| f.read(&mut head))
        .ok()?;
    if n >= 4 && head[..4] == *b"PK\x03\x04" {
        return Some(Archive::Zip);
    }
    if n >= 262 && &head[257..262] == b"ustar" {
        return Some(Archive::Tar);
    }
    None
}

/// The frames unpacked: how many, of which type, the ffmpeg input pattern.
#[derive(Debug, Clone, PartialEq)]
pub struct Unpacked {
    pub files: u32,
    pub ext: String,
    pub pattern: PathBuf,
    /// The frames in order (to pick one for a thumbnail)
    pub paths: Vec<PathBuf>,
}

/// The picture type of an archive entry's name, if it is a frame.
fn frame_ext(name: &str) -> Option<String> {
    let base = name.rsplit(['/', '\\']).next()?;
    if base.is_empty() || base.starts_with('.') || name.contains("__MACOSX") {
        return None;
    }
    let ext = base.rsplit_once('.')?.1.to_ascii_lowercase();
    IMAGE_EXTS.contains(&ext.as_str()).then_some(ext)
}

/// Natural order of names: runs of digits compare as numbers.
pub fn natural(a: &str, b: &str) -> Ordering {
    let (mut x, mut y) = (a.as_bytes(), b.as_bytes());
    loop {
        match (x.first(), y.first()) {
            (None, None) => return Ordering::Equal,
            (None, _) => return Ordering::Less,
            (_, None) => return Ordering::Greater,
            (Some(c), Some(d)) if c.is_ascii_digit() && d.is_ascii_digit() => {
                let i = x.iter().take_while(|c| c.is_ascii_digit()).count();
                let j = y.iter().take_while(|c| c.is_ascii_digit()).count();
                let (p, q) = (trim_zeros(&x[..i]), trim_zeros(&y[..j]));
                let o = p
                    .len()
                    .cmp(&q.len())
                    .then_with(|| p.cmp(q))
                    .then_with(|| i.cmp(&j));
                if o != Ordering::Equal {
                    return o;
                }
                x = &x[i..];
                y = &y[j..];
            }
            (Some(c), Some(d)) => {
                let o = c.to_ascii_lowercase().cmp(&d.to_ascii_lowercase());
                if o != Ordering::Equal {
                    return o;
                }
                x = &x[1..];
                y = &y[1..];
            }
        }
    }
}

fn trim_zeros(d: &[u8]) -> &[u8] {
    let k = d.iter().take_while(|c| **c == b'0').count();
    &d[k.min(d.len().saturating_sub(1))..]
}

/// Unpack the frames of `archive` into `dir` (emptied first), at most
/// `max_files` of them.
pub fn unpack(
    archive: &Path,
    kind: Archive,
    dir: &Path,
    max_files: u32,
) -> Result<Unpacked, String> {
    let _ = std::fs::remove_dir_all(dir);
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    // Each frame is written as it comes (an index), then renamed in order.
    let mut names: Vec<(String, PathBuf)> = Vec::new();
    let mut total = 0u64;
    let mut ext: Option<String> = None;
    let mut take = |name: &str, size: u64, r: &mut dyn Read| -> Result<(), String> {
        let Some(e) = frame_ext(name) else {
            return Ok(());
        };
        match &ext {
            None => ext = Some(e.clone()),
            Some(x)
                if *x != e
                    && !(matches!(x.as_str(), "tif" | "tiff")
                        && matches!(e.as_str(), "tif" | "tiff")) =>
            {
                return Err(format!(
                    "the frames must all be one type (found .{x} and .{e})"
                ));
            }
            _ => {}
        }
        if names.len() as u32 >= max_files {
            return Err(format!("more than {max_files} frames"));
        }
        if size > MAX_ENTRY {
            return Err(format!("{name}: larger than {} MB", MAX_ENTRY >> 20));
        }
        total += size;
        if total > MAX_TOTAL {
            return Err(format!(
                "the frames are larger than {} GB together",
                MAX_TOTAL >> 30
            ));
        }
        let p = dir.join(format!("in-{}", names.len()));
        let mut f = std::fs::File::create(&p).map_err(|e| e.to_string())?;
        std::io::copy(&mut r.take(MAX_ENTRY), &mut f).map_err(|e| format!("{name}: {e}"))?;
        names.push((name.to_string(), p));
        Ok(())
    };
    match kind {
        Archive::Tar => {
            let f = std::fs::File::open(archive).map_err(|e| e.to_string())?;
            let mut a = tar::Archive::new(f);
            for entry in a
                .entries()
                .map_err(|e| format!("not a TAR archive ({e})"))?
            {
                let mut entry = entry.map_err(|e| format!("TAR: {e}"))?;
                if !entry.header().entry_type().is_file() {
                    continue;
                }
                let name = entry
                    .path()
                    .map_err(|e| e.to_string())?
                    .to_string_lossy()
                    .to_string();
                let size = entry.size();
                take(&name, size, &mut entry)?;
            }
        }
        Archive::Zip => {
            let f = std::fs::File::open(archive).map_err(|e| e.to_string())?;
            let mut a = zip::ZipArchive::new(f).map_err(|e| format!("not a ZIP archive ({e})"))?;
            for i in 0..a.len() {
                let mut entry = a.by_index(i).map_err(|e| format!("ZIP: {e}"))?;
                if !entry.is_file() {
                    continue;
                }
                let name = entry.name().map_err(|e| format!("ZIP: {e}"))?.to_string();
                let size = entry.size();
                take(&name, size, &mut entry)?;
            }
        }
    }
    let ext = ext.ok_or_else(|| {
        format!(
            "no pictures in the archive ({})",
            IMAGE_EXTS.map(|e| format!(".{e}")).join(", ")
        )
    })?;
    names.sort_by(|a, b| natural(&a.0, &b.0));
    let mut paths = Vec::with_capacity(names.len());
    for (i, (_, p)) in names.iter().enumerate() {
        let to = dir.join(format!("{i:06}.{ext}"));
        std::fs::rename(p, &to).map_err(|e| e.to_string())?;
        paths.push(to);
    }
    Ok(Unpacked {
        files: names.len() as u32,
        pattern: dir.join(format!("%06d.{ext}")),
        ext,
        paths,
    })
}

/// A frame rate: `25`, `29.97`, `23.976`, `30000/1001`.
pub fn parse_fps(s: &str) -> Option<(u32, u32)> {
    let s = s.trim();
    if let Some((n, d)) = s.split_once('/') {
        let (n, d): (u32, u32) = (n.trim().parse().ok()?, d.trim().parse().ok()?);
        return (n > 0 && d > 0 && n / d <= 240).then_some((n, d));
    }
    let v: f64 = s.parse().ok()?;
    if !(1.0..=240.0).contains(&v) {
        return None;
    }
    for (x, n, d) in [
        (23.976, 24000, 1001),
        (23.98, 24000, 1001),
        (29.97, 30000, 1001),
        (59.94, 60000, 1001),
        (119.88, 120000, 1001),
    ] {
        if (v - x).abs() < 0.006 {
            return Some((n, d));
        }
    }
    if (v - v.round()).abs() < 1e-6 {
        return Some((v.round() as u32, 1));
    }
    Some(((v * 1000.0).round() as u32, 1000))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn natural_order() {
        let mut v = vec!["s_10.tga", "s_2.tga", "s_1.tga", "S_3.tga", "s_002.tga"];
        v.sort_by(|a, b| natural(a, b));
        assert_eq!(
            v,
            vec!["s_1.tga", "s_2.tga", "s_002.tga", "S_3.tga", "s_10.tga"]
        );
    }

    #[test]
    fn rates() {
        assert_eq!(parse_fps("25"), Some((25, 1)));
        assert_eq!(parse_fps("29.97"), Some((30000, 1001)));
        assert_eq!(parse_fps("60000/1001"), Some((60000, 1001)));
        assert_eq!(parse_fps("12.5"), Some((12500, 1000)));
        assert_eq!(parse_fps("0"), None);
        assert_eq!(parse_fps("fast"), None);
    }

    #[test]
    fn unpacks_a_tar_in_order() {
        let dir = tempfile::tempdir().unwrap();
        let tar_path = dir.path().join("seq.tar");
        {
            let mut b = tar::Builder::new(std::fs::File::create(&tar_path).unwrap());
            for (name, data) in [
                ("seq/f_10.tga", b"ten".as_slice()),
                ("seq/f_2.tga", b"two"),
                ("seq/.DS_Store", b"x"),
                ("seq/readme.txt", b"r"),
                ("seq/f_1.tga", b"one"),
            ] {
                let mut h = tar::Header::new_gnu();
                h.set_size(data.len() as u64);
                h.set_mode(0o644);
                h.set_cksum();
                b.append_data(&mut h, name, data).unwrap();
            }
            b.finish().unwrap();
        }
        assert_eq!(archive_kind(&tar_path), Some(Archive::Tar));
        let out = dir.path().join("frames");
        let u = unpack(&tar_path, Archive::Tar, &out, 100).unwrap();
        assert_eq!((u.files, u.ext.as_str()), (3, "tga"));
        let read = |i: usize| std::fs::read_to_string(&u.paths[i]).unwrap();
        assert_eq!(
            (read(0), read(1), read(2)),
            ("one".into(), "two".into(), "ten".into())
        );
        assert!(unpack(&tar_path, Archive::Tar, &out, 2)
            .unwrap_err()
            .contains("more than 2"));
    }

    #[test]
    fn unpacks_a_zip_and_refuses_mixed_types() {
        use std::io::Write;
        let dir = tempfile::tempdir().unwrap();
        let zip_path = dir.path().join("seq.zip");
        {
            let mut z = zip::ZipWriter::new(std::fs::File::create(&zip_path).unwrap());
            let o = zip::write::SimpleFileOptions::default();
            for name in ["a/0001.png", "a/0002.png", "__MACOSX/a/._0001.png"] {
                z.start_file(name, o).unwrap();
                z.write_all(name.as_bytes()).unwrap();
            }
            z.finish().unwrap();
        }
        assert_eq!(archive_kind(&zip_path), Some(Archive::Zip));
        let u = unpack(&zip_path, Archive::Zip, &dir.path().join("f"), 10).unwrap();
        assert_eq!(u.files, 2);
        let mixed = dir.path().join("mixed.zip");
        {
            let mut z = zip::ZipWriter::new(std::fs::File::create(&mixed).unwrap());
            let o = zip::write::SimpleFileOptions::default();
            for name in ["1.png", "2.tga"] {
                z.start_file(name, o).unwrap();
                z.write_all(b"x").unwrap();
            }
            z.finish().unwrap();
        }
        assert!(unpack(&mixed, Archive::Zip, &dir.path().join("g"), 10)
            .unwrap_err()
            .contains("one type"));
    }
}
