//! Persistent SSD cache for face embeddings, thumbnails, probed video metadata, and ORT graphs.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CachedFaceEntry {
    pub score: f32,
    pub bbox: [i32; 4],
    pub thumb_w: u32,
    pub thumb_h: u32,
    pub thumb_rgb: Vec<u8>,
    pub embedding: Vec<f32>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CachedVideoMeta {
    pub width: usize,
    pub height: usize,
    pub fps: f64,
    pub duration_s: f64,
    pub has_audio: bool,
}

#[derive(Clone, Debug, Default)]
pub struct CacheStats {
    pub embedding_hits: u64,
    pub embedding_misses: u64,
    pub media_hits: u64,
    pub bytes_on_disk: u64,
}

pub struct SsdCache {
    root: PathBuf,
    emb_dir: PathBuf,
    media_dir: PathBuf,
    ort_dir: PathBuf,
    pub hits: u64,
    pub misses: u64,
    pub media_hits: u64,
}

impl SsdCache {
    pub fn new(root: PathBuf) -> Self {
        let emb_dir = root.join("embeddings");
        let media_dir = root.join("media");
        let ort_dir = root.join("ort_graphs");
        let _ = fs::create_dir_all(&emb_dir);
        let _ = fs::create_dir_all(&media_dir);
        let _ = fs::create_dir_all(&ort_dir);
        Self {
            root,
            emb_dir,
            media_dir,
            ort_dir,
            hits: 0,
            misses: 0,
            media_hits: 0,
        }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn ort_graph_path(&self, model_id: &str, provider_tag: &str) -> PathBuf {
        let safe_id: String = model_id
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' })
            .collect();
        self.ort_dir.join(format!("{safe_id}_{provider_tag}.ort"))
    }

    fn file_fingerprint(path: &Path) -> Option<String> {
        let meta = fs::metadata(path).ok()?;
        let len = meta.len();
        let mtime = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let mut hasher = Sha256::new();
        hasher.update(path.to_string_lossy().as_bytes());
        hasher.update(len.to_le_bytes());
        hasher.update(mtime.to_le_bytes());
        if let Ok(mut f) = fs::File::open(path) {
            use std::io::Read;
            let mut buf = [0u8; 4096];
            if let Ok(n) = f.read(&mut buf) {
                hasher.update(&buf[..n]);
            }
        }
        Some(hex::encode(&hasher.finalize()[..16]))
    }

    pub fn load_faces(&mut self, image_path: &Path) -> Option<Vec<CachedFaceEntry>> {
        let key = Self::file_fingerprint(image_path)?;
        let file = self.emb_dir.join(format!("{key}.json"));
        let raw = fs::read(&file).ok()?;
        let entries: Vec<CachedFaceEntry> = serde_json::from_slice(&raw).ok()?;
        self.hits += 1;
        Some(entries)
    }

    pub fn save_faces(&mut self, image_path: &Path, entries: &[CachedFaceEntry]) {
        self.misses += 1;
        let Some(key) = Self::file_fingerprint(image_path) else {
            return;
        };
        let file = self.emb_dir.join(format!("{key}.json"));
        if let Ok(bytes) = serde_json::to_vec(entries) {
            let tmp = file.with_extension("json.tmp");
            if fs::write(&tmp, bytes).is_ok() {
                let _ = fs::rename(&tmp, &file);
            }
        }
    }

    pub fn load_video_meta(&mut self, video_path: &Path) -> Option<CachedVideoMeta> {
        let key = Self::file_fingerprint(video_path)?;
        let file = self.media_dir.join(format!("{key}.json"));
        let raw = fs::read(&file).ok()?;
        let meta: CachedVideoMeta = serde_json::from_slice(&raw).ok()?;
        self.media_hits += 1;
        Some(meta)
    }

    pub fn save_video_meta(&self, video_path: &Path, meta: &CachedVideoMeta) {
        let Some(key) = Self::file_fingerprint(video_path) else {
            return;
        };
        let file = self.media_dir.join(format!("{key}.json"));
        if let Ok(bytes) = serde_json::to_vec(meta) {
            let tmp = file.with_extension("json.tmp");
            if fs::write(&tmp, bytes).is_ok() {
                let _ = fs::rename(&tmp, &file);
            }
        }
    }

    pub fn clear(&mut self) {
        for dir in [&self.emb_dir, &self.media_dir, &self.ort_dir] {
            let _ = fs::remove_dir_all(dir);
            let _ = fs::create_dir_all(dir);
        }
        self.hits = 0;
        self.misses = 0;
        self.media_hits = 0;
    }

    pub fn stats(&self) -> CacheStats {
        let mut bytes = 0u64;
        for dir in [&self.emb_dir, &self.media_dir, &self.ort_dir] {
            bytes += dir_size(dir);
        }
        CacheStats {
            embedding_hits: self.hits,
            embedding_misses: self.misses,
            media_hits: self.media_hits,
            bytes_on_disk: bytes,
        }
    }
}

fn dir_size(dir: &Path) -> u64 {
    let Ok(rd) = fs::read_dir(dir) else {
        return 0;
    };
    let mut total = 0u64;
    for entry in rd.flatten() {
        let p = entry.path();
        if let Ok(m) = entry.metadata() {
            if m.is_file() {
                total += m.len();
            } else if m.is_dir() {
                total += dir_size(&p);
            }
        }
    }
    total
}
