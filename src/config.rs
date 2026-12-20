//! Shared constants and RealSwap Player configuration.

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

pub const APP_NAME: &str = "RealSwap Player";
pub const APP_VERSION: &str = "0.1.0";

// Tuning defaults and valid ranges for detection, tracking and restoration.
pub const DEFAULT_ROTATE_DETECT: bool = false;
pub const DEFAULT_DEVICE_ID: i32 = -1; // -1 = auto GPU, 0 = CPU, 1+ = GPU index
pub const DEFAULT_COMPAT_MODE: u8 = 0; // 0 = standard, 1 = eco1, 2 = eco2, 3 = vram-save
pub const DEFAULT_FACE_TRACKING_THRESH: f32 = 0.35;
pub const FACE_TRACKING_MIN: f32 = 0.30;
pub const FACE_TRACKING_MAX: f32 = 0.90;
pub const FACE_TRACKING_STEP: f32 = 0.01;
pub const DEFAULT_FACE_DETECTION_THRESH: f32 = 0.40;
pub const FACE_DETECTION_MIN: f32 = 0.10;
pub const FACE_DETECTION_MAX: f32 = 0.60;
pub const FACE_DETECTION_STEP: f32 = 0.01;
pub const DEFAULT_SR_MORPH: f32 = 0.80;
pub const SR_MORPH_MIN: f32 = 0.10;
pub const SR_MORPH_MAX: f32 = 1.00;
pub const SR_MORPH_STEP: f32 = 0.10;
pub const DEFAULT_DF_RCT: bool = true;
pub const DEFAULT_STREAM_PAUSE: bool = true;
// Frame hand-off retry limit and validation caps.
pub const SHM_SEQLOCK_MAX_RETRIES: usize = 3;
pub const MAX_PREVIEW_RES: usize = 8192;
pub const RESULT_CACHE_MEM_FLOOR_MIB: usize = 4096;

// Constants carried forward from existing RealSwap Player (engine.py / media_player.py / player_gui.py)
pub const DEFAULT_SWAP_STRENGTH: f32 = 1.0;
pub const DEFAULT_DETECT_EVERY_N: usize = 2;
pub const DEFAULT_TRACKING_SMOOTHING: f32 = 0.65;
pub const SCENE_CUT_MAD_THRESHOLD: f32 = 28.0;
pub const MASK_FEATHER: f32 = 0.18;
pub const LIVE_SYNC_DROP_THRESHOLD_S: f64 = 0.055;
pub const AV_DRIFT_RESYNC_S: f64 = 0.35;
pub const SEEK_STEP_S: f64 = 5.0;
pub const SPEED_PRESETS: &[f32] = &[0.5, 0.75, 1.0, 1.25, 1.5, 2.0];

// Memory & VRAM tuning
pub const FRAME_RING_CAPACITY: usize = 24;
pub const VRAM_LIMIT_ECO_MB: usize = 2200;
pub const VRAM_LIMIT_BALANCED_MB: usize = 3072;
pub const VRAM_LIMIT_TURBO_MB: usize = 3276;

pub const WINDOW_DEFAULT_SIZE: [f32; 2] = [1240.0, 780.0];
pub const WINDOW_MIN_SIZE: [f32; 2] = [880.0, 580.0];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum QualityMode {
    /// HyperSwap 256 + ellipse mask + alpha blend + RCT color transfer (max FPS)
    Fast,
    /// HyperSwap 256 + BiSeNet semantic mask + Laplacian blend + LAB color match
    Balanced,
    /// HyperSwap 256 + XSeg occlusion + BiSeNet + spatial LAB + Laplacian blend
    Hq,
    /// InSwapper 128 FP16 + XSeg occlusion + Laplacian blend + LAB color match
    Classic128,
}

impl QualityMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::Fast => "Fast Live (256px)",
            Self::Balanced => "Balanced Live (256px + Mask)",
            Self::Hq => "HyperReal (256px + XSeg + BiSeNet)",
            Self::Classic128 => "Classic 128px (InSwapper)",
        }
    }

    /// Numeric model-method id for each live quality mode.
    pub fn model_method_id(self) -> u8 {
        match self {
            Self::Balanced => 2,   // Expert
            Self::Hq => 3,         // Hybrid (occlusion-optimized)
            Self::Fast => 4,       // Fast
            Self::Classic128 => 5, // Pro
        }
    }

    pub fn all() -> &'static [QualityMode] {
        &[Self::Fast, Self::Balanced, Self::Hq, Self::Classic128]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum TargetMode {
    Largest,
    All,
    AutoMap,
}

impl TargetMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::Largest => "Largest Face",
            Self::All => "All Faces",
            Self::AutoMap => "Match People",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ColorMatchMode {
    None,
    Rct,
    Lab,
    SpatialLab,
}

impl ColorMatchMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::None => "Off",
            Self::Rct => "RCT (Fast)",
            Self::Lab => "LAB",
            Self::SpatialLab => "Spatial LAB",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum HwProfile {
    Eco,
    Balanced,
    Turbo,
    Max,
}

impl HwProfile {
    pub fn label(self) -> &'static str {
        match self {
            Self::Eco => "Eco (Low Power)",
            Self::Balanced => "Balanced",
            Self::Turbo => "Turbo",
            Self::Max => "Max Hardware",
        }
    }

    pub fn vram_limit_mb(self) -> usize {
        match self {
            Self::Eco => VRAM_LIMIT_ECO_MB,
            Self::Balanced => VRAM_LIMIT_BALANCED_MB,
            Self::Turbo => VRAM_LIMIT_TURBO_MB,
            Self::Max => 3840,
        }
    }

    pub fn intra_threads(self) -> usize {
        let cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        match self {
            Self::Eco => 2.min(cores).max(1),
            Self::Balanced => 4.min(cores).max(1),
            Self::Turbo => (cores / 2).max(4).min(12),
            Self::Max => cores.max(2),
        }
    }

    pub fn ring_capacity(self) -> usize {
        match self {
            Self::Eco => 12,
            Self::Balanced => FRAME_RING_CAPACITY,
            Self::Turbo => 36,
            Self::Max => 48,
        }
    }

    pub fn compat_mode(self) -> u8 {
        match self {
            Self::Eco => 3,
            Self::Balanced => DEFAULT_COMPAT_MODE,
            Self::Turbo => 0,
            Self::Max => 0,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SwapSettings {
    pub enabled: bool,
    pub quality_mode: QualityMode,
    pub target_mode: TargetMode,
    pub color_mode: ColorMatchMode,
    pub hw_profile: HwProfile,
    pub swap_strength: f32,
    pub tracking_smoothing: f32,
    pub tracking_threshold: f32,
    pub face_thresh: f32,
    pub detect_every_n: usize,
    pub restore_enabled: bool,
    pub sr_morph: f32,
    pub rotate_detect: bool,
    pub mirror: bool,
    pub live_audio_sync: bool,
    pub split_compare: bool,
    pub split_ratio: f32,
    pub force_cpu: bool,
}

impl Default for SwapSettings {
    fn default() -> Self {
        Self {
            enabled: true,
            quality_mode: QualityMode::Balanced,
            target_mode: TargetMode::Largest,
            color_mode: if DEFAULT_DF_RCT {
                ColorMatchMode::Lab
            } else {
                ColorMatchMode::None
            },
            hw_profile: HwProfile::Balanced,
            swap_strength: DEFAULT_SWAP_STRENGTH,
            tracking_smoothing: DEFAULT_TRACKING_SMOOTHING,
            tracking_threshold: DEFAULT_FACE_TRACKING_THRESH,
            face_thresh: DEFAULT_FACE_DETECTION_THRESH,
            detect_every_n: DEFAULT_DETECT_EVERY_N,
            restore_enabled: false,
            sr_morph: DEFAULT_SR_MORPH,
            rotate_detect: DEFAULT_ROTATE_DETECT,
            mirror: false,
            live_audio_sync: true,
            split_compare: false,
            split_ratio: 0.5,
            force_cpu: false,
        }
    }
}

pub fn platform_tag() -> &'static str {
    if cfg!(all(target_os = "windows", target_arch = "x86_64")) {
        "windows-x64"
    } else if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        "linux-x64"
    } else if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        "macos-arm64"
    } else if cfg!(all(target_os = "macos", target_arch = "x86_64")) {
        "macos-x64"
    } else {
        "unknown"
    }
}

pub fn ort_library_name() -> &'static str {
    if cfg!(target_os = "windows") {
        "onnxruntime.dll"
    } else if cfg!(target_os = "macos") {
        "libonnxruntime.dylib"
    } else {
        "libonnxruntime.so"
    }
}

#[derive(Clone, Debug)]
pub struct AppPaths {
    pub workspace_root: PathBuf,
    pub models_dir: Option<PathBuf>,
    pub runtime_dir: Option<PathBuf>,
    pub ffmpeg_bin: Option<PathBuf>,
    pub ffprobe_bin: Option<PathBuf>,
    pub cache_dir: PathBuf,
    pub snapshots_dir: PathBuf,
}

impl AppPaths {
    pub fn discover() -> Self {
        let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        let exe_dir = std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(|d| d.to_path_buf()))
            .unwrap_or_else(|| cwd.clone());

        let workspace_root = if cwd.join("Cargo.toml").is_file() || cwd.join("player_gui.py").is_file() {
            cwd.clone()
        } else if exe_dir.join("..").join("..").join("Cargo.toml").is_file() {
            exe_dir.join("..").join("..")
        } else {
            cwd.clone()
        };

        let mut model_candidates: Vec<PathBuf> = Vec::new();
        if let Some(v) = std::env::var_os("SWAPREAL_MODELS_DIR") {
            model_candidates.push(PathBuf::from(v));
        }
        if let Some(v) = std::env::var_os("OPEN_SWAPFACE_ROOT") {
            model_candidates.push(PathBuf::from(v).join("models").join("checkpoints"));
        }
        for base in [&workspace_root, &cwd, &exe_dir] {
            model_candidates.push(base.join("models").join("checkpoints"));
            model_candidates.push(base.join("models"));
            model_candidates.push(base.join("..").join("Open-Swapface").join("models").join("checkpoints"));
            model_candidates.push(base.join("..").join("open-swapface").join("models").join("checkpoints"));
            model_candidates.push(base.join("..").join("..").join("..").join("Open-Swapface").join("models").join("checkpoints"));
        }
        let models_dir = model_candidates.into_iter().find(|p| p.is_dir() && has_any_onnx(p));

        let lib_name = ort_library_name();
        let tag = platform_tag();
        let mut rt_candidates: Vec<PathBuf> = Vec::new();
        if let Some(v) = std::env::var_os("SWAPREAL_RUNTIME_DIR") {
            rt_candidates.push(PathBuf::from(v));
        }
        if let Some(v) = std::env::var_os("OPEN_SWAPFACE_ROOT") {
            let r = PathBuf::from(v).join("runtime");
            rt_candidates.push(r.join(tag));
            rt_candidates.push(r);
        }
        for base in [&workspace_root, &cwd, &exe_dir] {
            rt_candidates.push(base.join("runtime").join(tag));
            rt_candidates.push(base.join("runtime"));
            rt_candidates.push(base.join("..").join("Open-Swapface").join("runtime").join(tag));
            rt_candidates.push(base.join("..").join("Open-Swapface").join("runtime"));
            rt_candidates.push(base.join("..").join("..").join("..").join("Open-Swapface").join("runtime").join(tag));
        }
        let runtime_dir = rt_candidates
            .into_iter()
            .find(|p| p.is_dir() && p.join(lib_name).is_file());

        let ffmpeg_bin = find_tool("ffmpeg", &[&workspace_root, &cwd, &exe_dir]);
        let ffprobe_bin = find_tool("ffprobe", &[&workspace_root, &cwd, &exe_dir]);

        let cache_dir = workspace_root.join("cache");
        let snapshots_dir = workspace_root.join("snapshots");

        Self {
            workspace_root,
            models_dir,
            runtime_dir,
            ffmpeg_bin,
            ffprobe_bin,
            cache_dir,
            snapshots_dir,
        }
    }
}

fn has_any_onnx(dir: &Path) -> bool {
    std::fs::read_dir(dir)
        .ok()
        .map(|rd| {
            rd.flatten().any(|e| {
                e.path()
                    .extension()
                    .and_then(|s| s.to_str())
                    .map(|ext| ext.eq_ignore_ascii_case("onnx"))
                    .unwrap_or(false)
            })
        })
        .unwrap_or(false)
}

fn find_tool(name: &str, bases: &[&PathBuf]) -> Option<PathBuf> {
    let exe_name = if cfg!(target_os = "windows") {
        format!("{name}.exe")
    } else {
        name.to_string()
    };
    for base in bases {
        for rel in [
            "scripts/ffmpeg/bin",
            "ffmpeg/bin",
            "../Open-Swapface/scripts/ffmpeg/bin",
            "../open-swapface/scripts/ffmpeg/bin",
            "../../../Open-Swapface/scripts/ffmpeg/bin",
        ] {
            let p = base.join(rel).join(&exe_name);
            if p.is_file() {
                return Some(p);
            }
        }
    }
    if let Some(paths) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&paths) {
            let p = dir.join(&exe_name);
            if p.is_file() {
                return Some(p);
            }
        }
    }
    None
}
