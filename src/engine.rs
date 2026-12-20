//! Real-time multi-model ONNX Runtime face-swap engine (CUDA / TensorRT / DirectML / CoreML / CPU).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Instant;

use anyhow::{anyhow, Context, Result};
use half::f16;
use ort::environment::Environment;
use ort::ep;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::{Session, SessionInputValue};
use ort::value::{DynValue, Tensor, TensorElementType};

use crate::config::{
    ort_library_name, AppPaths, ColorMatchMode, HwProfile, QualityMode, SwapSettings, TargetMode,
    MASK_FEATHER, SCENE_CUT_MAD_THRESHOLD,
};
use crate::imgproc::{
    align_face, apply_lab_color_match, apply_rct_color_match, blend_crop_into_frame, blur_mask,
    build_ellipse_mask, resize_mask, resize_rgb, AlignTemplate, ImageRgb, MaskF32, SceneCutDetector,
};
use crate::onnx_pb::extract_emap_from_file;
use crate::ssd_cache::{CachedFaceEntry, SsdCache};

#[cfg(windows)]
fn prepare_windows_dlls(runtime_dir: &Path) {
    use std::os::windows::ffi::OsStrExt;
    let wide: Vec<u16> = runtime_dir
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    unsafe {
        let _ = windows_sys::Win32::System::LibraryLoader::AddDllDirectory(wide.as_ptr());
    }
    let current = std::env::var_os("PATH").unwrap_or_default();
    let mut paths: Vec<PathBuf> = std::env::split_paths(&current).collect();
    if !paths.iter().any(|p| p == runtime_dir) {
        paths.insert(0, runtime_dir.to_path_buf());
        if let Ok(joined) = std::env::join_paths(paths) {
            std::env::set_var("PATH", joined);
        }
    }
}

static ORT_ENV: OnceLock<std::result::Result<Environment, String>> = OnceLock::new();

fn ensure_ort_env(runtime_dir: &Path) -> Result<Environment> {
    #[cfg(windows)]
    prepare_windows_dlls(runtime_dir);

    let lib_path = runtime_dir.join(ort_library_name());
    let res = ORT_ENV.get_or_init(|| {
        if !lib_path.is_file() {
            return Err(format!("ONNX Runtime library missing: {}", lib_path.display()));
        }
        let builder = ort::init_from(&lib_path).map_err(|e| e.to_string())?;
        builder
            .with_name("realswap-player")
            .with_telemetry(false)
            .build()
            .map_err(|e| e.to_string())
    });
    match res {
        Ok(env) => Ok(env.clone()),
        Err(e) => Err(anyhow!("{e}")),
    }
}

#[derive(Clone, Debug)]
struct PortMeta {
    name: String,
    elem_type: TensorElementType,
    shape: Vec<i64>,
}

struct OrtModel {
    id: String,
    provider: String,
    session: Session,
    inputs: Vec<PortMeta>,
    emap: Option<Vec<f32>>,
}

fn make_input(
    shape: &[usize],
    data: Vec<f32>,
    elem: TensorElementType,
) -> Result<SessionInputValue<'static>> {
    match elem {
        TensorElementType::Float16 => {
            let f16s: Vec<f16> = data.into_iter().map(f16::from_f32).collect();
            let t = Tensor::from_array((shape.to_vec(), f16s))?;
            Ok(SessionInputValue::from(t))
        }
        _ => {
            let t = Tensor::from_array((shape.to_vec(), data))?;
            Ok(SessionInputValue::from(t))
        }
    }
}

fn extract_f32(val: &DynValue) -> Result<(Vec<usize>, Vec<f32>)> {
    if let Ok((shape, sl)) = val.try_extract_tensor::<f32>() {
        return Ok((shape.iter().map(|&d| d.max(0) as usize).collect(), sl.to_vec()));
    }
    if let Ok((shape, sl)) = val.try_extract_tensor::<f16>() {
        return Ok((
            shape.iter().map(|&d| d.max(0) as usize).collect(),
            sl.iter().map(|v| v.to_f32()).collect(),
        ));
    }
    Err(anyhow!("Unsupported ORT output dtype: {:?}", val.dtype()))
}

fn load_model_session(
    env: &Environment,
    model_id: &str,
    path: &Path,
    profile: HwProfile,
    force_cpu: bool,
    cache: &SsdCache,
) -> Result<OrtModel> {
    let intra = profile.intra_threads();
    let vram_bytes = profile.vram_limit_mb() * 1024 * 1024;

    let build_base = || -> Result<ort::session::builder::SessionBuilder> {
        let builder = Session::builder(env)
            .map_err(|e| anyhow!("{e}"))?
            .with_optimization_level(GraphOptimizationLevel::All)
            .map_err(|e| anyhow!("{e}"))?
            .with_intra_threads(intra)
            .map_err(|e| anyhow!("{e}"))?
            .with_inter_threads(1)
            .map_err(|e| anyhow!("{e}"))?
            .with_intra_op_spinning(false)
            .map_err(|e| anyhow!("{e}"))?
            .with_inter_op_spinning(false)
            .map_err(|e| anyhow!("{e}"))?
            .with_memory_pattern(true)
            .map_err(|e| anyhow!("{e}"))?;
        Ok(builder)
    };

    let try_build = |tag: &str| -> Result<(Session, String)> {
        let mut builder = build_base()?;
        let _graph_cache = cache.ort_graph_path(model_id, tag);

        let provider_label = match tag {
            "cuda" => {
                let cuda_ep = ep::CUDA::default()
                    .with_device_id(0)
                    .with_memory_limit(vram_bytes)
                    .with_arena_extend_strategy(ep::ArenaExtendStrategy::SameAsRequested)
                    .build()
                    .error_on_failure();
                builder = builder
                    .with_execution_providers([cuda_ep])
                    .map_err(|e| anyhow!("{e}"))?;
                "CUDA".to_string()
            }
            "dml" => {
                let dml_ep = ep::DirectML::default()
                    .with_device_id(0)
                    .build()
                    .error_on_failure();
                builder = builder
                    .with_execution_providers([dml_ep])
                    .map_err(|e| anyhow!("{e}"))?;
                "DirectML".to_string()
            }
            "coreml" => {
                let cml_ep = ep::CoreML::default()
                    .with_model_format(ep::coreml::ModelFormat::MLProgram)
                    .with_compute_units(ep::coreml::ComputeUnits::All)
                    .build()
                    .error_on_failure();
                builder = builder
                    .with_execution_providers([cml_ep])
                    .map_err(|e| anyhow!("{e}"))?;
                "CoreML".to_string()
            }
            _ => {
                let cpu_ep = ep::CPU::default().with_arena_allocator(true).build();
                builder = builder
                    .with_execution_providers([cpu_ep])
                    .map_err(|e| anyhow!("{e}"))?;
                "CPU".to_string()
            }
        };

        let sess = builder.commit_from_file(path).map_err(|e| anyhow!("{e}"))?;
        Ok((sess, provider_label))
    };

    let mut order: Vec<&str> = Vec::new();
    if !force_cpu {
        if cfg!(any(target_os = "windows", target_os = "linux")) {
            order.push("cuda");
        }
        if cfg!(target_os = "windows") {
            order.push("dml");
        }
        if cfg!(target_os = "macos") {
            order.push("coreml");
        }
    }
    order.push("cpu");

    let mut last_err = None;
    let mut chosen = None;
    for tag in order {
        match try_build(tag) {
            Ok(pair) => {
                chosen = Some(pair);
                break;
            }
            Err(e) => {
                last_err = Some(e);
            }
        }
    }

    let (session, provider) = chosen
        .ok_or_else(|| last_err.unwrap_or_else(|| anyhow!("Failed to load model {model_id}")))?;

    let inputs: Vec<PortMeta> = session
        .inputs()
        .iter()
        .map(|i| {
            let (elem_type, shape) = match i.dtype() {
                ort::value::ValueType::Tensor { ty, shape, .. } => {
                    (*ty, shape.iter().copied().collect())
                }
                _ => (TensorElementType::Float32, Vec::new()),
            };
            PortMeta {
                name: i.name().to_string(),
                elem_type,
                shape,
            }
        })
        .collect();

    let emap = if model_id.contains("inswapper") {
        extract_emap_from_file(path)
    } else {
        None
    };

    Ok(OrtModel {
        id: model_id.to_string(),
        provider,
        session,
        inputs,
        emap,
    })
}

#[derive(Clone, Debug)]
pub struct DetectedFace {
    pub bbox: [f32; 4],
    pub score: f32,
    pub kps5: [[f32; 2]; 5],
    pub track_id: u64,
}

impl DetectedFace {
    pub fn area(&self) -> f32 {
        (self.bbox[2] - self.bbox[0]).max(0.0) * (self.bbox[3] - self.bbox[1]).max(0.0)
    }
}

#[derive(Clone, Debug)]
pub struct SourceFace {
    pub id: usize,
    pub label: String,
    pub score: f32,
    pub bbox: [i32; 4],
    pub thumb_w: u32,
    pub thumb_h: u32,
    pub thumb_rgb: Vec<u8>,
    pub embedding: Vec<f32>,
    pub source_path: PathBuf,
}

#[inline]
pub fn l2_normalize(v: &[f32]) -> Vec<f32> {
    let norm = v.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
    if norm <= 1e-8 {
        return v.to_vec();
    }
    let inv = (1.0 / norm) as f32;
    v.iter().map(|&x| x * inv).collect()
}

#[inline]
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += (x as f64) * (y as f64);
    }
    dot as f32
}

fn bbox_iou(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let xx1 = a[0].max(b[0]);
    let yy1 = a[1].max(b[1]);
    let xx2 = a[2].min(b[2]);
    let yy2 = a[3].min(b[3]);
    let iw = (xx2 - xx1).max(0.0);
    let ih = (yy2 - yy1).max(0.0);
    let inter = iw * ih;
    if inter <= 0.0 {
        return 0.0;
    }
    let aa = (a[2] - a[0]).max(0.0) * (a[3] - a[1]).max(0.0);
    let ab = (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0);
    inter / (aa + ab - inter).max(1e-6)
}

fn nms(boxes: &[[f32; 4]], scores: &[f32], iou_thresh: f32) -> Vec<usize> {
    let mut order: Vec<usize> = (0..boxes.len()).collect();
    order.sort_by(|&a, &b| scores[b].partial_cmp(&scores[a]).unwrap_or(std::cmp::Ordering::Equal));
    let mut suppressed = vec![false; boxes.len()];
    let mut keep = Vec::new();
    for i in 0..order.len() {
        let idx = order[i];
        if suppressed[idx] {
            continue;
        }
        keep.push(idx);
        for &jdx in &order[i + 1..] {
            if !suppressed[jdx] && bbox_iou(&boxes[idx], &boxes[jdx]) > iou_thresh {
                suppressed[jdx] = true;
            }
        }
    }
    keep
}

struct TrackedState {
    id: u64,
    bbox: [f32; 4],
    kps5: [[f32; 2]; 5],
    missed: usize,
}

struct FaceTracker {
    next_id: u64,
    tracks: Vec<TrackedState>,
}

impl FaceTracker {
    fn new() -> Self {
        Self {
            next_id: 1,
            tracks: Vec::new(),
        }
    }

    fn reset(&mut self) {
        self.tracks.clear();
    }

    fn update(
        &mut self,
        mut dets: Vec<DetectedFace>,
        smoothing: f32,
        iou_thresh: f32,
        max_hold: usize,
    ) -> Vec<DetectedFace> {
        let alpha = (1.0 - smoothing.clamp(0.0, 0.95)).clamp(0.08, 1.0);
        let min_iou = iou_thresh.clamp(0.30, 0.90);
        let mut used = vec![false; self.tracks.len()];
        let mut out = Vec::with_capacity(dets.len());

        for mut d in dets.drain(..) {
            let mut best: Option<(usize, f32)> = None;
            for (ti, t) in self.tracks.iter().enumerate() {
                if used[ti] {
                    continue;
                }
                let iou = bbox_iou(&d.bbox, &t.bbox);
                if iou > min_iou && best.map(|(_, s)| iou > s).unwrap_or(true) {
                    best = Some((ti, iou));
                }
            }
            if let Some((ti, _)) = best {
                used[ti] = true;
                let tr = &mut self.tracks[ti];
                for c in 0..4 {
                    tr.bbox[c] = tr.bbox[c] + (d.bbox[c] - tr.bbox[c]) * alpha;
                }
                for p in 0..5 {
                    tr.kps5[p][0] += (d.kps5[p][0] - tr.kps5[p][0]) * alpha;
                    tr.kps5[p][1] += (d.kps5[p][1] - tr.kps5[p][1]) * alpha;
                }
                tr.missed = 0;
                d.bbox = tr.bbox;
                d.kps5 = tr.kps5;
                d.track_id = tr.id;
                out.push(d);
            } else {
                let id = self.next_id;
                self.next_id += 1;
                d.track_id = id;
                self.tracks.push(TrackedState {
                    id,
                    bbox: d.bbox,
                    kps5: d.kps5,
                    missed: 0,
                });
                used.push(true);
                out.push(d);
            }
        }

        let mut retained = Vec::new();
        for (ti, mut tr) in self.tracks.drain(..).enumerate() {
            if used[ti] {
                retained.push(tr);
            } else if tr.missed < max_hold {
                tr.missed += 1;
                out.push(DetectedFace {
                    bbox: tr.bbox,
                    score: 0.5,
                    kps5: tr.kps5,
                    track_id: tr.id,
                });
                retained.push(tr);
            }
        }
        self.tracks = retained;
        out
    }
}

pub struct SwapEngine {
    paths: AppPaths,
    env: Option<Environment>,
    cache: SsdCache,
    detector: Option<OrtModel>,
    recognizer: Option<OrtModel>,
    swapper: Option<OrtModel>,
    parser: Option<OrtModel>,
    occlusion: Option<OrtModel>,
    restorer: Option<OrtModel>,
    sources: Vec<SourceFace>,
    selected_source: usize,
    tracker: FaceTracker,
    scene_cut: SceneCutDetector,
    cached_faces: Vec<DetectedFace>,
    cached_bisenet: HashMap<u64, MaskF32>,
    cached_xseg: HashMap<u64, MaskF32>,
    ellipse_256: MaskF32,
    ellipse_128: MaskF32,
    step: usize,
    active_provider: String,
    active_profile: HwProfile,
    active_force_cpu: bool,
    pub status_message: String,
}

impl SwapEngine {
    pub fn new(paths: AppPaths) -> Self {
        let cache = SsdCache::new(paths.cache_dir.clone());
        let status_message = if paths.runtime_dir.is_some() && paths.models_dir.is_some() {
            "Ready to initialize GPU".to_string()
        } else if paths.models_dir.is_none() {
            "No ONNX models folder found (set SWAPREAL_MODELS_DIR)".to_string()
        } else {
            "No ONNX Runtime folder found (set SWAPREAL_RUNTIME_DIR)".to_string()
        };

        Self {
            paths,
            env: None,
            cache,
            detector: None,
            recognizer: None,
            swapper: None,
            parser: None,
            occlusion: None,
            restorer: None,
            sources: Vec::new(),
            selected_source: 0,
            tracker: FaceTracker::new(),
            scene_cut: SceneCutDetector::new(SCENE_CUT_MAD_THRESHOLD),
            cached_faces: Vec::new(),
            cached_bisenet: HashMap::new(),
            cached_xseg: HashMap::new(),
            ellipse_256: build_ellipse_mask(256, MASK_FEATHER),
            ellipse_128: build_ellipse_mask(128, MASK_FEATHER),
            step: 0,
            active_provider: "Initializing".to_string(),
            active_profile: HwProfile::Balanced,
            active_force_cpu: false,
            status_message,
        }
    }

    pub fn active_provider(&self) -> &str {
        &self.active_provider
    }

    pub fn loaded_model_names(&self) -> Vec<(String, String)> {
        let mut list = Vec::new();
        for m in [
            &self.detector,
            &self.recognizer,
            &self.swapper,
            &self.parser,
            &self.occlusion,
            &self.restorer,
        ]
        .into_iter()
        .flatten()
        {
            list.push((m.id.clone(), m.provider.clone()));
        }
        list
    }

    pub fn cache_stats(&self) -> crate::ssd_cache::CacheStats {
        self.cache.stats()
    }

    pub fn clear_cache(&mut self) {
        self.cache.clear();
    }

    pub fn sources(&self) -> &[SourceFace] {
        &self.sources
    }

    pub fn selected_source(&self) -> usize {
        self.selected_source
    }

    pub fn select_source(&mut self, idx: usize) {
        if idx < self.sources.len() {
            self.selected_source = idx;
        }
    }

    pub fn remove_source(&mut self, idx: usize) {
        if idx < self.sources.len() {
            self.sources.remove(idx);
            if self.selected_source >= self.sources.len() {
                self.selected_source = self.sources.len().saturating_sub(1);
            }
        }
    }

    pub fn has_source(&self) -> bool {
        !self.sources.is_empty()
    }

    pub fn reset_temporal(&mut self) {
        self.tracker.reset();
        self.scene_cut.reset();
        self.cached_faces.clear();
        self.cached_bisenet.clear();
        self.cached_xseg.clear();
        self.step = 0;
    }

    fn find_model(&self, candidates: &[&str]) -> Option<(String, PathBuf)> {
        let dir = self.paths.models_dir.as_ref()?;
        for &name in candidates {
            let p = dir.join(name);
            if p.is_file() {
                let id = name.trim_end_matches(".onnx").to_string();
                return Some((id, p));
            }
        }
        None
    }

    fn ensure_env(&mut self) -> Result<Environment> {
        if let Some(ref e) = self.env {
            return Ok(e.clone());
        }
        let rt_dir = self
            .paths
            .runtime_dir
            .clone()
            .ok_or_else(|| anyhow!("ONNX Runtime directory not found"))?;
        let env = ensure_ort_env(&rt_dir)?;
        self.env = Some(env.clone());
        Ok(env)
    }

    fn ensure_detector(&mut self, profile: HwProfile, force_cpu: bool) -> Result<()> {
        if self.detector.is_some()
            && self.active_profile == profile
            && self.active_force_cpu == force_cpu
        {
            return Ok(());
        }
        let env = self.ensure_env()?;
        let (id, path) = self
            .find_model(&["scrfd_2.5g.fp16.onnx", "scrfd_2.5g.onnx"])
            .ok_or_else(|| anyhow!("SCRFD face detector model not found"))?;
        let model = load_model_session(&env, &id, &path, profile, force_cpu, &self.cache)?;
        self.active_provider = model.provider.clone();
        self.detector = Some(model);
        Ok(())
    }

    fn ensure_recognizer(&mut self, profile: HwProfile, force_cpu: bool) -> Result<()> {
        if self.recognizer.is_some() {
            return Ok(());
        }
        let env = self.ensure_env()?;
        let (id, path) = self
            .find_model(&["arcface_w600k_r50.fp16.onnx", "arcface_w600k_r50.onnx"])
            .ok_or_else(|| anyhow!("ArcFace recognizer model not found"))?;
        let model = load_model_session(&env, &id, &path, profile, force_cpu, &self.cache)?;
        self.recognizer = Some(model);
        Ok(())
    }

    fn ensure_swapper(&mut self, mode: QualityMode, profile: HwProfile, force_cpu: bool) -> Result<()> {
        let candidates: &[&str] = match mode {
            QualityMode::Classic128 => &["inswapper_128_fp16.onnx"],
            _ => &["hyperswap_1a_256.onnx", "inswapper_128_fp16.onnx"],
        };
        let want_id = self
            .find_model(candidates)
            .map(|(id, _)| id)
            .ok_or_else(|| anyhow!("Swapper ONNX model not found"))?;
        if self.swapper.as_ref().map(|m| m.id.as_str()) == Some(want_id.as_str())
            && self.active_profile == profile
            && self.active_force_cpu == force_cpu
        {
            return Ok(());
        }
        let env = self.ensure_env()?;
        let (id, path) = self
            .find_model(candidates)
            .ok_or_else(|| anyhow!("Swapper ONNX model not found"))?;
        let model = load_model_session(&env, &id, &path, profile, force_cpu, &self.cache)?;
        self.active_provider = model.provider.clone();
        self.swapper = Some(model);
        Ok(())
    }

    fn ensure_parser(&mut self, want: bool, profile: HwProfile, force_cpu: bool) {
        if !want {
            self.parser = None;
            return;
        }
        if self.parser.is_some() {
            return;
        }
        let Ok(env) = self.ensure_env() else { return };
        let Some((id, path)) =
            self.find_model(&["bisenet_resnet_34.fp16.onnx", "bisenet_resnet_34.onnx"])
        else {
            return;
        };
        if let Ok(m) = load_model_session(&env, &id, &path, profile, force_cpu, &self.cache) {
            self.parser = Some(m);
        }
    }

    fn ensure_occlusion(&mut self, want: bool, profile: HwProfile, force_cpu: bool) {
        if !want {
            self.occlusion = None;
            return;
        }
        if self.occlusion.is_some() {
            return;
        }
        let Ok(env) = self.ensure_env() else { return };
        let Some((id, path)) = self.find_model(&["xseg_3.fp16.onnx", "xseg_3.onnx"]) else {
            return;
        };
        if let Ok(m) = load_model_session(&env, &id, &path, profile, force_cpu, &self.cache) {
            self.occlusion = Some(m);
        }
    }

    fn ensure_restorer(&mut self, want: bool, profile: HwProfile, force_cpu: bool) {
        if !want {
            self.restorer = None;
            return;
        }
        if self.restorer.is_some() {
            return;
        }
        let Ok(env) = self.ensure_env() else { return };
        let Some((id, path)) = self.find_model(&["gfpgan_1.4.onnx"]) else {
            return;
        };
        if let Ok(m) = load_model_session(&env, &id, &path, profile, force_cpu, &self.cache) {
            self.restorer = Some(m);
        }
    }

    pub fn warmup(&mut self, settings: &SwapSettings) -> Result<String> {
        self.active_profile = settings.hw_profile;
        self.active_force_cpu = settings.force_cpu;
        self.ensure_detector(settings.hw_profile, settings.force_cpu)?;
        self.ensure_swapper(settings.quality_mode, settings.hw_profile, settings.force_cpu)?;
        self.status_message = format!("READY ({})", self.active_provider);
        Ok(self.active_provider.clone())
    }

    pub fn add_source_image(&mut self, path: &Path, settings: &SwapSettings) -> Result<usize> {
        let base_label = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("Face")
            .to_string();

        // SSD Cache hit for instant (<1 ms) reference face loading!
        if let Some(cached) = self.cache.load_faces(path) {
            let mut added = 0;
            for (i, c) in cached.into_iter().enumerate() {
                let id = self.sources.len();
                let label = if i == 0 {
                    base_label.clone()
                } else {
                    format!("{base_label} #{}", i + 1)
                };
                self.sources.push(SourceFace {
                    id,
                    label,
                    score: c.score,
                    bbox: c.bbox,
                    thumb_w: c.thumb_w,
                    thumb_h: c.thumb_h,
                    thumb_rgb: c.thumb_rgb,
                    embedding: c.embedding,
                    source_path: path.to_path_buf(),
                });
                added += 1;
            }
            if added > 0 {
                self.selected_source = self.sources.len() - added;
                return Ok(added);
            }
        }

        let dyn_img = image::open(path)
            .with_context(|| format!("Failed to open image: {}", path.display()))?;
        let rgb8 = dyn_img.to_rgb8();
        let img = ImageRgb {
            width: rgb8.width() as usize,
            height: rgb8.height() as usize,
            data: rgb8.into_raw(),
        };

        self.ensure_detector(settings.hw_profile, settings.force_cpu)?;
        self.ensure_recognizer(settings.hw_profile, settings.force_cpu)?;

        let dets = self.detect_faces(&img, 0.38)?;
        if dets.is_empty() {
            return Err(anyhow!("No face detected in {}", path.display()));
        }

        let mut cache_entries = Vec::with_capacity(dets.len());
        let first_idx = self.sources.len();
        for (i, f) in dets.iter().enumerate() {
            let (aligned, _) = align_face(&img, &f.kps5, 112, AlignTemplate::Arcface)
                .ok_or_else(|| anyhow!("Failed to align source face"))?;
            let emb = self.extract_embedding(&aligned)?;
            let thumb = img.crop_thumb(f.bbox, 64);
            let bbox = [
                f.bbox[0] as i32,
                f.bbox[1] as i32,
                f.bbox[2] as i32,
                f.bbox[3] as i32,
            ];
            let label = if i == 0 {
                base_label.clone()
            } else {
                format!("{base_label} #{}", i + 1)
            };
            cache_entries.push(CachedFaceEntry {
                score: f.score,
                bbox,
                thumb_w: thumb.width as u32,
                thumb_h: thumb.height as u32,
                thumb_rgb: thumb.data.clone(),
                embedding: emb.clone(),
            });
            self.sources.push(SourceFace {
                id: first_idx + i,
                label,
                score: f.score,
                bbox,
                thumb_w: thumb.width as u32,
                thumb_h: thumb.height as u32,
                thumb_rgb: thumb.data,
                embedding: emb,
                source_path: path.to_path_buf(),
            });
        }

        // Persist to SSD cache & free recognizer VRAM right away
        self.cache.save_faces(path, &cache_entries);
        self.recognizer = None;
        self.selected_source = first_idx;
        Ok(dets.len())
    }

    fn detect_faces(&mut self, img: &ImageRgb, score_thresh: f32) -> Result<Vec<DetectedFace>> {
        let det = self
            .detector
            .as_mut()
            .ok_or_else(|| anyhow!("Detector not loaded"))?;
        let inp = det.inputs.first().ok_or_else(|| anyhow!("Detector missing input"))?.clone();
        let (in_h, in_w) = if inp.shape.len() == 4 && inp.shape[2] > 0 && inp.shape[3] > 0 {
            (inp.shape[2] as usize, inp.shape[3] as usize)
        } else {
            (640, 640)
        };

        let scale = (in_w as f32 / img.width as f32).min(in_h as f32 / img.height as f32);
        let new_w = ((img.width as f32 * scale).round() as usize).max(1).min(in_w);
        let new_h = ((img.height as f32 * scale).round() as usize).max(1).min(in_h);
        let resized = resize_rgb(img, new_w, new_h);

        let plane = in_h * in_w;
        let mut nchw = vec![-127.5f32 / 128.0; 3 * plane];
        let (c0, rest) = nchw.split_at_mut(plane);
        let (c1, c2) = rest.split_at_mut(plane);
        let inv = 1.0f32 / 128.0;
        let bias = -127.5f32 / 128.0;
        for y in 0..new_h {
            let src_row = &resized.data[y * new_w * 3..(y + 1) * new_w * 3];
            let dst_off = y * in_w;
            for x in 0..new_w {
                let s = x * 3;
                c0[dst_off + x] = src_row[s] as f32 * inv + bias;
                c1[dst_off + x] = src_row[s + 1] as f32 * inv + bias;
                c2[dst_off + x] = src_row[s + 2] as f32 * inv + bias;
            }
        }

        let val = make_input(&[1, 3, in_h, in_w], nchw, inp.elem_type)?;
        let outputs = det.session.run(vec![(inp.name, val)])?;
        let mut decoded = Vec::with_capacity(outputs.len());
        for i in 0..outputs.len() {
            decoded.push(extract_f32(&outputs[i])?);
        }

        let fmc = if matches!(decoded.len(), 6 | 9) { 3 } else { 5 };
        let strides: &[usize] = if fmc == 3 {
            &[8, 16, 32]
        } else {
            &[8, 16, 32, 64, 128]
        };
        let has_kps = decoded.len() >= fmc * 3;

        let mut boxes = Vec::new();
        let mut scores = Vec::new();
        let mut kpss = Vec::new();

        for (idx, &stride) in strides.iter().enumerate() {
            if idx + fmc >= decoded.len() {
                break;
            }
            let s_data = &decoded[idx].1;
            let b_data = &decoded[idx + fmc].1;
            let k_data = if has_kps { Some(&decoded[idx + fmc * 2].1) } else { None };
            let fh = (in_h / stride).max(1);
            let fw = (in_w / stride).max(1);
            let na = (s_data.len() / (fh * fw).max(1)).max(1);
            let sf = stride as f32;

            for y in 0..fh {
                let cy = y as f32 * sf;
                for x in 0..fw {
                    let cx = x as f32 * sf;
                    for a in 0..na {
                        let a_idx = (y * fw + x) * na + a;
                        if a_idx >= s_data.len() {
                            break;
                        }
                        let sc = s_data[a_idx];
                        if sc < score_thresh {
                            continue;
                        }
                        let bo = a_idx * 4;
                        if bo + 4 > b_data.len() {
                            continue;
                        }
                        let x1 = (cx - b_data[bo] * sf) / scale;
                        let y1 = (cy - b_data[bo + 1] * sf) / scale;
                        let x2 = (cx + b_data[bo + 2] * sf) / scale;
                        let y2 = (cy + b_data[bo + 3] * sf) / scale;
                        if x2 <= x1 + 4.0 || y2 <= y1 + 4.0 {
                            continue;
                        }
                        let mut kps5 = [[0.0f32; 2]; 5];
                        if let Some(kd) = k_data {
                            let ko = a_idx * 10;
                            if ko + 10 <= kd.len() {
                                for k in 0..5 {
                                    kps5[k] = [
                                        (cx + kd[ko + k * 2] * sf) / scale,
                                        (cy + kd[ko + k * 2 + 1] * sf) / scale,
                                    ];
                                }
                            }
                        } else {
                            let w = x2 - x1;
                            let h = y2 - y1;
                            kps5 = [
                                [x1 + 0.34 * w, y1 + 0.38 * h],
                                [x1 + 0.66 * w, y1 + 0.38 * h],
                                [x1 + 0.50 * w, y1 + 0.58 * h],
                                [x1 + 0.36 * w, y1 + 0.78 * h],
                                [x1 + 0.64 * w, y1 + 0.78 * h],
                            ];
                        }
                        boxes.push([
                            x1.clamp(0.0, img.width as f32),
                            y1.clamp(0.0, img.height as f32),
                            x2.clamp(0.0, img.width as f32),
                            y2.clamp(0.0, img.height as f32),
                        ]);
                        scores.push(sc);
                        kpss.push(kps5);
                    }
                }
            }
        }

        let keep = nms(&boxes, &scores, 0.40);
        let mut faces: Vec<DetectedFace> = keep
            .into_iter()
            .take(12)
            .map(|i| DetectedFace {
                bbox: boxes[i],
                score: scores[i],
                kps5: kpss[i],
                track_id: 0,
            })
            .collect();
        faces.sort_by(|a, b| b.area().partial_cmp(&a.area()).unwrap_or(std::cmp::Ordering::Equal));
        Ok(faces)
    }

    fn extract_embedding(&mut self, aligned_112: &ImageRgb) -> Result<Vec<f32>> {
        let rec = self
            .recognizer
            .as_mut()
            .ok_or_else(|| anyhow!("Recognizer not loaded"))?;
        let inp = rec.inputs[0].clone();
        let size = 112usize;
        let plane = size * size;
        let mut nchw = vec![0.0f32; 3 * plane];
        let (c0, rest) = nchw.split_at_mut(plane);
        let (c1, c2) = rest.split_at_mut(plane);
        let inv = 1.0f32 / 127.5;
        for (i, px) in aligned_112.data.chunks_exact(3).enumerate() {
            c0[i] = px[0] as f32 * inv - 1.0;
            c1[i] = px[1] as f32 * inv - 1.0;
            c2[i] = px[2] as f32 * inv - 1.0;
        }
        let val = make_input(&[1, 3, size, size], nchw, inp.elem_type)?;
        let outputs = rec.session.run(vec![(inp.name, val)])?;
        let (_, emb) = extract_f32(&outputs[0])?;
        Ok(l2_normalize(&emb))
    }

    fn run_swapper(&mut self, crop: &ImageRgb, source_emb: &[f32]) -> Result<(ImageRgb, Option<MaskF32>)> {
        let sw = self
            .swapper
            .as_mut()
            .ok_or_else(|| anyhow!("Swapper not loaded"))?;
        let is_hyperswap = sw.id.contains("hyperswap");
        let size = if is_hyperswap { 256usize } else { 128usize };
        let resized = if crop.width == size && crop.height == size {
            crop.clone()
        } else {
            resize_rgb(crop, size, size)
        };

        // Identify image & embedding input ports
        let mut img_port = sw.inputs[0].clone();
        let mut emb_port = sw.inputs.get(1).cloned().unwrap_or_else(|| sw.inputs[0].clone());
        for p in &sw.inputs {
            if p.shape.len() == 4 {
                img_port = p.clone();
            } else if p.shape.len() == 2 {
                emb_port = p.clone();
            }
        }

        let plane = size * size;
        let mut img_chw = vec![0.0f32; 3 * plane];
        let (c0, rest) = img_chw.split_at_mut(plane);
        let (c1, c2) = rest.split_at_mut(plane);
        if is_hyperswap {
            let inv = 1.0f32 / 127.5;
            for (i, px) in resized.data.chunks_exact(3).enumerate() {
                c0[i] = px[0] as f32 * inv - 1.0;
                c1[i] = px[1] as f32 * inv - 1.0;
                c2[i] = px[2] as f32 * inv - 1.0;
            }
        } else {
            let inv = 1.0f32 / 255.0;
            for (i, px) in resized.data.chunks_exact(3).enumerate() {
                c0[i] = px[0] as f32 * inv;
                c1[i] = px[1] as f32 * inv;
                c2[i] = px[2] as f32 * inv;
            }
        }

        let mut emb = l2_normalize(source_emb);
        if let Some(ref emap) = sw.emap {
            if emb.len() == 512 && emap.len() == 512 * 512 {
                let mut proj = vec![0.0f32; 512];
                for c in 0..512 {
                    let mut acc = 0.0f64;
                    for r in 0..512 {
                        acc += emb[r] as f64 * emap[r * 512 + c] as f64;
                    }
                    proj[c] = acc as f32;
                }
                emb = l2_normalize(&proj);
            }
        }

        let feeds = vec![
            (img_port.name, make_input(&[1, 3, size, size], img_chw, img_port.elem_type)?),
            (emb_port.name, make_input(&[1, 512], emb, emb_port.elem_type)?),
        ];
        let outputs = sw.session.run(feeds)?;
        let (_, pred) = extract_f32(&outputs[0])?;

        let mut data = vec![0u8; plane * 3];
        if pred.len() >= 3 * plane {
            let p0 = &pred[0..plane];
            let p1 = &pred[plane..2 * plane];
            let p2 = &pred[2 * plane..3 * plane];
            let neg1 = is_hyperswap || p0.iter().take(64).any(|&v| v < -0.1);
            for i in 0..plane {
                let (mut r, mut g, mut b) = (p0[i], p1[i], p2[i]);
                if neg1 {
                    r = (r + 1.0) * 0.5;
                    g = (g + 1.0) * 0.5;
                    b = (b + 1.0) * 0.5;
                }
                let o = i * 3;
                data[o] = (r * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                data[o + 1] = (g * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                data[o + 2] = (b * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
            }
        }

        let learned_mask = if outputs.len() >= 2 {
            let (ms, md) = extract_f32(&outputs[1])?;
            if ms.len() >= 3 {
                let (mh, mw) = (ms[ms.len() - 2], ms[ms.len() - 1]);
                if mh > 0 && mw > 0 && md.len() >= mh * mw {
                    let mut m: Vec<f32> = md[..mh * mw].iter().map(|&v| v.clamp(0.0, 1.0)).collect();
                    let mean: f32 = m.iter().sum::<f32>() / m.len().max(1) as f32;
                    if mean > 0.12 && mean < 0.98 {
                        if mh != size || mw != size {
                            return Ok((
                                ImageRgb { width: size, height: size, data },
                                Some(resize_mask(&MaskF32 { width: mw, height: mh, data: m }, size, size)),
                            ));
                        }
                        for v in &mut m {
                            *v = (*v).clamp(0.0, 1.0);
                        }
                        return Ok((
                            ImageRgb { width: size, height: size, data },
                            Some(MaskF32 { width: mw, height: mh, data: m }),
                        ));
                    }
                }
            }
            None
        } else {
            None
        };

        Ok((ImageRgb { width: size, height: size, data }, learned_mask))
    }

    fn run_bisenet_mask(&mut self, crop: &ImageRgb, out_size: usize) -> Option<MaskF32> {
        let p = self.parser.as_mut()?;
        let inp = p.inputs.first()?.clone();
        let sz = 512usize;
        let resized = resize_rgb(crop, sz, sz);
        let plane = sz * sz;
        let mut nchw = vec![0.0f32; 3 * plane];
        let (c0, rest) = nchw.split_at_mut(plane);
        let (c1, c2) = rest.split_at_mut(plane);
        let mean = [0.485f32, 0.456, 0.406];
        let std = [0.229f32, 0.224, 0.225];
        for (i, px) in resized.data.chunks_exact(3).enumerate() {
            c0[i] = (px[0] as f32 / 255.0 - mean[0]) / std[0];
            c1[i] = (px[1] as f32 / 255.0 - mean[1]) / std[1];
            c2[i] = (px[2] as f32 / 255.0 - mean[2]) / std[2];
        }
        let val = make_input(&[1, 3, sz, sz], nchw, inp.elem_type).ok()?;
        let outs = p.session.run(vec![(inp.name, val)]).ok()?;
        let (shape, data) = extract_f32(&outs[0]).ok()?;
        if shape.len() != 4 || shape[1] < 14 {
            return None;
        }
        let (ch, h, w) = (shape[1], shape[2], shape[3]);
        let hw = h * w;
        let mut mask = vec![0.0f32; hw];
        for i in 0..hw {
            let mut best_c = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for c in 0..ch {
                let v = data[c * hw + i];
                if v > best_v {
                    best_v = v;
                    best_c = c;
                }
            }
            // Skin(1), eyebrows(2,3), eyes(4,5), nose(10), mouth(11,12,13)
            if matches!(best_c, 1 | 2 | 3 | 4 | 5 | 10 | 11 | 12 | 13) {
                mask[i] = 1.0;
            }
        }
        let raw = MaskF32 { width: w, height: h, data: mask };
        let soft = blur_mask(&raw, 6);
        Some(resize_mask(&soft, out_size, out_size))
    }

    fn run_xseg_mask(&mut self, crop: &ImageRgb, out_size: usize) -> Option<MaskF32> {
        let occ = self.occlusion.as_mut()?;
        let inp = occ.inputs.first()?.clone();
        let is_nhwc = inp.shape.len() == 4 && inp.shape[3] == 3;
        let sz = 256usize;
        let resized = resize_rgb(crop, sz, sz);
        let plane = sz * sz;
        let inv = 1.0f32 / 255.0;
        let (shape, tensor) = if is_nhwc {
            let mut nhwc = Vec::with_capacity(plane * 3);
            for px in resized.data.chunks_exact(3) {
                // XSeg expects BGR [0, 1]
                nhwc.push(px[2] as f32 * inv);
                nhwc.push(px[1] as f32 * inv);
                nhwc.push(px[0] as f32 * inv);
            }
            (vec![1, sz, sz, 3], nhwc)
        } else {
            let mut nchw = vec![0.0f32; 3 * plane];
            let (c0, rest) = nchw.split_at_mut(plane);
            let (c1, c2) = rest.split_at_mut(plane);
            for (i, px) in resized.data.chunks_exact(3).enumerate() {
                c0[i] = px[2] as f32 * inv;
                c1[i] = px[1] as f32 * inv;
                c2[i] = px[0] as f32 * inv;
            }
            (vec![1, 3, sz, sz], nchw)
        };
        let val = make_input(&shape, tensor, inp.elem_type).ok()?;
        let outs = occ.session.run(vec![(inp.name, val)]).ok()?;
        let (os, od) = extract_f32(&outs[0]).ok()?;
        let (oh, ow) = if os.len() == 4 {
            if os[3] == 1 { (os[1], os[2]) } else { (os[2], os[3]) }
        } else {
            return None;
        };
        if oh == 0 || ow == 0 || od.len() < oh * ow {
            return None;
        }
        let m: Vec<f32> = od[..oh * ow].iter().map(|&v| v.clamp(0.0, 1.0)).collect();
        let soft = blur_mask(&MaskF32 { width: ow, height: oh, data: m }, 3);
        Some(resize_mask(&soft, out_size, out_size))
    }

    fn run_restorer(&mut self, crop: &ImageRgb, strength: f32) -> ImageRgb {
        let Some(rest) = self.restorer.as_mut() else {
            return crop.clone();
        };
        let Ok(inp) = rest.inputs.first().cloned().ok_or(()) else {
            return crop.clone();
        };
        let sz = 512usize;
        let resized = resize_rgb(crop, sz, sz);
        let plane = sz * sz;
        let mut nchw = vec![0.0f32; 3 * plane];
        let (c0, rest_s) = nchw.split_at_mut(plane);
        let (c1, c2) = rest_s.split_at_mut(plane);
        let inv = 1.0f32 / 127.5;
        for (i, px) in resized.data.chunks_exact(3).enumerate() {
            c0[i] = px[0] as f32 * inv - 1.0;
            c1[i] = px[1] as f32 * inv - 1.0;
            c2[i] = px[2] as f32 * inv - 1.0;
        }
        let Ok(val) = make_input(&[1, 3, sz, sz], nchw, inp.elem_type) else {
            return crop.clone();
        };
        let Ok(outs) = rest.session.run(vec![(inp.name, val)]) else {
            return crop.clone();
        };
        let Ok((_, od)) = extract_f32(&outs[0]) else {
            return crop.clone();
        };
        if od.len() < 3 * plane {
            return crop.clone();
        }
        let mut restored = vec![0u8; 3 * plane];
        let (p0, p1, p2) = (&od[0..plane], &od[plane..2 * plane], &od[2 * plane..3 * plane]);
        for i in 0..plane {
            let o = i * 3;
            restored[o] = ((p0[i] + 1.0) * 127.5).clamp(0.0, 255.0) as u8;
            restored[o + 1] = ((p1[i] + 1.0) * 127.5).clamp(0.0, 255.0) as u8;
            restored[o + 2] = ((p2[i] + 1.0) * 127.5).clamp(0.0, 255.0) as u8;
        }
        let back = resize_rgb(&ImageRgb { width: sz, height: sz, data: restored }, crop.width, crop.height);
        let k = strength.clamp(0.0, 1.0);
        let mut blended = crop.clone();
        for (d, &r) in blended.data.iter_mut().zip(back.data.iter()) {
            *d = (*d as f32 * (1.0 - k) + r as f32 * k + 0.5).clamp(0.0, 255.0) as u8;
        }
        blended
    }

    /// Process a single RGB24 video frame. Returns `(output_rgb, faces_swapped, infer_ms, provider)`.
    pub fn process_frame(
        &mut self,
        frame: &ImageRgb,
        cfg: &SwapSettings,
        force_detect: bool,
    ) -> (ImageRgb, usize, f32, String) {
        let t0 = Instant::now();
        let mut work = if cfg.mirror {
            frame.flip_horizontal()
        } else {
            frame.clone()
        };

        if !cfg.enabled || self.sources.is_empty() || cfg.swap_strength <= 0.001 {
            return (
                work,
                0,
                t0.elapsed().as_secs_f32() * 1000.0,
                self.active_provider.clone(),
            );
        }

        if self.scene_cut.is_cut(&work) || force_detect {
            self.reset_temporal();
        }

        let profile_changed =
            self.active_profile != cfg.hw_profile || self.active_force_cpu != cfg.force_cpu;
        if profile_changed {
            self.active_profile = cfg.hw_profile;
            self.active_force_cpu = cfg.force_cpu;
            self.detector = None;
            self.swapper = None;
            self.parser = None;
            self.occlusion = None;
            self.restorer = None;
        }

        if self.ensure_detector(cfg.hw_profile, cfg.force_cpu).is_err()
            || self.ensure_swapper(cfg.quality_mode, cfg.hw_profile, cfg.force_cpu).is_err()
        {
            return (
                work,
                0,
                t0.elapsed().as_secs_f32() * 1000.0,
                self.active_provider.clone(),
            );
        }

        let want_bisenet = matches!(cfg.quality_mode, QualityMode::Balanced | QualityMode::Hq);
        let want_xseg = matches!(cfg.quality_mode, QualityMode::Hq | QualityMode::Classic128);
        self.ensure_parser(want_bisenet, cfg.hw_profile, cfg.force_cpu);
        self.ensure_occlusion(want_xseg, cfg.hw_profile, cfg.force_cpu);
        self.ensure_restorer(cfg.restore_enabled, cfg.hw_profile, cfg.force_cpu);

        let cadence = cfg.detect_every_n.max(1);
        let det_thresh = cfg.face_thresh.clamp(
            crate::config::FACE_DETECTION_MIN,
            crate::config::FACE_DETECTION_MAX,
        );
        let trk_thresh = cfg.tracking_threshold.clamp(
            crate::config::FACE_TRACKING_MIN,
            crate::config::FACE_TRACKING_MAX,
        );
        if self.step % cadence == 0 || self.cached_faces.is_empty() {
            if let Ok(raw_faces) = self.detect_faces(&work, det_thresh) {
                self.cached_faces = self.tracker.update(raw_faces, cfg.tracking_smoothing, trk_thresh, 2);
            }
        }

        let faces_to_swap: Vec<DetectedFace> = match cfg.target_mode {
            TargetMode::Largest => self.cached_faces.iter().take(1).cloned().collect(),
            TargetMode::All | TargetMode::AutoMap => self.cached_faces.clone(),
        };

        let crop_size = if cfg.quality_mode == QualityMode::Classic128 {
            128usize
        } else {
            256usize
        };
        let refresh_bise = self.step == 0 || (self.step % 4) == 1;
        let refresh_xseg = self.step == 0 || (self.step % 4) == (if want_bisenet { 3 } else { 1 });

        let mut swapped_count = 0usize;
        for (fi, face) in faces_to_swap.iter().enumerate() {
            let src_idx = match cfg.target_mode {
                TargetMode::AutoMap if !self.sources.is_empty() => fi % self.sources.len(),
                _ => self.selected_source.min(self.sources.len().saturating_sub(1)),
            };
            let emb = self.sources[src_idx].embedding.clone();

            let Some((aligned_crop, fwd_m)) =
                align_face(&work, &face.kps5, crop_size, AlignTemplate::Arcface)
            else {
                continue;
            };

            let Ok((mut swapped_crop, learned_mask)) = self.run_swapper(&aligned_crop, &emb) else {
                continue;
            };

            // Build fused mask with staggered BiSeNet/XSeg refresh so heavy models never stack on same frame
            let mut mask = if crop_size == 128 {
                self.ellipse_128.clone()
            } else {
                self.ellipse_256.clone()
            };

            if want_bisenet {
                if refresh_bise || !self.cached_bisenet.contains_key(&face.track_id) {
                    if let Some(bm) = self.run_bisenet_mask(&aligned_crop, crop_size) {
                        self.cached_bisenet.insert(face.track_id, bm);
                    }
                }
                if let Some(bm) = self.cached_bisenet.get(&face.track_id) {
                    for (m, &b) in mask.data.iter_mut().zip(bm.data.iter()) {
                        *m *= b;
                    }
                }
            }

            if want_xseg {
                if refresh_xseg || !self.cached_xseg.contains_key(&face.track_id) {
                    if let Some(xm) = self.run_xseg_mask(&aligned_crop, crop_size) {
                        self.cached_xseg.insert(face.track_id, xm);
                    }
                }
                if let Some(xm) = self.cached_xseg.get(&face.track_id) {
                    for (m, &x) in mask.data.iter_mut().zip(xm.data.iter()) {
                        *m *= x;
                    }
                }
            }

            if let Some(lm) = learned_mask {
                for (m, &l) in mask.data.iter_mut().zip(lm.data.iter()) {
                    *m = (*m).min(0.35 + 0.65 * l);
                }
            }

            match cfg.color_mode {
                ColorMatchMode::None => {}
                ColorMatchMode::Rct => apply_rct_color_match(&mut swapped_crop, &aligned_crop, &mask, 0.85),
                ColorMatchMode::Lab => apply_lab_color_match(&mut swapped_crop, &aligned_crop, &mask, 0.85, false),
                ColorMatchMode::SpatialLab => apply_lab_color_match(&mut swapped_crop, &aligned_crop, &mask, 0.90, true),
            }

            if cfg.restore_enabled && cfg.sr_morph > 0.01 {
                let morph = cfg.sr_morph.clamp(crate::config::SR_MORPH_MIN, crate::config::SR_MORPH_MAX);
                swapped_crop = self.run_restorer(&swapped_crop, morph);
            }

            blend_crop_into_frame(&mut work, &swapped_crop, &mask, &fwd_m, cfg.swap_strength);
            swapped_count += 1;
        }

        self.step = self.step.wrapping_add(1);
        (
            work,
            swapped_count,
            t0.elapsed().as_secs_f32() * 1000.0,
            self.active_provider.clone(),
        )
    }
}
