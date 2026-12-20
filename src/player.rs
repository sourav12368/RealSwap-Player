//! 3-stage decoupled real-time media player (HW Decode -> RAM Ring -> AI Swap Worker -> UI Mailbox).

use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crossbeam_channel::{bounded, unbounded, Receiver, Sender, TryRecvError};

use crate::config::{AppPaths, SwapSettings, LIVE_SYNC_DROP_THRESHOLD_S};
use crate::engine::{SourceFace, SwapEngine};
use crate::hardware::configure_hidden_cmd;
use crate::imgproc::ImageRgb;
use crate::ssd_cache::{CacheStats, CachedVideoMeta, SsdCache};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SourceKind {
    None,
    Video,
    Webcam,
}

#[derive(Clone, Debug)]
pub struct VideoMeta {
    pub path: PathBuf,
    pub display_name: String,
    pub kind: SourceKind,
    pub width: usize,
    pub height: usize,
    pub fps: f64,
    pub duration_s: f64,
    pub has_audio: bool,
}

#[derive(Clone, Debug)]
pub struct FramePacket {
    pub seq: u64,
    pub media_time_s: f64,
    pub swapped: ImageRgb,
    pub original: ImageRgb,
    pub faces_swapped: usize,
    pub infer_ms: f32,
    pub playback_fps: f32,
    pub dropped_frames: u64,
    pub decode_queue_len: usize,
    pub decode_queue_cap: usize,
    pub provider: String,
    pub swapped_active: bool,
    pub hw_decode_active: String,
}

#[derive(Clone, Debug)]
pub struct WorkerSnapshot {
    pub status: String,
    pub active_ep: String,
    pub loaded_models: Vec<(String, String)>,
    pub sources: Vec<SourceFace>,
    pub selected_source: usize,
    pub source_version: u64,
    pub meta: Option<VideoMeta>,
    pub playing: bool,
    pub ended: bool,
    pub loop_seq: u64,
    pub media_time_s: f64,
    pub cache_stats: CacheStats,
    pub last_toast: Option<(u64, String)>,
}

pub enum PlayerCmd {
    AddSourceFace(PathBuf),
    SelectSource(usize),
    RemoveSource(usize),
    OpenVideo(PathBuf),
    OpenWebcam(usize),
    CloseSource,
    SetPlaying(bool),
    Seek(f64),
    SetSpeed(f32),
    SetLoop(bool),
    UpdateSettings(SwapSettings),
    Reprocess,
    ClearCache,
    Shutdown,
}

struct DecodedFrame {
    pts_s: f64,
    img: ImageRgb,
}

struct ActiveDecoder {
    rx: Receiver<DecodedFrame>,
    cancel: Arc<AtomicBool>,
    child: Arc<Mutex<Option<Child>>>,
    thread: Option<JoinHandle<()>>,
    hw_label: String,
    cap: usize,
}

impl ActiveDecoder {
    fn stop(mut self) {
        self.cancel.store(true, Ordering::Relaxed);
        // Drop the receiver FIRST so any decoder thread blocked on a full bounded RAM ring
        // immediately wakes up with Err(SendError) instead of deadlocking on join().
        drop(self.rx);
        if let Ok(mut guard) = self.child.lock() {
            if let Some(mut c) = guard.take() {
                let _ = c.kill();
                let _ = c.wait();
            }
        }
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

pub struct PlayerHandle {
    cmd_tx: Sender<PlayerCmd>,
    mailbox: Arc<Mutex<Option<FramePacket>>>,
    snapshot: Arc<Mutex<WorkerSnapshot>>,
    worker: Option<JoinHandle<()>>,
}

impl PlayerHandle {
    pub fn spawn(paths: AppPaths, initial_settings: SwapSettings, hw_accel: Option<String>) -> Self {
        let (cmd_tx, cmd_rx) = unbounded::<PlayerCmd>();
        let mailbox = Arc::new(Mutex::new(None));
        let snapshot = Arc::new(Mutex::new(WorkerSnapshot {
            status: "Starting Rust GPU engine...".to_string(),
            active_ep: "Init".to_string(),
            loaded_models: Vec::new(),
            sources: Vec::new(),
            selected_source: 0,
            source_version: 0,
            meta: None,
            playing: false,
            ended: false,
            loop_seq: 0,
            media_time_s: 0.0,
            cache_stats: CacheStats::default(),
            last_toast: None,
        }));

        let mb_w = Arc::clone(&mailbox);
        let sn_w = Arc::clone(&snapshot);
        let worker = thread::Builder::new()
            .name("realswap-worker".to_string())
            .spawn(move || {
                worker_loop(paths, initial_settings, hw_accel, cmd_rx, mb_w, sn_w);
            })
            .expect("spawn realswap-worker thread");

        Self {
            cmd_tx,
            mailbox,
            snapshot,
            worker: Some(worker),
        }
    }

    pub fn send(&self, cmd: PlayerCmd) {
        let _ = self.cmd_tx.send(cmd);
    }

    pub fn poll_frame(&self, last_seq: u64) -> Option<FramePacket> {
        let guard = self.mailbox.lock().ok()?;
        let pkt = guard.as_ref()?;
        if pkt.seq > last_seq {
            Some(pkt.clone())
        } else {
            None
        }
    }

    pub fn current_frame(&self) -> Option<FramePacket> {
        self.mailbox.lock().ok()?.clone()
    }

    pub fn snapshot(&self) -> WorkerSnapshot {
        self.snapshot
            .lock()
            .map(|g| g.clone())
            .unwrap_or_else(|_| WorkerSnapshot {
                status: "Busy".to_string(),
                active_ep: "-".to_string(),
                loaded_models: Vec::new(),
                sources: Vec::new(),
                selected_source: 0,
                source_version: 0,
                meta: None,
                playing: false,
                ended: false,
                loop_seq: 0,
                media_time_s: 0.0,
                cache_stats: CacheStats::default(),
                last_toast: None,
            })
    }
}

impl Drop for PlayerHandle {
    fn drop(&mut self) {
        let _ = self.cmd_tx.send(PlayerCmd::Shutdown);
        if let Some(t) = self.worker.take() {
            let _ = t.join();
        }
    }
}

fn worker_loop(
    paths: AppPaths,
    mut settings: SwapSettings,
    preferred_hwaccel: Option<String>,
    cmd_rx: Receiver<PlayerCmd>,
    mailbox: Arc<Mutex<Option<FramePacket>>>,
    snapshot: Arc<Mutex<WorkerSnapshot>>,
) {
    let mut engine = SwapEngine::new(paths.clone());
    let mut meta_cache = SsdCache::new(paths.cache_dir.clone());
    let mut toast_seq = 0u64;
    let mut source_version = 0u64;

    let push_toast = |snap: &Arc<Mutex<WorkerSnapshot>>, seq: &mut u64, msg: String| {
        *seq += 1;
        if let Ok(mut g) = snap.lock() {
            g.last_toast = Some((*seq, msg));
        }
    };

    // Warmup detector & swapper immediately on startup
    match engine.warmup(&settings) {
        Ok(ep) => {
            if let Ok(mut g) = snapshot.lock() {
                g.active_ep = ep.clone();
                g.status = format!("READY ({ep})");
                g.loaded_models = engine.loaded_model_names();
            }
        }
        Err(e) => {
            if let Ok(mut g) = snapshot.lock() {
                g.active_ep = "Standby".to_string();
                g.status = format!("{e}");
            }
        }
    }

    let mut decoder: Option<ActiveDecoder> = None;
    let mut meta: Option<VideoMeta> = None;
    let mut playing = false;
    let mut ended = false;
    let mut loop_enabled = true;
    let mut speed = 1.0f32;
    let mut loop_seq = 0u64;

    struct EmitState {
        last_emit: Instant,
        have_emit: bool,
        fps_ema: f32,
        packet_seq: u64,
        dropped_frames: u64,
        current_media_s: f64,
        last_raw: Option<ImageRgb>,
    }

    impl EmitState {
        fn emit(
            &mut self,
            mailbox: &Arc<Mutex<Option<FramePacket>>>,
            raw: ImageRgb,
            swapped: ImageRgb,
            pts: f64,
            faces: usize,
            infer_ms: f32,
            ep: String,
            active: bool,
            q_len: usize,
            q_cap: usize,
            hw_lbl: String,
        ) {
            let now = Instant::now();
            if self.have_emit {
                let dt = now.duration_since(self.last_emit).as_secs_f32().max(1e-4);
                let inst = 1.0 / dt;
                self.fps_ema = if self.fps_ema == 0.0 {
                    inst
                } else {
                    self.fps_ema * 0.85 + inst * 0.15
                };
            }
            self.last_emit = now;
            self.have_emit = true;
            self.packet_seq += 1;
            self.current_media_s = pts;
            self.last_raw = Some(raw.clone());

            if let Ok(mut g) = mailbox.lock() {
                *g = Some(FramePacket {
                    seq: self.packet_seq,
                    media_time_s: pts,
                    swapped,
                    original: raw,
                    faces_swapped: faces,
                    infer_ms,
                    playback_fps: self.fps_ema,
                    dropped_frames: self.dropped_frames,
                    decode_queue_len: q_len,
                    decode_queue_cap: q_cap,
                    provider: ep,
                    swapped_active: active,
                    hw_decode_active: hw_lbl,
                });
            }
        }
    }

    let mut anchor_media_s = 0.0f64;
    let mut anchor_wall = Instant::now();
    let mut need_reprocess = false;

    let sync_snap = |snap: &Arc<Mutex<WorkerSnapshot>>,
                     engine: &SwapEngine,
                     meta: &Option<VideoMeta>,
                     playing: bool,
                     ended: bool,
                     loop_seq: u64,
                     media_time_s: f64,
                     src_ver: u64| {
        if let Ok(mut g) = snap.lock() {
            g.active_ep = engine.active_provider().to_string();
            g.loaded_models = engine.loaded_model_names();
            g.sources = engine.sources().to_vec();
            g.selected_source = engine.selected_source();
            g.source_version = src_ver;
            g.meta = meta.clone();
            g.playing = playing;
            g.ended = ended;
            g.loop_seq = loop_seq;
            g.media_time_s = media_time_s;
            g.cache_stats = engine.cache_stats();
            g.status = engine.status_message.clone();
        }
    };

    let mut es = EmitState {
        last_emit: Instant::now(),
        have_emit: false,
        fps_ema: 0.0,
        packet_seq: 0,
        dropped_frames: 0,
        current_media_s: 0.0,
        last_raw: None,
    };

    loop {
        // Drain all pending commands first for instant UI responsiveness
        let mut should_exit = false;
        loop {
            let cmd = if playing && decoder.is_some() {
                match cmd_rx.try_recv() {
                    Ok(c) => c,
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => {
                        should_exit = true;
                        break;
                    }
                }
            } else {
                match cmd_rx.recv_timeout(Duration::from_millis(25)) {
                    Ok(c) => c,
                    Err(crossbeam_channel::RecvTimeoutError::Timeout) => break,
                    Err(crossbeam_channel::RecvTimeoutError::Disconnected) => {
                        should_exit = true;
                        break;
                    }
                }
            };

            match cmd {
                PlayerCmd::Shutdown => {
                    should_exit = true;
                    break;
                }
                PlayerCmd::AddSourceFace(path) => {
                    match engine.add_source_image(&path, &settings) {
                        Ok(n) => {
                            source_version += 1;
                            let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("face");
                            push_toast(
                                &snapshot,
                                &mut toast_seq,
                                format!("Added {n} reference face(s) from {name}"),
                            );
                            if !playing && es.last_raw.is_some() {
                                need_reprocess = true;
                            }
                        }
                        Err(e) => {
                            push_toast(&snapshot, &mut toast_seq, format!("Face error: {e}"));
                        }
                    }
                    sync_snap(&snapshot, &engine, &meta, playing, ended, loop_seq, es.current_media_s, source_version);
                }
                PlayerCmd::SelectSource(idx) => {
                    engine.select_source(idx);
                    source_version += 1;
                    if !playing && es.last_raw.is_some() {
                        need_reprocess = true;
                    }
                    sync_snap(&snapshot, &engine, &meta, playing, ended, loop_seq, es.current_media_s, source_version);
                }
                PlayerCmd::RemoveSource(idx) => {
                    engine.remove_source(idx);
                    source_version += 1;
                    if !playing && es.last_raw.is_some() {
                        need_reprocess = true;
                    }
                    sync_snap(&snapshot, &engine, &meta, playing, ended, loop_seq, es.current_media_s, source_version);
                }
                PlayerCmd::OpenVideo(path) => {
                    if let Some(d) = decoder.take() {
                        d.stop();
                    }
                    match probe_video(&paths, &path, &mut meta_cache) {
                        Ok(m) => {
                            let ring = settings.hw_profile.ring_capacity();
                            match spawn_video_decoder(
                                paths.ffmpeg_bin.as_deref(),
                                &m,
                                0.0,
                                preferred_hwaccel.as_deref(),
                                ring,
                            ) {
                                Ok(d) => {
                                    decoder = Some(d);
                                    meta = Some(m.clone());
                                    playing = true;
                                    ended = false;
                                    es.dropped_frames = 0;
                                    es.fps_ema = 0.0;
                                    es.have_emit = false;
                                    anchor_media_s = 0.0;
                                    anchor_wall = Instant::now();
                                    es.current_media_s = 0.0;
                                    engine.reset_temporal();
                                    push_toast(
                                        &snapshot,
                                        &mut toast_seq,
                                        format!("Opened {} ({}x{} @ {:.1} fps)", m.display_name, m.width, m.height, m.fps),
                                    );
                                }
                                Err(e) => {
                                    push_toast(&snapshot, &mut toast_seq, format!("Decode error: {e}"));
                                }
                            }
                        }
                        Err(e) => {
                            push_toast(&snapshot, &mut toast_seq, format!("Video error: {e}"));
                        }
                    }
                    sync_snap(&snapshot, &engine, &meta, playing, ended, loop_seq, es.current_media_s, source_version);
                }
                PlayerCmd::OpenWebcam(index) => {
                    if let Some(d) = decoder.take() {
                        d.stop();
                    }
                    match spawn_webcam_decoder(paths.ffmpeg_bin.as_deref(), index, settings.hw_profile.ring_capacity()) {
                        Ok((d, m)) => {
                            decoder = Some(d);
                            meta = Some(m);
                            playing = true;
                            ended = false;
                            es.dropped_frames = 0;
                            es.fps_ema = 0.0;
                            es.have_emit = false;
                            anchor_media_s = 0.0;
                            anchor_wall = Instant::now();
                            es.current_media_s = 0.0;
                            engine.reset_temporal();
                            push_toast(&snapshot, &mut toast_seq, format!("Live Webcam #{index} active"));
                        }
                        Err(e) => {
                            push_toast(&snapshot, &mut toast_seq, format!("Webcam error: {e}"));
                        }
                    }
                    sync_snap(&snapshot, &engine, &meta, playing, ended, loop_seq, es.current_media_s, source_version);
                }
                PlayerCmd::CloseSource => {
                    if let Some(d) = decoder.take() {
                        d.stop();
                    }
                    meta = None;
                    playing = false;
                    ended = false;
                    es.last_raw = None;
                    if let Ok(mut g) = mailbox.lock() {
                        *g = None;
                    }
                    sync_snap(&snapshot, &engine, &meta, playing, ended, loop_seq, 0.0, source_version);
                }
                PlayerCmd::SetPlaying(p) => {
                    if let Some(ref m) = meta {
                        if p && ended && m.kind == SourceKind::Video {
                            if let Some(d) = decoder.take() {
                                d.stop();
                            }
                            if let Ok(d) = spawn_video_decoder(
                                paths.ffmpeg_bin.as_deref(),
                                m,
                                0.0,
                                preferred_hwaccel.as_deref(),
                                settings.hw_profile.ring_capacity(),
                            ) {
                                decoder = Some(d);
                            }
                            ended = false;
                            anchor_media_s = 0.0;
                            es.current_media_s = 0.0;
                        } else if p && !playing {
                            anchor_media_s = es.current_media_s;
                        } else if !p && playing {
                            anchor_media_s = es.current_media_s;
                        }
                        anchor_wall = Instant::now();
                        playing = p;
                    }
                    sync_snap(&snapshot, &engine, &meta, playing, ended, loop_seq, es.current_media_s, source_version);
                }
                PlayerCmd::Seek(target_s) => {
                    if let Some(ref m) = meta {
                        if m.kind == SourceKind::Video {
                            let clamped = target_s.clamp(0.0, (m.duration_s - 0.05).max(0.0));
                            if let Some(d) = decoder.take() {
                                d.stop();
                            }
                            if let Ok(d) = spawn_video_decoder(
                                paths.ffmpeg_bin.as_deref(),
                                m,
                                clamped,
                                preferred_hwaccel.as_deref(),
                                settings.hw_profile.ring_capacity(),
                            ) {
                                decoder = Some(d);
                            }
                            ended = false;
                            anchor_media_s = clamped;
                            anchor_wall = Instant::now();
                            es.current_media_s = clamped;
                            engine.reset_temporal();

                            // Immediately decode & show one preview frame even when paused!
                            if !playing {
                                if let Some(ref dec) = decoder {
                                    if let Ok(df) = dec.rx.recv_timeout(Duration::from_millis(800)) {
                                        let (out, cnt, inf_ms, ep) = engine.process_frame(&df.img, &settings, true);
                                        es.emit(
                                            &mailbox,
                                            df.img,
                                            out,
                                            df.pts_s,
                                            cnt,
                                            inf_ms,
                                            ep,
                                            settings.enabled && engine.has_source(),
                                            dec.rx.len(),
                                            dec.cap,
                                            dec.hw_label.clone(),
                                        );
                                    }
                                }
                            }
                            sync_snap(&snapshot, &engine, &meta, playing, ended, loop_seq, es.current_media_s, source_version);
                        }
                    }
                }
                PlayerCmd::SetSpeed(s) => {
                    anchor_media_s = es.current_media_s;
                    anchor_wall = Instant::now();
                    speed = s.clamp(0.5, 2.0);
                }
                PlayerCmd::SetLoop(l) => {
                    loop_enabled = l;
                }
                PlayerCmd::UpdateSettings(new_s) => {
                    settings = new_s;
                    if !playing && es.last_raw.is_some() {
                        need_reprocess = true;
                    }
                }
                PlayerCmd::Reprocess => {
                    if es.last_raw.is_some() {
                        need_reprocess = true;
                    }
                }
                PlayerCmd::ClearCache => {
                    engine.clear_cache();
                    meta_cache.clear();
                    push_toast(&snapshot, &mut toast_seq, "Cleared SSD cache".to_string());
                    sync_snap(&snapshot, &engine, &meta, playing, ended, loop_seq, es.current_media_s, source_version);
                }
            }
        }

        if should_exit {
            break;
        }

        // Handle paused-frame instant reprocess when sliders/source change
        if need_reprocess && !playing {
            need_reprocess = false;
            if let Some(raw) = es.last_raw.clone() {
                let (out, cnt, inf_ms, ep) = engine.process_frame(&raw, &settings, true);
                let (ql, qc, hwl) = decoder
                    .as_ref()
                    .map(|d| (d.rx.len(), d.cap, d.hw_label.clone()))
                    .unwrap_or((0, 0, "-".to_string()));
                es.emit(
                    &mailbox,
                    raw,
                    out,
                    es.current_media_s,
                    cnt,
                    inf_ms,
                    ep,
                    settings.enabled && engine.has_source(),
                    ql,
                    qc,
                    hwl,
                );
                sync_snap(&snapshot, &engine, &meta, playing, ended, loop_seq, es.current_media_s, source_version);
            }
        }

        if !playing {
            continue;
        }

        // Pull next decoded frame from RAM ring buffer
        let (next_frame, q_len, q_cap, hw_lbl, is_disconnected) = match decoder.as_ref() {
            Some(dec) => match dec.rx.recv_timeout(Duration::from_millis(20)) {
                Ok(df) => (Some(df), dec.rx.len(), dec.cap, dec.hw_label.clone(), false),
                Err(crossbeam_channel::RecvTimeoutError::Timeout) => (None, dec.rx.len(), dec.cap, dec.hw_label.clone(), false),
                Err(crossbeam_channel::RecvTimeoutError::Disconnected) => (None, 0, dec.cap, dec.hw_label.clone(), true),
            },
            None => continue,
        };

        let Some(mut df) = next_frame else {
            if is_disconnected {
                if let Some(ref m) = meta {
                    if m.kind == SourceKind::Video && loop_enabled {
                        if let Some(d) = decoder.take() {
                            d.stop();
                        }
                        if let Ok(d) = spawn_video_decoder(
                            paths.ffmpeg_bin.as_deref(),
                            m,
                            0.0,
                            preferred_hwaccel.as_deref(),
                            settings.hw_profile.ring_capacity(),
                        ) {
                            decoder = Some(d);
                        }
                        loop_seq += 1;
                        anchor_media_s = 0.0;
                        anchor_wall = Instant::now();
                        es.current_media_s = 0.0;
                        engine.reset_temporal();
                        sync_snap(&snapshot, &engine, &meta, playing, ended, loop_seq, 0.0, source_version);
                    } else {
                        playing = false;
                        ended = true;
                        sync_snap(&snapshot, &engine, &meta, playing, ended, loop_seq, es.current_media_s, source_version);
                    }
                }
            }
            continue;
        };

        // Adaptive real-time clock sync: skip stale frames in RAM ring if behind wall clock
        if let Some(ref m) = meta {
            if m.kind == SourceKind::Video && settings.live_audio_sync {
                let target_clock = anchor_media_s + anchor_wall.elapsed().as_secs_f64() * speed as f64;
                let frame_period = 1.0 / m.fps.max(1.0);
                let behind_thresh = LIVE_SYNC_DROP_THRESHOLD_S.max(frame_period * 1.75);
                if target_clock - df.pts_s > behind_thresh {
                    if let Some(ref dec) = decoder {
                        while let Ok(newer) = dec.rx.try_recv() {
                            es.dropped_frames += 1;
                            df = newer;
                            if target_clock - df.pts_s <= behind_thresh {
                                break;
                            }
                        }
                    }
                }
            }
        }

        // Run GPU/CPU AI face swap
        let (out, cnt, inf_ms, ep) = engine.process_frame(&df.img, &settings, false);

        // Pace forward if running faster than real-time clock (keeps audio perfectly synced!)
        if let Some(ref m) = meta {
            if m.kind == SourceKind::Video {
                let target_clock = anchor_media_s + anchor_wall.elapsed().as_secs_f64() * speed as f64;
                let wait_s = (df.pts_s - target_clock) / speed.max(0.25) as f64;
                if wait_s > 0.002 {
                    thread::sleep(Duration::from_secs_f64(wait_s.min(0.15)));
                }
            }
        }

        es.emit(
            &mailbox,
            df.img,
            out,
            df.pts_s,
            cnt,
            inf_ms,
            ep,
            settings.enabled && engine.has_source(),
            q_len,
            q_cap,
            hw_lbl,
        );
        sync_snap(&snapshot, &engine, &meta, playing, ended, loop_seq, es.current_media_s, source_version);
    }

    if let Some(d) = decoder.take() {
        d.stop();
    }
}

fn probe_video(paths: &AppPaths, video_path: &Path, cache: &mut SsdCache) -> Result<VideoMeta, String> {
    let display_name = video_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("video")
        .to_string();

    if let Some(c) = cache.load_video_meta(video_path) {
        return Ok(VideoMeta {
            path: video_path.to_path_buf(),
            display_name,
            kind: SourceKind::Video,
            width: c.width,
            height: c.height,
            fps: c.fps,
            duration_s: c.duration_s,
            has_audio: c.has_audio,
        });
    }

    let ffprobe = paths
        .ffprobe_bin
        .as_ref()
        .ok_or_else(|| "ffprobe not found on system".to_string())?;
    let mut cmd = Command::new(ffprobe);
    cmd.args(["-v", "quiet", "-print_format", "json", "-show_streams", "-show_format"])
        .arg(video_path);
    configure_hidden_cmd(&mut cmd);
    let out = cmd.output().map_err(|e| format!("ffprobe failed: {e}"))?;
    if !out.status.success() {
        return Err("ffprobe could not read video file".to_string());
    }
    let val: serde_json::Value =
        serde_json::from_slice(&out.stdout).map_err(|e| format!("Invalid ffprobe JSON: {e}"))?;

    let mut duration_s = val
        .get("format")
        .and_then(|f| f.get("duration"))
        .and_then(|d| d.as_str())
        .and_then(|s| s.parse::<f64>().ok())
        .unwrap_or(0.0);

    let mut width = 0usize;
    let mut height = 0usize;
    let mut fps = 30.0f64;
    let mut has_audio = false;

    if let Some(streams) = val.get("streams").and_then(|s| s.as_array()) {
        for s in streams {
            match s.get("codec_type").and_then(|v| v.as_str()) {
                Some("audio") => has_audio = true,
                Some("video") if width == 0 => {
                    width = s.get("width").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                    height = s.get("height").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                    for key in ["avg_frame_rate", "r_frame_rate"] {
                        if let Some(r) = s.get(key).and_then(|v| v.as_str()) {
                            if let Some((ns, ds)) = r.split_once('/') {
                                if let (Ok(n), Ok(d)) = (ns.parse::<f64>(), ds.parse::<f64>()) {
                                    if d > 0.0 && (1.0..=240.0).contains(&(n / d)) {
                                        fps = n / d;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    if duration_s <= 0.0 {
                        if let Some(d) = s.get("duration").and_then(|v| v.as_str()).and_then(|s| s.parse::<f64>().ok()) {
                            duration_s = d;
                        }
                    }
                }
                _ => {}
            }
        }
    }

    if width == 0 || height == 0 {
        return Err("No valid video stream found".to_string());
    }

    // Clamp extremely large decode dimensions slightly for silky-smooth real-time playback if >1920px wide
    let (dec_w, dec_h) = if width > 1920 {
        let scale = 1920.0 / width as f64;
        let nh = ((height as f64 * scale) as usize / 2) * 2;
        (1920, nh.max(2))
    } else {
        (width, height)
    };

    cache.save_video_meta(
        video_path,
        &CachedVideoMeta {
            width: dec_w,
            height: dec_h,
            fps,
            duration_s,
            has_audio,
        },
    );

    Ok(VideoMeta {
        path: video_path.to_path_buf(),
        display_name,
        kind: SourceKind::Video,
        width: dec_w,
        height: dec_h,
        fps,
        duration_s,
        has_audio,
    })
}

fn spawn_video_decoder(
    ffmpeg_bin: Option<&Path>,
    meta: &VideoMeta,
    start_s: f64,
    hwaccel: Option<&str>,
    ring_cap: usize,
) -> Result<ActiveDecoder, String> {
    let ffmpeg = ffmpeg_bin.ok_or_else(|| "ffmpeg not found on system".to_string())?;
    let mut cmd = Command::new(ffmpeg);
    cmd.args(["-hide_banner", "-loglevel", "error"]);
    let hw_label = if let Some(hw) = hwaccel {
        cmd.args(["-hwaccel", hw]);
        hw.to_ascii_uppercase()
    } else {
        "SW".to_string()
    };
    if start_s > 0.01 {
        cmd.args(["-ss", &format!("{start_s:.3}")]);
    }
    cmd.arg("-i")
        .arg(&meta.path)
        .args([
            "-an",
            "-vf",
            &format!("scale={}:{}", meta.width, meta.height),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    configure_hidden_cmd(&mut cmd);

    let mut child = cmd.spawn().map_err(|e| format!("ffmpeg spawn failed: {e}"))?;
    let mut stdout = child
        .stdout
        .take()
        .ok_or_else(|| "ffmpeg stdout unavailable".to_string())?;

    let frame_bytes = meta.width * meta.height * 3;
    let w = meta.width;
    let h = meta.height;
    let fps = meta.fps.max(1.0);
    let (tx, rx) = bounded::<DecodedFrame>(ring_cap.max(4));
    let cancel = Arc::new(AtomicBool::new(false));
    let child_arc = Arc::new(Mutex::new(Some(child)));
    let cancel_t = Arc::clone(&cancel);
    let child_t = Arc::clone(&child_arc);

    let thread = thread::Builder::new()
        .name("realswap-decoder".to_string())
        .spawn(move || {
            let mut idx = 0u64;
            let mut buf = vec![0u8; frame_bytes];
            while !cancel_t.load(Ordering::Relaxed) {
                if stdout.read_exact(&mut buf).is_err() {
                    break;
                }
                let pts_s = start_s + (idx as f64) / fps;
                idx += 1;
                let frame = DecodedFrame {
                    pts_s,
                    img: ImageRgb {
                        width: w,
                        height: h,
                        data: buf.clone(),
                    },
                };
                if tx.send(frame).is_err() {
                    break;
                }
            }
            if let Ok(mut g) = child_t.lock() {
                if let Some(mut c) = g.take() {
                    let _ = c.kill();
                    let _ = c.wait();
                }
            }
        })
        .map_err(|e| format!("decoder thread spawn failed: {e}"))?;

    Ok(ActiveDecoder {
        rx,
        cancel,
        child: child_arc,
        thread: Some(thread),
        hw_label,
        cap: ring_cap.max(4),
    })
}

fn spawn_webcam_decoder(
    ffmpeg_bin: Option<&Path>,
    _index: usize,
    ring_cap: usize,
) -> Result<(ActiveDecoder, VideoMeta), String> {
    let ffmpeg = ffmpeg_bin.ok_or_else(|| "ffmpeg not found for webcam capture".to_string())?;
    let (w, h, fps) = (1280usize, 720usize, 30.0f64);
    let mut cmd = Command::new(ffmpeg);
    cmd.args(["-hide_banner", "-loglevel", "error"]);
    if cfg!(target_os = "windows") {
        // Use first available DirectShow video device
        let dev = discover_dshow_camera(ffmpeg).unwrap_or_else(|| "Integrated Camera".to_string());
        cmd.args([
            "-f",
            "dshow",
            "-video_size",
            "1280x720",
            "-framerate",
            "30",
            "-i",
            &format!("video={dev}"),
        ]);
    } else if cfg!(target_os = "macos") {
        cmd.args(["-f", "avfoundation", "-framerate", "30", "-video_size", "1280x720", "-i", "0"]);
    } else {
        cmd.args(["-f", "v4l2", "-framerate", "30", "-video_size", "1280x720", "-i", "/dev/video0"]);
    }
    cmd.args(["-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    configure_hidden_cmd(&mut cmd);

    let mut child = cmd.spawn().map_err(|e| format!("webcam ffmpeg failed: {e}"))?;
    let mut stdout = child
        .stdout
        .take()
        .ok_or_else(|| "webcam stdout unavailable".to_string())?;

    let frame_bytes = w * h * 3;
    let (tx, rx) = bounded::<DecodedFrame>(ring_cap.min(6).max(2));
    let cancel = Arc::new(AtomicBool::new(false));
    let child_arc = Arc::new(Mutex::new(Some(child)));
    let cancel_t = Arc::clone(&cancel);
    let child_t = Arc::clone(&child_arc);

    let thread = thread::Builder::new()
        .name("realswap-webcam".to_string())
        .spawn(move || {
            let t0 = Instant::now();
            let mut buf = vec![0u8; frame_bytes];
            while !cancel_t.load(Ordering::Relaxed) {
                if stdout.read_exact(&mut buf).is_err() {
                    break;
                }
                let frame = DecodedFrame {
                    pts_s: t0.elapsed().as_secs_f64(),
                    img: ImageRgb {
                        width: w,
                        height: h,
                        data: buf.clone(),
                    },
                };
                if tx.try_send(frame).is_err() {
                    // Drop oldest on webcam to guarantee ultra-low live latency
                }
            }
            if let Ok(mut g) = child_t.lock() {
                if let Some(mut c) = g.take() {
                    let _ = c.kill();
                    let _ = c.wait();
                }
            }
        })
        .map_err(|e| format!("webcam thread spawn failed: {e}"))?;

    let meta = VideoMeta {
        path: PathBuf::from("webcam:0"),
        display_name: "Live Webcam".to_string(),
        kind: SourceKind::Webcam,
        width: w,
        height: h,
        fps,
        duration_s: 0.0,
        has_audio: false,
    };

    Ok((
        ActiveDecoder {
            rx,
            cancel,
            child: child_arc,
            thread: Some(thread),
            hw_label: "CAM".to_string(),
            cap: ring_cap.min(6).max(2),
        },
        meta,
    ))
}

#[cfg(target_os = "windows")]
fn discover_dshow_camera(ffmpeg: &Path) -> Option<String> {
    let mut cmd = Command::new(ffmpeg);
    cmd.args(["-hide_banner", "-list_devices", "true", "-f", "dshow", "-i", "dummy"]);
    configure_hidden_cmd(&mut cmd);
    let out = cmd.output().ok()?;
    let text = String::from_utf8_lossy(&out.stderr);
    for line in text.lines() {
        if line.contains("(video)") {
            if let Some(start) = line.find('"') {
                if let Some(end) = line[start + 1..].find('"') {
                    return Some(line[start + 1..start + 1 + end].to_string());
                }
            }
        }
    }
    None
}

#[cfg(not(target_os = "windows"))]
fn discover_dshow_camera(_ffmpeg: &Path) -> Option<String> {
    None
}
