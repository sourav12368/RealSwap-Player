//! Sleek native dark-mode eframe/egui UI for RealSwap Player.

use std::collections::HashMap;
use std::path::PathBuf;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use eframe::egui::{
    self, Align, Color32, CornerRadius, FontId, Layout, Pos2, Rect, RichText, Sense, Stroke,
    TextureHandle, TextureOptions, Vec2,
};

use crate::audio::AudioPlayer;
use crate::config::{
    AppPaths, ColorMatchMode, HwProfile, QualityMode, SwapSettings, TargetMode, APP_NAME,
    AV_DRIFT_RESYNC_S, FACE_DETECTION_MAX, FACE_DETECTION_MIN, FACE_DETECTION_STEP,
    FACE_TRACKING_MAX, FACE_TRACKING_MIN, FACE_TRACKING_STEP, SEEK_STEP_S, SPEED_PRESETS,
    SR_MORPH_MAX, SR_MORPH_MIN, SR_MORPH_STEP,
};
use crate::hardware::{HardwareMonitor, HardwareSnapshot};
use crate::player::{FramePacket, PlayerCmd, PlayerHandle, SourceKind};

// Palette matching the existing RealSwap Player dark cinema theme
const BG_ROOT: Color32 = Color32::from_rgb(15, 17, 23);
const BG_STAGE: Color32 = Color32::from_rgb(7, 8, 12);
const BG_PANEL: Color32 = Color32::from_rgb(23, 26, 35);
const BG_TUNING: Color32 = Color32::from_rgb(19, 22, 31);
const BG_SURFACE: Color32 = Color32::from_rgb(33, 38, 52);
const BORDER: Color32 = Color32::from_rgb(41, 48, 66);
const ACCENT: Color32 = Color32::from_rgb(59, 130, 246);
const SUCCESS: Color32 = Color32::from_rgb(16, 185, 129);
const WARNING: Color32 = Color32::from_rgb(245, 158, 11);
const DANGER: Color32 = Color32::from_rgb(239, 68, 68);
const TEXT_PRIMARY: Color32 = Color32::from_rgb(241, 245, 249);
const TEXT_MUTED: Color32 = Color32::from_rgb(148, 163, 184);

pub struct ScreenshotConfig {
    pub output_path: PathBuf,
    pub target_frames: u32,
    pub frame_count: u32,
    pub expect_media: bool,
    pub requested: bool,
    pub saved: bool,
}

pub struct RealSwapApp {
    paths: AppPaths,
    player: PlayerHandle,
    audio: AudioPlayer,
    hw_mon: HardwareMonitor,
    hw_snap: HardwareSnapshot,
    wgpu_adapter: String,

    settings: SwapSettings,
    loop_enabled: bool,
    speed: f32,
    volume: u8,
    muted: bool,
    fullscreen: bool,
    show_tuning: bool,
    show_hw_panel: bool,
    compare_holding: bool,

    // Textures
    swapped_tex: Option<TextureHandle>,
    orig_tex: Option<TextureHandle>,
    thumb_textures: HashMap<usize, TextureHandle>,
    cached_src_version: u64,

    // Playback sync tracking
    last_pkt_seq: u64,
    last_pkt: Option<FramePacket>,
    last_loop_seq: u64,
    last_ended: bool,
    last_media_path: Option<PathBuf>,
    last_audio_sync: Instant,
    was_playing_before_scrub: bool,
    scrubbing: bool,
    scrub_pos_s: f64,

    // Notifications
    last_toast_seq: u64,
    toast: Option<(String, Instant)>,

    // Automated screenshot mode
    screenshot: Option<ScreenshotConfig>,
}

impl RealSwapApp {
    pub fn new(
        cc: &eframe::CreationContext<'_>,
        initial_video: Option<PathBuf>,
        initial_faces: Vec<PathBuf>,
        screenshot_path: Option<PathBuf>,
    ) -> Self {
        apply_theme(&cc.egui_ctx);

        let wgpu_adapter = cc
            .wgpu_render_state
            .as_ref()
            .map(|rs| {
                let info = rs.adapter.get_info();
                format!("{} ({:?})", info.name, info.backend)
            })
            .unwrap_or_else(|| "Auto".to_string());

        let paths = AppPaths::discover();
        let settings = SwapSettings::default();
        let mut hw_mon = HardwareMonitor::new(paths.ffmpeg_bin.as_deref());
        let preferred_hwaccel = hw_mon.preferred_ffmpeg_hwaccel().map(String::from);
        let hw_snap = hw_mon.poll(&paths.cache_dir, "Init", &wgpu_adapter);

        let audio = AudioPlayer::new(paths.ffmpeg_bin.as_deref());
        let player = PlayerHandle::spawn(paths.clone(), settings.clone(), preferred_hwaccel);

        let expect_media = initial_video.is_some();
        for f in initial_faces {
            player.send(PlayerCmd::AddSourceFace(f));
        }
        if let Some(v) = initial_video {
            player.send(PlayerCmd::OpenVideo(v));
        }

        let screenshot = screenshot_path.map(|output_path| ScreenshotConfig {
            output_path,
            target_frames: 120,
            frame_count: 0,
            expect_media,
            requested: false,
            saved: false,
        });

        Self {
            paths,
            player,
            audio,
            hw_mon,
            hw_snap,
            wgpu_adapter,
            settings,
            loop_enabled: true,
            speed: 1.0,
            volume: 100,
            muted: false,
            fullscreen: false,
            show_tuning: true,
            show_hw_panel: false,
            compare_holding: false,
            swapped_tex: None,
            orig_tex: None,
            thumb_textures: HashMap::new(),
            cached_src_version: u64::MAX,
            last_pkt_seq: 0,
            last_pkt: None,
            last_loop_seq: 0,
            last_ended: false,
            last_media_path: None,
            last_audio_sync: Instant::now(),
            was_playing_before_scrub: false,
            scrubbing: false,
            scrub_pos_s: 0.0,
            last_toast_seq: 0,
            toast: None,
            screenshot,
        }
    }

    fn push_settings(&self) {
        let mut effective = self.settings.clone();
        if self.compare_holding {
            effective.enabled = false;
        }
        self.player.send(PlayerCmd::UpdateSettings(effective));
    }

    fn show_toast(&mut self, msg: impl Into<String>) {
        self.toast = Some((msg.into(), Instant::now()));
    }

    fn pick_face_file(&mut self) {
        if let Some(files) = rfd::FileDialog::new()
            .set_title("Choose Reference Face Image(s)")
            .add_filter("Images", &["jpg", "jpeg", "png", "webp", "bmp"])
            .pick_files()
        {
            for path in files {
                self.player.send(PlayerCmd::AddSourceFace(path));
            }
        }
    }

    fn pick_video_file(&mut self) {
        if let Some(path) = rfd::FileDialog::new()
            .set_title("Open Video File")
            .add_filter(
                "Videos",
                &["mp4", "mkv", "mov", "avi", "webm", "wmv", "m4v", "ts", "gif"],
            )
            .pick_file()
        {
            self.player.send(PlayerCmd::OpenVideo(path));
        }
    }

    fn toggle_webcam(&mut self, is_webcam: bool) {
        if is_webcam {
            self.audio.stop();
            self.player.send(PlayerCmd::CloseSource);
            self.last_pkt = None;
            self.swapped_tex = None;
            self.orig_tex = None;
        } else {
            self.audio.stop();
            self.player.send(PlayerCmd::OpenWebcam(0));
        }
    }

    fn save_snapshot(&mut self) {
        let Some(pkt) = self.player.current_frame() else {
            self.show_toast("No frame to save yet.");
            return;
        };
        let _ = std::fs::create_dir_all(&self.paths.snapshots_dir);
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let out_path = self.paths.snapshots_dir.join(format!("swap_{ts}.png"));
        let img = image::RgbImage::from_raw(
            pkt.swapped.width as u32,
            pkt.swapped.height as u32,
            pkt.swapped.data,
        );
        if let Some(rgb) = img {
            if rgb.save(&out_path).is_ok() {
                self.show_toast(format!("Saved snapshot swap_{ts}.png"));
                return;
            }
        }
        self.show_toast("Failed to save snapshot.");
    }

    fn handle_shortcuts(&mut self, ctx: &egui::Context, playing: bool, media_time: f64, is_video: bool) {
        if ctx.wants_keyboard_input() {
            return;
        }
        ctx.input(|i| {
            if i.key_pressed(egui::Key::Space) {
                self.player.send(PlayerCmd::SetPlaying(!playing));
                if !playing {
                    self.audio.play_from(media_time);
                } else {
                    self.audio.stop();
                }
            }
            if i.key_pressed(egui::Key::S) {
                self.settings.enabled = !self.settings.enabled;
                self.push_settings();
            }
            if i.key_pressed(egui::Key::M) {
                self.muted = !self.muted;
                self.audio.set_volume(self.volume, self.muted, media_time, playing && is_video);
            }
            if i.key_pressed(egui::Key::F) {
                self.fullscreen = !self.fullscreen;
                ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(self.fullscreen));
            }
            if i.key_pressed(egui::Key::Escape) && self.fullscreen {
                self.fullscreen = false;
                ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(false));
            }
            if is_video && i.key_pressed(egui::Key::ArrowLeft) {
                let t = (media_time - SEEK_STEP_S).max(0.0);
                self.player.send(PlayerCmd::Seek(t));
                if playing {
                    self.audio.play_from(t);
                }
            }
            if is_video && i.key_pressed(egui::Key::ArrowRight) {
                let t = media_time + SEEK_STEP_S;
                self.player.send(PlayerCmd::Seek(t));
                if playing {
                    self.audio.play_from(t);
                }
            }
        });
    }

    fn handle_screenshot_step(&mut self, ctx: &egui::Context) {
        let mut save_event: Option<std::sync::Arc<egui::ColorImage>> = None;
        ctx.input(|i| {
            for ev in &i.raw.events {
                if let egui::Event::Screenshot { image, .. } = ev {
                    save_event = Some(std::sync::Arc::clone(image));
                }
            }
        });

        let Some(ref mut sc) = self.screenshot else {
            return;
        };

        if let Some(img) = save_event {
            if !sc.saved {
                if let Some(parent) = sc.output_path.parent() {
                    if !parent.as_os_str().is_empty() {
                        let _ = std::fs::create_dir_all(parent);
                    }
                }
                let w = img.width() as u32;
                let h = img.height() as u32;
                let mut rgba = Vec::with_capacity((w * h * 4) as usize);
                for px in &img.pixels {
                    rgba.push(px.r());
                    rgba.push(px.g());
                    rgba.push(px.b());
                    rgba.push(px.a());
                }
                if let Some(buf) = image::RgbaImage::from_raw(w, h, rgba) {
                    let _ = buf.save(&sc.output_path);
                }
                sc.saved = true;
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            }
            return;
        }

        sc.frame_count = sc.frame_count.saturating_add(1);
        let ready = if sc.expect_media || self.last_media_path.is_some() {
            self.last_pkt.as_ref().map(|p| p.seq >= 2).unwrap_or(false) && sc.frame_count >= 120
        } else {
            sc.frame_count >= sc.target_frames
        };
        if (ready || sc.frame_count >= 1200) && !sc.requested {
            sc.requested = true;
            ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(Default::default()));
        }
        ctx.request_repaint();
    }

    fn poll_frames_and_sync(&mut self, ctx: &egui::Context) -> crate::player::WorkerSnapshot {
        let snap = self.player.snapshot();

        // Sync toast notifications from worker
        if let Some((seq, ref msg)) = snap.last_toast {
            if seq != self.last_toast_seq {
                self.last_toast_seq = seq;
                self.show_toast(msg.clone());
            }
        }

        // Rebuild thumbnail textures only when reference face bank changes
        if snap.source_version != self.cached_src_version {
            self.cached_src_version = snap.source_version;
            self.thumb_textures.clear();
            for sf in &snap.sources {
                if sf.thumb_w > 0 && sf.thumb_h > 0 && !sf.thumb_rgb.is_empty() {
                    let ci = egui::ColorImage::from_rgb(
                        [sf.thumb_w as usize, sf.thumb_h as usize],
                        &sf.thumb_rgb,
                    );
                    let tex = ctx.load_texture(
                        format!("face_thumb_{}", sf.id),
                        ci,
                        TextureOptions::LINEAR,
                    );
                    self.thumb_textures.insert(sf.id, tex);
                }
            }
        }

        // Track audio source changes
        let cur_path = snap.meta.as_ref().and_then(|m| {
            if m.kind == SourceKind::Video && m.has_audio {
                Some(m.path.clone())
            } else {
                None
            }
        });
        if cur_path != self.last_media_path {
            self.last_media_path = cur_path.clone();
            self.audio.load(cur_path);
            if snap.playing && snap.meta.as_ref().map(|m| m.has_audio).unwrap_or(false) {
                self.audio.play_from(snap.media_time_s);
            }
        }

        // Loop restart & natural end
        if snap.loop_seq != self.last_loop_seq {
            self.last_loop_seq = snap.loop_seq;
            if snap.playing && snap.meta.as_ref().map(|m| m.has_audio).unwrap_or(false) {
                self.audio.play_from(0.0);
            }
        }
        if snap.ended && !self.last_ended {
            self.audio.stop();
        }
        self.last_ended = snap.ended;

        // Gentle A/V drift guard
        if snap.playing
            && snap.meta.as_ref().map(|m| m.has_audio).unwrap_or(false)
            && self.last_audio_sync.elapsed().as_secs_f64() >= AV_DRIFT_RESYNC_S * 2.5
        {
            self.last_audio_sync = Instant::now();
            if (snap.media_time_s - self.audio.last_start_s()).abs() > 60.0 {
                self.audio.play_from(snap.media_time_s);
            }
        }

        // Upload newest decoded/swapped video frame to GPU texture
        if let Some(pkt) = self.player.poll_frame(self.last_pkt_seq) {
            self.last_pkt_seq = pkt.seq;
            let sw_img = egui::ColorImage::from_rgb(
                [pkt.swapped.width, pkt.swapped.height],
                &pkt.swapped.data,
            );
            let og_img = egui::ColorImage::from_rgb(
                [pkt.original.width, pkt.original.height],
                &pkt.original.data,
            );
            match self.swapped_tex {
                Some(ref mut tex) => tex.set(sw_img, TextureOptions::LINEAR),
                None => {
                    self.swapped_tex =
                        Some(ctx.load_texture("video_swapped", sw_img, TextureOptions::LINEAR));
                }
            }
            match self.orig_tex {
                Some(ref mut tex) => tex.set(og_img, TextureOptions::LINEAR),
                None => {
                    self.orig_tex =
                        Some(ctx.load_texture("video_orig", og_img, TextureOptions::LINEAR));
                }
            }
            self.last_pkt = Some(pkt);
        }

        // Update hardware telemetry
        self.hw_snap =
            self.hw_mon
                .poll(&self.paths.cache_dir, &snap.active_ep, &self.wgpu_adapter);

        snap
    }
}

impl eframe::App for RealSwapApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        let snap = self.poll_frames_and_sync(ctx);
        let is_video = snap
            .meta
            .as_ref()
            .map(|m| m.kind == SourceKind::Video)
            .unwrap_or(false);
        let is_webcam = snap
            .meta
            .as_ref()
            .map(|m| m.kind == SourceKind::Webcam)
            .unwrap_or(false);
        let duration_s = snap.meta.as_ref().map(|m| m.duration_s).unwrap_or(0.0);

        self.handle_shortcuts(ctx, snap.playing, snap.media_time_s, is_video);

        // Always keep ticking smoothly while playing or in screenshot mode
        if snap.playing {
            ctx.request_repaint_after(std::time::Duration::from_millis(8));
        } else {
            ctx.request_repaint_after(std::time::Duration::from_millis(120));
        }

        // ── Top Toolbar ────────────────────────────────────────────────────────
        egui::TopBottomPanel::top("top_bar")
            .frame(egui::Frame::new().fill(BG_PANEL).inner_margin(egui::Margin::symmetric(12, 8)))
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 8.0;

                    // Reference Face Bank
                    for sf in &snap.sources {
                        let selected = sf.id == snap.selected_source;
                        let frame_stroke = if selected {
                            Stroke::new(2.0_f32, ACCENT)
                        } else {
                            Stroke::new(1.0_f32, BORDER)
                        };
                        let resp = egui::Frame::new()
                            .fill(BG_SURFACE)
                            .stroke(frame_stroke)
                            .corner_radius(CornerRadius::same(6))
                            .inner_margin(2)
                            .show(ui, |ui| {
                                if let Some(tex) = self.thumb_textures.get(&sf.id) {
                                    ui.add(
                                        egui::Image::new(tex)
                                            .fit_to_exact_size(Vec2::splat(34.0))
                                            .corner_radius(CornerRadius::same(4)),
                                    );
                                } else {
                                    ui.allocate_exact_size(Vec2::splat(34.0), Sense::click());
                                }
                            })
                            .response
                            .interact(Sense::click());
                        if resp.clone().on_hover_text(format!("{} (click to select)", sf.label)).clicked() {
                            self.player.send(PlayerCmd::SelectSource(sf.id));
                        }
                        if resp.secondary_clicked() {
                            self.player.send(PlayerCmd::RemoveSource(sf.id));
                        }
                    }

                    if styled_button(ui, "+ Add Face", BG_SURFACE, TEXT_PRIMARY).clicked() {
                        self.pick_face_file();
                    }

                    ui.separator();

                    if styled_button(ui, "Open Video", ACCENT, Color32::WHITE).clicked() {
                        self.pick_video_file();
                    }

                    let cam_bg = if is_webcam { DANGER } else { BG_SURFACE };
                    let cam_txt = if is_webcam { "Stop Cam" } else { "Live Webcam" };
                    if styled_button(ui, cam_txt, cam_bg, TEXT_PRIMARY).clicked() {
                        self.toggle_webcam(is_webcam);
                    }

                    let file_label = snap
                        .meta
                        .as_ref()
                        .map(|m| m.display_name.as_str())
                        .unwrap_or("No video loaded");
                    ui.label(
                        RichText::new(truncate_str(file_label, 22))
                            .color(if snap.meta.is_some() { TEXT_PRIMARY } else { TEXT_MUTED })
                            .size(12.5),
                    );

                    // Right-aligned controls
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let hw_bg = if self.show_hw_panel { ACCENT } else { BG_SURFACE };
                        if styled_button(ui, "HW", hw_bg, TEXT_PRIMARY)
                            .on_hover_text("CPU / GPU / RAM / SSD telemetry")
                            .clicked()
                        {
                            self.show_hw_panel = !self.show_hw_panel;
                        }

                        let tune_bg = if self.show_tuning { Color32::from_rgb(44, 52, 72) } else { BG_SURFACE };
                        if styled_button(ui, "Tune", tune_bg, TEXT_PRIMARY).clicked() {
                            self.show_tuning = !self.show_tuning;
                        }

                        let split_bg = if self.settings.split_compare { ACCENT } else { BG_SURFACE };
                        if styled_button(ui, "Split", split_bg, TEXT_PRIMARY)
                            .on_hover_text("Split-screen before/after divider")
                            .clicked()
                        {
                            self.settings.split_compare = !self.settings.split_compare;
                            self.push_settings();
                        }

                        let cmp_resp = ui.add(
                            egui::Button::new(RichText::new("Hold: Orig").size(12.0).strong().color(TEXT_PRIMARY))
                                .fill(if self.compare_holding { WARNING } else { BG_SURFACE })
                                .corner_radius(CornerRadius::same(6))
                                .min_size(Vec2::new(78.0, 28.0)),
                        );
                        let now_hold = cmp_resp.is_pointer_button_down_on();
                        if now_hold != self.compare_holding {
                            self.compare_holding = now_hold;
                            self.push_settings();
                        }

                        let sw_bg = if self.settings.enabled { SUCCESS } else { BG_SURFACE };
                        let sw_txt = if self.settings.enabled { "Swap: ON" } else { "Swap: OFF" };
                        if styled_button(ui, sw_txt, sw_bg, Color32::WHITE).clicked() {
                            self.settings.enabled = !self.settings.enabled;
                            self.push_settings();
                        }

                        let prev_q = self.settings.quality_mode;
                        egui::ComboBox::from_id_salt("quality_combo")
                            .selected_text(self.settings.quality_mode.label())
                            .width(205.0)
                            .show_ui(ui, |ui| {
                                for &q in QualityMode::all() {
                                    ui.selectable_value(&mut self.settings.quality_mode, q, q.label());
                                }
                            });
                        if self.settings.quality_mode != prev_q {
                            self.push_settings();
                        }
                    });
                });
            });

        // ── Bottom Transport + Seek + Tuning + Telemetry Strip ────────────────
        egui::TopBottomPanel::bottom("bottom_area")
            .frame(egui::Frame::new().fill(BG_PANEL).inner_margin(egui::Margin::ZERO))
            .show(ctx, |ui| {
                // Collapsible Tuning Strip
                if self.show_tuning {
                    egui::Frame::new()
                        .fill(BG_TUNING)
                        .inner_margin(egui::Margin::symmetric(12, 6))
                        .show(ui, |ui| {
                            ui.horizontal_wrapped(|ui| {
                                ui.spacing_mut().item_spacing.x = 10.0;
                                let mut changed = false;

                                ui.label(RichText::new("Blend").size(11.5).color(TEXT_MUTED));
                                let mut blend_pct = self.settings.swap_strength * 100.0;
                                if ui.add(egui::Slider::new(&mut blend_pct, 0.0..=100.0).show_value(true).suffix("%").fixed_decimals(0).trailing_fill(true)).changed() {
                                    self.settings.swap_strength = blend_pct / 100.0;
                                    changed = true;
                                }

                                ui.label(RichText::new("Smooth").size(11.5).color(TEXT_MUTED));
                                let mut sm_pct = self.settings.tracking_smoothing * 100.0;
                                if ui.add(egui::Slider::new(&mut sm_pct, 0.0..=95.0).show_value(true).suffix("%").fixed_decimals(0).trailing_fill(true)).changed() {
                                    self.settings.tracking_smoothing = sm_pct / 100.0;
                                    changed = true;
                                }

                                ui.label(RichText::new("Det").size(11.5).color(TEXT_MUTED));
                                let prev_n = self.settings.detect_every_n;
                                egui::ComboBox::from_id_salt("det_n_cb")
                                    .selected_text(format!("{}f", self.settings.detect_every_n))
                                    .width(44.0)
                                    .show_ui(ui, |ui| {
                                        for n in [1usize, 2, 3, 4] {
                                            ui.selectable_value(&mut self.settings.detect_every_n, n, format!("{n}f"));
                                        }
                                    });
                                if self.settings.detect_every_n != prev_n {
                                    changed = true;
                                }

                                let prev_t = self.settings.target_mode;
                                egui::ComboBox::from_id_salt("target_mode_cb")
                                    .selected_text(self.settings.target_mode.label())
                                    .width(102.0)
                                    .show_ui(ui, |ui| {
                                        ui.selectable_value(&mut self.settings.target_mode, TargetMode::Largest, "Largest Face");
                                        ui.selectable_value(&mut self.settings.target_mode, TargetMode::All, "All Faces");
                                        ui.selectable_value(&mut self.settings.target_mode, TargetMode::AutoMap, "Match People");
                                    });
                                if self.settings.target_mode != prev_t {
                                    changed = true;
                                }

                                let prev_c = self.settings.color_mode;
                                egui::ComboBox::from_id_salt("color_mode_cb")
                                    .selected_text(format!("Color: {}", self.settings.color_mode.label()))
                                    .width(116.0)
                                    .show_ui(ui, |ui| {
                                        ui.selectable_value(&mut self.settings.color_mode, ColorMatchMode::None, "Off");
                                        ui.selectable_value(&mut self.settings.color_mode, ColorMatchMode::Rct, "RCT (Fast)");
                                        ui.selectable_value(&mut self.settings.color_mode, ColorMatchMode::Lab, "LAB");
                                        ui.selectable_value(&mut self.settings.color_mode, ColorMatchMode::SpatialLab, "Spatial LAB");
                                    });
                                if self.settings.color_mode != prev_c {
                                    changed = true;
                                }

                                changed |= ui.checkbox(&mut self.settings.restore_enabled, "HD Restore").changed();
                                if self.settings.restore_enabled {
                                    ui.label(RichText::new("SR").size(11.0).color(TEXT_MUTED));
                                    if ui
                                        .add(
                                            egui::Slider::new(&mut self.settings.sr_morph, SR_MORPH_MIN..=SR_MORPH_MAX)
                                                .step_by(SR_MORPH_STEP as f64)
                                                .fixed_decimals(1)
                                                .trailing_fill(true),
                                        )
                                        .on_hover_text("Face enhancement intensity (0.1–1.0, default 0.8)")
                                        .changed()
                                    {
                                        changed = true;
                                    }
                                }
                                ui.label(RichText::new("FDet").size(11.0).color(TEXT_MUTED));
                                if ui
                                    .add(
                                        egui::Slider::new(&mut self.settings.face_thresh, FACE_DETECTION_MIN..=FACE_DETECTION_MAX)
                                            .step_by(FACE_DETECTION_STEP as f64)
                                            .fixed_decimals(2)
                                            .trailing_fill(true),
                                    )
                                    .on_hover_text("Face detection threshold (0.10–0.60, default 0.40)")
                                    .changed()
                                {
                                    changed = true;
                                }
                                ui.label(RichText::new("FTrk").size(11.0).color(TEXT_MUTED));
                                if ui
                                    .add(
                                        egui::Slider::new(&mut self.settings.tracking_threshold, FACE_TRACKING_MIN..=FACE_TRACKING_MAX)
                                            .step_by(FACE_TRACKING_STEP as f64)
                                            .fixed_decimals(2)
                                            .trailing_fill(true),
                                    )
                                    .on_hover_text("Face tracking threshold (0.30–0.90, default 0.35)")
                                    .changed()
                                {
                                    changed = true;
                                }
                                changed |= ui.checkbox(&mut self.settings.mirror, "Mirror").changed();
                                changed |= ui.checkbox(&mut self.settings.live_audio_sync, "Live Sync").changed();

                                let prev_p = self.settings.hw_profile;
                                egui::ComboBox::from_id_salt("hw_prof_cb")
                                    .selected_text(self.settings.hw_profile.label())
                                    .width(112.0)
                                    .show_ui(ui, |ui| {
                                        ui.selectable_value(&mut self.settings.hw_profile, HwProfile::Eco, "Eco (Low Power)");
                                        ui.selectable_value(&mut self.settings.hw_profile, HwProfile::Balanced, "Balanced");
                                        ui.selectable_value(&mut self.settings.hw_profile, HwProfile::Turbo, "Turbo");
                                        ui.selectable_value(&mut self.settings.hw_profile, HwProfile::Max, "Max Hardware");
                                    });
                                if self.settings.hw_profile != prev_p {
                                    changed = true;
                                }

                                if changed {
                                    self.push_settings();
                                }
                            });
                        });
                    draw_hline(ui);
                }

                // Seek Timeline Row
                egui::Frame::new()
                    .fill(BG_PANEL)
                    .inner_margin(egui::Margin::symmetric(12, 4))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            let disp_t = if self.scrubbing {
                                self.scrub_pos_s
                            } else {
                                snap.media_time_s
                            };
                            let left_lbl = if is_webcam { "LIVE".to_string() } else { format_time(disp_t) };
                            let right_lbl = if is_webcam { "LIVE".to_string() } else { format_time(duration_s) };

                            ui.label(RichText::new(left_lbl).monospace().size(11.5).color(TEXT_MUTED));

                            let desired = Vec2::new((ui.available_width() - 62.0).max(80.0), 20.0);
                            let (rect, resp) = ui.allocate_exact_size(desired, Sense::click_and_drag());
                            let cy = rect.center().y;
                            let pad = 6.0;
                            let x0 = rect.left() + pad;
                            let x1 = rect.right() - pad;
                            let track_w = (x1 - x0).max(1.0);

                            let track_col = if is_video && duration_s > 0.0 {
                                Color32::from_rgb(45, 53, 72)
                            } else {
                                Color32::from_rgb(30, 35, 48)
                            };
                            ui.painter().line_segment(
                                [Pos2::new(x0, cy), Pos2::new(x1, cy)],
                                Stroke::new(5.0_f32, track_col),
                            );

                            if is_video && duration_s > 0.0 {
                                let frac = (disp_t / duration_s).clamp(0.0, 1.0) as f32;
                                let kx = x0 + frac * track_w;
                                ui.painter().line_segment(
                                    [Pos2::new(x0, cy), Pos2::new(kx, cy)],
                                    Stroke::new(5.0_f32, ACCENT),
                                );
                                ui.painter().circle_filled(Pos2::new(kx, cy), if self.scrubbing { 7.5 } else { 6.0 }, Color32::WHITE);
                                ui.painter().circle_stroke(Pos2::new(kx, cy), if self.scrubbing { 7.5 } else { 6.0 }, Stroke::new(2.0_f32, ACCENT));

                                if resp.drag_started() {
                                    self.scrubbing = true;
                                    self.was_playing_before_scrub = snap.playing;
                                    if snap.playing {
                                        self.player.send(PlayerCmd::SetPlaying(false));
                                        self.audio.stop();
                                    }
                                }
                                if (resp.dragged() || resp.clicked()) && resp.interact_pointer_pos().is_some() {
                                    let px = resp.interact_pointer_pos().unwrap().x;
                                    let f = ((px - x0) / track_w).clamp(0.0, 1.0) as f64;
                                    self.scrub_pos_s = f * duration_s;
                                    self.player.send(PlayerCmd::Seek(self.scrub_pos_s));
                                }
                                if resp.drag_stopped() {
                                    self.scrubbing = false;
                                    if self.was_playing_before_scrub {
                                        self.player.send(PlayerCmd::SetPlaying(true));
                                        if snap.meta.as_ref().map(|m| m.has_audio).unwrap_or(false) {
                                            self.audio.play_from(self.scrub_pos_s);
                                        }
                                    }
                                }
                            }

                            ui.label(RichText::new(right_lbl).monospace().size(11.5).color(TEXT_MUTED));
                        });
                    });

                // Transport Bar
                egui::Frame::new()
                    .fill(BG_PANEL)
                    .inner_margin(egui::Margin::symmetric(12, 6))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 6.0;

                            let play_txt = if snap.playing { "Pause" } else { "Play" };
                            if styled_button(ui, play_txt, ACCENT, Color32::WHITE).clicked() && snap.meta.is_some() {
                                let want = !snap.playing;
                                self.player.send(PlayerCmd::SetPlaying(want));
                                if want && is_video && snap.meta.as_ref().map(|m| m.has_audio).unwrap_or(false) {
                                    self.audio.play_from(if snap.ended { 0.0 } else { snap.media_time_s });
                                } else {
                                    self.audio.stop();
                                }
                            }

                            if styled_button(ui, "Stop", BG_SURFACE, TEXT_PRIMARY).clicked() && snap.meta.is_some() {
                                self.player.send(PlayerCmd::SetPlaying(false));
                                if is_video {
                                    self.player.send(PlayerCmd::Seek(0.0));
                                }
                                self.audio.stop();
                            }

                            if styled_button(ui, "-5s", BG_SURFACE, TEXT_PRIMARY).clicked() && is_video {
                                let t = (snap.media_time_s - SEEK_STEP_S).max(0.0);
                                self.player.send(PlayerCmd::Seek(t));
                                if snap.playing {
                                    self.audio.play_from(t);
                                }
                            }
                            if styled_button(ui, "+5s", BG_SURFACE, TEXT_PRIMARY).clicked() && is_video {
                                let t = snap.media_time_s + SEEK_STEP_S;
                                self.player.send(PlayerCmd::Seek(t));
                                if snap.playing {
                                    self.audio.play_from(t);
                                }
                            }

                            let loop_txt = if self.loop_enabled { "Loop: ON" } else { "Loop: OFF" };
                            if styled_button(ui, loop_txt, BG_SURFACE, TEXT_PRIMARY).clicked() {
                                self.loop_enabled = !self.loop_enabled;
                                self.player.send(PlayerCmd::SetLoop(self.loop_enabled));
                            }

                            ui.label(RichText::new("Speed").size(11.5).color(TEXT_MUTED));
                            let prev_spd = self.speed;
                            let spd_text = format_speed(self.speed);
                            egui::ComboBox::from_id_salt("speed_cb")
                                .selected_text(spd_text)
                                .width(60.0)
                                .show_ui(ui, |ui| {
                                    for &s in SPEED_PRESETS {
                                        let lbl = format_speed(s);
                                        ui.selectable_value(&mut self.speed, s, lbl);
                                    }
                                });
                            if (self.speed - prev_spd).abs() > 0.001 {
                                self.player.send(PlayerCmd::SetSpeed(self.speed));
                                self.audio.set_speed(self.speed, snap.media_time_s, snap.playing && is_video);
                            }

                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                let fs_txt = if self.fullscreen { "Exit Full" } else { "Fullscreen" };
                                if styled_button(ui, fs_txt, BG_SURFACE, TEXT_PRIMARY).clicked() {
                                    self.fullscreen = !self.fullscreen;
                                    ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(self.fullscreen));
                                }

                                if styled_button(ui, "Snapshot", BG_SURFACE, TEXT_PRIMARY).clicked() {
                                    self.save_snapshot();
                                }

                                let mut vol = self.volume as f32;
                                if ui.add(egui::Slider::new(&mut vol, 0.0..=100.0).show_value(false).trailing_fill(true)).changed() {
                                    self.volume = vol.round() as u8;
                                    self.audio.set_volume(self.volume, self.muted, snap.media_time_s, snap.playing && is_video);
                                }

                                let mute_txt = if self.muted { "Muted" } else { "Mute" };
                                if styled_button(ui, mute_txt, if self.muted { WARNING } else { BG_SURFACE }, TEXT_PRIMARY).clicked() {
                                    self.muted = !self.muted;
                                    self.audio.set_volume(self.volume, self.muted, snap.media_time_s, snap.playing && is_video);
                                }
                            });
                        });
                    });

                // Compact live hardware power bar (CPU + GPU + RAM + SSD)
                draw_hline(ui);
                egui::Frame::new()
                    .fill(Color32::from_rgb(13, 15, 22))
                    .inner_margin(egui::Margin::symmetric(12, 4))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 14.0;
                            ui.label(
                                RichText::new(format!(
                                    "CPU {}t {:.0}%",
                                    self.hw_snap.cpu_cores, self.hw_snap.cpu_usage_pct
                                ))
                                .monospace()
                                .size(11.0)
                                .color(TEXT_MUTED),
                            );
                            let gpu_lbl = if self.hw_snap.vram_total_mb > 0.0 {
                                format!(
                                    "GPU {:.0}/{:.0} MB ({})",
                                    self.hw_snap.vram_used_mb,
                                    self.hw_snap.vram_total_mb,
                                    self.hw_snap.active_ep
                                )
                            } else {
                                format!("GPU Auto ({})", self.hw_snap.active_ep)
                            };
                            ui.label(RichText::new(gpu_lbl).monospace().size(11.0).color(SUCCESS));
                            ui.label(
                                RichText::new(format!(
                                    "RAM {:.1}/{:.1} GB",
                                    self.hw_snap.ram_used_gb, self.hw_snap.ram_total_gb
                                ))
                                .monospace()
                                .size(11.0)
                                .color(TEXT_MUTED),
                            );
                            ui.label(
                                RichText::new(format!(
                                    "SSD {:.0} GB free • Cache {} ({} hits)",
                                    self.hw_snap.ssd_free_gb,
                                    format_bytes(snap.cache_stats.bytes_on_disk),
                                    snap.cache_stats.embedding_hits + snap.cache_stats.media_hits
                                ))
                                .monospace()
                                .size(11.0)
                                .color(TEXT_MUTED),
                            );
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                ui.label(
                                    RichText::new(format!("{} v{}", APP_NAME, env!("CARGO_PKG_VERSION")))
                                        .size(10.5)
                                        .color(Color32::from_rgb(100, 116, 139)),
                                );
                            });
                        });
                    });
            });

        // ── Optional Hardware & Cache Diagnostics Side Panel ───────────────────
        if self.show_hw_panel {
            egui::SidePanel::right("hw_drawer")
                .default_width(275.0)
                .frame(egui::Frame::new().fill(BG_PANEL).inner_margin(12))
                .show(ctx, |ui| {
                    ui.heading(RichText::new("Hardware Power").color(TEXT_PRIMARY).size(15.0));
                    ui.separator();

                    ui.label(RichText::new("CPU").strong().color(TEXT_PRIMARY).size(12.0));
                    ui.label(RichText::new(&self.hw_snap.cpu_name).size(11.0).color(TEXT_MUTED));
                    let cpu_frac = (self.hw_snap.cpu_usage_pct / 100.0).clamp(0.0, 1.0);
                    ui.add(egui::ProgressBar::new(cpu_frac).text(format!("{:.0}% ({} threads)", self.hw_snap.cpu_usage_pct, self.hw_snap.cpu_cores)));
                    ui.add_space(8.0);

                    ui.label(RichText::new("GPU / VRAM").strong().color(TEXT_PRIMARY).size(12.0));
                    ui.label(RichText::new(&self.hw_snap.gpu_name).size(11.0).color(TEXT_MUTED));
                    if self.hw_snap.vram_total_mb > 0.0 {
                        let vf = (self.hw_snap.vram_used_mb / self.hw_snap.vram_total_mb).clamp(0.0, 1.0);
                        ui.add(egui::ProgressBar::new(vf).fill(SUCCESS).text(format!("{:.0} / {:.0} MiB", self.hw_snap.vram_used_mb, self.hw_snap.vram_total_mb)));
                    }
                    ui.label(RichText::new(format!("UI Renderer: {}", self.hw_snap.wgpu_adapter)).size(10.5).color(TEXT_MUTED));
                    ui.label(RichText::new(format!("AI Provider: {}", snap.active_ep)).size(10.5).color(SUCCESS));
                    if !self.hw_snap.hw_accels.is_empty() {
                        ui.label(RichText::new(format!("FFmpeg HW: {}", self.hw_snap.hw_accels.join(", "))).size(10.5).color(TEXT_MUTED));
                    }
                    ui.add_space(8.0);

                    ui.label(RichText::new("RAM & Ring Buffer").strong().color(TEXT_PRIMARY).size(12.0));
                    let rf = (self.hw_snap.ram_used_gb / self.hw_snap.ram_total_gb).clamp(0.0, 1.0);
                    ui.add(egui::ProgressBar::new(rf).text(format!("{:.1} / {:.1} GB", self.hw_snap.ram_used_gb, self.hw_snap.ram_total_gb)));
                    if let Some(ref pkt) = self.last_pkt {
                        ui.label(RichText::new(format!("Lookahead: {} / {} frames ({})", pkt.decode_queue_len, pkt.decode_queue_cap, pkt.hw_decode_active)).size(10.5).color(TEXT_MUTED));
                        ui.label(RichText::new(format!("Dropped (sync): {}", pkt.dropped_frames)).size(10.5).color(TEXT_MUTED));
                    }
                    ui.add_space(8.0);

                    ui.label(RichText::new("SSD Cache").strong().color(TEXT_PRIMARY).size(12.0));
                    ui.label(RichText::new(format!("Free SSD: {:.1} / {:.0} GB", self.hw_snap.ssd_free_gb, self.hw_snap.ssd_total_gb)).size(10.5).color(TEXT_MUTED));
                    ui.label(RichText::new(format!("Size: {} • Hits: {}", format_bytes(snap.cache_stats.bytes_on_disk), snap.cache_stats.embedding_hits + snap.cache_stats.media_hits)).size(10.5).color(TEXT_MUTED));
                    if styled_button(ui, "Clear SSD Cache", BG_SURFACE, TEXT_PRIMARY).clicked() {
                        self.player.send(PlayerCmd::ClearCache);
                    }
                    ui.add_space(8.0);

                    ui.label(RichText::new("Active ONNX Sessions").strong().color(TEXT_PRIMARY).size(12.0));
                    if snap.loaded_models.is_empty() {
                        ui.label(RichText::new("Warming up...").size(10.5).color(TEXT_MUTED));
                    } else {
                        for (m, ep) in &snap.loaded_models {
                            ui.label(RichText::new(format!("• {m}  [{ep}]")).size(10.5).color(TEXT_PRIMARY));
                        }
                    }
                    ui.add_space(6.0);
                    let mut cpu_only = self.settings.force_cpu;
                    if ui.checkbox(&mut cpu_only, "Force CPU Mode").changed() {
                        self.settings.force_cpu = cpu_only;
                        self.push_settings();
                    }
                });
        }

        // ── Main Video Viewport Stage ──────────────────────────────────────────
        egui::CentralPanel::default()
            .frame(egui::Frame::new().fill(BG_STAGE).inner_margin(egui::Margin::ZERO))
            .show(ctx, |ui| {
                let stage_rect = ui.max_rect();

                if let (Some(sw_tex), Some(og_tex), Some(pkt)) =
                    (self.swapped_tex.as_ref(), self.orig_tex.as_ref(), self.last_pkt.as_ref())
                {
                    let fw = pkt.swapped.width.max(1) as f32;
                    let fh = pkt.swapped.height.max(1) as f32;
                    let scale = (stage_rect.width() / fw).min(stage_rect.height() / fh);
                    let draw_size = Vec2::new(fw * scale, fh * scale);
                    let draw_rect = Rect::from_center_size(stage_rect.center(), draw_size);

                    if self.compare_holding {
                        ui.painter().image(
                            og_tex.id(),
                            draw_rect,
                            Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                            Color32::WHITE,
                        );
                    } else if self.settings.split_compare {
                        let split = self.settings.split_ratio.clamp(0.05, 0.95);
                        let split_x = draw_rect.left() + draw_rect.width() * split;
                        let left_rect = Rect::from_min_max(draw_rect.min, Pos2::new(split_x, draw_rect.bottom()));
                        let right_rect = Rect::from_min_max(Pos2::new(split_x, draw_rect.top()), draw_rect.max);

                        ui.painter().image(
                            og_tex.id(),
                            left_rect,
                            Rect::from_min_max(Pos2::ZERO, Pos2::new(split, 1.0)),
                            Color32::WHITE,
                        );
                        ui.painter().image(
                            sw_tex.id(),
                            right_rect,
                            Rect::from_min_max(Pos2::new(split, 0.0), Pos2::new(1.0, 1.0)),
                            Color32::WHITE,
                        );
                        ui.painter().line_segment(
                            [Pos2::new(split_x, draw_rect.top()), Pos2::new(split_x, draw_rect.bottom())],
                            Stroke::new(2.0_f32, Color32::WHITE),
                        );

                        // Draggable split handle
                        let handle_rect = Rect::from_center_size(
                            Pos2::new(split_x, draw_rect.center().y),
                            Vec2::new(24.0, draw_rect.height()),
                        );
                        let resp = ui.interact(handle_rect, egui::Id::new("split_drag"), Sense::drag());
                        if resp.dragged() {
                            if let Some(pos) = resp.interact_pointer_pos() {
                                self.settings.split_ratio =
                                    ((pos.x - draw_rect.left()) / draw_rect.width().max(1.0)).clamp(0.05, 0.95);
                            }
                        }
                    } else {
                        ui.painter().image(
                            sw_tex.id(),
                            draw_rect,
                            Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                            Color32::WHITE,
                        );
                    }

                    // Floating live HUD pill
                    let (hud_txt, hud_col) = if self.compare_holding {
                        (
                            format!("COMPARE ORIGINAL • {:4.1} FPS • AI: {}", pkt.playback_fps, pkt.provider),
                            WARNING,
                        )
                    } else if pkt.swapped_active {
                        (
                            format!(
                                "LIVE SWAP M{} ({} face) • {:4.1} FPS • {:4.1} ms • AI: {} • DEC: {}",
                                self.settings.quality_mode.model_method_id(),
                                pkt.faces_swapped,
                                pkt.playback_fps,
                                pkt.infer_ms,
                                pkt.provider,
                                pkt.hw_decode_active
                            ),
                            SUCCESS,
                        )
                    } else {
                        let tag = if !self.settings.enabled { "ORIGINAL" } else { "NO REF FACE" };
                        (
                            format!("{tag} • {:4.1} FPS • AI: {}", pkt.playback_fps, pkt.provider),
                            TEXT_MUTED,
                        )
                    };
                    draw_hud_pill(ui, stage_rect.min + Vec2::new(12.0, 10.0), &hud_txt, hud_col);
                } else {
                    // Polished empty-state onboarding card
                    draw_hud_pill(
                        ui,
                        stage_rect.min + Vec2::new(12.0, 10.0),
                        &format!("{} • Pick reference face & video", snap.status),
                        if snap.active_ep == "CUDA" || snap.active_ep == "CoreML" || snap.active_ep == "DirectML" {
                            SUCCESS
                        } else {
                            TEXT_PRIMARY
                        },
                    );

                    let card_size = Vec2::new(640.0, 265.0);
                    let card_rect = Rect::from_center_size(stage_rect.center(), card_size);
                    ui.scope_builder(egui::UiBuilder::new().max_rect(card_rect), |ui| {
                        egui::Frame::new()
                            .fill(BG_PANEL)
                            .stroke(Stroke::new(1.0_f32, BORDER))
                            .corner_radius(CornerRadius::same(12))
                            .inner_margin(egui::Margin::symmetric(30, 24))
                            .show(ui, |ui| {
                                ui.vertical_centered(|ui| {
                                    ui.add_space(4.0);
                                    ui.label(
                                        RichText::new("RealSwap Player")
                                            .size(26.0)
                                            .strong()
                                            .color(TEXT_PRIMARY),
                                    );
                                    ui.add_space(6.0);
                                    ui.label(
                                        RichText::new("Hyper-realistic real-time GPU face-swap media player powered by Rust")
                                            .size(13.0)
                                            .color(TEXT_MUTED),
                                    );
                                    ui.add_space(4.0);
                                    ui.label(
                                        RichText::new("1. Add Reference Face(s)   •   2. Open Video or Webcam   •   3. Swap Live Without Lag")
                                            .size(12.0)
                                            .color(Color32::from_rgb(120, 134, 160)),
                                    );
                                    ui.add_space(20.0);

                                    ui.horizontal(|ui| {
                                        let w = ui.available_width();
                                        ui.add_space(((w - 500.0) * 0.5).max(0.0));
                                        if big_button(ui, "1. Add Reference Face", BG_SURFACE).clicked() {
                                            self.pick_face_file();
                                        }
                                        ui.add_space(10.0);
                                        if big_button(ui, "2. Open Video File", ACCENT).clicked() {
                                            self.pick_video_file();
                                        }
                                        ui.add_space(10.0);
                                        if big_button(ui, "3. Start Webcam", BG_SURFACE).clicked() {
                                            self.toggle_webcam(false);
                                        }
                                    });

                                    ui.add_space(20.0);
                                    // Centered hardware status badges row
                                    ui.horizontal(|ui| {
                                        let gpu_badge = if self.hw_snap.vram_total_mb > 0.0 {
                                            format!("GPU: {} ({:.0} MB)", short_gpu(&self.hw_snap.gpu_name), self.hw_snap.vram_total_mb)
                                        } else {
                                            format!("GPU: {}", snap.active_ep)
                                        };
                                        let cpu_badge = format!("CPU: {} threads", self.hw_snap.cpu_cores);
                                        let ram_badge = format!("RAM: {:.1} GB", self.hw_snap.ram_total_gb);
                                        let ssd_badge = format!("SSD Free: {:.0} GB", self.hw_snap.ssd_free_gb);
                                        let w = ui.available_width();
                                        let est = if snap.sources.is_empty() { 515.0 } else { 615.0 };
                                        ui.add_space(((w - est) * 0.5).max(0.0));
                                        ui.spacing_mut().item_spacing = Vec2::new(8.0, 6.0);
                                        draw_chip(ui, &gpu_badge, SUCCESS);
                                        draw_chip(ui, &cpu_badge, ACCENT);
                                        draw_chip(ui, &ram_badge, ACCENT);
                                        draw_chip(ui, &ssd_badge, TEXT_MUTED);
                                        if !snap.sources.is_empty() {
                                            draw_chip(ui, &format!("{} Face(s) Ready", snap.sources.len()), SUCCESS);
                                        }
                                    });
                                });
                            });
                    });
                }

                // Floating Toast Pill
                if let Some((ref msg, ts)) = self.toast {
                    if ts.elapsed().as_secs_f32() < 3.0 {
                        let center = Pos2::new(stage_rect.center().x, stage_rect.bottom() - 28.0);
                        let galley = ui.painter().layout_no_wrap(
                            msg.clone(),
                            FontId::proportional(12.5),
                            Color32::WHITE,
                        );
                        let rect = Rect::from_center_size(center, galley.size() + Vec2::new(24.0, 12.0));
                        ui.painter().rect_filled(rect, CornerRadius::same(8), Color32::from_rgba_unmultiplied(31, 41, 55, 235));
                        ui.painter().galley(rect.min + Vec2::new(12.0, 6.0), galley, Color32::WHITE);
                    } else {
                        self.toast = None;
                    }
                }
            });

        self.handle_screenshot_step(ctx);
    }
}

fn apply_theme(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::dark();
    visuals.panel_fill = BG_PANEL;
    visuals.window_fill = BG_PANEL;
    visuals.extreme_bg_color = BG_ROOT;
    visuals.widgets.inactive.bg_fill = BG_SURFACE;
    visuals.widgets.inactive.weak_bg_fill = BG_SURFACE;
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0_f32, TEXT_PRIMARY);
    visuals.widgets.hovered.bg_fill = Color32::from_rgb(44, 51, 70);
    visuals.widgets.active.bg_fill = ACCENT;
    visuals.selection.bg_fill = ACCENT;
    ctx.set_visuals(visuals);
}

fn styled_button(ui: &mut egui::Ui, label: &str, bg: Color32, fg: Color32) -> egui::Response {
    ui.add(
        egui::Button::new(RichText::new(label).size(12.0).strong().color(fg))
            .fill(bg)
            .corner_radius(CornerRadius::same(6))
            .min_size(Vec2::new(0.0, 28.0)),
    )
}

fn big_button(ui: &mut egui::Ui, label: &str, bg: Color32) -> egui::Response {
    ui.add(
        egui::Button::new(RichText::new(label).size(13.0).strong().color(Color32::WHITE))
            .fill(bg)
            .corner_radius(CornerRadius::same(8))
            .min_size(Vec2::new(155.0, 38.0)),
    )
}

fn draw_hline(ui: &mut egui::Ui) {
    let rect = ui.available_rect_before_wrap();
    let y = rect.top();
    ui.painter().line_segment(
        [Pos2::new(rect.left(), y), Pos2::new(rect.right(), y)],
        Stroke::new(1.0_f32, BORDER),
    );
    ui.allocate_space(Vec2::new(rect.width(), 1.0));
}

fn draw_hud_pill(ui: &mut egui::Ui, pos: Pos2, text: &str, color: Color32) {
    let galley = ui.painter().layout_no_wrap(
        text.to_string(),
        FontId::monospace(11.5),
        color,
    );
    let rect = Rect::from_min_size(pos, galley.size() + Vec2::new(18.0, 8.0));
    ui.painter().rect_filled(rect, CornerRadius::same(6), Color32::from_rgba_unmultiplied(17, 21, 33, 225));
    ui.painter().rect_stroke(rect, CornerRadius::same(6), Stroke::new(1.0_f32, BORDER), egui::StrokeKind::Inside);
    ui.painter().galley(rect.min + Vec2::new(9.0, 4.0), galley, color);
}

fn draw_chip(ui: &mut egui::Ui, text: &str, dot_color: Color32) {
    egui::Frame::new()
        .fill(BG_SURFACE)
        .stroke(Stroke::new(1.0_f32, BORDER))
        .corner_radius(CornerRadius::same(12))
        .inner_margin(egui::Margin::symmetric(10, 4))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 5.0;
                let (r, _) = ui.allocate_exact_size(Vec2::splat(7.0), Sense::hover());
                ui.painter().circle_filled(r.center(), 3.2, dot_color);
                ui.label(RichText::new(text).size(11.0).color(TEXT_PRIMARY));
            });
        });
}

fn format_bytes(bytes: u64) -> String {
    if bytes < 1024 {
        format!("{bytes} B")
    } else if bytes < 1024 * 1024 {
        format!("{:.0} KB", bytes as f64 / 1024.0)
    } else {
        format!("{:.2} MB", bytes as f64 / (1024.0 * 1024.0))
    }
}

fn format_speed(s: f32) -> String {
    if (s - s.round()).abs() < 0.01 {
        format!("{:.1}x", s)
    } else if ((s * 10.0) - (s * 10.0).round()).abs() < 0.01 {
        format!("{:.1}x", s)
    } else {
        format!("{:.2}x", s)
    }
}

fn format_time(seconds: f64) -> String {
    let s = seconds.max(0.0).round() as u64;
    let h = s / 3600;
    let m = (s % 3600) / 60;
    let sec = s % 60;
    if h > 0 {
        format!("{h}:{m:02}:{sec:02}")
    } else {
        format!("{m:02}:{sec:02}")
    }
}

fn truncate_str(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_string()
    } else {
        let head: String = s.chars().take(max_chars.saturating_sub(1)).collect();
        format!("{head}…")
    }
}

fn short_gpu(name: &str) -> String {
    name.replace("NVIDIA GeForce ", "")
        .replace(" Laptop GPU", "")
        .replace("AMD Radeon ", "")
}
