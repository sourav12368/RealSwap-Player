//! Cross-platform FFmpeg/FFplay synchronized audio playback controller.

use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};

use crate::hardware::configure_hidden_cmd;

pub struct AudioPlayer {
    ffplay_bin: Option<PathBuf>,
    media_path: Option<PathBuf>,
    child: Option<Child>,
    volume: u8,
    muted: bool,
    speed: f32,
    playing: bool,
    last_start_s: f64,
}

impl AudioPlayer {
    pub fn new(ffmpeg_bin: Option<&Path>) -> Self {
        let ffplay_bin = ffmpeg_bin.and_then(|ff| {
            let name = if cfg!(target_os = "windows") {
                "ffplay.exe"
            } else {
                "ffplay"
            };
            let sibling = ff.parent().map(|d| d.join(name));
            if let Some(p) = sibling {
                if p.is_file() {
                    return Some(p);
                }
            }
            find_in_path(name)
        });

        Self {
            ffplay_bin,
            media_path: None,
            child: None,
            volume: 100,
            muted: false,
            speed: 1.0,
            playing: false,
            last_start_s: 0.0,
        }
    }

    pub fn load(&mut self, path: Option<PathBuf>) {
        self.stop();
        self.media_path = path;
        self.last_start_s = 0.0;
    }

    pub fn is_available(&self) -> bool {
        self.ffplay_bin.is_some()
    }

    pub fn play_from(&mut self, pos_s: f64) {
        self.stop_process();
        let (Some(ref ffplay), Some(ref media)) = (&self.ffplay_bin, &self.media_path) else {
            return;
        };
        let eff_vol = if self.muted { 0 } else { self.volume.min(100) };
        let spd = self.speed.clamp(0.5, 2.0);
        let atempo = format!("atempo={spd:.3}");

        let mut cmd = Command::new(ffplay);
        cmd.args(["-nodisp", "-autoexit", "-loglevel", "quiet"])
            .arg("-ss")
            .arg(format!("{:.3}", pos_s.max(0.0)))
            .arg("-volume")
            .arg(eff_vol.to_string())
            .arg("-af")
            .arg(&atempo)
            .arg("-i")
            .arg(media)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        configure_hidden_cmd(&mut cmd);

        if let Ok(child) = cmd.spawn() {
            self.child = Some(child);
            self.playing = true;
            self.last_start_s = pos_s.max(0.0);
        }
    }

    pub fn stop(&mut self) {
        self.stop_process();
        self.playing = false;
    }

    pub fn set_volume(&mut self, volume: u8, muted: bool, current_pos_s: f64, is_playing: bool) {
        let changed = self.volume != volume || self.muted != muted;
        self.volume = volume.min(100);
        self.muted = muted;
        if changed && is_playing {
            self.play_from(current_pos_s);
        }
    }

    pub fn set_speed(&mut self, speed: f32, current_pos_s: f64, is_playing: bool) {
        let clamped = speed.clamp(0.5, 2.0);
        let changed = (self.speed - clamped).abs() > 0.01;
        self.speed = clamped;
        if changed && is_playing {
            self.play_from(current_pos_s);
        }
    }

    pub fn last_start_s(&self) -> f64 {
        self.last_start_s
    }

    fn stop_process(&mut self) {
        if let Some(mut c) = self.child.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

impl Drop for AudioPlayer {
    fn drop(&mut self) {
        self.stop_process();
    }
}

fn find_in_path(name: &str) -> Option<PathBuf> {
    let paths = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&paths) {
        let p = dir.join(name);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}
