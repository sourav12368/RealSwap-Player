//! Cross-platform hardware discovery & live CPU/GPU/RAM/SSD telemetry.

use std::path::Path;
use std::process::Command;
use std::time::{Duration, Instant};

use sysinfo::{Disks, System};

#[cfg(windows)]
use std::os::windows::process::CommandExt;

#[cfg(windows)]
pub const CREATE_NO_WINDOW: u32 = 0x0800_0000;

pub fn configure_hidden_cmd(cmd: &mut Command) {
    #[cfg(windows)]
    {
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    let _ = cmd;
}

#[derive(Clone, Debug, Default)]
pub struct HardwareSnapshot {
    pub cpu_name: String,
    pub cpu_cores: usize,
    pub cpu_usage_pct: f32,
    pub ram_used_gb: f32,
    pub ram_total_gb: f32,
    pub gpu_name: String,
    pub gpu_util_pct: Option<f32>,
    pub vram_used_mb: f32,
    pub vram_total_mb: f32,
    pub ssd_free_gb: f32,
    pub ssd_total_gb: f32,
    pub hw_accels: Vec<String>,
    pub active_ep: String,
    pub wgpu_adapter: String,
}

pub struct HardwareMonitor {
    sys: System,
    disks: Disks,
    last_refresh: Instant,
    last_gpu_poll: Instant,
    gpu_name: String,
    gpu_util_pct: Option<f32>,
    vram_used_mb: f32,
    vram_total_mb: f32,
    cpu_name: String,
    cpu_cores: usize,
    hw_accels: Vec<String>,
}

impl HardwareMonitor {
    pub fn new(ffmpeg_bin: Option<&Path>) -> Self {
        let mut sys = System::new_all();
        sys.refresh_cpu_all();
        sys.refresh_memory();
        let disks = Disks::new_with_refreshed_list();

        let cpu_name = sys
            .cpus()
            .first()
            .map(|c| c.brand().trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "Unknown CPU".to_string());
        let cpu_cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(sys.cpus().len().max(1));

        let hw_accels = probe_ffmpeg_hwaccels(ffmpeg_bin);
        let (gpu_name, gpu_util_pct, vram_used_mb, vram_total_mb) = query_nvidia_smi()
            .unwrap_or_else(|| ("Integrated / Auto GPU".to_string(), None, 0.0, 0.0));

        Self {
            sys,
            disks,
            last_refresh: Instant::now() - Duration::from_secs(10),
            last_gpu_poll: Instant::now(),
            gpu_name,
            gpu_util_pct,
            vram_used_mb,
            vram_total_mb,
            cpu_name,
            cpu_cores,
            hw_accels,
        }
    }

    pub fn poll(
        &mut self,
        cache_root: &Path,
        active_ep: &str,
        wgpu_adapter: &str,
    ) -> HardwareSnapshot {
        if self.last_refresh.elapsed() >= Duration::from_millis(850) {
            self.sys.refresh_cpu_usage();
            self.sys.refresh_memory();
            self.disks.refresh(false);
            self.last_refresh = Instant::now();
        }
        if self.last_gpu_poll.elapsed() >= Duration::from_secs(2) {
            if let Some((name, util, used, total)) = query_nvidia_smi() {
                self.gpu_name = name;
                self.gpu_util_pct = util;
                self.vram_used_mb = used;
                self.vram_total_mb = total;
            }
            self.last_gpu_poll = Instant::now();
        }

        let cpu_usage_pct = self.sys.global_cpu_usage();
        let ram_used_gb = self.sys.used_memory() as f32 / (1024.0 * 1024.0 * 1024.0);
        let ram_total_gb = (self.sys.total_memory() as f32 / (1024.0 * 1024.0 * 1024.0)).max(0.1);

        let (ssd_free_gb, ssd_total_gb) = pick_disk_for_path(&self.disks, cache_root);

        HardwareSnapshot {
            cpu_name: self.cpu_name.clone(),
            cpu_cores: self.cpu_cores,
            cpu_usage_pct,
            ram_used_gb,
            ram_total_gb,
            gpu_name: self.gpu_name.clone(),
            gpu_util_pct: self.gpu_util_pct,
            vram_used_mb: self.vram_used_mb,
            vram_total_mb: self.vram_total_mb,
            ssd_free_gb,
            ssd_total_gb,
            hw_accels: self.hw_accels.clone(),
            active_ep: active_ep.to_string(),
            wgpu_adapter: wgpu_adapter.to_string(),
        }
    }

    pub fn preferred_ffmpeg_hwaccel(&self) -> Option<&'static str> {
        let candidates: &[&str] = if cfg!(target_os = "macos") {
            &["videotoolbox"]
        } else if cfg!(target_os = "windows") {
            &["cuda", "d3d11va", "dxva2"]
        } else {
            &["cuda", "vaapi", "qsv"]
        };
        for c in candidates {
            if self.hw_accels.iter().any(|h| h.eq_ignore_ascii_case(c)) {
                return Some(c);
            }
        }
        None
    }
}

fn pick_disk_for_path(disks: &Disks, target: &Path) -> (f32, f32) {
    let mut best: Option<(usize, u64, u64)> = None;
    let abs = std::fs::canonicalize(target).unwrap_or_else(|_| target.to_path_buf());
    for d in disks.list() {
        let mp = d.mount_point();
        if abs.starts_with(mp) {
            let len = mp.as_os_str().len();
            if best.map(|(b, _, _)| len > b).unwrap_or(true) {
                best = Some((len, d.available_space(), d.total_space()));
            }
        }
    }
    if let Some((_, free, total)) = best.or_else(|| {
        disks
            .list()
            .first()
            .map(|d| (0, d.available_space(), d.total_space()))
    }) {
        (
            free as f32 / (1024.0 * 1024.0 * 1024.0),
            total as f32 / (1024.0 * 1024.0 * 1024.0),
        )
    } else {
        (0.0, 0.0)
    }
}

fn query_nvidia_smi() -> Option<(String, Option<f32>, f32, f32)> {
    let mut cmd = Command::new("nvidia-smi");
    cmd.args([
        "--query-gpu=name,utilization.gpu,memory.used,memory.total",
        "--format=csv,noheader,nounits",
    ]);
    configure_hidden_cmd(&mut cmd);
    let out = cmd.output().ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let line = text.lines().next()?.trim();
    let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
    if parts.len() < 4 {
        return None;
    }
    let name = parts[0].to_string();
    let util = parts[1].parse::<f32>().ok();
    let used = parts[2].parse::<f32>().ok().unwrap_or(0.0);
    let total = parts[3].parse::<f32>().ok().unwrap_or(0.0);
    Some((name, util, used, total))
}

fn probe_ffmpeg_hwaccels(ffmpeg_bin: Option<&Path>) -> Vec<String> {
    let Some(bin) = ffmpeg_bin else {
        return Vec::new();
    };
    let mut cmd = Command::new(bin);
    cmd.args(["-hide_banner", "-hwaccels"]);
    configure_hidden_cmd(&mut cmd);
    let Ok(out) = cmd.output() else {
        return Vec::new();
    };
    let text = String::from_utf8_lossy(&out.stdout);
    text.lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.ends_with(':'))
        .map(String::from)
        .collect()
}
