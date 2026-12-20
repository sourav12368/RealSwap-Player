#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod audio;
mod config;
mod engine;
mod hardware;
mod imgproc;
mod onnx_pb;
mod player;
mod ssd_cache;
mod ui;

use std::path::PathBuf;

use eframe::egui_wgpu::{wgpu, WgpuConfiguration, WgpuSetup, WgpuSetupCreateNew};

use crate::config::{APP_NAME, WINDOW_DEFAULT_SIZE, WINDOW_MIN_SIZE};
use crate::ui::RealSwapApp;

struct CliArgs {
    video: Option<PathBuf>,
    faces: Vec<PathBuf>,
    screenshot: Option<PathBuf>,
}

fn parse_args() -> CliArgs {
    let args: Vec<String> = std::env::args().collect();
    let mut video = None;
    let mut faces = Vec::new();
    let mut screenshot = None;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--video" => {
                if i + 1 < args.len() {
                    video = Some(PathBuf::from(&args[i + 1]));
                    i += 1;
                }
            }
            "--face" => {
                if i + 1 < args.len() {
                    faces.push(PathBuf::from(&args[i + 1]));
                    i += 1;
                }
            }
            "--screenshot" => {
                if i + 1 < args.len() {
                    screenshot = Some(PathBuf::from(&args[i + 1]));
                    i += 1;
                }
            }
            other if !other.starts_with('-') && video.is_none() => {
                video = Some(PathBuf::from(other));
            }
            _ => {}
        }
        i += 1;
    }
    CliArgs {
        video,
        faces,
        screenshot,
    }
}

fn main() -> eframe::Result<()> {
    let cli = parse_args();
    let is_screenshot = cli.screenshot.is_some();

    // Keep GUI compositing on integrated GPU (LowPower) so dedicated NVIDIA/AMD GPU VRAM stays 100% free for AI face swapping.
    let wgpu_options = WgpuConfiguration {
        wgpu_setup: WgpuSetup::CreateNew(WgpuSetupCreateNew {
            power_preference: wgpu::PowerPreference::LowPower,
            ..Default::default()
        }),
        ..Default::default()
    };

    let mut viewport = egui::ViewportBuilder::default()
        .with_title(APP_NAME)
        .with_inner_size(WINDOW_DEFAULT_SIZE)
        .with_min_inner_size(WINDOW_MIN_SIZE);

    if is_screenshot {
        viewport = viewport.with_active(false);
        #[cfg(target_os = "windows")]
        {
            viewport = viewport.with_window_level(egui::WindowLevel::AlwaysOnBottom);
        }
    }

    #[cfg_attr(not(target_os = "macos"), allow(unused_mut))]
    let mut native_options = eframe::NativeOptions {
        renderer: eframe::Renderer::Wgpu,
        wgpu_options,
        viewport,
        ..Default::default()
    };

    #[cfg(target_os = "macos")]
    if is_screenshot {
        native_options.event_loop_builder = Some(Box::new(|builder| {
            use winit::platform::macos::EventLoopBuilderExtMacOS;
            builder.with_activate_ignoring_other_apps(false);
        }));
    }

    let video = cli.video;
    let faces = cli.faces;
    let screenshot = cli.screenshot;

    eframe::run_native(
        APP_NAME,
        native_options,
        Box::new(move |cc| Ok(Box::new(RealSwapApp::new(cc, video, faces, screenshot)))),
    )
}
