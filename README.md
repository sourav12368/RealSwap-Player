<div align="center">

# 🎭 RealSwap Player

**A real-time, GPU-accelerated face-swap media player — written in Rust.**

Play any video or open your webcam, pick a reference face, and watch it swapped *live* — with audio in sync, no pre-rendering, no waiting.

[![Build](https://github.com/sourav12368/RealSwap-Player/actions/workflows/build.yml/badge.svg)](https://github.com/sourav12368/RealSwap-Player/actions/workflows/build.yml)
[![Release](https://img.shields.io/github/v/release/sourav12368/RealSwap-Player?include_prereleases&sort=semver&color=3b82f6)](https://github.com/sourav12368/RealSwap-Player/releases)
[![License: MIT](https://img.shields.io/badge/license-MIT-10b981.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/rust-2021-orange?logo=rust)](https://www.rust-lang.org/)
![Platforms](https://img.shields.io/badge/platforms-Windows%20%7C%20Linux%20%7C%20macOS-6366f1)

<img src="docs/screenshot.png" alt="RealSwap Player main window" width="860">

</div>

---

## ✨ Highlights

| | |
| :--- | :--- |
| ⚡ **Live, clock-synced playback** | Frames are swapped as the video plays. Stale frames are dropped when the engine falls behind, so picture and sound stay together like a live stream. |
| 🎥 **Video *and* webcam** | Open any FFmpeg-readable file, or switch to live webcam mode with one click. |
| 🧠 **Four quality modes** | From maximum-FPS *Fast Live* to *HyperReal* with occlusion and semantic masks. |
| 🖥️ **Any GPU** | ONNX Runtime with CUDA, DirectML (Windows) and CoreML (macOS), falling back to CPU automatically. |
| 🎛️ **Instant controls** | Swap on/off, hold-to-compare original, split view, blend & smoothing sliders, colour matching, face selection, speed, loop, snapshot, fullscreen. |
| 📊 **Hardware aware** | Live CPU / GPU / VRAM / RAM / SSD readout and power profiles from *Eco* to *Max Hardware*. |
| 💾 **Smart caching** | Face embeddings and decoded media are cached on disk so reopening is instant. |

## 🧪 Quality modes

| Mode | Swapper | Extras | Best for |
| :--- | :--- | :--- | :--- |
| **Fast Live (256px)** | `hyperswap_1a_256` | fast blending | Highest FPS, modest GPUs |
| **Balanced Live (256px + Mask)** | `hyperswap_1a_256` | `bisenet` semantic mask + LAB colour match | Everyday use |
| **HyperReal (256px + XSeg + BiSeNet)** | `hyperswap_1a_256` | `xseg_3` occlusion + `bisenet` + spatial LAB | Hands, hair & glasses in front of the face |
| **Classic 128px (InSwapper)** | `inswapper_128_fp16` | `xseg_3` occlusion + LAB | Compatibility |

Optional **HD Restore** runs `gfpgan_1.4` on the swapped face, blended by a strength slider.

## 📦 Download

Grab the latest build for your platform from the **[Releases page](https://github.com/sourav12368/RealSwap-Player/releases)**, or from the artifacts of the most recent **[Build workflow run](https://github.com/sourav12368/RealSwap-Player/actions/workflows/build.yml)**.

| Platform | Package | Bundled runtime |
| :--- | :--- | :--- |
| 🪟 Windows x64 | `realswap-player-windows-x64.zip` | ONNX Runtime (CPU) |
| 🐧 Linux x64 | `realswap-player-linux-x64.tar.gz` | ONNX Runtime (CPU) |
| 🍎 macOS Apple Silicon | `realswap-player-macos-arm64.tar.gz` | ONNX Runtime (CPU + CoreML) |
| 🍏 macOS Intel | `realswap-player-macos-x64.tar.gz` | ONNX Runtime (CPU + CoreML, built from source) |

Every package contains the player, a matching ONNX Runtime in `runtime/<platform>/`, and an empty `models/` folder.

> [!NOTE]
> Builds are not code-signed. On macOS run `xattr -dr com.apple.quarantine realswap-player` once after extracting; on Windows choose **More info → Run anyway** in SmartScreen.

## 🚀 Quick start

1. **Install FFmpeg** and make sure `ffmpeg` (and `ffplay`, for audio) are on your `PATH`, or put them in an `ffmpeg/bin/` folder next to the player.
   - Windows: `winget install Gyan.FFmpeg` · macOS: `brew install ffmpeg` · Linux: `sudo apt install ffmpeg`
2. **Add the ONNX models** to the `models/` folder next to the player (see below).
3. **Run** `realswap-player`, click **Add Reference Face**, then **Open Video File** or **Start Webcam**.

Command-line flags:

```bash
realswap-player --face path/to/face.jpg --video path/to/video.mp4
```

## 🧩 Models

RealSwap Player does not ship model weights. Place these ONNX files in `models/` (or `models/checkpoints/`). FP16 variants (`*.fp16.onnx`) are preferred automatically when present.

| File | Purpose | Required |
| :--- | :--- | :---: |
| `scrfd_2.5g.onnx` | Face detection | ✅ |
| `arcface_w600k_r50.onnx` | Face identity embedding | ✅ |
| `hyperswap_1a_256.onnx` | 256px face swapper | ✅ (all modes but Classic) |
| `inswapper_128_fp16.onnx` | 128px face swapper | Classic mode |
| `bisenet_resnet_34.onnx` | Semantic face mask | Balanced / HyperReal |
| `xseg_3.onnx` | Occlusion mask | HyperReal / Classic |
| `gfpgan_1.4.onnx` | Face restoration | HD Restore |

### Where the player looks

| What | Environment variable | Default search paths (next to the exe, cwd, workspace) |
| :--- | :--- | :--- |
| Models | `SWAPREAL_MODELS_DIR` | `models/checkpoints/`, `models/` |
| ONNX Runtime | `SWAPREAL_RUNTIME_DIR` | `runtime/<platform>/`, `runtime/` |
| FFmpeg | — | `ffmpeg/bin/`, `scripts/ffmpeg/bin/`, then `PATH` |

`<platform>` is one of `windows-x64`, `linux-x64`, `macos-arm64`, `macos-x64`.

## ⚡ GPU acceleration

The release packages bundle the **CPU** build of ONNX Runtime so they run everywhere. For full speed, drop a GPU build into `runtime/<platform>/`:

- **NVIDIA (Windows / Linux)** — the `gpu_cuda12` ONNX Runtime package from [microsoft/onnxruntime releases](https://github.com/microsoft/onnxruntime/releases), plus CUDA 12 and cuDNN 9 DLLs/libs in the same folder.
- **Any GPU on Windows** — the DirectML build of ONNX Runtime.
- **Mac** — CoreML is already included in both macOS packages.

At start-up the player tries the GPU execution providers available on your platform and falls back to CPU if none can be loaded.

## ⌨️ Keyboard shortcuts

| Key | Action |
| :---: | :--- |
| `Space` | Play / pause |
| `S` | Toggle face swap |
| `M` | Mute |
| `F` | Fullscreen |
| `Esc` | Leave fullscreen |
| `←` / `→` | Seek back / forward |

## 🛠️ Build from source

Requires a recent stable **Rust** toolchain ([rustup.rs](https://rustup.rs)).

```bash
git clone https://github.com/sourav12368/RealSwap-Player.git
cd RealSwap-Player
cargo build --release
```

The binary lands in `target/release/realswap-player`. ONNX Runtime is loaded dynamically at run time, so nothing GPU-specific is needed to compile — just put the runtime library in `runtime/<platform>/` as described above.

Builds for all three platforms are produced automatically by [GitHub Actions](.github/workflows/build.yml) on every push; pushing a `v*` tag publishes them as a GitHub Release.

## 🗂️ Project layout

```
src/
├── main.rs        CLI parsing, window setup
├── ui.rs          egui interface, controls, shortcuts
├── player.rs      FFmpeg decode pipeline, A/V clock, webcam capture
├── engine.rs      ONNX Runtime sessions: detect → embed → swap → mask → blend
├── imgproc.rs     Alignment, warping, colour transfer, blending
├── audio.rs       ffplay-driven audio playback
├── hardware.rs    CPU / GPU / RAM monitoring, hwaccel probing
├── ssd_cache.rs   On-disk embedding & media cache
├── config.rs      Constants, modes, path discovery
└── onnx_pb.rs     Minimal ONNX protobuf reader

player_gui.py, media_player.py, engine.py   Original Python prototype (legacy)
```

## 🙏 Built with

[egui / eframe](https://github.com/emilk/egui) · [wgpu](https://github.com/gfx-rs/wgpu) · [ort](https://github.com/pykeio/ort) · [ONNX Runtime](https://onnxruntime.ai) · [FFmpeg](https://ffmpeg.org) · [nalgebra](https://nalgebra.org) · [rayon](https://github.com/rayon-rs/rayon)

## ⚖️ Responsible use

Face swapping is powerful. Only use faces and footage you have the right to use, get consent from the people involved, and never use this software to deceive, harass, impersonate, or create non-consensual content. Label manipulated media clearly when you share it. You are responsible for complying with the laws where you live.

## 📄 License

Released under the [MIT License](LICENSE). Model weights are distributed separately under their own licenses.
