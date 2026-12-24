<div align="center">

<p>
  <img src="docs/assets/hero.svg" alt="ImmersiveVR — Real-Time 2D-to-3D Desktop Streaming & Native OpenXR PCVR" width="100%" />
</p>

<p>
  <a href="README.md">中文</a> · <strong>English</strong>
</p>

<p>
  <a href="https://github.com/xkeyC/ImmersiveVR/releases/latest">
    <img alt="Latest Release" src="https://img.shields.io/github/v/release/xkeyC/ImmersiveVR?label=Download&amp;style=for-the-badge&amp;logo=github&amp;logoColor=white&amp;labelColor=141714&amp;color=2f5d3a" />
  </a>
  <a href="https://github.com/xkeyC/ImmersiveVR/releases/tag/models-v0.0.2">
    <img alt="Models v0.0.2" src="https://img.shields.io/badge/Models-v0.0.2-3b7a57?style=for-the-badge&amp;labelColor=141714" />
  </a>
  <a href="#nixos-recommended-on-linux">
    <img alt="NixOS Flake" src="https://img.shields.io/badge/NixOS-Flake_Ready-2f5d3a?style=for-the-badge&amp;logo=nixos&amp;logoColor=white&amp;labelColor=141714" />
  </a>
  <a href="LICENSE-MIT">
    <img alt="MIT / Apache-2.0" src="https://img.shields.io/badge/License-MIT_%2F_Apache--2.0-244032?style=for-the-badge&amp;labelColor=141714" />
  </a>
</p>

<p>
  <img alt="Rust 1.95" src="https://img.shields.io/badge/Rust-1.95-dfede5?style=flat-square&amp;logo=rust&amp;logoColor=dfede5&amp;labelColor=141714&amp;color=244032" />
  <img alt="CUDA 13 & TensorRT 10" src="https://img.shields.io/badge/GPU-CUDA_13_%7C_TensorRT_10-8bcbb1?style=flat-square&amp;logo=nvidia&amp;logoColor=8bcbb1&amp;labelColor=141714&amp;color=1c3629" />
  <img alt="NVENC H.265 / AV1" src="https://img.shields.io/badge/NVENC-H.265_%2F_AV1_HDR10-8bcbb1?style=flat-square&amp;labelColor=141714&amp;color=1c3629" />
  <img alt="OpenXR / Vulkan / WebXR" src="https://img.shields.io/badge/Clients-OpenXR_%7C_Vulkan_%7C_WebXR-86c7c5?style=flat-square&amp;labelColor=141714&amp;color=1b3638" />
</p>

<p>
  <a href="#client-modes"><strong>Client Modes</strong></a> ·
  <a href="#feature-support">Features</a> ·
  <a href="#installation--usage">Install &amp; Usage</a> ·
  <a href="#in-vr-controls">In-VR Controls</a> ·
  <a href="#how-it-works">Pipeline</a> ·
  <a href="#performance">Benchmarks</a> ·
  <a href="#building-from-source">Build</a>
</p>

<br />

<table>
  <tr>
    <td align="center" width="25%">
      <h3>8–10 ms</h3>
      <sub>Capture → NVENC median<br/>(RTX 4090 at 1440p / 4K)</sub>
    </td>
    <td align="center" width="25%">
      <h3>4K · 240 Hz</h3>
      <sub>1440p / 2160p per eye<br/>Full 3D recomputed every frame</sub>
    </td>
    <td align="center" width="25%">
      <h3>10-bit HDR10</h3>
      <sub>End-to-end HDR10 streaming<br/>Calibratable BT.2446A PQ</sub>
    </td>
    <td align="center" width="25%">
      <h3>100% Pure Rust</h3>
      <sub>Zero Unity · 3 native clients<br/>Android OpenXR · WebXR · PCVR</sub>
    </td>
  </tr>
</table>

</div>

<br />

ImmersiveVR is a high-performance real-time 2D-to-3D converter. It turns your Windows or Linux desktop into stereoscopic 3D in real time and streams it over LAN to VR headsets such as PICO or Meta Quest (via the native **Android OpenXR APK** or zero-install **WebXR browser**), or renders directly to PCVR headsets via the native **OpenXR PCVR client (`ivr-pcvr`)**. Capture, depth estimation, stereo rendering and encoding all stay in GPU memory, supporting 1440p / 4K high-refresh-rate and **HDR10** streaming with ~8–10 ms capture-to-encode latency on an RTX 4090 (see [Performance](#performance)).

By default, the PC estimates temporally stable metric depth with the **Pico recurrent FP16 model (`1024×576`)** and synthesizes both eyes with a **CUDA 3D scanline mesh renderer** (`--stereo-mode pico`), while Depth-Anything-V2-Small + [iw3](https://github.com/nagadomi/nunif) mlbw_l2 remains available (`--depth-model dav2s --stereo-mode iw3`). NVENC encodes directly from VRAM (H.265 / AV1, including 10-bit HDR10). All three clients are pure Rust with zero Unity dependency.

> If you play VR on Linux, you may also like my other projects:
> [pico-connect-linux](https://github.com/xkeyC/pico-connect-linux) (open-source Linux PICO Connect with DP-VR and face/eye tracking) and
> [starsector-vr](https://github.com/xkeyC/starsector-vr) (OpenXR VR mod for Starsector).

---

## Client Modes

| Mode | PC side | Headset side | Pipeline & best for |
| :--- | :--- | :--- | :--- |
| **Android OpenXR APK** *(recommended)* | `immersive-vr` | `ImmersiveVR-v0.0.3-android-openxr.apk` | Pure Rust + OpenXR + Vulkan + MediaCodec hardware decode + AAudio; best for 4K, high refresh rates & HDR10 on PICO / Quest / Android XR |
| **WebXR browser** | `immersive-vr` | Open `https://<PC IP>:13256` in browser | Zero-install quick start via WebCodecs hardware decode + WebXR stereo cylinder layer |
| **Native PCVR** ([`ivr-pcvr`](#pcvr-client)) | `ivr-pcvr` | SteamVR / VDXR / Pimax / Meta Link / Monado / WiVRn / ALVR | Pure Rust + OpenXR + Vulkan (Windows / Linux); zero video encoding via CUDA-Vulkan external memory sharing |

## Feature Support

| Area | Details | Status |
| :--- | :--- | :---: |
| **Real-time 2D to 3D** | Defaults to Pico recurrent FP16 depth (`1024×576`, override via `--depth-size`) + continuous CUDA 3D mesh stereo projection for clean silhouettes without ghosting; optional `dav2s` + `iw3 mlbw_l2` | ✅ |
| **Zero-copy desktop capture** | Windows WGC D3D11 → CUDA; Linux zero-copy DRM/KMS via `ivr-kms-fd` with Wayland PipeWire fallback (EGL/GL → CUDA) | ✅ |
| **End-to-end HDR10** | Automatically streams 10-bit HDR10 when the PC display is in HDR mode; OpenXR clients include calibratable ITU-R BT.2446 Method A PQ luminance mapping (0–1000 nits) plus a one-click fixed BT.2390 HDR→SDR mode | ✅ |
| **Low latency & pacing** | Encoder tuning follows [Sunshine](https://github.com/LizardByte/Sunshine) with on-demand keyframes; VR panel switches refresh rate live (30 / 60 / 120 / 144 / 240 Hz, matching headset refresh rate by default) | ✅ |
| **Synchronized audio** | Low-latency PC audio streaming on Windows (WASAPI) and Linux (PipeWire / PulseAudio), with automatic PC speaker mute while streaming (on by default) | ✅ |
| **Persistent VR controls** | Live resolution (1080p / 1440p / 2160p), refresh rate, codec (H.265 / AV1), bitrate (10–300 Mbps, default 100 Mbps), HDR, 3D strength, convergence, screen geometry & 9-key numeric pad; all saved automatically | ✅ |
| **Passthrough** | Watch the virtual 3D screen inside your real room with adjustable background opacity where supported | ✅ |

Documentation:

- [OpenXR clients architecture & build guide](docs/openxr-clients.md)
- [Depth-to-stereo synthesis notes](docs/depth-to-stereo.md)
- [OpenXR client research notes](docs/openxr-research.md)

## Requirements

| | Requirement |
| :--- | :--- |
| **OS** | Windows 10 2004+ / Windows 11 (x64), or Linux (x86_64, Wayland / X11; `ivr-kms-fd` recommended for flicker-free DRM/KMS capture) |
| **GPU** | NVIDIA RTX 20 series or newer (AV1 encoding requires RTX 40 series), with a driver supporting CUDA 13 |
| **Headset** | PICO 4 / 4 Ultra, Meta Quest 3 / 3S, or other Android OpenXR headsets (native APK recommended; WebXR browser also supported), or any OpenXR PCVR headset |
| **Network** | PC and headset on the same LAN; a wired PC and a Wi-Fi 6 / 6E headset are recommended |

---

## Installation & Usage

### NixOS (recommended on Linux)

The repository ships a Nix flake and NixOS module bundling `immersive-vr`, `ivr-pcvr`, pre-exported models, `ONNX Runtime 1.30.0 (CUDA 13)`, `TensorRT 10.16`, and the `cap_sys_admin+ep` wrapper for `ivr-kms-fd`:

```nix
# flake.nix
inputs.immersive-vr.url = "github:xkeyC/ImmersiveVR";

# configuration.nix (with `inputs` passed to your modules)
imports = [ inputs.immersive-vr.nixosModules.default ];
programs.immersive-vr = {
  enable = true;        # installs immersive-vr, ivr-pcvr, models & CUDA 13 / TensorRT 10 runtime
  capSysAdmin = true;   # grants cap_sys_admin+ep to ivr-kms-fd for zero-copy DRM/KMS + HDR10 capture
  openFirewall = true;  # opens TCP/UDP port 13256
  # autoStart = false;  # set to true to auto-start the systemd user service on graphical login
};
```

### Prebuilt Packages (Windows / Linux / Android)

#### 1. Download and extract into one folder

Programs, models and runtime libraries are published as three separate Releases. Download what you need and **extract everything into the same directory** (models and runtimes rarely change, so upgrades usually only replace the programs archive):

| Release | File | Contents | Needed |
| :--- | :--- | :--- | :--- |
| [Programs v0.0.3](../../releases/tag/v0.0.3) | `ImmersiveVR-v0.0.3-windows-x64.zip` | Windows: `immersive-vr.exe`, `ivr-pcvr.exe` + VC++ runtime | Windows required |
| | `ImmersiveVR-v0.0.3-linux-x64.tar.gz` | Linux: `immersive-vr`, `ivr-kms-fd`, `ivr-pcvr` | Linux required |
| | `ImmersiveVR-v0.0.3-android-openxr.apk` | Standalone Android OpenXR APK (PICO / Quest / Android XR; recommended for 4K & HDR10) | Standalone recommended |
| [Models models-v0.0.2](../../releases/tag/models-v0.0.2) | `ImmersiveVR-models-v0.0.2.zip` | `models/depth/` (Pico `1024×576` & `770×434` FP16, Depth-Anything-V2-Small), `models/stereo/` (iw3 mlbw_l2) | Required |
| [Runtime runtime-v0.0.2](../../releases/tag/runtime-v0.0.2) | `ImmersiveVR-runtime-v0.0.2-windows-x64.zip` | Windows `runtime/ort/`: ONNX Runtime 1.30.0 (CUDA 13), CUDA 13, cuDNN 9 | Windows required |
| | `ImmersiveVR-runtime-tensorrt-v0.0.2-windows-x64.zip` | Windows `runtime/ort/`: TensorRT 10.16 (CUDA 13, RTX 20 / 30 / 40 / 50 series) | Windows recommended |

> [!NOTE]
> **TensorRT is optional**: without it the models fall back to CUDA; with it depth inference runs about 2× faster. On first run TensorRT builds engines for your GPU (a few minutes) and caches them under `models/`.
> On non-NixOS Linux, run `python3 scripts/fetch_onnxruntime.py` or point `ORT_DYLIB_PATH` at system CUDA 13 / cuDNN 9 / TensorRT 10 libraries.

Resulting layout (Windows example):

```text
ImmersiveVR/
├─ immersive-vr.exe       streaming server (for Android OpenXR APK & WebXR browser)
├─ ivr-pcvr.exe           native OpenXR PCVR client (no video encoding)
├─ runtime/ort/…          ONNX Runtime, CUDA 13, cuDNN 9 (and optional TensorRT 10)
└─ models/
   ├─ depth/…             pico_1024x576_fp16.onnx, etc.
   └─ stereo/…
```

On Linux, grant DRM capture capability to `ivr-kms-fd` once to eliminate Wayland capture flicker and enable HDR10 metadata capture:

```bash
sudo setcap cap_sys_admin+ep ./ivr-kms-fd
```

#### 2. Start the server

Run `immersive-vr` (`immersive-vr.exe` on Windows) from that directory. On first run, allow it through Windows Firewall on **private networks**. The log prints the listening address:

```text
serving on https://192.168.1.20:13256/
```

> [!TIP]
> On the PC itself, open `https://localhost:13256` and press **预览 (Preview)** to view both eyes side by side and test the panel with the mouse.

#### 3. Connect from your headset

- **Option A: Android OpenXR APK (recommended)**
  Install `ImmersiveVR-v0.0.3-android-openxr.apk` on your PICO, Quest, or Android XR headset, launch it, and enter the PC's LAN IP printed in the log for 4K high-refresh-rate and 10-bit HDR10 streaming.
- **Option B: WebXR browser (zero-install)**
  1. Open `https://<PC IP>:13256` in the headset browser.
  2. Accept the auto-generated self-signed certificate once (*Advanced → Proceed*).
  3. Toggle **Passthrough** if you want to see your room, then press **进入 VR (Enter VR)**. You can also install the page as an app from the browser menu.

### PCVR Client

`ivr-pcvr` (`ivr-pcvr.exe` on Windows) is a pure Rust native OpenXR + Vulkan PCVR client for Windows and Linux with zero Unity dependency. It runs the same GPU 2D-to-3D pipeline in-process and submits both eye textures directly to OpenXR via CUDA-Vulkan external memory—no video encoding and no browser. Compatible with SteamVR, VDXR, Pimax, Meta Link, Monado, WiVRn, and ALVR.

1. Prepare programs, models and runtime as shown in [Prebuilt Packages](#1-download-and-extract-into-one-folder) or the NixOS module (`ivr-pcvr` is included).
2. Start your PC OpenXR runtime and make sure it is active.
3. Run `ivr-pcvr` (supports `--depth-model`, `--depth-size`, `--fps`, `--monitor`, etc.; see `ivr-pcvr --help`).
4. Toggle the VR panel with the menu or grip button to adjust resolution, 3D strength, convergence, and screen geometry; settings persist automatically. See [docs/openxr-clients.md](docs/openxr-clients.md) for details.

---

## In-VR Controls

- Point the controller ray at the panel and pull the trigger, or pinch with hand tracking.
- Press the grip button to show or hide the panel; while hidden, a trigger pull or pinch brings it back.
- The header shows live resolution, frame rate, bitrate and latency. "收 / 显" are capture-to-received and capture-to-displayed times, corrected for PC–headset clock offset.

| Control | Behaviour |
| :--- | :--- |
| **Resolution / refresh / codec / bitrate** | 1080p / 1440p / 2160p, 30–240 Hz, H.265 / AV1, 10–300 Mbps (default 100 Mbps); changing resolution or codec restarts the PC encoder and automatically falls back if unsupported |
| **HDR & luminance range** | Toggle HDR10, calibrate ITU-R BT.2446 Method A min/max nits (0–1000), or switch to fixed BT.2390 HDR→SDR tone mapping |
| **3D strength** | Adjusts stereoscopic depth intensity (default `0.5%`); lower it if straining |
| **Convergence** | `0` pops the image out of the screen; `1` pushes it behind the screen |
| **Distance / width / curvature / height** | Shapes and positions the virtual screen; **Recenter** brings it back in front of you |
| **Background opacity** *(passthrough)* | `100%` shows the full room, `0%` hides it completely; steps in `5%` increments (click past either end for `0%` / `100%`) |
| **Mute PC** | Mutes PC speakers while streaming (on by default) and restores their prior state on disconnect or exit |

### Command Line

Common options are listed below; run `immersive-vr --help` for the full reference:

| Option | Default | Meaning |
| :--- | :--- | :--- |
| `--resolution` | `1440` | Initial stream resolution (`1080` / `1440` / `2160`, clamped to display resolution) |
| `--codec` | `hevc` | Initial codec: `hevc` or `av1` |
| `--bitrate` | `100` | Initial bitrate in Mbit/s (`10–300`; switchable live in VR) |
| `--fps` | `60` | Initial output frame rate (switchable live in VR: `30 / 60 / 120 / 144 / 240` Hz) |
| `--preset` | `1` | NVENC preset: `1` fastest & lowest latency, `7` highest quality per bit |
| `--depth-model` | `pico` | Depth model family: `pico` (default) or `dav2s` |
| `--depth-size` | by model | Depth input size (`WxH` or width shorthand like `1024` / `770`); default `1024x576` for `pico`, `770x434` for `dav2s` |
| `--stereo-mode` | `pico` | Stereo synthesis: `pico` (CUDA 3D mesh) or `iw3` (mlbw_l2) |
| `--monitor` | `0` | Monitor to capture: `0` = primary, otherwise 1-based index |
| `--listen` | `0.0.0.0:13256` | Address to serve on |
| `--mute-pc` | `true` | Mute PC speakers by default while streaming (also toggleable in VR) |
| `--divergence` / `--convergence` | `2` / `0.5` | Initial 3D strength and convergence |
| `--providers` | `trt,cuda,dml,cpu` | Inference providers tried in order |
| `--http` | off | Plain HTTP instead of HTTPS (WebXR only works on `http://localhost`, e.g. via `adb reverse`) |

<details>
<summary><strong>Troubleshooting</strong></summary>

- **Headset cannot open the page**: verify PC and headset are on the same LAN, private-network firewall access is allowed, and the URL starts with `https://`.
- **"Cannot decode"**: switch codec in the VR panel (Quest 3 hardware-decodes both H.265 and AV1).
- **High latency or stutter**: lower resolution or bitrate, wire the PC to the router, and use 5 GHz or 6 GHz Wi-Fi close to the AP.
- **3D too strong or too weak**: tune **3D strength** in the panel; lower it if uncomfortable.

</details>

---

## How It Works

Every stage stays in GPU memory with zero-copy handoff, paced on a steady output clock and routed either to NVENC LAN streaming or directly to local OpenXR:

<p align="center">
  <img src="docs/assets/pipeline.svg" alt="ImmersiveVR Zero-Copy GPU Pipeline Architecture" width="100%" />
</p>

---

## Performance

### Test Setup

- **Hardware**: RTX 4090, 4K 240 Hz primary monitor, driver 616.56.
- **Runtime**: ONNX Runtime 1.30 (CUDA 12) + TensorRT 10.16; NVENC preset P1, H.265.
- **Workload**: `--synthetic` 4K scrolling pattern (every frame changing horizontally like a fast-moving game, heavier than a typical desktop).
- **Latency measurement**: measured on the same PC with headless Chrome as client; excludes Wi-Fi transit and headset decode time.

### Stage Times (every frame new, 60 fps output)

| Stage | 1440p per eye (`2560×2880` frame) | 2160p per eye (`3840×4320` frame) |
| :--- | :---: | :---: |
| New frames / s | 60 | 60 |
| GPU load | ~48% | ~48% |
| Capture scaled to eye size (GPU) | 0.14 ms | 0 ms (matches capture size, shared) |
| Depth model (TensorRT, incl. normalization) | ~3.4 ms | ~3.6 ms |
| mlbw_l2 stereo fields (TensorRT) | ~2.3 ms | ~3.4 ms |
| Eye rendering (CUDA kernel) | 0.12 ms | 0.20 ms |
| NVENC encode (P1) | 2.9 ms | 5.3 ms |
| **Capture to encoded (median)** | **~8 ms** | **~10 ms** |
| Capture to browser received / displayed | 9–11 ms / 12–15 ms | — |

Measured bitrate is ~48 Mbit/s at 1440p (target 60) and 82–100 Mbit/s at 2160p; both H.265 and AV1 decode at 60 fps in the browser.

<details>
<summary><strong>More benchmarks: frame pacing, frame sizes & before/after optimization</strong></summary>

#### Frame Pacing (60 fps output across source refresh rates)

| Source | Output | Arrival gaps p10 / median / p90 | Capture to encoded |
| :--- | :---: | :---: | :---: |
| 60 Hz | 60.0 fps | 16.2 / 16.7 / 17.1 ms | 4.5 ms |
| 144 Hz | 60.0 fps | 15.9 / 16.7 / 17.4 ms | 7.7 ms |
| 240 Hz (1440p) | 60.0 fps | 16.2 / 16.6 / 17.2 ms | 7.8 ms |
| 240 Hz (2160p) | 60.0 fps | 16.1 / 16.7 / 17.2 ms | 10.2 ms |

#### Encoded Frame Sizes (2160p, 11 s)

Frames averaged `167 KB` with a maximum of `183 KB`, containing only the single keyframe requested on connect. No frame exceeds a single frame-time budget, avoiding periodic keyframe stutter.

#### Before & After Optimization

| Metric | First version | Current |
| :--- | :--- | :--- |
| New frames / s at 1440p | ~52 (visible drops) | **60** |
| New frames / s at 2160p | ~29 | **60** |
| GPU load at 1440p | 60–88% | **~48%** (with depth & stereo now on every frame) |
| Encoder input → client received | 32 ms (ffmpeg pipe) | **~4 ms** (in-process NVENC) |
| Eye rendering at 2160p | 17.8 ms (ONNX graph) | **0.2 ms** (CUDA kernel) |
| Depth / stereo models | 4.1 / 5.0 ms (CUDA) | **1.9 / 2.3 ms** (TensorRT, standalone) |
| Encode at 1440p | 5.4 ms (P4) | **2.9 ms** (P1 + two-pass) |
| Keyframes | 1/s, up to ~15× average frame size | **On demand**, never larger than one frame budget |

</details>

---

## Building from Source

### Prerequisites

- Windows 10/11 x64 or Linux x86_64 with an NVIDIA GPU and driver supporting CUDA 13.
- [Rust](https://rustup.rs/): `rust-toolchain.toml` pins `1.95.0`, installed automatically by `rustup`.
- ONNX Runtime 1.30.0 GPU (CUDA 13): `python scripts/fetch_onnxruntime.py` downloads and SHA-256 verifies it into `runtime/ort/`, paired with CUDA 13 + cuDNN 9 (and optional TensorRT 10). Nix users can enter `nix develop` (desktop) or `nix develop .#android` (Android OpenXR APK).
- CUDA Toolkit: only needed to regenerate `kernels.ptx` after editing `kernels.cu`; precompiled PTX is checked in.

### Build

```bash
cargo build --release -p immersive-vr -p ivr-pcvr
```

Binaries land in `target/release/` (`immersive-vr`, `ivr-pcvr`, plus `ivr-kms-fd` on Linux). Run from the repository root, they load models from `models/` and ONNX Runtime from `runtime/ort/` by default.

If runtime libraries live elsewhere, list them in `runtime/runtime.txt` (untracked); `--ort` and `--lib-dir` flags take precedence:

```ini
# ONNX Runtime library
ort=D:/libs/onnxruntime/onnxruntime.dll
# CUDA 13 / cuDNN 9 / TensorRT 10 DLL directories
lib=D:/libs/cuda13/bin
lib=D:/libs/TensorRT-10/lib
```

### Models, Clients & Packaging

- **Download or export models**: fetch [`models-v0.0.2`](../../releases/tag/models-v0.0.2), or export locally:
  ```bash
  # 1. Pico FP16 depth (1024x576 & 770x434)
  python scripts/export_pico_depth.py --out models/depth
  # 2. Legacy DAV2S depth
  python scripts/export_depth.py --source models/source/Depth-Anything-V2-Small-hf --out models/depth --size 770x434 --image <photo>
  # 3. Legacy iw3 stereo
  <nunif>/.venv/Scripts/python.exe scripts/export_iw3_stereo.py --nunif <nunif> --size 770x434 --image <photo>
  ```
- **Android OpenXR APK**: run `./scripts/build_android_apk.sh release` to produce `android/app/build/outputs/apk/release/app-release.apk`.
- **Tests**:
  ```bash
  cargo test --release --workspace
  # GPU & model tests (skipped unless these env vars are set)
  IVR_DEPTH_MODEL_DIR=models/depth IVR_STEREO_MODEL_DIR=models/stereo ORT_DYLIB_PATH=runtime/ort/onnxruntime.dll \
    cargo test --release --workspace
  ```
- **Release archives**:
  ```bash
  cargo build --release -p immersive-vr -p ivr-pcvr
  python scripts/package_release.py --version 0.0.3 --only programs
  ```
  Writes platform archives (Windows `.zip` / Linux `.tar.gz`) to `target/dist/`; `--only programs,models,runtime,tensorrt` selects subsets.

<details>
<summary><strong>Development tools & repository layout</strong></summary>

#### Development Tools

- `--synthetic`: streams a moving test pattern instead of the desktop for throughput measurements.
- `--synthetic-fps 240`: emulates a high-refresh monitor.
- `--never-mute-pc`: prevents tests from changing PC speaker mute state.
- `scripts/ws_probe.mjs`: reports stream frame rate, bitrate and arrival gaps.
- `scripts/page_check.mjs`: drives the WebXR client in headless Chrome.

#### Repository Layout

| Path | Contents |
| :--- | :--- |
| `crates/immersive-vr` | Server: capture (WGC / Linux DRM-KMS & PipeWire), GPU pipeline, CUDA kernels (`kernels.cu`), NVENC, audio, HTTPS / WebSocket, and `ivr-kms-fd`; `web/` is embedded at build time |
| `crates/depth-infer` | ONNX Runtime inference: Pico / DAV2S depth, mlbw stereo fields, depth normalization and smoothing |
| `crates/ivr-xr-core` | Shared OpenXR + Vulkan stereo renderer, HDR mapping, compositor layers, input, and VR UI panel |
| `crates/ivr-pcvr` | Native PCVR client (Windows / Linux, OpenXR + Vulkan, no Unity dependency) |
| `crates/ivr-android` | Android OpenXR native library (MediaCodec + AAudio + OpenXR) |
| `android/` | Android OpenXR APK project (Quest / PICO / Android XR) |
| `scripts/` | Model export, ONNX Runtime download, release packaging, and E2E verification scripts |
| `docs/` | Design docs and research notes |

</details>

---

## Acknowledgements

- [nunif / iw3](https://github.com/nagadomi/nunif) (nagadomi, MIT; weights MIT): the mlbw_l2 stereo network and backward warp.
- [Depth-Anything-V2](https://github.com/DepthAnything/Depth-Anything-V2): depth estimation (Small model, Apache-2.0).
- [Sunshine](https://github.com/LizardByte/Sunshine) (LizardByte): low-latency encoder settings and frame pacing ideas.
- [ONNX Runtime](https://github.com/microsoft/onnxruntime) and [ort](https://github.com/pykeio/ort): model inference.
- [moq-nvenc](https://crates.io/crates/moq-nvenc) (derived from [nvidia-video-codec-sdk](https://github.com/ViliamVadocz/nvidia-video-codec-sdk)) and [cudarc](https://github.com/coreylowman/cudarc): NVENC and CUDA bindings.
- [Khronos OpenXR](https://www.khronos.org/openxr/), `openxrs`, and `ash`: native PCVR and Android OpenXR clients.
- [windows-capture](https://github.com/NiiightmareXD/windows-capture), [wasapi-rs](https://github.com/HEnquist/wasapi-rs), [axum](https://github.com/tokio-rs/axum), and the rest of the Rust ecosystem.

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option. The weights in the model release keep their own licenses: Depth-Anything-V2-Small is Apache-2.0, and the iw3 weights are MIT.
