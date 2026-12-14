# ImmersiveVR

[中文](README.md) | English

ImmersiveVR is a **high-performance** real-time 2D-to-3D converter. It turns your Windows or Linux desktop into stereoscopic 3D in real time and streams it over LAN to VR headsets such as PICO or Meta Quest (via the native **Android OpenXR APK** or zero-install **WebXR browser**), or renders directly to PCVR headsets via the native **OpenXR PCVR client (`ivr-pcvr`)**. Capture, depth estimation, stereo rendering and encoding all run on the GPU, supporting 1440p / 4K high-refresh-rate and **HDR10** streaming, with ~8–10 ms capture-to-encode latency on an RTX 4090 (see [Performance](#performance)).

By default, the PC estimates temporally stable metric depth with the **Pico recurrent FP16 model (1024×576)** and synthesizes both eyes with a **CUDA 3D scanline mesh renderer** (`--stereo-mode pico`), with legacy Depth-Anything-V2-Small + [iw3](https://github.com/nagadomi/nunif) mlbw_l2 still available (`--depth-model dav2s --stereo-mode iw3`). NVENC encodes directly from GPU memory (H.265 / AV1, including 10-bit HDR10).

All clients are pure Rust with zero Unity dependency:
- **Android OpenXR APK** (`ImmersiveVR-v0.0.3-android-openxr.apk`): native OpenXR + Vulkan + MediaCodec hardware decode + AAudio, recommended for high-resolution 4K and HDR10 streaming on PICO / Quest / Android XR.
- **WebXR browser client**: open in the headset browser with nothing to install.
- **Native [PCVR client](#pcvr-client)** (`ivr-pcvr`): Rust + OpenXR + Vulkan for Windows and Linux, zero video encoding, works with SteamVR, VDXR, Pimax, Meta Link, Monado, WiVRn, and ALVR.

## Features

- **Real-time 2D to 3D.** Defaults to the Pico recurrent FP16 depth model (`1024×576` default, configurable via `--depth-size`) and continuous CUDA 3D mesh stereo projection for clean silhouettes without ghosting, with optional `dav2s` + `iw3 mlbw_l2` mode.
- **Cross-platform zero-copy GPU pipeline.** Supports **Windows** (WGC D3D11 → CUDA) and **Linux** (zero-copy DRM/KMS via `ivr-kms-fd` with Wayland PipeWire fallback, EGL/GL → CUDA). Scaling, inference (TensorRT / CUDA), stereo synthesis (CUDA kernels), and encoding (NVENC) all stay in VRAM.
- **HDR10 capture, encoding & display.** Automatically enables 10-bit HDR10 streaming when the PC display is in HDR mode, with calibratable ITU-R BT.2446 Method A PQ luminance mapping (min/max nits sliders 0–1000) and a one-click fixed BT.2390 HDR→SDR tone-mapping mode.
- **Low latency & steady frame pacing.** Encoder tuning follows [Sunshine](https://github.com/LizardByte/Sunshine) with on-demand keyframes; VR panel includes a refresh-rate switcher (matches headset refresh rate by default, supports 30 / 60 / 120 / 144 / 240 Hz).
- **Synchronized audio.** Low-latency PC audio streaming on both Windows (WASAPI) and Linux (PipeWire/PulseAudio), with optional automatic PC speaker mute while streaming (on by default).
- **In-VR controls with persistence.** Adjust resolution (1080p / 1440p / 2160p), refresh rate, codec (H.265 / AV1), video bitrate (10–300 Mbps, default 100 Mbps), HDR toggle & brightness range, 3D strength, convergence, screen distance / size / curvature / height, passthrough opacity, and a 9-key numeric pad; all settings persist automatically.
- **Passthrough.** Watch the virtual 3D screen in your real room where supported.

## Requirements

| | |
|---|---|
| OS | Windows 10 2004+ / Windows 11 (x64), or Linux (x86_64, Wayland / X11; `ivr-kms-fd` recommended for flicker-free DRM/KMS capture) |
| GPU | NVIDIA RTX 20 series or newer (AV1 encoding needs RTX 40 series), driver supporting CUDA 13 |
| Headset | PICO 4 / 4 Ultra, Meta Quest 3 / 3S, or other Android OpenXR headsets (native APK recommended; WebXR browser also supported), or any OpenXR PCVR headset |
| Network | PC and headset on the same LAN. A wired PC and a Wi-Fi 6/6E headset are recommended |

## Usage

### 1. Download

The programs, the models and the runtime libraries are published as three Releases. Download what you need and **extract everything into the same folder**:

| Release | File | Contents | Needed |
|---|---|---|---|
| [Programs v0.0.3](../../releases/tag/v0.0.3) | `ImmersiveVR-v0.0.3-windows-x64.zip` | Windows: `immersive-vr.exe` (streaming server) and `ivr-pcvr.exe` (native PCVR client) + VC++ runtime | Windows |
| | `ImmersiveVR-v0.0.3-linux-x64.tar.gz` | Linux: `immersive-vr`, `ivr-kms-fd` (DRM/KMS helper), `ivr-pcvr` | Linux |
| | `ImmersiveVR-v0.0.3-android-openxr.apk` | Standalone Android OpenXR APK (PICO / Quest / Android XR; recommended for 4K & HDR10) | Standalone headsets |
| [Models models-v0.0.2](../../releases/tag/models-v0.0.2) | `ImmersiveVR-models-v0.0.2.zip` | `models/depth/` (Pico `1024×576` & `770×434` FP16, Depth-Anything-V2-Small), `models/stereo/` (iw3 mlbw_l2) | Required |
| [Runtime runtime-v0.0.2](../../releases/tag/runtime-v0.0.2) | `ImmersiveVR-runtime-v0.0.2-windows-x64.zip` | Windows `runtime/ort/`: ONNX Runtime 1.30.0 (CUDA 13), CUDA 13, cuDNN 9 | Windows required |
| | `ImmersiveVR-runtime-tensorrt-v0.0.2-windows-x64.zip` | Windows `runtime/ort/`: TensorRT 10.16 (CUDA 13, RTX 20 / 30 / 40 / 50 series) | Windows recommended |

The TensorRT package is optional. Without it the models run on CUDA; with it they run about 2× faster and leave more GPU headroom. On first start TensorRT builds engines for your GPU (a few minutes), then caches them under `models/`. On Linux, run `python3 scripts/fetch_onnxruntime.py` or use system CUDA 13 / cuDNN 9 / TensorRT 10 libraries with `ORT_DYLIB_PATH`.

The models and the runtime rarely change, so upgrades usually only need the programs package.

The folder afterwards (Windows example):

```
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

Pick one of the three modes:

| Mode | PC start | Headset | Best for |
|---|---|---|---|
| **Native APK streaming (recommended)** | `immersive-vr` | Install & open `ImmersiveVR-v0.0.3-android-openxr.apk`, enter PC IP | High-resolution 4K, high refresh rate & HDR10 on PICO / Quest |
| **WebXR streaming** | `immersive-vr` | Open `https://<PC IP>:13256` in the headset browser | Zero-install quick start |
| **Native PCVR** | `ivr-pcvr` | Through a PC OpenXR runtime (SteamVR, VDXR, Pimax, Meta Link, Monado, WiVRn, …) | PCVR headsets, no video encoding; see [PCVR client](#pcvr-client) |

### 2. Start

Run `immersive-vr.exe` from that folder. On first run, allow it through Windows Firewall on **private networks**.

The log lists the addresses to open, for example:

```
serving on https://192.168.1.20:13256/
```

### 3. Open it in the headset

1. In the Quest browser, open the address from the log (`https://<PC IP>:13256`).
2. The certificate is self-signed (generated at startup), so the browser warns once. Choose *Advanced → Proceed*.
3. To see your room, turn on the **passthrough** toggle next to the enter button.
4. Press **进入 VR** (Enter VR).

You can also install the page as an app from the browser menu and open it from the app library next time.

### 4. In VR

- Point the controller ray at the panel and pull the trigger, or pinch with hand tracking.
- The grip button shows or hides the panel. While it is hidden, a trigger pull or pinch brings it back.
- Panel options:
  - **Resolution** and **codec** go to the PC, which restarts its encoder. A codec the device cannot decode is swapped for the other one automatically.
  - **3D strength**: how strong the depth effect is. The default is 0.5%; too high becomes uncomfortable.
  - **Convergence**: at 0 the image pops out of the screen; at 1 it recedes into it.
  - **Screen distance / size / curvature / height** shape the virtual screen. **Recenter** moves it in front of you.
  - **Background opacity** (passthrough): how much of the room shows. At 100% you see all of it; at 0% the background is fully opaque, so only the virtual screen shows. The slider moves in 5% steps, and clicking just past either end sets 0% or 100%.
  - **Mute PC**: mutes the PC's speakers while streaming, so sound only plays in the headset. It is on by default, and the PC's state is restored when you disconnect or the server stops.
- The panel's header shows resolution, frame rate, bitrate and latency. "收 / 显" are capture-to-received and capture-to-displayed times, corrected for the clock difference between PC and headset.

On the PC, open `https://localhost:13256` and press 预览 (Preview) to see both eyes side by side and use the panel with the mouse.

### 5. Command line

The most useful options are below; run `immersive-vr.exe --help` for the full list.

| Option | Default | Meaning |
|---|---|---|
| `--resolution` | `1440` | Initial stream resolution (1080 / 1440 / 2160, never above the screen's) |
| `--codec` | `hevc` | Initial codec: `hevc` or `av1` |
| `--bitrate` | `100` | Initial bitrate in Mbit/s (10–300; switchable live in the VR panel) |
| `--fps` | `60` | Initial output frame rate (switchable in VR panel: 30 / 60 / 120 / 144 / 240 Hz) |
| `--preset` | `1` | NVENC preset: 1 fastest and lowest latency, 7 best quality per bit |
| `--depth-model` | `pico` | Depth model family: `pico` (default) or `dav2s` |
| `--depth-size` | by model | Depth input size (`WxH` or width shorthand like `1024` / `770`). Default: `1024x576` for `pico`, `770x434` for `dav2s` |
| `--stereo-mode` | `pico` | Stereo synthesis method: `pico` (CUDA 3D mesh) or `iw3` (mlbw_l2) |
| `--monitor` | `0` | Monitor to capture: 0 = primary, otherwise 1-based index |
| `--listen` | `0.0.0.0:13256` | Address to serve on |
| `--mute-pc` | `true` | Whether streaming mutes the PC by default (also switchable in the panel) |
| `--divergence` / `--convergence` | `2` / `0.5` | Initial 3D strength and convergence |
| `--providers` | `trt,cuda,dml,cpu` | Inference backends for the depth and stereo models, tried in order |
| `--http` | off | Plain HTTP instead of HTTPS. WebXR then only works as `http://localhost`, for example via `adb reverse` |

### 6. Troubleshooting

- **The headset cannot open the page.** Check that both are on the same LAN, that the firewall allows private networks, and that the address starts with `https`.
- **"Cannot decode".** Switch the codec in the panel. Quest 3 decodes both H.265 and AV1 in hardware.
- **Latency or stutter.** Lower the resolution or bitrate. Wire the PC to the router, keep the headset close to it, and use the 5 GHz or 6 GHz band.
- **3D too strong or too weak.** Adjust 3D strength. Lower it if the image is straining.

## PCVR client

`ivr-pcvr` (`ivr-pcvr.exe` on Windows) is a pure Rust OpenXR + Vulkan PCVR client for both Windows and Linux, with zero Unity dependency. It runs the same GPU 2D-to-3D pipeline in-process and hands both eye textures directly to OpenXR via CUDA-Vulkan external memory—no video encoding and no browser. Works with SteamVR, VDXR, Pimax, Meta Link, Monado, WiVRn, and ALVR.

1. Download the programs, models and runtime as described in [Download](#1-download) (`ivr-pcvr` is included in the programs archive).
2. Start your PC OpenXR runtime and set it as active.
3. Run `ivr-pcvr` (supports `--depth-model`, `--depth-size`, `--fps`, `--monitor`, etc.; see `ivr-pcvr --help`).
4. Toggle the VR panel with the menu/grip button and adjust resolution, 3D strength, convergence, and screen geometry; settings persist automatically. See [docs/openxr-clients.md](docs/openxr-clients.md) for details.

## How it works

```
WGC capture (D3D11 -> CUDA memory, up to 4x the output rate)
  └─ the newest capture on a steady 60 Hz grid
       ├─ GPU scale to the stream resolution ──────────────────────────┐
       └─ GPU scale to 770x434 -> depth (TensorRT) -> iw3 mlbw_l2 (TensorRT)
                     per eye: two sampling offsets + blend weights (stay on the GPU)
            CUDA kernel: both eyes at full resolution, stacked, as NV12   ▼
          NVENC (H.265 / AV1, from GPU memory) -> WebSocket (video + PCM sound)
                                                                         ▼
          headset browser: WebCodecs hardware decode -> WebXR stereo cylinder layer (one image per eye)
```

## Performance

### Test setup

- **Hardware:** RTX 4090, a 4K 240 Hz primary monitor, driver 616.56.
- **Runtime:** ONNX Runtime 1.30 (CUDA 12) with TensorRT 10.16; NVENC preset P1, H.265.
- **Content:** the `--synthetic` test pattern, 4K and scrolling sideways every frame like a game in constant motion. This is harder than a normal desktop.
- **Latency:** measured on the same PC with headless Chrome as the client. Wi-Fi and headset decoding are not included.

### Stage times (every frame new, 60 fps out)

| | 1440p per eye (frame 2560×2880) | 2160p per eye (frame 3840×4320) |
|---|---|---|
| New frames / s | 60 | 60 |
| GPU load | ~48% | ~48% |
| Capture scaled to eye size (GPU) | 0.14 ms | 0 (the capture is the eye size: shared) |
| Depth model (TensorRT, with normalization) | ~3.4 ms | ~3.6 ms |
| mlbw_l2 stereo fields (TensorRT) | ~2.3 ms | ~3.4 ms |
| Eye rendering (CUDA kernel) | 0.12 ms | 0.20 ms |
| NVENC encode (P1) | 2.9 ms | 5.3 ms |
| **Capture to encoded (median)** | **~8 ms** | **~10 ms** |
| Capture to received / displayed in the browser | 9–11 ms / 12–15 ms | — |

Bitrate is about 48 Mbit/s at 1440p (target 60) and 82–100 Mbit/s at 2160p. The browser decodes both H.265 and AV1 at 60 fps.

### Frame pacing (60 fps out from sources of different refresh rates)

| Source | Output | Arrival gaps p10 / median / p90 | Capture to encoded |
|---|---|---|---|
| 60 Hz | 60.0 fps | 16.2 / 16.7 / 17.1 ms | 4.5 ms |
| 144 Hz | 60.0 fps | 15.9 / 16.7 / 17.4 ms | 7.7 ms |
| 240 Hz (1440p) | 60.0 fps | 16.2 / 16.6 / 17.2 ms | 7.8 ms |
| 240 Hz (2160p) | 60.0 fps | 16.1 / 16.7 / 17.2 ms | 10.2 ms |

### Encoded frame sizes (2160p, 11 s)

Frames averaged 167 KB with a maximum of 183 KB, and the run contained a single keyframe, the one requested on connect. No frame exceeds what the link carries in a frame time, so there is no periodic keyframe stutter.

### Before and after optimization

| | First version | Now |
|---|---|---|
| New frames / s at 1440p | ~52 (visible drops) | 60 |
| New frames / s at 2160p | ~29 | 60 |
| GPU load at 1440p | 60–88% | ~48% (with depth and stereo now on every frame) |
| Encoder input to client received | 32 ms (ffmpeg pipe) | ~4 ms (in-process NVENC) |
| Eye rendering at 2160p | 17.8 ms (ONNX graph) | 0.2 ms (CUDA kernel) |
| Depth / stereo models | 4.1 / 5.0 ms (CUDA) | 1.9 / 2.3 ms (TensorRT, standalone) |
| Encode at 1440p | 5.4 ms (P4) | 2.9 ms (P1 + two-pass) |
| Keyframes | one per second, up to ~15× an average frame | on demand, none bigger than a frame time |

## Building from source

### Prerequisites

- Windows 10/11 x64 or Linux x86_64, with an NVIDIA GPU and driver supporting CUDA 13.
- [Rust](https://rustup.rs/). `rust-toolchain.toml` pins 1.95.0, which rustup installs automatically.
- ONNX Runtime 1.30.0 GPU (CUDA 13): `python scripts/fetch_onnxruntime.py` downloads and SHA-256 verifies it into `runtime/ort/`, used with CUDA 13 + cuDNN 9 (and optional TensorRT 10).
- CUDA Toolkit: only needed to regenerate `kernels.ptx` after editing `kernels.cu`. The compiled PTX is in the repository.

### Build

```bash
cargo build --release -p immersive-vr -p ivr-pcvr
```

Binaries land in `target/release/` (`immersive-vr`, `ivr-pcvr`, plus `ivr-kms-fd` on Linux). Run from the repository root, they read models from `models/` and ONNX Runtime from `runtime/ort/` by default.

For libraries elsewhere, list them in `runtime/runtime.txt` (not tracked). Entries are added to the front of the library search path in order. `--ort` and `--lib-dir` on the command line take precedence.

```
# ONNX Runtime library
ort=D:/libs/onnxruntime/onnxruntime.dll
# CUDA 13 / cuDNN 9 / TensorRT 10 DLL directories
lib=D:/libs/cuda13/bin
lib=D:/libs/TensorRT-10/lib
```

### Models

Download [`models-v0.0.2`](../../releases/tag/models-v0.0.2), or export them yourself:

```bash
# 1. Pico FP16 depth (1024x576 & 770x434)
python scripts/export_pico_depth.py --out models/depth
# 2. Legacy DAV2S depth
python scripts/export_depth.py --source models/source/Depth-Anything-V2-Small-hf --out models/depth --size 770x434 --image <photo>
# 3. Legacy iw3 stereo
<nunif>/.venv/Scripts/python.exe scripts/export_iw3_stereo.py --nunif <nunif> --size 770x434 --image <photo>
```

### Tests

```bash
cargo test --release --workspace
# tests that need the models and a GPU (skipped without these variables)
IVR_DEPTH_MODEL_DIR=models/depth IVR_STEREO_MODEL_DIR=models/stereo ORT_DYLIB_PATH=runtime/ort/onnxruntime.dll \
  cargo test --release --workspace
```

### PCVR client and Android OpenXR APK

- **Native PCVR client (Windows & Linux, no Unity)**: `cargo build --release -p ivr-pcvr` produces `target/release/ivr-pcvr` (`ivr-pcvr.exe` on Windows), rendering directly via OpenXR + Vulkan on SteamVR, VDXR, Meta Link, Monado, WiVRn, or ALVR. See [docs/openxr-clients.md](docs/openxr-clients.md).
- **Standalone Android OpenXR APK (Quest / PICO / Android XR)**: run `./scripts/build_android_apk.sh release` to build `android/app/build/outputs/apk/release/app-release.apk`.

### Packaging a release

```bash
cargo build --release -p immersive-vr -p ivr-pcvr
python scripts/package_release.py --version 0.0.2 --only programs
```

Writes platform program archives (Windows `.zip` / Linux `.tar.gz`) to `target/dist/`; `--only programs,models,runtime,tensorrt` selects subsets.

Development tools:
- `--synthetic` streams a moving test pattern instead of the screen, for throughput measurements.
- `--synthetic-fps 240` emulates a high-refresh monitor.
- `--never-mute-pc` keeps tests away from the PC's speakers.
- `scripts/ws_probe.mjs` reports a stream's frame rate, bitrate and arrival gaps.
- `scripts/page_check.mjs` drives the web client in headless Chrome.

### Layout

| Path | Contents |
|---|---|
| `crates/immersive-vr` | The server: capture (WGC / Linux DRM-KMS & PipeWire), pipeline, CUDA kernels (`kernels.cu`), NVENC, sound, HTTPS / WebSocket, and `ivr-kms-fd`. `web/` is embedded at build time |
| `crates/depth-infer` | ONNX Runtime inference: Pico / DAV2S depth, mlbw stereo fields, depth normalization and smoothing |
| `crates/ivr-xr-core` | Shared OpenXR + Vulkan stereo renderer, HDR mapping, compositor layers, input, and VR UI panel |
| `crates/ivr-pcvr` | Native PCVR client (Windows & Linux, OpenXR + Vulkan, no Unity dependency) |
| `crates/ivr-android` | Android OpenXR native library (MediaCodec + AAudio + OpenXR) |
| `android/` | Android OpenXR APK project (Quest / PICO / Android XR) |
| `scripts/` | Model export, ONNX Runtime download, release packaging, and E2E verification scripts |
| `docs/` | Design docs and research notes |

## Acknowledgements

- [nunif / iw3](https://github.com/nagadomi/nunif) (nagadomi, MIT; weights MIT): the mlbw_l2 stereo network and backward warp.
- [Depth-Anything-V2](https://github.com/DepthAnything/Depth-Anything-V2): depth estimation (the Small model, Apache-2.0).
- [Sunshine](https://github.com/LizardByte/Sunshine) (LizardByte): ideas for low-latency encoder settings and frame pacing.
- [ONNX Runtime](https://github.com/microsoft/onnxruntime) and [ort](https://github.com/pykeio/ort): inference.
- [moq-nvenc](https://crates.io/crates/moq-nvenc) (derived from [nvidia-video-codec-sdk](https://github.com/ViliamVadocz/nvidia-video-codec-sdk)) and [cudarc](https://github.com/coreylowman/cudarc): NVENC and CUDA bindings.
- [Khronos OpenXR](https://www.khronos.org/openxr/), `openxrs`, and `ash`: native PCVR and Android OpenXR clients.
- [windows-capture](https://github.com/NiiightmareXD/windows-capture), [wasapi-rs](https://github.com/HEnquist/wasapi-rs), [axum](https://github.com/tokio-rs/axum) and the rest of the Rust ecosystem.

## License

The code is dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option. The models in the model release keep their own licenses: Depth-Anything-V2-Small is Apache-2.0, and the iw3 weights are MIT.
