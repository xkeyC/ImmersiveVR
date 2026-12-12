# ImmersiveVR 原生 OpenXR 客户端架构（PCVR & Android APK）

ImmersiveVR 现在提供两套基于同一份 Rust **OpenXR + Vulkan** 核心（[`crates/ivr-xr-core`](../crates/ivr-xr-core)）的原生客户端，彻底摆脱 Unity 依赖，覆盖桌面 PCVR（Linux + Windows）和一体机高分辨率串流（Android OpenXR APK）：

```
crates/
├── ivr-xr-core/   # 共享 OpenXR + Vulkan 渲染引擎、合成层、曲面网格、手柄交互与 VR 内 UI 面板
├── ivr-pcvr/      # 原生 PCVR 客户端（Linux + Windows）：进程内 CUDA 管线直通，零视频编码
├── ivr-android/   # 独立 OpenXR APK 原生库（arm64-v8a）：WebSocket + AMediaCodec + AAudio
└── immersive-vr/  # 桌面采集 / 深度与立体生成 / NVENC 串流服务端（含 UDP 局域网自动发现）
android/           # Gradle APK 工程（集成 Khronos OpenXR Android Loader，兼容 Quest & PICO）
```

## 1. 原生 PCVR 客户端（`ivr-pcvr`，Linux & Windows）

- **不再依赖 Unity**：纯 Rust + OpenXR 1.0 + Vulkan 1.1。
- **跨平台兼容**：
  - **Linux**：支持 SteamVR、Monado、WiVRn、ALVR 等 OpenXR 运行时；复用 `immersive-vr` 的 Wayland ScreenCast Portal / PipeWire、`wlr-screencopy`、X11 采集。
  - **Windows**：支持 SteamVR、VDXR（Virtual Desktop）、Meta Quest Link / Air Link、Pimax；复用 WGC 桌面采集。
- **CUDA ↔ Vulkan 零拷贝传输**（[`cuda_vk.rs`](../crates/ivr-pcvr/src/cuda_vk.rs)）：
  - Linux 通过 `VK_KHR_external_memory_fd` (`OPAQUE_FD`)、Windows 通过 `VK_KHR_external_memory_win32` (`OPAQUE_WIN32`) 将 Vulkan 设备本地缓冲区导入 CUDA，直接 `cuMemcpyDtoDAsync` 显存内拷贝，再由 Vulkan 拷贝到 OpenXR 交换链或带 Mipmap 的左右眼纹理。
  - 若 OpenXR 所选 GPU 与 CUDA GPU UUID 不一致或驱动不支持外部内存，自动回退到映射 staging buffer，确保任何环境均可正常运行。
- **运行方式**：
  ```bash
  # Linux（NixOS）
  nix develop -c cargo run --release -p ivr-pcvr

  # 使用合成 4K 测试图案验证管线与 OpenXR
  nix develop -c cargo run --release -p ivr-pcvr -- --synthetic
  ```

## 2. 独立 OpenXR APK 客户端（`ivr-android` + `android/`）

用于在 **4K（2160p/眼，3840×4320 上下堆叠）** 等高分辨率场景下替代浏览器 WebXR：

- **绕开浏览器瓶颈**：直接调用 Android NDK `AMediaCodec`（`video/hevc` / `video/av01`，开启低延迟标志）解码到 `AImageReader` (`AHardwareBuffer`)，通过 `VK_ANDROID_external_memory_android_hardware_buffer` + `VK_KHR_sampler_ycbcr_conversion` 零拷贝渲染到原生 OpenXR 立体 **Cylinder / Quad 合成层**（或带 16x 各向异性 + CAS 锐化的曲面投影网格）。
- **低延迟音频**：Android NDK `AAudio` 低延迟模式播放 48 kHz 立体声 PCM。
- **自动连接**：内置 UDP 局域网自动发现（`immersive-vr` 服务端自动响应 `IVR_DISCOVER` 探测）、USB `adb reverse tcp:13256 tcp:13256` 快捷入口，以及 VR 内数字键盘手动输入 PC IP/端口；支持自签名 `wss://` 和明文 `ws://`。
- **兼容多品牌头显**：使用 Khronos 官方 `openxr_loader_for_android:1.1.49`，Manifest 同时声明 Quest 2/3/3S、PICO 4 / 4 Ultra 与 Khronos `IMMERSIVE_HMD`，支持 `XR_FB_display_refresh_rate`（自动匹配 120 Hz）、`XR_KHR_composition_layer_cylinder`、`XR_FB_passthrough` / `ALPHA_BLEND` 透视与 PICO 4 手柄配置。
- **构建 APK**：
  ```bash
  # Linux（NixOS）
  nix develop .#android -c ./scripts/build_android_apk.sh release

  # 安装到头显
  adb install -r android/app/build/outputs/apk/release/app-release.apk
  ```

## 3. VR 内操作说明（PCVR 与 APK 通用）

- **短按握持键（Grip）**：显示 / 隐藏设置面板（合成层模式下面板走独立 `CompositionLayerQuad` 单次采样渲染，字迹更锐利）。
- **长按握持键（Grip）**：直接拖动移动屏幕位置（手腕转动调节朝向与高度，拖动期间推摇杆前后调距离、左右调宽度）。
- **面板隐藏时按扳机（Trigger）**：在面前重新唤出面板。
- **手柄射线 + 扳机**：调节分辨率（1080p / 1440p / 2160p）、编码（APK）、合成层开关、立体强度、会聚、距离、宽度、曲率、高度、锐度、透视与背景透明度（合成层模式下自动通过 `XR_KHR_composition_layer_equirect2` 黑底调暗层生效）、重新居中、中英文切换与退出。
- **B / Y 键**：快捷重新居中屏幕与面板。
