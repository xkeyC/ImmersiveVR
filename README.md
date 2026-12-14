# ImmersiveVR

中文 | [English](README.en.md)

ImmersiveVR 是一个**高性能**的实时 2D 转 3D 方案：把 Windows / Linux 桌面实时转成立体 3D，通过局域网串流到 PICO、Meta Quest 等 VR 头显（支持原生 **Android OpenXR APK** 或免安装 **WebXR 浏览器**），或直接通过原生 **OpenXR PCVR 客户端（`ivr-pcvr`）**渲染到头显。从采集、深度估计、立体生成到编码全程在显卡上完成，支持 1440p / 4K 高帧率与 **HDR10** 串流，每一帧都是重新计算的 3D 画面，从采集到编码完成只需约 8–10 ms（RTX 4090 实测，见[性能](#性能)）。

PC 采集屏幕后默认使用 **Pico 循环时序 FP16 深度模型（1024×576）+ CUDA 3D 扫描线网格立体渲染**（也可切换传统的 Depth-Anything-V2-Small + [iw3](https://github.com/nagadomi/nunif) mlbw_l2），再用 NVENC 直接从显存编码（支持 H.265 / AV1 与 10-bit HDR10），通过局域网发给头显。

三端客户端均基于纯 Rust（不再依赖 Unity）：
- **Android OpenXR APK**（`ImmersiveVR-v0.0.3-android-openxr.apk`）：基于 OpenXR + Vulkan + MediaCodec 硬解 + AAudio，高分辨率与 HDR10 场景下体验优于浏览器，支持 PICO / Quest / Android XR。
- **WebXR 网页端**：头显浏览器打开即可观看，无需安装应用。
- **原生 [PCVR 客户端](#pcvr-客户端)**（`ivr-pcvr`）：Rust + OpenXR + Vulkan，支持 Windows 与 Linux，不经过视频编码，可配合 SteamVR、VDXR、Pimax、Meta Link、Monado、WiVRn、ALVR 等运行时使用。

## 特性

- **实时 2D 转 3D**：默认采用 Pico 时序稳定 FP16 深度模型（默认 `1024×576`，支持 `--depth-size` 覆盖）与 CUDA 连续 3D 网格立体投影，轮廓自然无重影；同时保留 `dav2s` + `iw3 mlbw_l2` 模式可选。
- **跨平台零拷贝 GPU 流水线**：支持 **Windows**（WGC D3D11 → CUDA）与 **Linux**（零拷贝 DRM/KMS `ivr-kms-fd` 与 Wayland PipeWire 回退，EGL/GL → CUDA）。缩放、深度推理（TensorRT / CUDA）、左右眼渲染（CUDA 核函数）和编码（NVENC）全程留在显存。
- **HDR10 采集、编码与显示**：PC 处于 HDR 模式时自动启用 10-bit HDR10 串流，OpenXR 客户端内置基于 ITU-R BT.2446 Method A 的可校准 PQ 亮度映射（支持手动调节最低 / 最高亮度 0–1000 nits），也可一键切换固定 BT.2390 的 HDR→SDR 色调映射。
- **低延迟与稳帧**：编码参数参考 [Sunshine](https://github.com/LizardByte/Sunshine)，按需关键帧无周期性码率突增；支持 VR 面板切换采集刷新率（默认匹配头显当前刷新率，支持 30 / 60 / 120 / 144 / 240 Hz）。
- **声音同步**：Windows（WASAPI）与 Linux（PipeWire/PulseAudio）均可把电脑声音低延迟同步到头显，支持串流时自动静音电脑扬声器（默认开启）。
- **在 VR 里调整并持久化**：支持调节传输分辨率（1080p / 1440p / 2160p）、刷新率、编码（H.265 / AV1）、视频码率（10–300 Mbps，默认 100 Mbps）、HDR 开关与亮度区间、立体强度、会聚、屏幕距离 / 宽度 / 曲率 / 高度、透视背景透明度、9 键数字键盘等；所有设置自动持久化。
- **透视**：设备支持时，可在真实房间环境中观看虚拟 3D 屏幕。

## 系统要求

| | 要求 |
|---|---|
| 系统 | Windows 10 2004+ / Windows 11 (x64)，或 Linux (x86_64，Wayland / X11；推荐配合 `ivr-kms-fd` 零拷贝采集) |
| 显卡 | NVIDIA RTX 20 系列或更新（AV1 编码需要 RTX 40 系列），支持 CUDA 13 的驱动 |
| 头显 | PICO 4 / 4 Ultra、Meta Quest 3 / 3S 或其他 Android OpenXR 一体机（推荐使用原生 APK，也可用 WebXR 浏览器）；或任意 OpenXR PCVR 头显 |
| 网络 | PC 与头显在同一局域网。推荐 PC 用有线连接，头显用 Wi-Fi 6/6E |

## 使用说明

### 1. 下载

程序、模型、运行库分成三个 Release 发布，按需下载后**解压到同一个文件夹**：

| Release | 文件 | 内容 | 需要吗 |
|---|---|---|---|
| [程序 v0.0.3](../../releases/tag/v0.0.3) | `ImmersiveVR-v0.0.3-windows-x64.zip` | Windows：`immersive-vr.exe`（串流服务端）和 `ivr-pcvr.exe`（原生 PCVR 客户端）+ VC++ 运行库 | Windows 必需 |
| | `ImmersiveVR-v0.0.3-linux-x64.tar.gz` | Linux：`immersive-vr`、`ivr-kms-fd`（DRM/KMS 零拷贝采集辅助程序）、`ivr-pcvr` | Linux 必需 |
| | `ImmersiveVR-v0.0.3-android-openxr.apk` | 一体机原生 OpenXR APK 客户端（PICO / Quest / Android XR，高分辨率 + HDR10 推荐） | 一体机推荐 |
| [模型 models-v0.0.2](../../releases/tag/models-v0.0.2) | `ImmersiveVR-models-v0.0.2.zip` | `models/depth/`（Pico `1024×576` & `770×434` FP16、Depth-Anything-V2-Small）、`models/stereo/`（iw3 mlbw_l2） | 必需 |
| [运行库 runtime-v0.0.2](../../releases/tag/runtime-v0.0.2) | `ImmersiveVR-runtime-v0.0.2-windows-x64.zip` | Windows `runtime/ort/`：ONNX Runtime 1.30.0（CUDA 13）、CUDA 13、cuDNN 9 | Windows 必需 |
| | `ImmersiveVR-runtime-tensorrt-v0.0.2-windows-x64.zip` | Windows `runtime/ort/`：TensorRT 10.16（CUDA 13，RTX 20 / 30 / 40 / 50 系列） | Windows 推荐 |

TensorRT 包是可选的。不安装时程序会自动改用 CUDA，同样能稳定运行；安装后深度推理速度约提高 2 倍，显卡负载更低。首次使用 TensorRT 时需要为你的显卡构建引擎，大约要几分钟，之后会直接读取 `models/` 下的缓存。Linux 用户可运行 `python3 scripts/fetch_onnxruntime.py` 或使用系统已安装的 CUDA 13 / cuDNN 9 / TensorRT 10 与 `ORT_DYLIB_PATH`。

模型和运行库很少变化，以后升级时通常只需要更换程序包。

解压后的目录（以 Windows 为例）：

```
ImmersiveVR/
├─ immersive-vr.exe       串流服务端（配合 Android OpenXR APK 或 WebXR 浏览器）
├─ ivr-pcvr.exe           原生 OpenXR PCVR 客户端（不经编码直出头显）
├─ runtime/ort/…          ONNX Runtime、CUDA 13、cuDNN 9（和可选的 TensorRT 10）
└─ models/
   ├─ depth/…             pico_1024x576_fp16.onnx 等
   └─ stereo/…
```

Linux 下建议为 `ivr-kms-fd` 授予一次 DRM 采集权限（消除 Wayland 闪烁并启用 HDR10 元数据读取）：

```bash
sudo setcap cap_sys_admin+ep ./ivr-kms-fd
```

三种使用模式，任选其一：

| 模式 | PC 端启动 | 头显端 | 适合 |
|---|---|---|---|
| **原生 APK 串流（推荐）** | `immersive-vr` | 安装并打开 `ImmersiveVR-v0.0.3-android-openxr.apk`，输入 PC IP 连接 | PICO / Quest 高分辨率（4K）、高刷与 HDR10 无线串流 |
| **WebXR 网页串流** | `immersive-vr` | 在头显浏览器打开 `https://<PC IP>:13256` | 免安装快速体验 |
| **原生 PCVR** | `ivr-pcvr` | 通过 PC 端 OpenXR 运行时（SteamVR、VDXR、Pimax、Meta Link、Monado、WiVRn 等） | PCVR 头显，画面不经过视频编码，见 [PCVR 客户端](#pcvr-客户端) |

### 2. 启动

在该文件夹里双击 `immersive-vr.exe`，或者在终端运行它。首次运行 Windows 防火墙会弹窗，请允许**专用网络**。

启动日志会列出访问地址，例如：

```
serving on https://192.168.1.20:13256/
```

### 3. 在头显里打开

1. 在 Quest 浏览器里打开日志中的地址（`https://<电脑 IP>:13256`）。
2. 程序用的是启动时自动生成的自签证书，浏览器会提示「连接不是私密连接」：点「高级」→「继续前往」。每台设备只需要一次。
3. 想在真实房间里看，先打开「进入 VR」旁边的**透视**开关。
4. 点击**进入 VR**。

也可以在浏览器菜单里把网页安装为应用，以后直接从应用列表打开。

### 4. VR 里的操作

- 用手柄射线指向面板按扳机，或者手势捏合，操作控制面板。
- 握持键开关面板；面板隐藏时，按扳机或捏合会把它叫回来。
- 面板选项：
  - **传输分辨率**、**编码**：修改后会发送给 PC，PC 随即重启编码器。如果设备无法解码所选的编码，会自动换成另一种。
  - **立体强度**：控制 3D 效果的强弱，默认 0.5%。调得太高时，画面看起来会不舒服。
  - **会聚**：设为 0 时物体向屏幕外凸出，设为 1 时向屏幕里凹进去。
  - **屏幕距离 / 宽度 / 曲率 / 高度**：调整虚拟屏幕的位置和形状。点**重新居中**可以把屏幕移回你面前。
  - **背景透明度**（透视模式）：控制现实房间的可见程度。100% 时完整显示房间，0% 时完全不透明，只能看到虚拟屏幕。滑块以 5% 为一档，点击滑轨两端外侧可以直接设为 0% 或 100%。
  - **电脑静音**：串流时让电脑扬声器静音，声音只在头显里播放。默认开启，断开连接或退出程序后会恢复原来的状态。
- 面板顶部会显示分辨率、帧率、码率和延迟。其中「收 / 显」分别表示从采集到头显收到、从采集到画面显示所用的时间，已经按 PC 与头显之间的时钟差做了校正。

在 PC 浏览器里打开 `https://localhost:13256` 并点击「预览」，可以并排查看左右眼画面，并用鼠标操作面板。

### 5. 命令行参数

常用参数如下，完整列表见 `immersive-vr.exe --help`：

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--resolution` | `1440` | 初始传输分辨率（1080 / 1440 / 2160，不超过屏幕分辨率） |
| `--codec` | `hevc` | 初始编码：`hevc` 或 `av1` |
| `--bitrate` | `100` | 初始码率（Mbit/s，10–300；客户端面板可实时切换） |
| `--fps` | `60` | 初始输出帧率（客户端面板可实时切换 30 / 60 / 120 / 144 / 240 Hz） |
| `--preset` | `1` | NVENC 预设：1 速度最快、延迟最低，7 在相同码率下画质最好 |
| `--depth-model` | `pico` | 深度模型族：`pico`（默认）或 `dav2s` |
| `--depth-size` | 按模型 | 深度输入尺寸（`WxH` 或宽度简写如 `1024` / `770`）。`pico` 默认 `1024x576`，`dav2s` 默认 `770x434` |
| `--stereo-mode` | `pico` | 立体合成方式：`pico`（CUDA 3D 网格投影）或 `iw3`（mlbw_l2） |
| `--monitor` | `0` | 采集哪个显示器：0 是主显示器，其他按编号（从 1 开始） |
| `--listen` | `0.0.0.0:13256` | 监听地址 |
| `--mute-pc` | `true` | 串流时默认是否让电脑静音（面板里也能切换） |
| `--divergence` / `--convergence` | `2` / `0.5` | 初始立体强度与会聚 |
| `--providers` | `trt,cuda,dml,cpu` | 深度和立体模型的推理后端，按顺序尝试 |
| `--http` | 关 | 用 HTTP 代替 HTTPS（WebXR 这时只能通过 `http://localhost` 使用，比如配合 `adb reverse`） |

### 6. 常见问题

- **头显打不开网页**：确认 PC 和头显在同一局域网，防火墙已允许专用网络，并且地址是以 `https` 开头的。
- **提示无法解码**：在面板的「编码」里换成另一种编码。Quest 3 支持 H.265 和 AV1 硬件解码。
- **延迟高或卡顿**：先降低传输分辨率或码率。PC 最好用网线连接路由器，头显尽量靠近路由器，并使用 5 GHz 或 6 GHz 频段。
- **3D 效果太强或太弱**：调整「立体强度」，觉得刺眼就调小一些。

## PCVR 客户端

`ivr-pcvr`（Windows 为 `ivr-pcvr.exe`）是纯 Rust 实现的原生 OpenXR + Vulkan PCVR 客户端（支持 Windows 与 Linux，无 Unity 依赖）。转换流水线与服务端一致，但左右眼画面直接通过 CUDA-Vulkan 外部内存共享交给 OpenXR 合成层，既不需要视频编码，也不需要浏览器。适合 SteamVR、VDXR、Pimax、Meta Link、Monado、WiVRn、ALVR 等 OpenXR 运行时。

1. 按[下载](#1-下载)说明准备好程序、模型和运行库（`ivr-pcvr` 已包含在程序包里）。
2. 启动头显的 PC 端 OpenXR 运行时并设为默认运行时。
3. 运行 `ivr-pcvr`（支持 `--depth-model`、`--depth-size`、`--fps`、`--monitor` 等参数，详见 `ivr-pcvr --help`）。
4. 在 VR 内按菜单/握持键开关面板，用扳机调整分辨率、立体强度、会聚、屏幕距离 / 宽度 / 曲率 / 高度等；所有设置自动持久化。更多细节见 [docs/openxr-clients.md](docs/openxr-clients.md)。

## 工作原理

```
WGC 采集（D3D11 → CUDA 显存，最高 4 倍输出帧率）
  └─ 按固定 60 Hz 节拍取最新一帧
       ├─ GPU 缩放到传输分辨率 ───────────────────────────────────┐
       └─ GPU 缩放到 770×434 → 深度 (TensorRT) → iw3 mlbw_l2 (TensorRT) │
                       每只眼两层采样偏移 + 混合权重（留在显存）     ▼
            CUDA 核函数：按全分辨率画出左右眼，上下叠成一帧，输出 NV12
                                                                    ▼
          NVENC（H.265 / AV1，直接读显存）→ WebSocket（视频 + PCM 声音）
                                                                    ▼
          头显浏览器：WebCodecs 硬解 → WebXR stereo 圆柱合成层（每只眼一层）
```

## 性能

### 测试环境

- **硬件**：RTX 4090，主显示器 4K 240 Hz，驱动 616.56。
- **运行库**：ONNX Runtime 1.30（CUDA 12）+ TensorRT 10.16；NVENC 预设 P1，H.265。
- **测试内容**：`--synthetic` 合成测试图（4K，每一帧都在横向滚动，相当于一直在动的游戏画面），比普通桌面的负载更高。
- **延迟测法**：在同一台 PC 上测量，客户端是无头 Chrome，因此不包含无线网络传输和头显解码的时间。

### 各阶段耗时（每帧都是新画面，60 fps 输出）

| | 1440p 每眼（帧 2560×2880） | 2160p 每眼（帧 3840×4320） |
|---|---|---|
| 每秒新画面 | 60 | 60 |
| GPU 占用 | 约 48% | 约 48% |
| 采集缩放到眼尺寸（GPU） | 0.14 ms | 0（采集尺寸就是单眼尺寸，不需要缩放） |
| 深度模型（TensorRT，含归一化） | 约 3.4 ms | 约 3.6 ms |
| mlbw_l2 立体字段（TensorRT） | 约 2.3 ms | 约 3.4 ms |
| 左右眼渲染（CUDA 核函数） | 0.12 ms | 0.20 ms |
| NVENC 编码（P1） | 2.9 ms | 5.3 ms |
| **采集 → 编码完成（中位数）** | **约 8 ms** | **约 10 ms** |
| 采集 → 浏览器收到 / 显示 | 9–11 ms / 12–15 ms | — |

码率：1440p 约 48 Mbps（目标 60），2160p 约 82–100 Mbps。H.265 和 AV1 都能在浏览器里以 60 fps 解码。

### 帧节奏（输出 60 fps，画面源刷新率不同）

| 画面源 | 实际输出 | 到达间隔 p10 / 中位 / p90 | 采集 → 编码完成 |
|---|---|---|---|
| 60 Hz | 60.0 fps | 16.2 / 16.7 / 17.1 ms | 4.5 ms |
| 144 Hz | 60.0 fps | 15.9 / 16.7 / 17.4 ms | 7.7 ms |
| 240 Hz（1440p） | 60.0 fps | 16.2 / 16.6 / 17.2 ms | 7.8 ms |
| 240 Hz（2160p） | 60.0 fps | 16.1 / 16.7 / 17.2 ms | 10.2 ms |

### 编码帧大小（2160p，11 秒）

每帧平均 167 KB，最大 183 KB，整段只有连接时请求的 1 个关键帧。每一帧的大小都不会超过一帧时间内能传完的量，所以不会因为关键帧突然变大而周期性卡顿。

### 优化前后

| 指标 | 初版 | 现在 |
|---|---|---|
| 1440p 每秒新画面 | 约 52（可见掉帧） | 60 |
| 2160p 每秒新画面 | 约 29 | 60 |
| 1440p GPU 占用 | 60–88% | 约 48%（同时深度和立体模型也已改为每帧计算） |
| 编码器入口 → 客户端收到 | 32 ms（ffmpeg 管道） | 约 4 ms（进程内 NVENC） |
| 2160p 左右眼渲染 | 17.8 ms（ONNX 图） | 0.2 ms（CUDA 核函数） |
| 深度 / 立体模型 | 4.1 / 5.0 ms（CUDA） | 1.9 / 2.3 ms（TensorRT，单独测） |
| 1440p 编码 | 5.4 ms（P4） | 2.9 ms（P1 + 两遍） |
| 关键帧 | 每秒一个，单帧最大约为平均的 15 倍 | 按需发送，单帧不超过一帧时间内能传完的量 |

## 从源码构建

### 依赖

- Windows 10/11 x64 或 Linux x86_64，NVIDIA 显卡和驱动（支持 CUDA 13）
- [Rust](https://rustup.rs/)：`rust-toolchain.toml` 固定为 1.95.0，rustup 会自动安装
- ONNX Runtime 1.30.0 GPU（CUDA 13）版：`python scripts/fetch_onnxruntime.py` 会自动下载并校验 SHA-256 到 `runtime/ort/`，搭配 CUDA 13 + cuDNN 9（及可选 TensorRT 10）运行。
- CUDA Toolkit：只有修改 `kernels.cu` 后重新生成 `kernels.ptx` 时才需要，仓库里已经带了编译好的 PTX。

### 编译

```bash
cargo build --release -p immersive-vr -p ivr-pcvr
```

产物在 `target/release/`（`immersive-vr`、`ivr-pcvr`，Linux 还会编出 `ivr-kms-fd`）。在仓库根目录运行时，程序默认从 `models/` 读模型，从 `runtime/ort/` 读 ONNX Runtime。

如果运行库不在默认位置，可以在 `runtime/runtime.txt`（不提交到仓库）里写上本机路径。这些目录会按顺序加到动态库搜索路径的最前面；命令行的 `--ort` / `--lib-dir` 优先级更高：

```
# ONNX Runtime 库
ort=D:/libs/onnxruntime/onnxruntime.dll
# CUDA 13 / cuDNN 9 / TensorRT 10 的 DLL 目录
lib=D:/libs/cuda13/bin
lib=D:/libs/TensorRT-10/lib
```

### 模型

可以直接下载 [`models-v0.0.2`](../../releases/tag/models-v0.0.2)，也可以自行导出：

```bash
# 1. Pico FP16 深度模型（默认 1024x576 / 770x434）
python scripts/export_pico_depth.py --out models/depth
# 2. 传统 DAV2S 深度模型
python scripts/export_depth.py --source models/source/Depth-Anything-V2-Small-hf --out models/depth --size 770x434 --image <照片>
# 3. 传统 iw3 立体模型
<nunif>/.venv/Scripts/python.exe scripts/export_iw3_stereo.py --nunif <nunif> --size 770x434 --image <照片>
```

### 测试

```bash
cargo test --release --workspace
# 需要模型和 GPU 的测试（没有设置环境变量时会跳过）
IVR_DEPTH_MODEL_DIR=models/depth IVR_STEREO_MODEL_DIR=models/stereo ORT_DYLIB_PATH=runtime/ort/onnxruntime.dll \
  cargo test --release --workspace
```

### PCVR 客户端与 Android OpenXR APK

- **原生 PCVR 客户端（Windows / Linux，无 Unity 依赖）**：`cargo build --release -p ivr-pcvr`，产物为 `target/release/ivr-pcvr`（Windows 为 `ivr-pcvr.exe`），直接通过 OpenXR + Vulkan 接入 SteamVR / VDXR / Meta Link / Monado / WiVRn / ALVR。详见 [docs/openxr-clients.md](docs/openxr-clients.md)。
- **Android OpenXR APK 客户端（Quest / PICO / Android XR）**：运行 `./scripts/build_android_apk.sh release`，产物位于 `android/app/build/outputs/apk/release/app-release.apk`。

### 打包发布

```bash
cargo build --release -p immersive-vr -p ivr-pcvr
python scripts/package_release.py --version 0.0.2 --only programs
```

在 `target/dist/` 生成对应平台的程序压缩包（Windows `.zip` / Linux `.tar.gz`），支持 `--only programs,models,runtime,tensorrt`。

开发工具：
- `--synthetic` 用一张移动的测试图代替屏幕，用来测试处理能力。
- `--synthetic-fps 240` 模拟高刷新率显示器。
- `--never-mute-pc` 确保测试时不会改变电脑扬声器的静音状态。
- `scripts/ws_probe.mjs` 统计流的帧率、码率和到达间隔。
- `scripts/page_check.mjs` 用无头 Chrome 自动检查网页端。

### 目录

| 路径 | 内容 |
|---|---|
| `crates/immersive-vr` | 主程序：采集（WGC / Linux DRM-KMS & PipeWire）、流水线、CUDA 核函数（`kernels.cu`）、NVENC、声音、HTTPS / WebSocket 服务与 `ivr-kms-fd`；`web/` 是网页端，编译时嵌入程序 |
| `crates/depth-infer` | ONNX Runtime 推理：Pico / DAV2S 深度、mlbw 立体字段、深度归一化与平滑 |
| `crates/ivr-xr-core` | 共享 OpenXR + Vulkan 立体渲染、HDR 映射、合成层、交互与 VR 面板 |
| `crates/ivr-pcvr` | 原生 PCVR 客户端（Windows / Linux，OpenXR + Vulkan，无 Unity 依赖） |
| `crates/ivr-android` | Android OpenXR 原生库（MediaCodec 硬解 + AAudio + OpenXR） |
| `android/` | Android OpenXR APK 工程（Quest / PICO / Android XR） |
| `scripts/` | 模型导出、ONNX Runtime 下载、发布打包与 E2E 校验脚本 |
| `docs/` | 设计文档与研究笔记 |

## 致谢

- [nunif / iw3](https://github.com/nagadomi/nunif)（nagadomi，MIT，模型权重同为 MIT）：mlbw_l2 立体生成网络和 backward warp 算法。
- [Depth-Anything-V2](https://github.com/DepthAnything/Depth-Anything-V2)：深度估计，使用 Small 模型（Apache-2.0）。
- [Sunshine](https://github.com/LizardByte/Sunshine)（LizardByte）：低延迟编码参数和帧节奏的思路。
- [ONNX Runtime](https://github.com/microsoft/onnxruntime) 与 [ort](https://github.com/pykeio/ort)：模型推理。
- [moq-nvenc](https://crates.io/crates/moq-nvenc)（源自 [nvidia-video-codec-sdk](https://github.com/ViliamVadocz/nvidia-video-codec-sdk)）与 [cudarc](https://github.com/coreylowman/cudarc)：NVENC 与 CUDA 绑定。
- [Khronos OpenXR](https://www.khronos.org/openxr/)、`openxrs` 与 `ash`：原生 PCVR 与 Android OpenXR 客户端。
- [windows-capture](https://github.com/NiiightmareXD/windows-capture)、[wasapi-rs](https://github.com/HEnquist/wasapi-rs)、[axum](https://github.com/tokio-rs/axum) 等 Rust 生态项目。

## 许可证

代码以 [MIT](LICENSE-MIT) 或 [Apache-2.0](LICENSE-APACHE) 双许可证发布，可任选其一。模型 Release 包里的模型遵循各自的许可证：Depth-Anything-V2-Small 为 Apache-2.0，iw3 权重为 MIT。
