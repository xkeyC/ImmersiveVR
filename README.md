<div align="center">

<p>
  <img src="docs/assets/hero.svg" alt="ImmersiveVR — Real-Time 2D-to-3D Desktop Streaming & Native OpenXR PCVR" width="100%" />
</p>

<p>
  <strong>中文</strong> · <a href="README.en.md">English</a>
</p>

<p>
  <a href="https://github.com/xkeyC/ImmersiveVR/releases/latest">
    <img alt="Latest Release" src="https://img.shields.io/github/v/release/xkeyC/ImmersiveVR?label=Download&amp;style=for-the-badge&amp;logo=github&amp;logoColor=white&amp;labelColor=141714&amp;color=2f5d3a" />
  </a>
  <a href="https://github.com/xkeyC/ImmersiveVR/releases/tag/models-v0.0.2">
    <img alt="Models v0.0.2" src="https://img.shields.io/badge/Models-v0.0.2-3b7a57?style=for-the-badge&amp;labelColor=141714" />
  </a>
  <a href="#nixos推荐-linux-方式">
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
  <a href="#客户端模式"><strong>客户端模式</strong></a> ·
  <a href="#功能支持">功能支持</a> ·
  <a href="#安装与使用">安装与使用</a> ·
  <a href="#vr-内操作">VR 内操作</a> ·
  <a href="#工作原理">工作原理</a> ·
  <a href="#性能">实测性能</a> ·
  <a href="#从源码构建">从源码构建</a>
</p>

<br />

<table>
  <tr>
    <td align="center" width="25%">
      <h3>8–10 ms</h3>
      <sub>采集 → NVENC 中位耗时<br/>(RTX 4090 1440p / 4K)</sub>
    </td>
    <td align="center" width="25%">
      <h3>4K · 240 Hz</h3>
      <sub>1440p / 2160p 单眼输出<br/>每帧重算真实 3D 立体画面</sub>
    </td>
    <td align="center" width="25%">
      <h3>10-bit HDR10</h3>
      <sub>端到端 HDR10 采集编解码<br/>可校准 BT.2446A PQ 映射</sub>
    </td>
    <td align="center" width="25%">
      <h3>100% Pure Rust</h3>
      <sub>零 Unity · 三端原生客户端<br/>OpenXR APK · WebXR · PCVR</sub>
    </td>
  </tr>
</table>

</div>

<br />

ImmersiveVR 是一个高性能的实时 2D 转 3D 方案：把 Windows / Linux 桌面实时转换为立体 3D，通过局域网串流到 PICO、Meta Quest 等 VR 头显（支持原生 **Android OpenXR APK** 或免安装 **WebXR 浏览器**），或直接经由原生 **OpenXR PCVR 客户端**（`ivr-pcvr`）渲染到头显。从采集、深度估计、立体合成到视频编码全程留在 GPU 显存中完成，支持 1440p / 4K 高刷与 **HDR10** 串流，每一帧都是重新计算的 3D 画面，从采集到编码完成只需约 8–10 ms（RTX 4090 实测，见[性能](#性能)）。

PC 端默认使用 **Pico 循环时序 FP16 深度模型（`1024×576`）+ CUDA 3D 扫描线网格立体渲染**，同时保留 Depth-Anything-V2-Small + [iw3](https://github.com/nagadomi/nunif) mlbw_l2 模式可选；视频编码由 NVENC 直接从显存完成（H.265 / AV1 与 10-bit HDR10）。三端客户端均基于纯 Rust 实现，不依赖 Unity。

> 如果你在 Linux 上玩 VR，还可以看看我的其他项目：
> [pico-connect-linux](https://github.com/xkeyC/pico-connect-linux)（开源 Linux 版 PICO Connect，支持 DP-VR 与面捕眼追）和
> [starsector-vr](https://github.com/xkeyC/starsector-vr)（《远行星号》OpenXR VR 模组）。

---

## 客户端模式

| 模式 | PC 端 | 头显端 | 链路与特点 |
| :--- | :--- | :--- | :--- |
| **Android OpenXR APK**（推荐） | `immersive-vr` | `ImmersiveVR-v0.0.3-android-openxr.apk` | 纯 Rust + OpenXR + Vulkan + MediaCodec 硬解 + AAudio；PICO / Quest / Android XR 下 4K 与 HDR10 体验优于浏览器 |
| **WebXR 网页端** | `immersive-vr` | 浏览器打开 `https://<PC IP>:13256` | 免安装快速体验，WebCodecs 硬解 + WebXR 立体圆柱合成层 |
| **原生 PCVR**（[`ivr-pcvr`](#pcvr-客户端)） | `ivr-pcvr` | SteamVR / VDXR / Pimax / Meta Link / Monado / WiVRn / ALVR | 纯 Rust + OpenXR + Vulkan（Windows / Linux），经 CUDA-Vulkan 外部内存直出头显，不经过视频编码 |

## 功能支持

| 模块 | 能力说明 | 支持范围 |
| :--- | :--- | :---: |
| **实时 2D 转 3D** | 默认 Pico 时序稳定 FP16 深度模型（`1024×576`，支持 `--depth-size` 覆盖）+ CUDA 连续 3D 网格立体投影，轮廓自然无重影；可选 `dav2s` + `iw3 mlbw_l2` | ✅ |
| **零拷贝桌面采集** | Windows 采用 WGC D3D11 → CUDA；Linux 推荐 `ivr-kms-fd` DRM/KMS 零拷贝采集（并支持 Wayland PipeWire 回退，EGL/GL → CUDA） | ✅ |
| **HDR10 全链路** | PC 处于 HDR 模式时自动启用 10-bit HDR10 串流；OpenXR 客户端内置可校准 ITU-R BT.2446 Method A PQ 亮度映射（0–1000 nits），并支持一键切换 BT.2390 HDR→SDR | ✅ |
| **低延迟与稳帧** | 编码参数参考 [Sunshine](https://github.com/LizardByte/Sunshine)，按需关键帧无周期性码率突增；VR 面板支持切换 30 / 60 / 120 / 144 / 240 Hz（默认匹配头显刷新率） | ✅ |
| **音频同步** | Windows（WASAPI）与 Linux（PipeWire / PulseAudio）低延迟同步 PC 声音到头显，支持串流时自动静音电脑扬声器（默认开启） | ✅ |
| **VR 调参与持久化** | 在 VR 面板内实时调整分辨率（1080p / 1440p / 2160p）、刷新率、编码（H.265 / AV1）、码率（10–300 Mbps，默认 100 Mbps）、HDR、立体强度、会聚、屏幕几何与 9 键数字键盘，自动持久化 | ✅ |
| **透视模式** | 设备支持时可在真实房间环境中观看虚拟 3D 屏幕，并调节背景透明度 | ✅ |

延伸文档：

- [OpenXR 客户端架构与构建说明](docs/openxr-clients.md)
- [深度转立体算法设计](docs/depth-to-stereo.md)
- [OpenXR 客户端调研笔记](docs/openxr-research.md)

## 系统要求

| | 要求 |
| :--- | :--- |
| **系统** | Windows 10 2004+ / Windows 11（x64），或 Linux（x86_64，Wayland / X11；推荐配合 `ivr-kms-fd` 零拷贝采集） |
| **显卡** | NVIDIA RTX 20 系列或更新（AV1 编码需要 RTX 40 系列），配备支持 CUDA 13 的驱动 |
| **头显** | PICO 4 / 4 Ultra、Meta Quest 3 / 3S 或其他 Android OpenXR 一体机（推荐原生 APK，亦可用 WebXR 浏览器）；或任意 OpenXR PCVR 头显 |
| **网络** | PC 与头显在同一局域网；推荐 PC 有线连接，头显连接 Wi-Fi 6 / 6E |

---

## 安装与使用

### NixOS（推荐 Linux 方式）

仓库提供开箱即用的 Nix Flake 与 NixOS 模块，自动打包 `immersive-vr`、`ivr-pcvr`、预导出模型、`ONNX Runtime 1.30.0 (CUDA 13)`、`TensorRT 10.16` 以及带 `cap_sys_admin+ep` 权限的 `ivr-kms-fd`：

```nix
# flake.nix
inputs.immersive-vr.url = "github:xkeyC/ImmersiveVR";

# configuration.nix（需要将 `inputs` 传入模块）
imports = [ inputs.immersive-vr.nixosModules.default ];
programs.immersive-vr = {
  enable = true;        # 安装 immersive-vr、ivr-pcvr、模型与 CUDA 13 / TensorRT 10 运行库
  capSysAdmin = true;   # 为 ivr-kms-fd 配置 cap_sys_admin+ep，用于无闪烁 DRM/KMS + HDR10 采集
  openFirewall = true;  # 放行 TCP/UDP 13256 端口
  # autoStart = false;  # 需要随图形会话自动启动 systemd 用户服务时可设为 true
};
```

### 预编译包（Windows / Linux / Android）

#### 1. 下载并解压到同一目录

程序、模型与运行库拆分为三个 Release 发布，按需下载后**解压到同一个文件夹**（模型与运行库极少变动，后续升级通常只需替换程序包）：

| Release | 文件 | 内容 | 需求 |
| :--- | :--- | :--- | :--- |
| [程序 v0.0.3](../../releases/tag/v0.0.3) | `ImmersiveVR-v0.0.3-windows-x64.zip` | Windows：`immersive-vr.exe`、`ivr-pcvr.exe` + VC++ 运行库 | Windows 必需 |
| | `ImmersiveVR-v0.0.3-linux-x64.tar.gz` | Linux：`immersive-vr`、`ivr-kms-fd`、`ivr-pcvr` | Linux 必需 |
| | `ImmersiveVR-v0.0.3-android-openxr.apk` | 一体机原生 OpenXR APK（PICO / Quest / Android XR，4K 与 HDR10 推荐） | 一体机推荐 |
| [模型 models-v0.0.2](../../releases/tag/models-v0.0.2) | `ImmersiveVR-models-v0.0.2.zip` | `models/depth/`（Pico `1024×576` & `770×434` FP16、Depth-Anything-V2-Small）、`models/stereo/`（iw3 mlbw_l2） | 必需 |
| [运行库 runtime-v0.0.2](../../releases/tag/runtime-v0.0.2) | `ImmersiveVR-runtime-v0.0.2-windows-x64.zip` | Windows `runtime/ort/`：ONNX Runtime 1.30.0（CUDA 13）、CUDA 13、cuDNN 9 | Windows 必需 |
| | `ImmersiveVR-runtime-tensorrt-v0.0.2-windows-x64.zip` | Windows `runtime/ort/`：TensorRT 10.16（CUDA 13，RTX 20 / 30 / 40 / 50 系列） | Windows 推荐 |

> [!NOTE]
> **TensorRT 为可选加速包**：未安装时会自动回退到 CUDA 后端；安装后深度推理速度约提升 2 倍。首次启动 TensorRT 会为当前显卡构建引擎（耗时数分钟），之后直接复用 `models/` 下的缓存。
> Linux 非 NixOS 用户可运行 `python3 scripts/fetch_onnxruntime.py`，或使用系统已安装的 CUDA 13 / cuDNN 9 / TensorRT 10 与 `ORT_DYLIB_PATH`。

解压后的目录结构（以 Windows 为例）：

```text
ImmersiveVR/
├─ immersive-vr.exe       串流服务端（配合 Android OpenXR APK 或 WebXR 浏览器）
├─ ivr-pcvr.exe           原生 OpenXR PCVR 客户端（不经编码直出头显）
├─ runtime/ort/…          ONNX Runtime、CUDA 13、cuDNN 9（与可选 TensorRT 10）
└─ models/
   ├─ depth/…             pico_1024x576_fp16.onnx 等
   └─ stereo/…
```

Linux 下建议为 `ivr-kms-fd` 授予一次 DRM 采集权限，以消除 Wayland 闪烁并启用 HDR10 元数据读取：

```bash
sudo setcap cap_sys_admin+ep ./ivr-kms-fd
```

#### 2. 启动服务端

在解压目录中运行 `immersive-vr`（Windows 双击 `immersive-vr.exe`）。首次运行弹出 Windows 防火墙提示时，请允许**专用网络**。终端日志会打印监听地址：

```text
serving on https://192.168.1.20:13256/
```

> [!TIP]
> 在本机浏览器打开 `https://localhost:13256` 并点击「预览」，可以直接并排查看左右眼画面并用鼠标调试面板。

#### 3. 在头显中连接

- **方式 A：Android OpenXR APK（推荐）**
  在 PICO / Quest / Android XR 头显上安装 `ImmersiveVR-v0.0.3-android-openxr.apk`，打开后输入日志中显示的 PC 局域网 IP 即可连接，支持 4K 高刷与 10-bit HDR10。
- **方式 B：WebXR 浏览器（免安装）**
  1. 在头显浏览器打开 `https://<电脑 IP>:13256`。
  2. 服务端使用启动时生成的自签证书，首次访问会提示「连接不是私密连接」，点击「高级」→「继续前往」（每台设备仅需一次）。
  3. 如需在真实房间观看，先打开「进入 VR」旁的**透视**开关，再点击**进入 VR**；也可通过浏览器菜单将其安装为快捷应用。

### PCVR 客户端

`ivr-pcvr`（Windows 为 `ivr-pcvr.exe`）是纯 Rust 实现的原生 OpenXR + Vulkan PCVR 客户端（支持 Windows 与 Linux，无 Unity 依赖）。它在进程内运行同一套 GPU 2D 转 3D 流水线，并通过 CUDA-Vulkan 外部内存把左右眼纹理直接提交给 OpenXR 合成层，不经过视频编码与浏览器，适用于 SteamVR、VDXR、Pimax、Meta Link、Monado、WiVRn、ALVR 等运行时。

1. 按[预编译包](#1-下载并解压到同一目录)或 NixOS 模块准备好程序、模型与运行库（`ivr-pcvr` 已包含在程序包中）。
2. 启动并激活 PC 端的 OpenXR 运行时。
3. 运行 `ivr-pcvr`（支持 `--depth-model`、`--depth-size`、`--fps`、`--monitor` 等参数，完整列表见 `ivr-pcvr --help`）。
4. 在 VR 内按菜单或握持键开关面板，调整分辨率、立体强度、会聚与屏幕几何，所有设置自动持久化。更多说明见 [docs/openxr-clients.md](docs/openxr-clients.md)。

---

## VR 内操作

- 用手柄射线指向面板按扳机，或使用手势捏合操作控制面板。
- 按握持键显示或隐藏面板；面板隐藏时，按扳机或捏合可再次呼出。
- 面板顶部实时显示分辨率、帧率、码率与延迟；其中「收 / 显」分别为采集到头显收到、采集到画面显示的时间，已按 PC 与头显时钟差校正。

| 选项 | 说明 |
| :--- | :--- |
| **传输分辨率 / 刷新率 / 编码 / 码率** | 支持 1080p / 1440p / 2160p、30–240 Hz、H.265 / AV1、10–300 Mbps（默认 100 Mbps）；修改分辨率或编码后 PC 立即重启编码器，不支持的编码会自动回退 |
| **HDR 与亮度区间** | 开关 HDR10，调节 ITU-R BT.2446 Method A 的最低 / 最高亮度（0–1000 nits），或一键切换固定 BT.2390 的 HDR→SDR 色调映射 |
| **立体强度** | 控制 3D 深度强弱（默认 `0.5%`）；调得过高可能产生视疲劳 |
| **会聚** | 设为 `0` 时画面向屏幕外凸出，设为 `1` 时向屏幕内凹入 |
| **屏幕距离 / 宽度 / 曲率 / 高度** | 调整虚拟屏幕空间位置与曲率；点击**重新居中**将屏幕移回正前方 |
| **背景透明度**（透视模式） | 控制现实房间可见度（`100%` 全透视，`0%` 全遮挡），滑块步进 `5%`，点击滑轨两端外侧可直接置为 `0%` 或 `100%` |
| **电脑静音** | 串流期间自动静音电脑扬声器（默认开启），断开连接或退出程序后自动恢复原状态 |

### 命令行参数

常用参数如下，完整列表请运行 `immersive-vr --help`：

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `--resolution` | `1440` | 初始传输分辨率（`1080` / `1440` / `2160`，不超过显示器实际分辨率） |
| `--codec` | `hevc` | 初始编码：`hevc` 或 `av1` |
| `--bitrate` | `100` | 初始码率（Mbit/s，`10–300`；客户端面板可实时切换） |
| `--fps` | `60` | 初始输出帧率（客户端面板可实时切换 `30 / 60 / 120 / 144 / 240` Hz） |
| `--preset` | `1` | NVENC 预设：`1` 速度最快、延迟最低，`7` 同码率画质最好 |
| `--depth-model` | `pico` | 深度模型族：`pico`（默认）或 `dav2s` |
| `--depth-size` | 按模型 | 深度输入尺寸（`WxH` 或宽度简写如 `1024` / `770`）；`pico` 默认 `1024x576`，`dav2s` 默认 `770x434` |
| `--stereo-mode` | `pico` | 立体合成方式：`pico`（CUDA 3D 网格投影）或 `iw3`（mlbw_l2） |
| `--monitor` | `0` | 采集的显示器编号：`0` 为主显示器，其余从 `1` 开始 |
| `--listen` | `0.0.0.0:13256` | 服务端监听地址 |
| `--mute-pc` | `true` | 串流时默认是否静音电脑（可在面板内切换） |
| `--divergence` / `--convergence` | `2` / `0.5` | 初始立体强度与会聚 |
| `--providers` | `trt,cuda,dml,cpu` | 推理后端优先级列表，按顺序尝试 |
| `--http` | 关 | 使用明文 HTTP 代替 HTTPS（WebXR 此时仅支持 `http://localhost`，如配合 `adb reverse`） |

<details>
<summary><strong>常见问题排查</strong></summary>

- **头显打不开网页**：确认 PC 与头显在同一局域网、防火墙已放行专用网络，且地址以 `https://` 开头。
- **提示无法解码**：在面板的「编码」中切换另一种编码（Quest 3 支持 H.265 与 AV1 硬件解码）。
- **延迟高或卡顿**：适当降低分辨率或码率；建议 PC 使用有线连接，头显靠近路由器并连接 5 GHz / 6 GHz 频段。
- **3D 效果偏强或偏弱**：在面板内微调「立体强度」，感到刺眼时适当调低。

</details>

---

## 工作原理

整条流水线在 GPU 显存内零拷贝衔接，按固定输出节拍取最新采集帧，按需走视频串流或本地 OpenXR 直出：

<p align="center">
  <img src="docs/assets/pipeline.svg" alt="ImmersiveVR Zero-Copy GPU Pipeline Architecture" width="100%" />
</p>

---

## 性能

### 测试环境

- **硬件**：RTX 4090，主显示器 4K 240 Hz，驱动 616.56。
- **运行库**：ONNX Runtime 1.30（CUDA 12）+ TensorRT 10.16；NVENC 预设 P1，H.265。
- **负载**：`--synthetic` 4K 合成测试图（每帧横向滚动，近似持续运动的游戏画面，负载高于常规桌面）。
- **延迟口径**：同机无头 Chrome 客户端实测，不包含 Wi-Fi 无线传输与头显端解码耗时。

### 各阶段耗时（每帧重算，60 fps 输出）

| 阶段 | 1440p 每眼（帧 `2560×2880`） | 2160p 每眼（帧 `3840×4320`） |
| :--- | :---: | :---: |
| 每秒新画面 | 60 | 60 |
| GPU 占用 | 约 48% | 约 48% |
| 采集缩放到眼尺寸（GPU） | 0.14 ms | 0 ms（与采集尺寸一致，共享纹理） |
| 深度模型（TensorRT，含归一化） | 约 3.4 ms | 约 3.6 ms |
| mlbw_l2 立体字段（TensorRT） | 约 2.3 ms | 约 3.4 ms |
| 左右眼渲染（CUDA 核函数） | 0.12 ms | 0.20 ms |
| NVENC 编码（P1） | 2.9 ms | 5.3 ms |
| **采集 → 编码完成（中位数）** | **约 8 ms** | **约 10 ms** |
| 采集 → 浏览器收到 / 显示 | 9–11 ms / 12–15 ms | — |

实测码率：1440p 约 48 Mbps（目标 60），2160p 约 82–100 Mbps；H.265 与 AV1 均可在浏览器稳定 60 fps 解码。

<details>
<summary><strong>展开详细数据：帧节奏、编码帧大小与优化前后对比</strong></summary>

#### 帧节奏（输出 60 fps，不同画面源刷新率）

| 画面源 | 实际输出 | 到达间隔 p10 / 中位 / p90 | 采集 → 编码完成 |
| :--- | :---: | :---: | :---: |
| 60 Hz | 60.0 fps | 16.2 / 16.7 / 17.1 ms | 4.5 ms |
| 144 Hz | 60.0 fps | 15.9 / 16.7 / 17.4 ms | 7.7 ms |
| 240 Hz（1440p） | 60.0 fps | 16.2 / 16.6 / 17.2 ms | 7.8 ms |
| 240 Hz（2160p） | 60.0 fps | 16.1 / 16.7 / 17.2 ms | 10.2 ms |

#### 编码帧大小（2160p，连续 11 秒）

每帧平均 `167 KB`，最大 `183 KB`，整段仅有连接时请求的 1 个关键帧。单帧体积始终低于单帧时间内的网络吞吐上限，避免了关键帧突增引起的周期性卡顿。

#### 优化前后对比

| 指标 | 初版 | 当前 |
| :--- | :--- | :--- |
| 1440p 每秒新画面 | 约 52（可见掉帧） | **60** |
| 2160p 每秒新画面 | 约 29 | **60** |
| 1440p GPU 占用 | 60–88% | **约 48%**（且深度与立体已改为每帧计算） |
| 编码器入口 → 客户端收到 | 32 ms（ffmpeg 管道） | **约 4 ms**（进程内 NVENC） |
| 2160p 左右眼渲染 | 17.8 ms（ONNX 图） | **0.2 ms**（CUDA 核函数） |
| 深度 / 立体模型 | 4.1 / 5.0 ms（CUDA） | **1.9 / 2.3 ms**（TensorRT，单独测） |
| 1440p 编码 | 5.4 ms（P4） | **2.9 ms**（P1 + 两遍） |
| 关键帧 | 每秒一次，单帧最高约为均值 15 倍 | **按需发送**，单帧不超过单帧可传输上限 |

</details>

---

## 从源码构建

### 依赖

- Windows 10/11 x64 或 Linux x86_64，配备支持 CUDA 13 的 NVIDIA 显卡与驱动。
- [Rust](https://rustup.rs/)：`rust-toolchain.toml` 已锁定 `1.95.0`，`rustup` 会自动安装。
- ONNX Runtime 1.30.0 GPU（CUDA 13）：运行 `python scripts/fetch_onnxruntime.py` 自动下载并校验 SHA-256 到 `runtime/ort/`，配合 CUDA 13 + cuDNN 9（与可选 TensorRT 10）使用。Nix 用户可直接进入 `nix develop`（桌面端）或 `nix develop .#android`（Android OpenXR APK）。
- CUDA Toolkit：仅在修改 `kernels.cu` 重新生成 `kernels.ptx` 时需要，仓库已附带编译好的 PTX。

### 编译

```bash
cargo build --release -p immersive-vr -p ivr-pcvr
```

产物位于 `target/release/`（`immersive-vr`、`ivr-pcvr`，Linux 额外生成 `ivr-kms-fd`）。在仓库根目录运行时，默认从 `models/` 加载模型、从 `runtime/ort/` 加载 ONNX Runtime。

如果本机运行库位于其他路径，可在 `runtime/runtime.txt`（已加入 `.gitignore`）中按顺序指定搜索目录；命令行参数 `--ort` / `--lib-dir` 优先级更高：

```ini
# ONNX Runtime 库
ort=D:/libs/onnxruntime/onnxruntime.dll
# CUDA 13 / cuDNN 9 / TensorRT 10 的 DLL 目录
lib=D:/libs/cuda13/bin
lib=D:/libs/TensorRT-10/lib
```

### 模型与客户端打包

- **获取或导出模型**：可直接下载 [`models-v0.0.2`](../../releases/tag/models-v0.0.2)，或自行导出：
  ```bash
  # 1. Pico FP16 深度模型（默认 1024x576 / 770x434）
  python scripts/export_pico_depth.py --out models/depth
  # 2. 传统 DAV2S 深度模型
  python scripts/export_depth.py --source models/source/Depth-Anything-V2-Small-hf --out models/depth --size 770x434 --image <照片>
  # 3. 传统 iw3 立体模型
  <nunif>/.venv/Scripts/python.exe scripts/export_iw3_stereo.py --nunif <nunif> --size 770x434 --image <照片>
  ```
- **Android OpenXR APK**：运行 `./scripts/build_android_apk.sh release`，产物位于 `android/app/build/outputs/apk/release/app-release.apk`。
- **测试**：
  ```bash
  cargo test --release --workspace
  # 需要模型与 GPU 的测试（未设置环境变量时自动跳过）
  IVR_DEPTH_MODEL_DIR=models/depth IVR_STEREO_MODEL_DIR=models/stereo ORT_DYLIB_PATH=runtime/ort/onnxruntime.dll \
    cargo test --release --workspace
  ```
- **打包发布**：
  ```bash
  cargo build --release -p immersive-vr -p ivr-pcvr
  python scripts/package_release.py --version 0.0.3 --only programs
  ```
  产物写入 `target/dist/`（Windows `.zip` / Linux `.tar.gz`），支持 `--only programs,models,runtime,tensorrt`。

<details>
<summary><strong>开发调试工具与仓库目录结构</strong></summary>

#### 开发工具

- `--synthetic`：使用移动测试图替代屏幕采集，用于压测吞吐能力。
- `--synthetic-fps 240`：模拟高刷新率显示器输入。
- `--never-mute-pc`：测试期间禁止修改电脑扬声器静音状态。
- `scripts/ws_probe.mjs`：统计视频流帧率、码率与帧到达间隔。
- `scripts/page_check.mjs`：通过无头 Chrome 自动检查 WebXR 网页端。

#### 目录结构

| 路径 | 内容 |
| :--- | :--- |
| `crates/immersive-vr` | 主服务端：采集（WGC / Linux DRM-KMS & PipeWire）、GPU 流水线、CUDA 核函数（`kernels.cu`）、NVENC、音频、HTTPS / WebSocket 与 `ivr-kms-fd`；`web/` 在编译期嵌入 |
| `crates/depth-infer` | ONNX Runtime 推理：Pico / DAV2S 深度、mlbw 立体字段、深度归一化与平滑 |
| `crates/ivr-xr-core` | 共享 OpenXR + Vulkan 立体渲染、HDR 映射、合成层、交互与 VR 面板 |
| `crates/ivr-pcvr` | 原生 PCVR 客户端（Windows / Linux，OpenXR + Vulkan，无 Unity 依赖） |
| `crates/ivr-android` | Android OpenXR 原生库（MediaCodec 硬解 + AAudio + OpenXR） |
| `android/` | Android OpenXR APK 工程（Quest / PICO / Android XR） |
| `scripts/` | 模型导出、ONNX Runtime 下载、发布打包与 E2E 校验脚本 |
| `docs/` | 设计文档与研究笔记 |

</details>

---

## 致谢

- [nunif / iw3](https://github.com/nagadomi/nunif)（nagadomi，MIT，模型权重同为 MIT）：mlbw_l2 立体生成网络与 backward warp 算法。
- [Depth-Anything-V2](https://github.com/DepthAnything/Depth-Anything-V2)：深度估计（Small 模型，Apache-2.0）。
- [Sunshine](https://github.com/LizardByte/Sunshine)（LizardByte）：低延迟编码参数与帧节奏思路。
- [ONNX Runtime](https://github.com/microsoft/onnxruntime) 与 [ort](https://github.com/pykeio/ort)：模型推理。
- [moq-nvenc](https://crates.io/crates/moq-nvenc)（源自 [nvidia-video-codec-sdk](https://github.com/ViliamVadocz/nvidia-video-codec-sdk)）与 [cudarc](https://github.com/coreylowman/cudarc)：NVENC 与 CUDA 绑定。
- [Khronos OpenXR](https://www.khronos.org/openxr/)、`openxrs` 与 `ash`：原生 PCVR 与 Android OpenXR 客户端。
- [windows-capture](https://github.com/NiiightmareXD/windows-capture)、[wasapi-rs](https://github.com/HEnquist/wasapi-rs)、[axum](https://github.com/tokio-rs/axum) 等 Rust 生态项目。

## 许可证

代码以 [MIT](LICENSE-MIT) 或 [Apache-2.0](LICENSE-APACHE) 双许可证发布，可任选其一。模型 Release 包内的权重遵循各自原有许可证：Depth-Anything-V2-Small 为 Apache-2.0，iw3 权重为 MIT。
