"""Packs release archives into target/dist. Every archive unpacks into the same
folder:

  ImmersiveVR-v<ver>-windows-x64.zip          Windows programs: immersive-vr.exe
                                               (streaming server) and ivr-pcvr.exe
                                               (native OpenXR PCVR client) + VC++ runtime
  ImmersiveVR-v<ver>-linux-x64.tar.gz         Linux programs: immersive-vr, ivr-kms-fd,
                                               ivr-pcvr + README-linux.txt
  ImmersiveVR-models-v<ver>.zip               models/depth (Pico + DAV2S), models/stereo (iw3)
  ImmersiveVR-runtime-v<ver>-windows-x64.zip  runtime/ort: ONNX Runtime 1.30 (CUDA 13),
                                               CUDA 13 runtime/cuBLAS/cuFFT/NVRTC, cuDNN 9
  ImmersiveVR-runtime-tensorrt-v<ver>-windows-x64.zip
                                               runtime/ort: TensorRT 10 (CUDA 13) for RTX 20-50

Usage:
  python scripts/package_release.py --version 0.0.2 --only programs
  python scripts/package_release.py --version 0.0.2 --only models
  python scripts/package_release.py --version 0.0.2 --only runtime,tensorrt --search-dir <venv>
"""

from __future__ import annotations

import argparse
import fnmatch
import os
import platform
import stat
import sys
import tarfile
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DIST = REPO / "target" / "dist"

# ONNX Runtime GPU (CUDA 13) DLLs
ORT_FILES = [
    "onnxruntime.dll",
    "onnxruntime_providers_shared.dll",
    "onnxruntime_providers_cuda.dll",
    "onnxruntime_providers_tensorrt.dll",
]

# Required CUDA 13 + cuDNN 9 DLL patterns (exact names or glob patterns for minor-versioned NVRTC)
CUDA13_PATTERNS = [
    "cudart64_13.dll",
    "cublas64_13.dll",
    "cublasLt64_13.dll",
    "cufft64_12.dll",
    "cudnn64_9.dll",
    "cudnn_graph64_9.dll",
    "cudnn_ops64_9.dll",
    "cudnn_cnn64_9.dll",
    "cudnn_adv64_9.dll",
    "cudnn_heuristic64_9.dll",
    "cudnn_engines_precompiled64_9.dll",
    "cudnn_engines_runtime_compiled64_9.dll",
    "nvrtc64_13*.dll",
    "nvrtc-builtins64_13*.dll",
]

# TensorRT 10 (CUDA 13) core DLLs + consumer GPU builder resources (RTX 20 / 30 / 40 / 50).
# Other GPUs fall back cleanly to the CUDA provider.
TENSORRT_REQUIRED = [
    "nvinfer_10.dll",
    "nvinfer_plugin_10.dll",
    "nvonnxparser_10.dll",
]
TENSORRT_OPTIONAL = [
    "nvinfer_dispatch_10.dll",
    "nvinfer_lean_10.dll",
    "nvinfer_builder_resource_10.dll",
    "nvinfer_builder_resource_sm75_10.dll",
    "nvinfer_builder_resource_sm86_10.dll",
    "nvinfer_builder_resource_sm89_10.dll",
    "nvinfer_builder_resource_sm120_10.dll",
]

MODEL_FILES = [
    "models/depth/pico_1024x576_fp16.onnx",
    "models/depth/pico_770x434_fp16.onnx",
    "models/depth/dav2s_770x434_fp32.onnx",
    "models/depth/dav2s_770x434_fp16.onnx",
    "models/stereo/iw3_mlbw_l2_d1_770x434_fields.onnx",
    "models/stereo/iw3_mlbw_l2_d2_770x434_fields.onnx",
    "models/stereo/iw3_mlbw_l2_d3_770x434_fields.onnx",
]

# The MSVC runtime both programs and ONNX Runtime link against, app-local.
VC_RUNTIME = ["vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll", "msvcp140_1.dll"]

RUNTIME_NOTICE = """ImmersiveVR runtime libraries (unpack next to immersive-vr.exe / ivr-pcvr.exe)

runtime/ort/ holds third-party libraries, redistributed under their licenses:
- ONNX Runtime 1.30.0 (MIT): see LICENSE-onnxruntime.txt and ThirdPartyNotices-onnxruntime.txt
- NVIDIA CUDA 13 runtime, cuBLAS, cuFFT, NVRTC: NVIDIA CUDA Toolkit EULA,
  https://docs.nvidia.com/cuda/eula/
- NVIDIA cuDNN 9 (CUDA 13): NVIDIA cuDNN Software License Agreement,
  https://docs.nvidia.com/deeplearning/cudnn/latest/reference/eula.html
"""

TENSORRT_NOTICE = """ImmersiveVR TensorRT libraries (optional; unpack next to immersive-vr.exe / ivr-pcvr.exe)

runtime/ort/ gets NVIDIA TensorRT 10 (CUDA 13) for RTX 20 / 30 / 40 / 50 GPUs,
redistributed under the NVIDIA TensorRT Software License Agreement:
https://docs.nvidia.com/deeplearning/tensorrt/latest/reference/sla.html
"""

MODELS_NOTICE = """ImmersiveVR models (unpack next to immersive-vr / ivr-pcvr)

- models/depth/pico_1024x576_fp16.onnx (default) & pico_770x434_fp16.onnx:
  Pico Spatial Video recurrent mono2stereo metric depth model, exported to FP16 ONNX
  (scripts/export_pico_depth.py). Used with the CUDA 3D scanline mesh stereo renderer.
- models/depth/dav2s_770x434_fp32.onnx & dav2s_770x434_fp16.onnx:
  Depth-Anything-V2-Small (Apache-2.0), https://github.com/DepthAnything/Depth-Anything-V2
  Exported to ONNX at 770x434 (scripts/export_depth.py).
- models/stereo/iw3_mlbw_l2_d{1,2,3}_770x434_fields.onnx:
  iw3 mlbw_l2 (MIT, nagadomi), https://github.com/nagadomi/nunif
  Exported to ONNX at 770x434 (scripts/export_iw3_stereo.py).
"""

LINUX_README = """ImmersiveVR Linux x86_64
========================

Binaries in this archive:
  - immersive-vr   : Streaming server (for standalone Android OpenXR APK & WebXR headsets)
  - ivr-kms-fd     : Zero-copy DRM/KMS framebuffer helper (eliminates Wayland capture flicker)
  - ivr-pcvr       : Native OpenXR + Vulkan PCVR client (SteamVR / Monado / WiVRn / ALVR)

Quick start:
  1. Extract the models archive (models-v0.0.2) into this folder so ./models/ exists.
  2. Install ONNX Runtime 1.30.0 (CUDA 13) + CUDA 13 + cuDNN 9 (+ optional TensorRT 10)
     into ./runtime/ort/ or export ORT_DYLIB_PATH / LD_LIBRARY_PATH.
  3. (Recommended on Wayland / KWin / HDR) Grant DRM capture capability to ivr-kms-fd once:
       sudo setcap cap_sys_admin+ep ./ivr-kms-fd
  4. Run ./immersive-vr (for headset streaming) or ./ivr-pcvr (for PCVR).
"""


def index_dlls(search_dirs: list[Path]) -> dict[str, Path]:
    """Recursively index all DLLs under `search_dirs` (first match wins, case-insensitive)."""
    found: dict[str, Path] = {}
    for root in search_dirs:
        if not root.exists():
            continue
        if root.is_file():
            key = root.name.lower()
            found.setdefault(key, root)
            continue
        for path in sorted(root.rglob("*.dll")):
            if path.is_file():
                found.setdefault(path.name.lower(), path)
    return found


def runtime_search_dirs(extra_dirs: list[Path]) -> tuple[Path, list[Path]]:
    """Returns (ort_dir, search_dirs) combining runtime/runtime.txt, runtime/ort, and --search-dir."""
    dirs: list[Path] = []
    ort_dir = REPO / "runtime" / "ort"
    rt_txt = REPO / "runtime" / "runtime.txt"
    if rt_txt.is_file():
        for line in rt_txt.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("ort="):
                p = Path(line[4:].strip())
                ort_dir = p.parent if p.is_file() else p
                dirs.append(ort_dir)
            elif line.startswith("lib="):
                dirs.append(Path(line[4:].strip()))
    if ort_dir.exists() and ort_dir not in dirs:
        dirs.insert(0, ort_dir)
    for d in extra_dirs:
        if d not in dirs:
            dirs.append(d)
    return ort_dir, dirs


def find_exact(name: str, dirs: list[Path]) -> Path:
    for directory in dirs:
        path = directory / name
        if path.is_file():
            return path
    sys.exit(f"{name} not found in: " + ", ".join(str(d) for d in dirs))


def resolve_patterns(patterns: list[str], dll_map: dict[str, Path], required: bool = True) -> list[Path]:
    matched: list[Path] = []
    seen: set[str] = set()
    for pat in patterns:
        pat_l = pat.lower()
        hits = [p for name, p in sorted(dll_map.items()) if fnmatch.fnmatch(name, pat_l)]
        if not hits and required:
            sys.exit(f"required library matching {pat!r} not found (indexed {len(dll_map)} DLLs)")
        for p in hits:
            k = p.name.lower()
            if k not in seen:
                seen.add(k)
                matched.append(p)
    return matched


class Zip:
    def __init__(self, name: str):
        self.path = DIST / name
        self.path.unlink(missing_ok=True)
        self.zip = zipfile.ZipFile(self.path, "w", zipfile.ZIP_DEFLATED, compresslevel=6)
        self.raw = 0

    def add(self, source: Path, name: str):
        self.zip.write(source, name)
        self.raw += source.stat().st_size

    def text(self, name: str, content: str):
        self.zip.writestr(name, content)

    def close(self):
        self.zip.close()
        size = self.path.stat().st_size
        print(f"{self.path.name}: {self.raw / 2**20:,.1f} MiB -> {size / 2**20:,.1f} MiB")
        if size >= 2 * 2**30:
            sys.exit(f"{self.path.name} is over GitHub's 2 GiB asset limit")


def programs_windows(version: str):
    server = REPO / "target" / "release" / "immersive-vr.exe"
    pcvr = REPO / "target" / "release" / "ivr-pcvr.exe"
    if not server.is_file():
        sys.exit("build it first: cargo build --release -p immersive-vr --bin immersive-vr")
    if not pcvr.is_file():
        sys.exit("build it first: cargo build --release -p ivr-pcvr")

    out = Zip(f"ImmersiveVR-v{version}-windows-x64.zip")
    out.add(server, "immersive-vr.exe")
    out.add(pcvr, "ivr-pcvr.exe")

    system = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"
    for name in VC_RUNTIME:
        out.add(find_exact(name, [system]), name)
    for name in ["LICENSE-MIT", "LICENSE-APACHE"]:
        if (REPO / name).is_file():
            out.add(REPO / name, name)
    out.close()


def programs_linux(version: str):
    bins = ["immersive-vr", "ivr-kms-fd", "ivr-pcvr"]
    paths = []
    for b in bins:
        p = REPO / "target" / "release" / b
        if not p.is_file():
            sys.exit(f"missing {p}; build with cargo build --release -p immersive-vr -p ivr-pcvr")
        paths.append((b, p))

    out_path = DIST / f"ImmersiveVR-v{version}-linux-x64.tar.gz"
    out_path.unlink(missing_ok=True)
    raw = 0
    prefix = f"ImmersiveVR-v{version}-linux-x64"
    with tarfile.open(out_path, "w:gz", compresslevel=6) as tf:
        for name, p in paths:
            ti = tf.gettarinfo(str(p), arcname=f"{prefix}/{name}")
            ti.mode = stat.S_IFREG | 0o755
            with p.open("rb") as f:
                tf.addfile(ti, f)
            raw += p.stat().st_size
        for name in ["LICENSE-MIT", "LICENSE-APACHE"]:
            p = REPO / name
            if p.is_file():
                tf.add(str(p), arcname=f"{prefix}/{name}")
                raw += p.stat().st_size
        readme_bytes = LINUX_README.encode("utf-8")
        ti = tarfile.TarInfo(name=f"{prefix}/README-linux.txt")
        ti.size = len(readme_bytes)
        ti.mode = 0o644
        import io
        tf.addfile(ti, io.BytesIO(readme_bytes))
        raw += len(readme_bytes)

    size = out_path.stat().st_size
    print(f"{out_path.name}: {raw / 2**20:,.1f} MiB -> {size / 2**20:,.1f} MiB")


def programs(version: str, _extra_dirs: list[Path]):
    if platform.system() == "Windows":
        programs_windows(version)
    elif platform.system() == "Linux":
        programs_linux(version)
    else:
        sys.exit(f"unsupported platform for programs packaging: {platform.system()}")


def models(version: str, _extra_dirs: list[Path]):
    out = Zip(f"ImmersiveVR-models-v{version}.zip")
    for name in MODEL_FILES:
        path = REPO / name
        if not path.is_file():
            sys.exit(f"{name} is missing (see scripts/export_pico_depth.py & scripts/export_depth.py)")
        out.add(path, name)
    out.text("models/NOTICE.txt", MODELS_NOTICE)
    out.close()


def runtime(version: str, extra_dirs: list[Path]):
    ort_dir, dirs = runtime_search_dirs(extra_dirs)
    dll_map = index_dlls(dirs)
    files = resolve_patterns(ORT_FILES + CUDA13_PATTERNS, dll_map, required=True)

    out = Zip(f"ImmersiveVR-runtime-v{version}-windows-x64.zip")
    for path in files:
        print(f"  [runtime] {path.name} ({path.stat().st_size / 2**20:.1f} MiB)")
        out.add(path, f"runtime/ort/{path.name}")

    # Copy ORT license/notice files if present next to ort_dir or in search dirs
    for base in [ort_dir, ort_dir.parent, *dirs]:
        for name in ["LICENSE", "ThirdPartyNotices.txt"]:
            cand = base / name
            if cand.is_file():
                stem = Path(name).stem
                target = f"runtime/ort/{stem}-onnxruntime.txt"
                if target not in out.zip.namelist():
                    out.add(cand, target)
    out.text("runtime/ort/NOTICE.txt", RUNTIME_NOTICE)
    out.close()


def tensorrt(version: str, extra_dirs: list[Path]):
    _, dirs = runtime_search_dirs(extra_dirs)
    dll_map = index_dlls(dirs)
    req_files = resolve_patterns(TENSORRT_REQUIRED, dll_map, required=True)
    opt_files = resolve_patterns(TENSORRT_OPTIONAL, dll_map, required=False)

    # Deduplicate while preserving order
    files: list[Path] = []
    seen: set[str] = set()
    for p in req_files + opt_files:
        k = p.name.lower()
        if k not in seen:
            seen.add(k)
            files.append(p)

    out = Zip(f"ImmersiveVR-runtime-tensorrt-v{version}-windows-x64.zip")
    for path in files:
        print(f"  [tensorrt] {path.name} ({path.stat().st_size / 2**20:.1f} MiB)")
        out.add(path, f"runtime/ort/{path.name}")
    out.text("runtime/ort/NOTICE-tensorrt.txt", TENSORRT_NOTICE)
    out.close()


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", default="0.0.2")
    parser.add_argument(
        "--only",
        default="programs",
        help="comma-separated: programs, models, runtime, tensorrt",
    )
    parser.add_argument(
        "--search-dir",
        action="append",
        type=Path,
        default=[],
        help="extra directories to recursively search for runtime/TensorRT DLLs (repeatable)",
    )
    args = parser.parse_args()
    DIST.mkdir(parents=True, exist_ok=True)
    steps = {
        "programs": programs,
        "models": models,
        "runtime": runtime,
        "tensorrt": tensorrt,
    }
    for name in [s.strip() for s in args.only.split(",") if s.strip()]:
        if name not in steps:
            sys.exit(f"unknown package {name!r}; choose from {', '.join(steps)}")
        steps[name](args.version, args.search_dir)


if __name__ == "__main__":
    main()
