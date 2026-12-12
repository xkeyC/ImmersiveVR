"""End-to-end verification checks for packaged ImmersiveVR release artifacts.

Subcommands:
  windows-programs <zip>
  linux-programs <tar.gz>
  android-apk <apk>
  windows-runtime <runtime-zip> <tensorrt-zip>
"""

from __future__ import annotations

import argparse
import os
import shutil
import stat
import struct
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

GITHUB_ASSET_LIMIT = 2 * 2**30

# Standard Windows OS / API-set / MSVC / NVIDIA driver DLLs that do not ship inside runtime/ort.
ALLOWED_EXTERNAL_WIN_DLLS = {
    # Windows core / OS DLLs
    "advapi32.dll",
    "bcrypt.dll",
    "bcryptprimitives.dll",
    "cfgmgr32.dll",
    "combase.dll",
    "coremessaging.dll",
    "crypt32.dll",
    "d3d11.dll",
    "d3d12.dll",
    "d3dcompiler_47.dll",
    "dbghelp.dll",
    "dwmapi.dll",
    "dxgi.dll",
    "gdi32.dll",
    "imm32.dll",
    "iphlpapi.dll",
    "kernel32.dll",
    "kernelbase.dll",
    "mfplat.dll",
    "mmdevapi.dll",
    "msvcrt.dll",
    "netapi32.dll",
    "ntdll.dll",
    "ole32.dll",
    "oleaut32.dll",
    "opengl32.dll",
    "powrprof.dll",
    "propsys.dll",
    "psapi.dll",
    "rpcrt4.dll",
    "secur32.dll",
    "setupapi.dll",
    "shcore.dll",
    "shell32.dll",
    "shlwapi.dll",
    "ucrtbase.dll",
    "user32.dll",
    "userenv.dll",
    "uxtheme.dll",
    "version.dll",
    "vulkan-1.dll",
    "winhttp.dll",
    "winmm.dll",
    "ws2_32.dll",
    # VC++ redistributable (bundled in the main Windows program zip)
    "concrt140.dll",
    "msvcp140.dll",
    "msvcp140_1.dll",
    "msvcp140_2.dll",
    "vcruntime140.dll",
    "vcruntime140_1.dll",
    "vcomp140.dll",
    # NVIDIA display driver DLLs (provided by host GPU driver)
    "nvcuda.dll",
    "nvml.dll",
    "nvapi64.dll",
    "nvencodeapi64.dll",
}

ALLOWED_EXTERNAL_WIN_PREFIXES = (
    "api-ms-win-",
    "ext-ms-win-",
)


def is_allowed_external_win_dll(name: str) -> bool:
    low = name.lower()
    if low in ALLOWED_EXTERNAL_WIN_DLLS:
        return True
    return any(low.startswith(p) for p in ALLOWED_EXTERNAL_WIN_PREFIXES)


def run_cmd(cmd: list[str], cwd: Path | None = None, expect_ok: bool = True) -> subprocess.CompletedProcess[str]:
    print(f"[e2e] $ {' '.join(cmd)}")
    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=60,
    )
    if expect_ok and proc.returncode != 0:
        print(proc.stdout)
        print(proc.stderr, file=sys.stderr)
        sys.exit(f"[e2e] command failed with exit code {proc.returncode}: {' '.join(cmd)}")
    return proc


def check_pe_imports(pe_path: Path, local_dlls: set[str]) -> None:
    try:
        import pefile  # type: ignore
    except ImportError:
        print(f"[e2e] pefile not installed; skipping PE import inspection for {pe_path.name}")
        return

    pe = pefile.PE(str(pe_path), fast_load=True)
    pe.parse_data_directories(
        directories=[
            pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_IMPORT"],
            pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT"],
        ]
    )
    missing: list[str] = []
    imports: list[str] = []
    if hasattr(pe, "DIRECTORY_ENTRY_IMPORT"):
        for entry in pe.DIRECTORY_ENTRY_IMPORT:
            dll = entry.dll.decode("utf-8", errors="replace")
            imports.append(dll)
            low = dll.lower()
            if low not in local_dlls and not is_allowed_external_win_dll(low):
                missing.append(dll)

    delay_missing: list[str] = []
    if hasattr(pe, "DIRECTORY_ENTRY_DELAY_IMPORT"):
        for entry in pe.DIRECTORY_ENTRY_DELAY_IMPORT:
            dll = entry.dll.decode("utf-8", errors="replace")
            low = dll.lower()
            if low not in local_dlls and not is_allowed_external_win_dll(low):
                delay_missing.append(dll)

    pe.close()
    print(f"[e2e] PE imports ({pe_path.name}): {', '.join(sorted(set(imports)))}")
    if delay_missing:
        print(f"[e2e]   delay-load external ({pe_path.name}): {', '.join(sorted(set(delay_missing)))}")
    if missing:
        sys.exit(
            f"[e2e] FAIL: {pe_path.name} has unresolved non-system PE imports: {', '.join(sorted(set(missing)))}"
        )


def verify_windows_programs(archive: Path) -> None:
    if not archive.is_file():
        sys.exit(f"[e2e] archive not found: {archive}")
    size = archive.stat().st_size
    print(f"[e2e] verifying Windows programs zip: {archive.name} ({size / 2**20:.1f} MiB)")
    if size >= GITHUB_ASSET_LIMIT:
        sys.exit(f"[e2e] archive exceeds GitHub 2 GiB limit: {size}")

    with tempfile.TemporaryDirectory(prefix="ivr-e2e-win-") as tmp:
        root = Path(tmp)
        with zipfile.ZipFile(archive, "r") as zf:
            zf.extractall(root)

        required = [
            "immersive-vr.exe",
            "ivr-pcvr.exe",
            "vcruntime140.dll",
            "vcruntime140_1.dll",
            "msvcp140.dll",
            "msvcp140_1.dll",
            "LICENSE-MIT",
            "LICENSE-APACHE",
        ]
        for rel in required:
            p = root / rel
            if not p.is_file():
                sys.exit(f"[e2e] missing required file in zip: {rel}")

        local_dlls = {p.name.lower() for p in root.glob("*.dll")}
        check_pe_imports(root / "immersive-vr.exe", local_dlls)
        check_pe_imports(root / "ivr-pcvr.exe", local_dlls)

        # CLI E2E smoke tests
        help_srv = run_cmd([str(root / "immersive-vr.exe"), "--help"], cwd=root)
        for flag in ("--listen", "--depth-model", "--depth-size", "--stereo-mode", "--ort"):
            if flag not in help_srv.stdout:
                sys.exit(f"[e2e] immersive-vr.exe --help missing expected flag {flag}")

        help_pcvr = run_cmd([str(root / "ivr-pcvr.exe"), "--help"], cwd=root)
        for flag in ("--depth-model", "--depth-size", "--stereo-mode", "--ort", "--fps"):
            if flag not in help_pcvr.stdout:
                sys.exit(f"[e2e] ivr-pcvr.exe --help missing expected flag {flag}")

        # Verify clean error exit when --ort points to a nonexistent path (no crash/missing-DLL dialog)
        bad = run_cmd(
            [str(root / "immersive-vr.exe"), "--ort", str(root / "nonexistent-ort.dll")],
            cwd=root,
            expect_ok=False,
        )
        if bad.returncode == 0:
            sys.exit("[e2e] expected immersive-vr.exe --ort nonexistent to fail cleanly, got exit 0")
        print(f"[e2e] bad --ort exited cleanly with code {bad.returncode}")

    print("[e2e] PASS: Windows programs package verified!")


def verify_linux_programs(archive: Path) -> None:
    if not archive.is_file():
        sys.exit(f"[e2e] archive not found: {archive}")
    size = archive.stat().st_size
    print(f"[e2e] verifying Linux programs tarball: {archive.name} ({size / 2**20:.1f} MiB)")

    with tempfile.TemporaryDirectory(prefix="ivr-e2e-linux-") as tmp:
        tmp_path = Path(tmp)
        with tarfile.open(archive, "r:gz") as tf:
            tf.extractall(tmp_path)

        entries = list(tmp_path.iterdir())
        if len(entries) != 1 or not entries[0].is_dir():
            sys.exit(f"[e2e] expected single top-level directory in tar.gz, found: {[e.name for e in entries]}")
        root = entries[0]

        required_files = [
            "immersive-vr",
            "ivr-kms-fd",
            "ivr-pcvr",
            "README-linux.txt",
            "LICENSE-MIT",
            "LICENSE-APACHE",
        ]
        for rel in required_files:
            p = root / rel
            if not p.is_file():
                sys.exit(f"[e2e] missing required file in tar.gz: {rel}")

        bins = ["immersive-vr", "ivr-kms-fd", "ivr-pcvr"]
        for name in bins:
            p = root / name
            mode = p.stat().st_mode
            if not (mode & stat.S_IXUSR):
                sys.exit(f"[e2e] binary is not executable: {name} (mode={oct(mode)})")
            ldd = run_cmd(["ldd", str(p)], cwd=root)
            print(ldd.stdout.strip())
            for line in ldd.stdout.splitlines():
                if "not found" in line:
                    sys.exit(f"[e2e] missing shared library for {name}: {line.strip()}")
            if name == "ivr-kms-fd":
                for forbidden in ("libcuda", "libonnxruntime", "libvulkan", "libopenxr", "libEGL", "libGL"):
                    if forbidden.lower() in ldd.stdout.lower():
                        sys.exit(
                            f"[e2e] ivr-kms-fd must not link against {forbidden} (breaks cap_sys_admin isolation)"
                        )

        # CLI E2E smoke tests
        help_srv = run_cmd([str(root / "immersive-vr"), "--help"], cwd=root)
        for flag in ("--listen", "--depth-model", "--depth-size", "--stereo-mode", "--ort"):
            if flag not in help_srv.stdout:
                sys.exit(f"[e2e] immersive-vr --help missing expected flag {flag}")

        help_pcvr = run_cmd([str(root / "ivr-pcvr"), "--help"], cwd=root)
        for flag in ("--depth-model", "--depth-size", "--stereo-mode", "--ort", "--fps"):
            if flag not in help_pcvr.stdout:
                sys.exit(f"[e2e] ivr-pcvr --help missing expected flag {flag}")

        bad = run_cmd(
            [str(root / "immersive-vr"), "--ort", "/nonexistent/libonnxruntime.so"],
            cwd=root,
            expect_ok=False,
        )
        if bad.returncode <= 0:
            sys.exit(f"[e2e] immersive-vr --ort nonexistent exited unexpectedly with {bad.returncode}")

        # ivr-kms-fd should fail cleanly (exit 1, not signal) when DRM/KMS is absent in headless CI
        kms = run_cmd([str(root / "ivr-kms-fd")], cwd=root, expect_ok=False)
        if kms.returncode <= 0:
            sys.exit(f"[e2e] ivr-kms-fd exited unexpectedly with {kms.returncode}")
        print(f"[e2e] ivr-kms-fd headless exit code: {kms.returncode}")

    print("[e2e] PASS: Linux programs package verified!")


def find_android_tool(name: str) -> str | None:
    direct = shutil.which(name)
    if direct:
        return direct
    for env_key in ("ANDROID_HOME", "ANDROID_SDK_ROOT"):
        sdk = os.environ.get(env_key)
        if not sdk:
            continue
        bt = Path(sdk) / "build-tools"
        if bt.is_dir():
            for ver_dir in sorted(bt.iterdir(), reverse=True):
                cand = ver_dir / name
                if cand.is_file():
                    return str(cand)
    return None


def verify_android_apk(apk: Path) -> None:
    if not apk.is_file():
        sys.exit(f"[e2e] APK not found: {apk}")
    size = apk.stat().st_size
    print(f"[e2e] verifying Android OpenXR APK: {apk.name} ({size / 2**20:.1f} MiB)")

    with zipfile.ZipFile(apk, "r") as zf:
        names = set(zf.namelist())
        required = [
            "AndroidManifest.xml",
            "classes.dex",
            "lib/arm64-v8a/libivr_android.so",
            "lib/arm64-v8a/libopenxr_loader.so",
        ]
        for entry in required:
            if entry not in names:
                sys.exit(f"[e2e] APK missing required entry: {entry}")

        sig_files = [n for n in names if n.startswith("META-INF/") and n.endswith(".SF")]
        has_v2_sig = b"APK Sig Block 42" in apk.read_bytes()
        if not sig_files and not has_v2_sig:
            sys.exit("[e2e] APK is unsigned (no v1 META-INF/*.SF and no v2/v3 APK Sig Block 42)")
        print(f"[e2e] APK signature: v1={sig_files or 'none'}, v2/v3={'present' if has_v2_sig else 'none'}")

        # Verify libivr_android.so is an AArch64 64-bit little-endian ELF shared object
        so_hdr = zf.read("lib/arm64-v8a/libivr_android.so")[:24]
        if so_hdr[:4] != b"\x7fELF":
            sys.exit("[e2e] libivr_android.so is not a valid ELF binary")
        ei_class = so_hdr[4]
        e_type, e_machine = struct.unpack_from("<HH", so_hdr, 16)
        if ei_class != 2 or e_type != 3 or e_machine != 183:
            sys.exit(
                f"[e2e] libivr_android.so unexpected ELF header: class={ei_class} type={e_type} machine={e_machine}"
            )
        so_size = zf.getinfo("lib/arm64-v8a/libivr_android.so").file_size
        print(f"[e2e] libivr_android.so: ELF64 AArch64 DYN ({so_size / 2**20:.2f} MiB)")

    aapt2 = find_android_tool("aapt2")
    if aapt2:
        badging = run_cmd([aapt2, "dump", "badging", str(apk)])
        if "name='com.immersivevr.openxr'" not in badging.stdout:
            sys.exit("[e2e] aapt2 badging missing package name com.immersivevr.openxr")
        if "arm64-v8a" not in badging.stdout:
            sys.exit("[e2e] aapt2 badging missing native-code arm64-v8a")
        print("[e2e] aapt2 dump badging OK")

    apksigner = find_android_tool("apksigner")
    if apksigner:
        run_cmd([apksigner, "verify", "--verbose", str(apk)])
        print("[e2e] apksigner verify OK")

    print("[e2e] PASS: Android OpenXR APK verified!")


def verify_windows_runtime(runtime_zip: Path, tensorrt_zip: Path) -> None:
    for z in (runtime_zip, tensorrt_zip):
        if not z.is_file():
            sys.exit(f"[e2e] runtime zip not found: {z}")
        size = z.stat().st_size
        print(f"[e2e] {z.name}: {size / 2**20:,.1f} MiB")
        if size >= GITHUB_ASSET_LIMIT:
            sys.exit(f"[e2e] {z.name} exceeds GitHub 2 GiB asset limit ({size} bytes)")

    with tempfile.TemporaryDirectory(prefix="ivr-e2e-rt-") as tmp:
        root = Path(tmp)
        with zipfile.ZipFile(runtime_zip, "r") as zf:
            zf.extractall(root)
        with zipfile.ZipFile(tensorrt_zip, "r") as zf:
            zf.extractall(root)

        ort_dir = root / "runtime" / "ort"
        if not ort_dir.is_dir():
            sys.exit("[e2e] runtime/ort/ directory missing after extracting archives")

        dlls = sorted(ort_dir.glob("*.dll"))
        local_dlls = {p.name.lower() for p in dlls}
        print(f"[e2e] unpacked {len(dlls)} DLLs into runtime/ort/:")
        for p in dlls:
            print(f"  - {p.name} ({p.stat().st_size / 2**20:.1f} MiB)")

        must_have = [
            "onnxruntime.dll",
            "onnxruntime_providers_shared.dll",
            "onnxruntime_providers_cuda.dll",
            "onnxruntime_providers_tensorrt.dll",
            "cudart64_13.dll",
            "cublas64_13.dll",
            "cublaslt64_13.dll",
            "cufft64_12.dll",
            "cudnn64_9.dll",
            "nvinfer_10.dll",
            "nvinfer_plugin_10.dll",
            "nvonnxparser_10.dll",
        ]
        for req in must_have:
            if req not in local_dlls:
                sys.exit(f"[e2e] missing required runtime DLL: {req}")

        # Verify PE imports of EVERY DLL in runtime/ort/
        for p in dlls:
            check_pe_imports(p, local_dlls)

        # On Windows, dynamically load onnxruntime.dll in a child process (so Windows releases
        # the DLL handle before TemporaryDirectory cleans up) and check OrtGetApiBase()->GetVersionString().
        if os.name == "nt":
            probe = "\n".join(
                [
                    "import ctypes, os, sys",
                    "ort_dir = sys.argv[1]",
                    "h = os.add_dll_directory(ort_dir)",
                    "ort = ctypes.WinDLL(os.path.join(ort_dir, 'onnxruntime.dll'))",
                    "class OrtApiBase(ctypes.Structure):",
                    "    _fields_ = [('GetApi', ctypes.c_void_p), ('GetVersionString', ctypes.CFUNCTYPE(ctypes.c_char_p))]",
                    "ort.OrtGetApiBase.restype = ctypes.POINTER(OrtApiBase)",
                    "ver = ort.OrtGetApiBase().contents.GetVersionString().decode('utf-8')",
                    "print(ver)",
                    "assert ver.startswith('1.30.'), f'unexpected ORT version: {ver}'",
                    "h.close()",
                ]
            )
            res = run_cmd([sys.executable, "-c", probe, str(ort_dir)])
            print(f"[e2e] loaded onnxruntime.dll successfully -> ORT version {res.stdout.strip()}")

    print("[e2e] PASS: Windows CUDA 13 + TensorRT 10 runtime packages verified!")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_wp = sub.add_parser("windows-programs")
    p_wp.add_argument("archive", type=Path)

    p_lp = sub.add_parser("linux-programs")
    p_lp.add_argument("archive", type=Path)

    p_apk = sub.add_parser("android-apk")
    p_apk.add_argument("apk", type=Path)

    p_rt = sub.add_parser("windows-runtime")
    p_rt.add_argument("runtime_zip", type=Path)
    p_rt.add_argument("tensorrt_zip", type=Path)

    args = parser.parse_args()
    if args.cmd == "windows-programs":
        verify_windows_programs(args.archive)
    elif args.cmd == "linux-programs":
        verify_linux_programs(args.archive)
    elif args.cmd == "android-apk":
        verify_android_apk(args.apk)
    elif args.cmd == "windows-runtime":
        verify_windows_runtime(args.runtime_zip, args.tensorrt_zip)


if __name__ == "__main__":
    main()
