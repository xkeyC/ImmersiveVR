"""Exports the Pico Spatial Video mono2stereo depth encoder to fixed-shape ONNX
graphs for depth-infer.

Each graph takes the BGRA frame the capture side already has plus the recurrent
ConvGRU feature state, and returns raw relative inverse depth plus the updated
state:

    inputs:
      `bgra`       uint8   [1, H, W, 4]             (B, G, R, A)
      `prefeature` float32 [1, 48, Hin/4, Win/4]    (zero on first frame / scene cut)
    outputs:
      `depth`      float32 [1, H, W]                (relative inverse depth: larger = nearer)
      `feature`    float32 [1, 48, Hin/4, Win/4]    (next frame's `prefeature`)

By default the internal encoder runs at its native 512x512 resolution in FP16
(matching Pico's official training distribution and ~1.8 ms latency on RTX 4090)
while resizing cleanly from/to the ImmersiveVR depth/stereo resolution (770x434)
inside the graph so it plugs straight into existing `iw3_mlbw_l2_*_770x434`
stereo models with zero extra host copies.

    python scripts/export_pico_depth.py \
        --source /home/xkeyc/下载/PicoVideoPlayer \
        --out models/depth --size 770x434 --internal-size 512x512 --precision fp16
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import onnx
import torch
import torch.nn.functional as F
from torch import nn

OPSET = 17


def load_pico_module(source: Path):
    model_py = source / "model.py"
    if not model_py.is_file():
        raise FileNotFoundError(f"model.py not found in {source}")
    spec = importlib.util.spec_from_file_location("pico_mono2stereo_model", str(model_py))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {model_py}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class BgraPicoDepth(nn.Module):
    """uint8 BGRA [1,H,W,4] + f32 prefeature [1,48,Hin/4,Win/4]
    -> f32 relative depth [1,H,W] + f32 feature [1,48,Hin/4,Win/4]."""

    def __init__(
        self,
        model: nn.Module,
        dtype: torch.dtype,
        out_size: tuple[int, int],
        in_size: tuple[int, int],
    ) -> None:
        super().__init__()
        self.model = model
        self.dtype = dtype
        self.out_w, self.out_h = out_size
        self.in_w, self.in_h = in_size

    def forward(
        self, bgra: torch.Tensor, prefeature: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Cast uint8 -> float32 FIRST so TensorRT keeps the entire graph inside
        # a single engine (and supports TensorRT CUDA graph capture).
        rgb = bgra.to(torch.float32)[..., [2, 1, 0]].permute(0, 3, 1, 2) / 255.0
        if (self.out_h, self.out_w) != (self.in_h, self.in_w):
            rgb = F.interpolate(
                rgb, size=(self.in_h, self.in_w), mode="bilinear", align_corners=False
            )
        img = rgb.to(self.dtype)
        pre = prefeature.to(self.dtype)
        feat, depth = self.model.forward_nchw(img, pre)
        depth = depth.to(torch.float32)
        if (self.out_h, self.out_w) != (self.in_h, self.in_w):
            depth = F.interpolate(
                depth, size=(self.out_h, self.out_w), mode="bilinear", align_corners=False
            )
        return depth.squeeze(1), feat.to(torch.float32)


def load_wrapper(
    source: Path,
    out_size: tuple[int, int],
    in_size: tuple[int, int],
    dtype: torch.dtype,
    device: str,
) -> BgraPicoDepth:
    weights_path = source / "encoder_weights.pt"
    if not weights_path.is_file():
        raise FileNotFoundError(f"encoder_weights.pt not found in {source}")
    mod = load_pico_module(source)
    model = mod.PicoMono2StereoEncoder()
    state = torch.load(str(weights_path), map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model = model.to(device=device, dtype=dtype).eval()
    return BgraPicoDepth(model, dtype=dtype, out_size=out_size, in_size=in_size).to(device).eval()


def export_one(
    source: Path,
    out: Path,
    out_size: tuple[int, int],
    in_size: tuple[int, int],
    precision: str,
    device: str,
) -> Path:
    if precision == "fp16" and device == "cpu":
        raise RuntimeError(
            "FP16 ONNX export requires a CUDA GPU (PyTorch CPU lacks half-precision conv/interpolate kernels); "
            "run on a CUDA host or pass --precision fp32"
        )
    dtype = torch.float16 if precision == "fp16" else torch.float32
    out_w, out_h = out_size
    in_w, in_h = in_size
    if in_w % 32 != 0 or in_h % 32 != 0:
        raise ValueError(f"internal size must be multiples of 32, got {in_w}x{in_h}")

    wrapper = load_wrapper(source, out_size, in_size, dtype, device)
    dummy_bgra = torch.zeros(1, out_h, out_w, 4, dtype=torch.uint8, device=device)
    dummy_pre = torch.zeros(1, 48, in_h // 4, in_w // 4, dtype=torch.float32, device=device)
    path = out / f"pico_{out_w}x{out_h}_{precision}.onnx"
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (dummy_bgra, dummy_pre),
            str(path),
            input_names=["bgra", "prefeature"],
            output_names=["depth", "feature"],
            opset_version=OPSET,
            do_constant_folding=True,
            dynamo=False,
        )

    model = onnx.load(str(path))
    onnx.checker.check_model(model)
    model.producer_name = "ImmersiveVR export_pico_depth.py"
    for key, value in {
        "model_family": "pico_mono2stereo",
        "input_layout": f"bgra u8 [1,{out_h},{out_w},4]",
        "state_layout": f"prefeature/feature f32 [1,48,{in_h // 4},{in_w // 4}]",
        "output": f"relative inverse depth f32 [1,{out_h},{out_w}]",
        "width": str(out_w),
        "height": str(out_h),
        "internal_width": str(in_w),
        "internal_height": str(in_h),
        "precision": precision,
    }.items():
        entry = model.metadata_props.add()
        entry.key, entry.value = key, value
    onnx.save(model, str(path))
    print(f"[export] {path} ({path.stat().st_size / 1e6:.1f} MB)")
    return path


def test_frame(image: Path | None, width: int, height: int) -> np.ndarray:
    if image is not None:
        from PIL import Image

        rgb = np.asarray(Image.open(image).convert("RGB").resize((width, height), Image.BICUBIC))
    else:
        y, x = np.mgrid[0:height, 0:width]
        rgb = np.stack([x * 255 // width, y * 255 // height, (x + y) % 256], axis=-1).astype(np.uint8)
    alpha = np.full((height, width, 1), 255, dtype=np.uint8)
    return np.concatenate([rgb[..., ::-1], alpha], axis=-1)[None].copy()


def normalized(depth: np.ndarray) -> np.ndarray:
    depth = depth.astype(np.float64)
    return (depth - depth.min()) / max(depth.max() - depth.min(), 1e-12)


def parity(
    source: Path,
    paths: list[Path],
    out_size: tuple[int, int],
    in_size: tuple[int, int],
    image: Path | None,
) -> dict:
    import onnxruntime as ort

    out_w, out_h = out_size
    in_w, in_h = in_size
    frame = test_frame(image, out_w, out_h)
    ref_device = "cuda" if torch.cuda.is_available() else "cpu"
    ref_model = load_wrapper(source, out_size, in_size, torch.float32, ref_device)
    with torch.no_grad():
        pre = torch.zeros(1, 48, in_h // 4, in_w // 4, dtype=torch.float32, device=ref_device)
        frame_t = torch.from_numpy(frame).to(ref_device)
        # Run 2 recurrent steps to verify both frame 0 (zero state) and frame 1 (non-zero state)
        ref_d0, ref_f0 = ref_model(frame_t, pre)
        ref_d1, _ = ref_model(frame_t, ref_f0)
        ref_d0_np = ref_d0.cpu().numpy()
        ref_d1_np = ref_d1.cpu().numpy()

    available = ort.get_available_providers()
    results = {}
    for path in paths:
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in available else ["CPUExecutionProvider"]
        try:
            session = ort.InferenceSession(str(path), providers=providers)
            pre0 = np.zeros((1, 48, in_h // 4, in_w // 4), dtype=np.float32)
            d0, f0 = session.run(["depth", "feature"], {"bgra": frame, "prefeature": pre0})
            d1, _ = session.run(["depth", "feature"], {"bgra": frame, "prefeature": f0})
        except Exception as error:
            print(f"[parity] {path.name}: {providers[0]} failed ({error}); retrying on CPU")
            session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            pre0 = np.zeros((1, 48, in_h // 4, in_w // 4), dtype=np.float32)
            d0, f0 = session.run(["depth", "feature"], {"bgra": frame, "prefeature": pre0})
            d1, _ = session.run(["depth", "feature"], {"bgra": frame, "prefeature": f0})
        diff0 = np.abs(normalized(d0) - normalized(ref_d0_np))
        diff1 = np.abs(normalized(d1) - normalized(ref_d1_np))
        results[path.name] = {
            "provider": session.get_providers()[0],
            "shape": list(d0.shape),
            "feature_shape": list(f0.shape),
            "frame0_corr": float(np.corrcoef(d0.ravel(), ref_d0_np.ravel())[0, 1]),
            "frame0_mean_abs_norm": float(diff0.mean()),
            "frame1_corr": float(np.corrcoef(d1.ravel(), ref_d1_np.ravel())[0, 1]),
            "frame1_mean_abs_norm": float(diff1.mean()),
        }
        print(f"[parity] {path.name}: {results[path.name]}")
    return results


def parse_size(text: str) -> tuple[int, int]:
    cleaned = text.strip().lower()
    if "x" in cleaned:
        w, h = cleaned.split("x", 1)
        return int(w), int(h)
    # Single-width shorthand (e.g. "1024" -> 1024x576, 16:9 rounded to multiples of 32).
    w = int(cleaned)
    h = max(32, int(round((w * 9.0 / 16.0) / 32.0)) * 32)
    return w, h


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("models/source/pico-mono2stereo"),
        help="Directory containing model.py and encoder_weights.pt",
    )
    parser.add_argument("--out", type=Path, default=Path("models/depth"))
    parser.add_argument(
        "--size",
        default="1024x576",
        help="Output/input BGRA WxH or width shorthand (default: 1024x576)",
    )
    parser.add_argument(
        "--internal-size",
        default=None,
        help="Internal Pico encoder WxH (multiples of 32; default: matches --size if multiple of 32, else 1024x576)",
    )
    parser.add_argument(
        "--precision",
        action="append",
        choices=["fp16", "fp32"],
        default=None,
        help="Precision to export (repeatable; default: fp16)",
    )
    parser.add_argument("--image", type=Path, default=None, help="Photo for parity check")
    parser.add_argument("--skip-parity", action="store_true")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_size = parse_size(args.size)
    if args.internal_size is not None:
        in_size = parse_size(args.internal_size)
    elif out_size[0] % 32 == 0 and out_size[1] % 32 == 0:
        in_size = out_size
    else:
        in_size = (1024, 576)
    precisions = args.precision or ["fp16"]

    paths = [export_one(args.source, args.out, out_size, in_size, p, device) for p in precisions]
    if not args.skip_parity:
        report = parity(args.source, paths, out_size, in_size, args.image)
        (args.out / "pico_parity.json").write_text(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
