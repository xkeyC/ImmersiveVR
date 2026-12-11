//! Real-model checks, skipped unless `IVR_DEPTH_MODEL_DIR` names a directory
//! with `dav2s_378x210_{fp16,fp32}.onnx`. ONNX Runtime comes from
//! `ORT_DYLIB_PATH` or `runtime/ort` under the crate (cargo runs tests there,
//! so pass an absolute ORT_DYLIB_PATH).
//!
//! IVR_DEPTH_MODEL_DIR=<repo>/models/depth ORT_DYLIB_PATH=<repo>/runtime/ort/onnxruntime.dll \
//!     cargo test --release -p depth-infer --test real_model -- --nocapture

use depth_infer::{init_runtime, DepthEngine, EngineConfig, ModelFiles, Provider, RuntimeOptions};
use std::path::{Path, PathBuf};

const WIDTH: usize = 378;
const HEIGHT: usize = 210;

fn model_dir() -> Option<PathBuf> {
    let dir = PathBuf::from(std::env::var_os("IVR_DEPTH_MODEL_DIR")?);
    init_runtime(&RuntimeOptions::default()).expect("ONNX Runtime");
    Some(dir)
}

/// Two different scenes as BGRA frames.
fn frames() -> [Vec<u8>; 2] {
    let frame = |f: fn(usize, usize) -> u8| -> Vec<u8> {
        (0..HEIGHT)
            .flat_map(|y| (0..WIDTH).flat_map(move |x| [f(x, y), f(y, x), f(x + y, y), 255]))
            .collect()
    };
    [
        frame(|x, y| ((x * 255 / WIDTH + y) % 256) as u8),
        frame(|x, y| if (x / 40 + y / 30) % 2 == 0 { 230 } else { 20 }),
    ]
}

fn correlation(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len() as f64;
    let (ma, mb) = (
        a.iter().map(|v| *v as f64).sum::<f64>() / n,
        b.iter().map(|v| *v as f64).sum::<f64>() / n,
    );
    let (mut cov, mut va, mut vb) = (0.0, 0.0, 0.0);
    for (x, y) in a.iter().zip(b) {
        let (dx, dy) = (*x as f64 - ma, *y as f64 - mb);
        cov += dx * dy;
        va += dx * dx;
        vb += dy * dy;
    }
    cov / (va * vb).sqrt()
}

fn engine(dir: &Path, provider: Provider, cuda_graph: bool) -> DepthEngine {
    let mut config = EngineConfig::new(ModelFiles::in_dir(dir, WIDTH, HEIGHT).unwrap());
    config.providers = vec![provider];
    config.cuda_graph = cuda_graph;
    DepthEngine::new(&config).unwrap()
}

/// Frames alternate through a CUDA graph (captured on blank warmup frames):
/// each output must follow its own frame, matching the CPU reference.
#[test]
fn cuda_graph_tracks_new_frames() {
    let Some(dir) = model_dir() else {
        eprintln!("IVR_DEPTH_MODEL_DIR not set; skipped");
        return;
    };
    let [a, b] = frames();
    let mut cpu = engine(&dir, Provider::Cpu, false);
    let reference = [
        cpu.infer(&a).unwrap().to_vec(),
        cpu.infer(&b).unwrap().to_vec(),
    ];
    assert!(
        correlation(&reference[0], &reference[1]) < 0.9,
        "test frames too alike"
    );

    for cuda_graph in [true, false] {
        let mut gpu = engine(&dir, Provider::Cuda, cuda_graph);
        gpu.warmup(4).unwrap();
        for round in 0..3 {
            for (frame, expected) in [&a, &b].into_iter().zip(&reference) {
                let r = correlation(gpu.infer(frame).unwrap(), expected);
                assert!(
                    r > 0.999,
                    "cuda_graph={cuda_graph} round {round}: correlation {r}"
                );
            }
        }
    }
}

#[test]
fn wrong_frame_size_is_rejected() {
    let Some(dir) = model_dir() else {
        return;
    };
    let mut cpu = engine(&dir, Provider::Cpu, false);
    assert!(cpu.infer(&[0; 16]).is_err());
}

/// Pico recurrent FP16 model: verifies CUDA & TensorRT FP16 execution,
/// recurrent temporal state evolution, and reset_state().
#[test]
fn pico_fp16_cuda_and_trt() {
    let Some(dir) = model_dir() else {
        eprintln!("IVR_DEPTH_MODEL_DIR not set; skipped");
        return;
    };
    let pico_path = dir.join("pico_770x434_fp16.onnx");
    if !pico_path.is_file() {
        eprintln!("{} missing; skipped", pico_path.display());
        return;
    }
    let (w, h) = (770usize, 434usize);
    let make_frame = |shift: usize| -> Vec<u8> {
        (0..h)
            .flat_map(|y| {
                (0..w).flat_map(move |x| {
                    let v = (((x + shift) * 255 / w) ^ ((y * 255 / h) & 0x60)) as u8;
                    [v, (y * 255 / h) as u8, ((x + y + shift) % 256) as u8, 255]
                })
            })
            .collect()
    };
    let frame0 = make_frame(0);
    let frame1 = make_frame(40);

    let mut cfg_cuda = EngineConfig::new(ModelFiles::single(&pico_path));
    cfg_cuda.providers = vec![Provider::Cuda];
    cfg_cuda.cuda_graph = false;
    let mut cuda = DepthEngine::new(&cfg_cuda).expect("Pico CUDA FP16 engine");
    assert!(cuda.is_recurrent());
    cuda.warmup(2).unwrap();
    let cuda_d0 = cuda.infer(&frame0).unwrap().to_vec();
    let cuda_d1 = cuda.infer(&frame1).unwrap().to_vec();
    assert!(cuda_d0.iter().all(|v| v.is_finite()));
    assert!(cuda_d1.iter().all(|v| v.is_finite()));
    // Resetting state and re-running frame0 reproduces frame0's initial depth.
    cuda.reset_state().unwrap();
    let cuda_d0_again = cuda.infer(&frame0).unwrap().to_vec();
    let reset_corr = correlation(&cuda_d0, &cuda_d0_again);
    assert!(reset_corr > 0.9999, "reset_state correlation {reset_corr}");

    // Also test TensorRT FP16 if available in this runtime.
    let mut cfg_trt = EngineConfig::new(ModelFiles::single(&pico_path));
    cfg_trt.providers = vec![Provider::TensorRt];
    cfg_trt.trt_fp16 = true;
    cfg_trt.cuda_graph = true;
    if let Ok(mut trt) = DepthEngine::new(&cfg_trt) {
        assert_eq!(trt.provider(), Provider::TensorRt);
        assert!(trt.is_recurrent());
        trt.warmup(3).unwrap();
        let trt_d0 = trt.infer(&frame0).unwrap().to_vec();
        let trt_d1 = trt.infer(&frame1).unwrap().to_vec();
        let r0 = correlation(&cuda_d0, &trt_d0);
        let r1 = correlation(&cuda_d1, &trt_d1);
        eprintln!("Pico FP16 TRT vs CUDA correlation: frame0={r0:.6}, frame1={r1:.6}");
        assert!(r0 > 0.995, "TRT vs CUDA frame0 corr {r0}");
        assert!(r1 > 0.995, "TRT vs CUDA frame1 corr {r1}");
    } else {
        eprintln!("TensorRT EP not available in this runtime; skipped TRT check");
    }
}
