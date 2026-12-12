//! Loading the depth and stereo models and the GPU kernels, once at startup.

use crate::gpu::{Gpu, GpuDisparity, GpuFrame, GpuImage};
use anyhow::{Context as _, Result};
use depth_infer::{DepthEngine, EngineConfig, ModelFiles, Provider, StereoEngine};
use std::{path::PathBuf, sync::Arc};

/// Stereo eye synthesis method.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StereoMode {
    /// Pico-style metric depth conversion + 3D scanline mesh Z-buffer projection
    /// with background-only disocclusion fill (CUDA kernel; zero extra ONNX models).
    Pico,
    /// Legacy iw3 mlbw_l2 neural 2-layer backward warp fields.
    Iw3,
}

pub struct EngineOptions {
    /// Directory with `{depth_model}_{W}x{H}_{fp16,fp32}.onnx`.
    pub models: PathBuf,
    /// Depth model prefix (`pico` or `dav2s`).
    pub depth_model: String,
    /// Stereo eye synthesis method (`Pico` default, or `Iw3`).
    pub stereo_mode: StereoMode,
    /// Directory with iw3_mlbw_l2_d{1,2,3}_{W}x{H}_fields.onnx (only used in `StereoMode::Iw3`).
    pub stereo_models: PathBuf,
    /// Depth model input size.
    pub depth_size: (usize, usize),
    /// Provider order for the models.
    pub providers: Vec<Provider>,
    /// For the warm-up runs.
    pub divergence: f32,
    pub convergence: f32,
}

/// Everything the pipeline computes with.
pub struct Engines {
    pub depth: DepthEngine,
    /// mlbw_l2 fields models by level (iw3 levels 1, 2, 3).
    pub stereo: Vec<StereoEngine>,
    /// The GPU kernels, in the CUDA primary context (ONNX Runtime's too).
    pub gpu: Arc<Gpu>,
    /// iw3's grid shift per field offset: 1 / (depth width / 2 - 1).
    pub delta_scale: f32,
}

/// Default depth input size per model family:
/// - `pico`: `1024x576` (16:9, exact multiples of 32 for sharp 3D mesh boundaries)
/// - `dav2s` / others: `770x434` (matches legacy `iw3_mlbw_l2_*_770x434`)
pub fn default_depth_size(depth_model: &str) -> (usize, usize) {
    if depth_model.eq_ignore_ascii_case("pico") {
        (1024, 576)
    } else {
        (770, 434)
    }
}

/// Resolve an optional CLI/config depth size (accepts `"WxH"` or width shorthand like `"1024"`).
pub fn resolve_depth_size(size: Option<&str>, depth_model: &str) -> Result<(usize, usize)> {
    match size.map(str::trim).filter(|s| !s.is_empty()) {
        Some(text) => parse_size(text),
        None => Ok(default_depth_size(depth_model)),
    }
}

/// `"WxH"` or single-width shorthand (e.g. `"1024"` -> `1024x576`, 16:9 rounded to multiples of 32).
pub fn parse_size(size: &str) -> Result<(usize, usize)> {
    let trimmed = size.trim();
    if let Some((w, h)) = trimmed.split_once(['x', 'X']) {
        return Ok((
            w.trim()
                .parse()
                .with_context(|| format!("invalid width in size {size:?}"))?,
            h.trim()
                .parse()
                .with_context(|| format!("invalid height in size {size:?}"))?,
        ));
    }
    let w: usize = trimmed
        .parse()
        .with_context(|| format!("expected WxH or width (e.g. 1024x576 or 1024), got {size:?}"))?;
    anyhow::ensure!(w >= 32, "depth width must be >= 32, got {w}");
    let h = (((w as f64 * 9.0 / 16.0) / 32.0).round() as usize * 32).max(32);
    Ok((w, h))
}

/// Loads and warms up the models (ONNX Runtime must be initialized) and the
/// GPU kernels, checking the stereo fields end up where the warp reads them.
pub fn load(options: &EngineOptions) -> Result<Engines> {
    let (depth_width, depth_height) = options.depth_size;
    let mut config = EngineConfig::new(ModelFiles::in_dir_with_prefix(
        &options.models,
        &options.depth_model,
        depth_width,
        depth_height,
    )?);
    config.providers = options.providers.clone();
    config.trt_fp16 = true;
    let mut depth = DepthEngine::new(&config)?;
    if depth.provider() == Provider::Cuda && config.cuda_graph {
        // ONNX Runtime's CUDA provider records its graph per thread and in
        // global capture mode: the depth thread would record it while the
        // capture and warp threads use CUDA, which breaks the recording
        // (cudaErrorStreamCaptureInvalidated). TensorRT's is unaffected.
        let providers = std::mem::replace(&mut config.providers, vec![Provider::Cuda]);
        config.cuda_graph = false;
        depth = DepthEngine::new(&config)?;
        config.providers = providers;
    }
    depth.warmup(5)?;
    tracing::info!(
        provider = %depth.provider(),
        model = %depth.model_path().display(),
        recurrent = depth.is_recurrent(),
        "depth ready"
    );

    let size = format!("{depth_width}x{depth_height}");
    let mut stereo = Vec::new();
    if options.stereo_mode == StereoMode::Iw3 {
        for level in 1..=3 {
            let path = options
                .stereo_models
                .join(format!("iw3_mlbw_l2_d{level}_{size}_fields.onnx"));
            if !path.is_file() {
                anyhow::ensure!(
                    level > 1,
                    "iw3 model {} not found: run scripts/export_iw3_stereo.py --size {size} (see README)",
                    path.display()
                );
                tracing::warn!(model = %path.display(), "missing; stronger settings use the previous level");
                break;
            }
            let mut engine = StereoEngine::new(&path, &config.providers, config.device_id)?;
            anyhow::ensure!(
                (engine.width(), engine.height()) == (depth_width, depth_height),
                "{} is {}x{}, the depth model {size}",
                path.display(),
                engine.width(),
                engine.height()
            );
            // The first runs allocate and autotune (tens of ms): not on a live frame.
            let flat = vec![0.5; engine.width() * engine.height()];
            for _ in 0..3 {
                engine.infer_fields(&flat, options.divergence, options.convergence)?;
            }
            stereo.push(engine);
        }
    }
    // The CUDA primary context (ONNX Runtime's too): the kernels and NVENC
    // work on the fields and frames in place.
    let cuda = cudarc::driver::CudaContext::new(config.device_id as usize)
        .map_err(|error| anyhow::anyhow!("CUDA device {}: {error:?}", config.device_id))?;
    let gpu = Gpu::new(&cuda)?;
    let delta_scale = 1.0 / (depth_width / 2 - 1) as f32;
    {
        let stream = gpu.stream()?;
        let picture = GpuImage::new(&stream, 1920, 1080)?;
        let mut frame = GpuFrame::new(&gpu, 1920, 2160)?;
        if let Some(first) = stereo.first_mut() {
            // Check the fields are where the warp kernel reads them, and run it once.
            let fields = first.infer_fields(&vec![0.5; depth_width * depth_height], 3.0, 0.5)?;
            anyhow::ensure!(
                fields.on_gpu(),
                "the stereo model runs on {}; the warp needs it on CUDA or TensorRT",
                first.provider()
            );
            gpu.warp(&stream, &picture, &fields, delta_scale, &mut frame)?;
            tracing::info!(levels = stereo.len(), provider = %stereo[0].provider(), "iw3 mlbw_l2 ready");
        } else {
            let disp = GpuDisparity::new(&stream, depth_width, depth_height)?;
            gpu.pico_warp_nv12(&stream, &picture, &disp, options.divergence, 0.46, &mut frame)?;
            tracing::info!("stereo: Pico continuous 3D mesh Z-buffer projection (CUDA) ready");
        }
    }
    Ok(Engines {
        depth,
        stereo,
        gpu,
        delta_scale,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn depth_size_defaults_and_shorthand() {
        assert_eq!(resolve_depth_size(None, "pico").unwrap(), (1024, 576));
        assert_eq!(resolve_depth_size(None, "dav2s").unwrap(), (770, 434));
        assert_eq!(resolve_depth_size(Some("1024"), "pico").unwrap(), (1024, 576));
        assert_eq!(
            resolve_depth_size(Some("770x434"), "pico").unwrap(),
            (770, 434)
        );
    }
}
