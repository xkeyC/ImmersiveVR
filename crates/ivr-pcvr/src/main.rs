//! Native OpenXR + Vulkan PCVR client for ImmersiveVR (Linux & Windows).
//!
//! Runs desktop capture -> depth inference -> stereo eye synthesis in-process
//! on CUDA and displays both eyes directly in OpenXR (SteamVR, VDXR, Meta Link,
//! Monado, WiVRn, ALVR) without Unity and without video encoding.

mod cuda_vk;

use anyhow::Result;
use ash::vk;
use clap::Parser;
use cuda_vk::CudaVkTransfer;
use depth_infer::{init_runtime, Provider, RuntimeOptions};
use immersive_vr::{
    capture::{self, Capture, LatestFrame},
    codec::Codec,
    engines,
    gpu::Gpu,
    pipeline::{Controls, EyeOutput, Output, Pipeline, Settings, SettingsUpdate, RESOLUTIONS},
};
use ivr_xr_core::{
    run_xr_session, EyeTarget, FrameInfo, FrameSource, PanelStatus, VkContext, XrAppConfig,
    XrSettings,
};
use std::{
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
    thread::JoinHandle,
    time::Instant,
};

#[derive(Parser, Clone)]
#[command(about = "Native OpenXR PCVR client for ImmersiveVR (Linux & Windows, no Unity)")]
struct Args {
    /// Monitor to capture: 0 = primary, otherwise 1-based index.
    #[arg(long, default_value_t = 0)]
    monitor: usize,
    /// Use a moving synthetic 4K test pattern instead of desktop capture.
    #[arg(long)]
    synthetic: bool,
    /// Frame rate of the synthetic test pattern (default: --fps).
    #[arg(long)]
    synthetic_fps: Option<u32>,
    /// Target capture / rendering rate (Hz).
    #[arg(long, default_value_t = 60)]
    fps: u32,
    /// Max depth inference rate (0 = every frame).
    #[arg(long, default_value_t = 0.0)]
    depth_fps: f64,
    /// Initial eye image height (1080, 1440, or 2160; capped at monitor height).
    #[arg(long)]
    resolution: Option<usize>,
    /// Initial divergence (% of width).
    #[arg(long)]
    divergence: Option<f32>,
    /// Initial convergence (0..1).
    #[arg(long)]
    convergence: Option<f32>,
    /// Directory with `{depth_model}_{W}x{H}_{fp16,fp32}.onnx`.
    #[arg(long, default_value = "models/depth")]
    models: PathBuf,
    /// Depth model family prefix (`pico` or `dav2s`).
    #[arg(long, default_value = "pico")]
    depth_model: String,
    /// Depth model input size (`WxH` or width shorthand like `1024`).
    /// Default: `1024x576` for `pico`, `770x434` for `dav2s`.
    #[arg(long)]
    depth_size: Option<String>,
    /// Stereo eye synthesis method (`pico` or `iw3`).
    #[arg(long, value_enum, default_value_t = StereoModeArg::Pico)]
    stereo_mode: StereoModeArg,
    /// Directory with iw3 mlbw_l2 models (used only with `--stereo-mode iw3`).
    #[arg(long, default_value = "models/stereo")]
    stereo_models: PathBuf,
    /// Execution provider order (trt,cuda,dml,cpu).
    #[arg(long, default_value = "trt,cuda,dml,cpu")]
    providers: String,
    /// ONNX Runtime shared library path (default: runtime/runtime.txt, ORT_DYLIB_PATH, runtime/ort).
    #[arg(long)]
    ort: Option<PathBuf>,
    /// Extra directory for CUDA/cuDNN/TensorRT libraries (repeatable).
    #[arg(long = "lib-dir")]
    lib_dirs: Vec<PathBuf>,
    /// Force projection curved mesh mode even if the OpenXR runtime supports cylinder layers.
    #[arg(long)]
    force_mesh: bool,
}

#[derive(Debug, Clone, Copy, clap::ValueEnum)]
enum StereoModeArg {
    Pico,
    Iw3,
}

impl From<StereoModeArg> for engines::StereoMode {
    fn from(mode: StereoModeArg) -> Self {
        match mode {
            StereoModeArg::Pico => engines::StereoMode::Pico,
            StereoModeArg::Iw3 => engines::StereoMode::Iw3,
        }
    }
}

const RUNTIME_FILE: &str = "runtime/runtime.txt";

fn runtime_options(args: &Args) -> Result<RuntimeOptions> {
    let mut options = RuntimeOptions::default();
    if let Ok(text) = std::fs::read_to_string(RUNTIME_FILE) {
        for line in text.lines().map(str::trim) {
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            match line.split_once('=').map(|(k, v)| (k.trim(), v.trim())) {
                Some(("ort", path)) => {
                    let candidate = PathBuf::from(path);
                    if candidate.is_file() {
                        options.dylib = Some(candidate);
                    }
                }
                Some(("lib", dir)) => {
                    let candidate = PathBuf::from(dir);
                    if candidate.is_dir() {
                        options.library_dirs.push(candidate);
                    }
                }
                _ => anyhow::bail!(
                    "{RUNTIME_FILE}: expected ort=<file> or lib=<dir>, found {line:?}"
                ),
            }
        }
    }
    if let Some(ort) = &args.ort {
        options.dylib = Some(ort.clone());
    }
    options.library_dirs.extend(args.lib_dirs.iter().cloned());
    Ok(options)
}

struct RunningPipeline {
    stop: Arc<AtomicBool>,
    controls: Arc<Controls>,
    latest: Arc<LatestFrame>,
    eyes: Arc<EyeOutput>,
    gpu: Arc<Gpu>,
    capture_height: usize,
    _capture: Capture,
    worker: Option<JoinHandle<Result<()>>>,
}

enum PipelineState {
    Loading,
    Running(RunningPipeline),
    Failed(String),
}

struct LocalPipelineSource {
    args: Option<Args>,
    global_stop: Arc<AtomicBool>,
    state: Arc<Mutex<PipelineState>>,
    fps: u32,
    pending_settings: XrSettings,
    settings_dirty: bool,
    transfer: Option<CudaVkTransfer>,
    counted_frame: u64,
    counted_since: Instant,
    pictures_fps: f32,
    loader: Option<JoinHandle<()>>,
}

impl LocalPipelineSource {
    fn new(args: Args, initial: XrSettings, global_stop: Arc<AtomicBool>) -> Self {
        let fps = args.fps;
        Self {
            args: Some(args),
            global_stop,
            state: Arc::new(Mutex::new(PipelineState::Loading)),
            fps,
            pending_settings: initial,
            settings_dirty: false,
            transfer: None,
            counted_frame: 0,
            counted_since: Instant::now(),
            pictures_fps: 0.0,
            loader: None,
        }
    }

    fn ensure_started(&mut self) {
        let Some(args) = self.args.take() else {
            return;
        };
        let state_bg = self.state.clone();
        let settings_bg = self.pending_settings.clone();
        let stop_bg = self.global_stop.clone();

        let loader = std::thread::Builder::new()
            .name("ivr-pcvr-init".into())
            .spawn(move || {
                match start_pipeline(&args, &settings_bg, stop_bg) {
                    Ok(running) => {
                        *state_bg.lock().unwrap_or_else(|e| e.into_inner()) =
                            PipelineState::Running(running);
                    }
                    Err(err) => {
                        let msg = format!("{err:#}");
                        tracing::error!(error = %msg, "PCVR pipeline failed to initialize");
                        *state_bg.lock().unwrap_or_else(|e| e.into_inner()) =
                            PipelineState::Failed(msg);
                    }
                }
            })
            .expect("spawn pipeline loader thread");
        self.loader = Some(loader);
    }

    fn stop_and_join(&mut self) {
        self.global_stop.store(true, Ordering::Release);
        if let Some(loader) = self.loader.take() {
            let _ = loader.join();
        }
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let PipelineState::Running(p) = &mut *guard {
            p.stop.store(true, Ordering::Release);
            if let Some(worker) = p.worker.take() {
                let _ = worker.join();
            }
        }
    }
}

impl Drop for LocalPipelineSource {
    fn drop(&mut self) {
        self.stop_and_join();
    }
}

fn start_pipeline(
    args: &Args,
    initial: &XrSettings,
    global_stop: Arc<AtomicBool>,
) -> Result<RunningPipeline> {
    init_runtime(&runtime_options(args)?)?;
    let engines = engines::load(&engines::EngineOptions {
        models: args.models.clone(),
        depth_model: args.depth_model.clone(),
        stereo_mode: args.stereo_mode.into(),
        stereo_models: args.stereo_models.clone(),
        depth_size: engines::resolve_depth_size(args.depth_size.as_deref(), &args.depth_model)?,
        providers: Provider::parse_list(&args.providers)?,
        divergence: initial.divergence,
        convergence: initial.convergence,
    })?;
    let gpu = engines.gpu.clone();
    let controls = Arc::new(Controls::new(Settings {
        divergence: initial.divergence,
        convergence: initial.convergence,
        resolution: initial.resolution,
        codec: Codec::Hevc,
        mute_pc: false,
        fps: initial.effective_fps(None),
        bitrate: initial.bitrate_mbps,
        hdr: false,
        hdr_max_nits: initial.hdr_max_nits,
        hdr_min_nits: initial.hdr_min_nits,
    }));
    let latest = Arc::new(LatestFrame::default());
    let capture = if args.synthetic {
        let sfps = args.synthetic_fps.unwrap_or(args.fps);
        capture::start_synthetic((3840, 2160), sfps, latest.clone(), gpu.clone())?
    } else {
        capture::start(args.monitor, args.fps, latest.clone(), gpu.clone())?
    };
    let capture_height = capture.size.1;
    let eyes = Arc::new(EyeOutput::default());
    let stop = global_stop;
    let pipeline = Pipeline {
        capture_size: capture.size,
        output: Output::Eyes(eyes.clone()),
        fps: args.fps,
        stop: stop.clone(),
        engine: engines.depth,
        stereo: engines.stereo,
        gpu: engines.gpu,
        delta_scale: engines.delta_scale,
        controls: controls.clone(),
        latest: latest.clone(),
        depth_fps: args.depth_fps,
    };
    let worker = std::thread::Builder::new()
        .name("ivr-pipeline".into())
        .spawn(move || pipeline.run())?;

    tracing::info!(
        capture_w = capture.size.0,
        capture_h = capture.size.1,
        "PCVR 2D-to-3D pipeline started"
    );

    Ok(RunningPipeline {
        stop,
        controls,
        latest,
        eyes,
        gpu,
        capture_height,
        _capture: capture,
        worker: Some(worker),
    })
}

impl FrameSource for LocalPipelineSource {
    fn attach(&mut self, _vk: &VkContext) -> Result<()> {
        // Start loading ONNX Runtime / CUDA models only once OpenXR + Vulkan are alive.
        self.ensure_started();
        Ok(())
    }

    fn on_settings_changed(&mut self, settings: &XrSettings, effective_fps: u32) {
        self.pending_settings = settings.clone();
        self.fps = effective_fps;
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let PipelineState::Running(p) = &*guard {
            p.controls.apply(SettingsUpdate {
                divergence: Some(settings.divergence),
                convergence: Some(settings.convergence),
                resolution: Some(settings.resolution),
                codec: None,
                mute_pc: None,
                fps: Some(effective_fps),
                bitrate: None,
                hdr: Some(settings.hdr),
                hdr_max_nits: Some(settings.hdr_max_nits),
                hdr_min_nits: Some(settings.hdr_min_nits),
            });
            self.settings_dirty = false;
        } else {
            self.settings_dirty = true;
        }
    }

    fn on_local_hdr_changed(&mut self, min_nits: f32, max_nits: f32) {
        self.pending_settings.hdr_min_nits = min_nits;
        self.pending_settings.hdr_max_nits = max_nits;
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let PipelineState::Running(p) = &*guard {
            p.latest.set_hdr_calibration(min_nits, max_nits);
        }
    }

    fn poll(&mut self) -> FrameInfo {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        match &mut *guard {
            PipelineState::Loading => FrameInfo {
                target_fps: self.fps,
                status: PanelStatus {
                    problem: Some("启动中：加载深度模型与捕获桌面… / Starting: loading models…".into()),
                    ..Default::default()
                },
                ..Default::default()
            },
            PipelineState::Failed(err) => FrameInfo {
                target_fps: self.fps,
                status: PanelStatus {
                    problem: Some(format!("管线错误 / Pipeline error: {err}")),
                    ..Default::default()
                },
                ..Default::default()
            },
            PipelineState::Running(p) => {
                // Apply any settings changed while the pipeline was still initializing
                if self.settings_dirty {
                    p.controls.apply(SettingsUpdate {
                        divergence: Some(self.pending_settings.divergence),
                        convergence: Some(self.pending_settings.convergence),
                        resolution: Some(self.pending_settings.resolution),
                        codec: None,
                        mute_pc: None,
                        fps: Some(self.fps),
                        bitrate: None,
                        hdr: Some(self.pending_settings.hdr),
                        hdr_max_nits: Some(self.pending_settings.hdr_max_nits),
                        hdr_min_nits: Some(self.pending_settings.hdr_min_nits),
                    });
                    self.settings_dirty = false;
                }

                if p.worker.as_ref().is_some_and(|h| h.is_finished()) {
                    let msg = match p.worker.take().unwrap().join() {
                        Ok(Err(e)) => format!("{e:#}"),
                        Err(_) => "pipeline thread panicked".into(),
                        Ok(Ok(())) => "pipeline stopped".into(),
                    };
                    *guard = PipelineState::Failed(msg.clone());
                    return FrameInfo {
                        target_fps: self.fps,
                        status: PanelStatus {
                            problem: Some(msg),
                            ..Default::default()
                        },
                        ..Default::default()
                    };
                }

                let resolutions: Vec<usize> = RESOLUTIONS
                    .iter()
                    .copied()
                    .filter(|&h| h <= p.capture_height)
                    .collect();

                if let Some((frame, eyes)) = p.eyes.latest() {
                    let width = eyes.left.width() as u32;
                    let height = eyes.left.height() as u32;
                    let elapsed = self.counted_since.elapsed().as_secs_f32();
                    if self.counted_frame == 0 {
                        self.counted_frame = frame;
                        self.counted_since = Instant::now();
                    } else if elapsed >= 1.0 {
                        self.pictures_fps = (frame - self.counted_frame) as f32 / elapsed;
                        self.counted_frame = frame;
                        self.counted_since = Instant::now();
                    }
                    let xfer = match &self.transfer {
                        Some(t) if t.is_zero_copy() => "CUDA-VK Zero-Copy",
                        Some(_) => "CUDA-VK Staging",
                        None => "",
                    };
                    FrameInfo {
                        frame,
                        width,
                        height,
                        target_fps: self.fps,
                        status: PanelStatus {
                            problem: None,
                            summary: format!(
                                "{width}x{height} · {:.0} fps · PCVR Direct",
                                self.pictures_fps
                            ),
                            diagnostics: xfer.into(),
                            resolutions,
                            source_hdr: p.latest.source_hdr(),
                            ..Default::default()
                        },
                    }
                } else {
                    FrameInfo {
                        frame: 0,
                        width: 0,
                        height: 0,
                        target_fps: self.fps,
                        status: PanelStatus {
                            problem: Some("等待首帧画面… / Waiting for first frame…".into()),
                            resolutions,
                            ..Default::default()
                        },
                    }
                }
            }
        }
    }

    fn record_copy_eyes(
        &mut self,
        vk: &VkContext,
        cmd: vk::CommandBuffer,
        left: EyeTarget,
        right: EyeTarget,
    ) -> Result<Option<vk::ImageLayout>> {
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let PipelineState::Running(p) = &*guard else {
            return Ok(None);
        };
        let Some((_frame, eyes)) = p.eyes.latest() else {
            return Ok(None);
        };
        let w = eyes.left.width() as u32;
        let h = eyes.left.height() as u32;
        if w != left.width || h != left.height || w != right.width || h != right.height {
            return Ok(None);
        }
        let cuda = p.gpu.context();
        if self.transfer.as_ref().is_none_or(|t| t.size() != (w, h)) {
            if let Some(old) = self.transfer.take() {
                old.destroy(vk, cuda);
            }
            self.transfer = Some(CudaVkTransfer::new(vk, cuda, w, h)?);
        }
        let transfer = self.transfer.as_ref().unwrap();
        transfer.record_copy(vk, cuda, cmd, &eyes, left, right)?;
        Ok(Some(vk::ImageLayout::TRANSFER_DST_OPTIMAL))
    }

    fn detach(&mut self, vk: &VkContext) {
        self.global_stop.store(true, Ordering::Release);
        if let Some(loader) = self.loader.take() {
            let _ = loader.join();
        }
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let PipelineState::Running(p) = &mut *guard {
            if let Some(old) = self.transfer.take() {
                old.destroy(vk, p.gpu.context());
            }
            p.stop.store(true, Ordering::Release);
            if let Some(worker) = p.worker.take() {
                let _ = worker.join();
            }
        }
    }
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "info,ort=warn".into()),
        )
        .init();

    let args = Args::parse();
    let settings_path = XrSettings::default_desktop_path("pcvr_settings.json");
    let mut initial = XrSettings::load(&settings_path);
    if let Some(res) = args.resolution {
        initial.resolution = res;
    }
    if let Some(div) = args.divergence {
        initial.divergence = div;
    }
    if let Some(conv) = args.convergence {
        initial.convergence = conv;
    }
    if args.force_mesh {
        initial.use_layers = false;
    }
    initial.clamp_all();

    let stop = Arc::new(AtomicBool::new(false));
    let mut source = LocalPipelineSource::new(args, initial.clone(), stop.clone());

    let app_cfg = XrAppConfig {
        app_name: "ImmersiveVR PCVR".into(),
        settings_path,
        is_remote_stream: false,
        initial_settings: Some(initial),
        stop: stop.clone(),
    };

    let result = run_xr_session(&(), app_cfg, &mut source, || true);
    stop.store(true, Ordering::Release);
    result
}
