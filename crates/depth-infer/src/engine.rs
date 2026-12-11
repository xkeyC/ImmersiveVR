use crate::{Error, Provider, Result};
#[cfg(any(
    feature = "cuda",
    feature = "tensorrt",
    all(feature = "directml", windows)
))]
use ort::ep::ExecutionProvider;
use ort::{
    memory::{AllocationDevice, Allocator, AllocatorType, MemoryInfo, MemoryType},
    session::{
        builder::{GraphOptimizationLevel, SessionBuilder},
        IoBinding, Session,
    },
    value::{Tensor, TensorElementType, TensorValueType, ValueType},
};
use std::path::{Path, PathBuf};

const INPUT: &str = "bgra";
const OUTPUT: &str = "depth";
const STATE_INPUT: &str = "prefeature";
const STATE_OUTPUT: &str = "feature";

/// The exported graphs of one input size, by precision.
#[derive(Debug, Clone, Default)]
pub struct ModelFiles {
    pub fp16: Option<PathBuf>,
    pub fp32: Option<PathBuf>,
}

impl ModelFiles {
    /// `dav2s_{width}x{height}_{fp16,fp32}.onnx` in `dir`, as
    /// `scripts/export_depth.py` names them; at least one must exist.
    pub fn in_dir(dir: &Path, width: usize, height: usize) -> Result<Self> {
        Self::in_dir_with_prefix(dir, "dav2s", width, height)
    }

    /// `{prefix}_{width}x{height}_{fp16,fp32}.onnx` in `dir` (e.g. `pico` or
    /// `dav2s`); at least one precision must exist.
    pub fn in_dir_with_prefix(
        dir: &Path,
        prefix: &str,
        width: usize,
        height: usize,
    ) -> Result<Self> {
        let pick = |precision: &str| {
            let path = dir.join(format!("{prefix}_{width}x{height}_{precision}.onnx"));
            path.is_file().then_some(path)
        };
        let files = Self {
            fp16: pick("fp16"),
            fp32: pick("fp32"),
        };
        if files.fp16.is_none() && files.fp32.is_none() {
            return Err(Error::Model {
                path: dir.to_path_buf(),
                reason: format!(
                    "no {prefix}_{width}x{height}_{{fp16,fp32}}.onnx here"
                ),
            });
        }
        Ok(files)
    }

    /// One graph for every provider.
    pub fn single(path: impl Into<PathBuf>) -> Self {
        let path = path.into();
        Self {
            fp16: Some(path.clone()),
            fp32: Some(path),
        }
    }

    /// TensorRT builds its own fp16 engine from fp32 (keeping precision where
    /// it matters) and the CPU runs fp16 slowly, so both prefer fp32; CUDA
    /// and DirectML prefer fp16.
    fn for_provider(&self, provider: Provider) -> Option<&Path> {
        let (first, second) = match provider {
            Provider::TensorRt | Provider::Cpu => (&self.fp32, &self.fp16),
            Provider::Cuda | Provider::DirectMl => (&self.fp16, &self.fp32),
        };
        first.as_deref().or(second.as_deref())
    }
}

#[derive(Debug, Clone)]
pub struct EngineConfig {
    pub models: ModelFiles,
    /// Tried in order; the first that loads the model is used.
    pub providers: Vec<Provider>,
    pub device_id: u32,
    /// Replay each frame as a CUDA graph (CUDA and TensorRT), which removes
    /// the per-kernel launch cost.
    pub cuda_graph: bool,
    /// Let TensorRT build fp16 kernels.
    pub trt_fp16: bool,
    /// TensorRT engine and timing caches; default `trt-cache/` beside the model.
    pub trt_cache_dir: Option<PathBuf>,
    /// CPU provider threads; ORT's default when `None`.
    pub cpu_threads: Option<usize>,
}

impl EngineConfig {
    pub fn new(models: ModelFiles) -> Self {
        Self {
            models,
            providers: Provider::DEFAULT_ORDER.to_vec(),
            device_id: 0,
            cuda_graph: true,
            trt_fp16: true,
            trt_cache_dir: None,
            cpu_threads: None,
        }
    }
}

/// A provider passed over while creating an engine, and why.
#[derive(Debug, Clone)]
pub struct ProviderFailure {
    pub provider: Provider,
    pub reason: String,
}

/// One depth graph loaded on one provider, with its buffers bound for repeated
/// frames of the model's fixed size (stateless or recurrent with ConvGRU state).
pub struct DepthEngine {
    // Dropped before the session: bound values and the allocator they use.
    io: Io,
    session: Session,
    provider: Provider,
    model: PathBuf,
    width: usize,
    height: usize,
    recurrent: bool,
    depth: Vec<f32>,
    failures: Vec<ProviderFailure>,
}

impl DepthEngine {
    /// Loads the model on the first provider of `config.providers` that
    /// accepts it. A provider that fails is recorded (see
    /// [`Self::provider_failures`]) and the next one is tried with a fresh
    /// session, so a requested GPU never silently becomes the CPU inside a
    /// half-assigned session.
    pub fn new(config: &EngineConfig) -> Result<Self> {
        if config.providers.is_empty() {
            return Err(Error::Invalid("no providers requested".into()));
        }
        let mut failures = Vec::new();
        for &provider in &config.providers {
            let Some(model) = config.models.for_provider(provider) else {
                failures.push(ProviderFailure {
                    provider,
                    reason: "no model file".into(),
                });
                continue;
            };
            match Self::load(provider, model, config) {
                Ok(mut engine) => {
                    tracing::info!(
                        %provider,
                        model = %model.display(),
                        width = engine.width,
                        height = engine.height,
                        "depth engine ready"
                    );
                    engine.failures = failures;
                    return Ok(engine);
                }
                Err(error) => {
                    tracing::warn!(%provider, %error, "provider unusable, trying the next");
                    failures.push(ProviderFailure {
                        provider,
                        reason: error.to_string(),
                    });
                }
            }
        }
        Err(Error::NoProvider(
            failures
                .iter()
                .map(|failure| format!("{}: {}", failure.provider, failure.reason))
                .collect::<Vec<_>>()
                .join("; "),
        ))
    }

    fn load(provider: Provider, model: &Path, config: &EngineConfig) -> Result<Self> {
        let session = build_session(provider, model, config)?;
        let spec = check_io(&session, model)?;
        let recurrent = spec.state_shape.is_some();
        let io = if provider.is_cuda() {
            Io::Device(DeviceIo::new(
                &session,
                config.device_id,
                spec.width,
                spec.height,
                spec.state_shape.as_deref(),
            )?)
        } else {
            Io::Host(HostIo::new(
                &session,
                spec.width,
                spec.height,
                spec.state_shape.as_deref(),
            )?)
        };
        Ok(Self {
            io,
            session,
            provider,
            model: model.to_path_buf(),
            width: spec.width,
            height: spec.height,
            recurrent,
            depth: vec![0.0; spec.width * spec.height],
            failures: Vec::new(),
        })
    }

    /// Model input width in pixels.
    pub fn width(&self) -> usize {
        self.width
    }

    /// Model input height in pixels.
    pub fn height(&self) -> usize {
        self.height
    }

    /// Whether the loaded model carries recurrent temporal state (`prefeature`/`feature`).
    pub fn is_recurrent(&self) -> bool {
        self.recurrent
    }

    /// Zeroes recurrent temporal state (no-op for stateless models). Call on scene cuts.
    pub fn reset_state(&mut self) -> Result<()> {
        match &mut self.io {
            Io::Device(io) => io.reset_state(),
            Io::Host(io) => {
                io.reset_state();
                Ok(())
            }
        }
    }

    pub fn provider(&self) -> Provider {
        self.provider
    }

    pub fn model_path(&self) -> &Path {
        &self.model
    }

    /// Providers tried before [`Self::provider`] and why each was passed over.
    pub fn provider_failures(&self) -> &[ProviderFailure] {
        &self.failures
    }

    /// Bytes of one input frame: `width * height * 4` (BGRA).
    pub fn frame_len(&self) -> usize {
        self.width * self.height * 4
    }

    /// Runs one BGRA frame of the model's size; returns its relative depth,
    /// row-major `height x width`, larger = nearer. The slice is overwritten
    /// by the next call.
    pub fn infer(&mut self, bgra: &[u8]) -> Result<&[f32]> {
        if bgra.len() != self.frame_len() {
            return Err(Error::FrameSize {
                actual: bgra.len(),
                expected: self.frame_len(),
                width: self.width,
                height: self.height,
            });
        }
        match &mut self.io {
            Io::Device(io) => io.run(&mut self.session, bgra, &mut self.depth)?,
            Io::Host(io) => io.run(&mut self.session, bgra, &mut self.depth)?,
        }
        Ok(&self.depth)
    }

    /// Runs `runs` blank frames: autotuning, lazy allocations and CUDA graph
    /// capture happen here instead of on the first real frames. Resets any
    /// recurrent state afterwards so blank frames do not leak into live video.
    pub fn warmup(&mut self, runs: usize) -> Result<()> {
        let frame = vec![0u8; self.frame_len()];
        for _ in 0..runs {
            self.infer(&frame)?;
        }
        self.reset_state()?;
        Ok(())
    }
}

enum Io {
    Device(DeviceIo),
    Host(HostIo),
}

struct DeviceState {
    input_device: Tensor<f32>,
    zeros_host: Tensor<f32>,
}

/// CUDA and TensorRT: the input and output are device buffers bound once at
/// fixed addresses (what a CUDA graph replays). Each frame is copied in, and
/// the depth out, through host staging tensors; optional recurrent state stays
/// in GPU memory between frames.
///
/// No view over device memory is built with `TensorRefMut::from_raw`: in ort
/// 2.0.0-rc.13 it tags the memory as CPU (see the root Cargo.toml).
struct DeviceIo {
    binding: IoBinding,
    input_host: Tensor<u8>,
    output_host: Tensor<f32>,
    input_device: Tensor<u8>,
    state: Option<DeviceState>,
    // Last: the device buffers above were allocated by it.
    _allocator: Allocator,
}

impl DeviceIo {
    fn new(
        session: &Session,
        device_id: u32,
        width: usize,
        height: usize,
        state_shape: Option<&[usize]>,
    ) -> Result<Self> {
        let memory = MemoryInfo::new(
            AllocationDevice::CUDA,
            device_id as i32,
            AllocatorType::Device,
            MemoryType::Default,
        )?;
        let allocator = Allocator::new(session, memory.clone())?;
        let input_shape = [1, height, width, 4];
        let output_shape = [1, height, width];
        let input_device = Tensor::<u8>::new(&allocator, input_shape)?;
        let output_device = Tensor::<f32>::new(&allocator, output_shape)?;
        let mut binding = session.create_binding()?;
        // A device input on the session's device is used in place, so later
        // writes into `input_device` reach every run. The binding keeps the
        // output buffer and every run hands back a value over it.
        binding.bind_input(INPUT, &input_device)?;
        binding.bind_output(OUTPUT, output_device)?;
        let host = Allocator::default();
        let state = match state_shape {
            Some(shape) => {
                let mut input_state = Tensor::<f32>::new(&allocator, shape)?;
                let output_state = Tensor::<f32>::new(&allocator, shape)?;
                let mut zeros_host = Tensor::<f32>::new(&host, shape)?;
                zeros_host.extract_tensor_mut().1.fill(0.0);
                zeros_host.copy_into(&mut input_state)?;
                binding.bind_input(STATE_INPUT, &input_state)?;
                binding.bind_output(STATE_OUTPUT, output_state)?;
                Some(DeviceState {
                    input_device: input_state,
                    zeros_host,
                })
            }
            None => None,
        };
        Ok(Self {
            binding,
            input_host: Tensor::<u8>::new(&host, input_shape)?,
            output_host: Tensor::<f32>::new(&host, output_shape)?,
            input_device,
            state,
            _allocator: allocator,
        })
    }

    fn reset_state(&mut self) -> Result<()> {
        if let Some(state) = &mut self.state {
            state.zeros_host.copy_into(&mut state.input_device)?;
        }
        Ok(())
    }

    fn run(&mut self, session: &mut Session, bgra: &[u8], depth: &mut [f32]) -> Result<()> {
        self.input_host.extract_tensor_mut().1.copy_from_slice(bgra);
        self.input_host.copy_into(&mut self.input_device)?;
        let outputs = session.run_binding(&self.binding)?;
        outputs
            .get(OUTPUT)
            .ok_or_else(|| Error::Ort(format!("run returned no `{OUTPUT}`")))?
            .view()
            .downcast::<TensorValueType<f32>>()?
            .copy_into(&mut self.output_host)?;
        if let Some(state) = &mut self.state {
            outputs
                .get(STATE_OUTPUT)
                .ok_or_else(|| Error::Ort(format!("run returned no `{STATE_OUTPUT}`")))?
                .view()
                .downcast::<TensorValueType<f32>>()?
                .copy_into(&mut state.input_device)?;
        }
        drop(outputs);
        depth.copy_from_slice(self.output_host.extract_tensor().1);
        Ok(())
    }
}

/// DirectML and CPU: the frame is bound from host memory for each run and the
/// depth comes back to host memory.
struct HostIo {
    binding: IoBinding,
    input: Tensor<u8>,
    state: Option<Tensor<f32>>,
}

impl HostIo {
    fn new(
        session: &Session,
        width: usize,
        height: usize,
        state_shape: Option<&[usize]>,
    ) -> Result<Self> {
        let mut binding = session.create_binding()?;
        let host = MemoryInfo::new(
            AllocationDevice::CPU,
            0,
            AllocatorType::Device,
            MemoryType::CPUOutput,
        )?;
        binding.bind_output_to_device(OUTPUT, &host)?;
        let alloc = Allocator::default();
        let input = Tensor::<u8>::new(&alloc, [1, height, width, 4])?;
        let state = match state_shape {
            Some(shape) => {
                binding.bind_output_to_device(STATE_OUTPUT, &host)?;
                let mut tensor = Tensor::<f32>::new(&alloc, shape)?;
                tensor.extract_tensor_mut().1.fill(0.0);
                Some(tensor)
            }
            None => None,
        };
        Ok(Self {
            binding,
            input,
            state,
        })
    }

    fn reset_state(&mut self) {
        if let Some(state) = &mut self.state {
            state.extract_tensor_mut().1.fill(0.0);
        }
    }

    fn run(&mut self, session: &mut Session, bgra: &[u8], depth: &mut [f32]) -> Result<()> {
        self.input.extract_tensor_mut().1.copy_from_slice(bgra);
        // Binding copies the frame to the provider's device now (DirectML) or
        // refers to it in place (CPU).
        self.binding.bind_input(INPUT, &self.input)?;
        if let Some(state) = &self.state {
            self.binding.bind_input(STATE_INPUT, state)?;
        }
        let outputs = session.run_binding(&self.binding)?;
        let output = outputs
            .get(OUTPUT)
            .ok_or_else(|| Error::Ort(format!("run returned no `{OUTPUT}`")))?;
        depth.copy_from_slice(output.try_extract_tensor::<f32>()?.1);
        if let Some(state) = &mut self.state {
            let feat = outputs
                .get(STATE_OUTPUT)
                .ok_or_else(|| Error::Ort(format!("run returned no `{STATE_OUTPUT}`")))?;
            state
                .extract_tensor_mut()
                .1
                .copy_from_slice(feat.try_extract_tensor::<f32>()?.1);
        }
        Ok(())
    }
}

pub(crate) fn build_session(
    provider: Provider,
    model: &Path,
    config: &EngineConfig,
) -> Result<Session> {
    let env = crate::runtime::environment()?;
    let builder = Session::builder(env)?.with_optimization_level(GraphOptimizationLevel::Level3)?;
    let mut builder = match provider {
        Provider::TensorRt => tensorrt(builder, model, config)?,
        Provider::Cuda => cuda(builder, config)?,
        Provider::DirectMl => directml(builder, config)?,
        Provider::Cpu => match config.cpu_threads {
            Some(threads) => builder.with_intra_threads(threads)?,
            None => builder,
        },
    };
    Ok(builder.commit_from_file(model)?)
}

#[cfg(feature = "tensorrt")]
fn tensorrt(
    builder: SessionBuilder,
    model: &Path,
    config: &EngineConfig,
) -> Result<SessionBuilder> {
    if !ort::ep::TensorRT::is_available()? {
        return Err(Error::Runtime(
            "the loaded ONNX Runtime has no TensorRT provider".into(),
        ));
    }
    let trt = ort::ep::TensorRT::default();
    let cache = config.trt_cache_dir.clone().unwrap_or_else(|| {
        model
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join("trt-cache")
    });
    std::fs::create_dir_all(&cache).map_err(|source| Error::Io {
        path: cache.clone(),
        source,
    })?;
    let cache = cache.display().to_string();
    tracing::info!(
        %cache,
        "TensorRT: the first session for a model and GPU builds an engine (can take minutes), later ones load it from the cache"
    );
    let trt = trt
        .with_device_id(config.device_id as i32)
        .with_fp16(config.trt_fp16)
        .with_engine_cache(true)
        .with_engine_cache_path(&cache)
        .with_timing_cache(true)
        .with_timing_cache_path(&cache)
        .with_cuda_graph(config.cuda_graph);
    // Nodes TensorRT rejects run on CUDA rather than the CPU. CUDA's own
    // graph capture stays off: it requires the whole graph on CUDA.
    let cuda = ort::ep::CUDA::default().with_device_id(config.device_id as i32);
    Ok(builder.with_execution_providers([
        trt.build().error_on_failure(),
        cuda.build().error_on_failure(),
    ])?)
}

#[cfg(not(feature = "tensorrt"))]
fn tensorrt(_: SessionBuilder, _: &Path, _: &EngineConfig) -> Result<SessionBuilder> {
    Err(Error::Runtime(
        "built without the `tensorrt` feature".into(),
    ))
}

#[cfg(feature = "cuda")]
fn cuda(builder: SessionBuilder, config: &EngineConfig) -> Result<SessionBuilder> {
    if !ort::ep::CUDA::is_available()? {
        return Err(Error::Runtime(
            "the loaded ONNX Runtime has no CUDA provider".into(),
        ));
    }
    let cuda = ort::ep::CUDA::default();
    let cuda = cuda
        .with_device_id(config.device_id as i32)
        .with_cuda_graph(config.cuda_graph);
    Ok(builder.with_execution_providers([cuda.build().error_on_failure()])?)
}

#[cfg(not(feature = "cuda"))]
fn cuda(_: SessionBuilder, _: &EngineConfig) -> Result<SessionBuilder> {
    Err(Error::Runtime("built without the `cuda` feature".into()))
}

#[cfg(all(feature = "directml", windows))]
fn directml(builder: SessionBuilder, config: &EngineConfig) -> Result<SessionBuilder> {
    if !ort::ep::DirectML::is_available()? {
        return Err(Error::Runtime(
            "the loaded ONNX Runtime has no DirectML provider (it needs the DirectML build)".into(),
        ));
    }
    let dml = ort::ep::DirectML::default();
    let dml = dml.with_device_id(config.device_id as i32);
    // DirectML supports neither memory patterns nor parallel execution.
    Ok(builder
        .with_memory_pattern(false)?
        .with_parallel_execution(false)?
        .with_execution_providers([dml.build().error_on_failure()])?)
}

#[cfg(not(all(feature = "directml", windows)))]
fn directml(_: SessionBuilder, _: &EngineConfig) -> Result<SessionBuilder> {
    Err(Error::Runtime(
        "built without the `directml` feature (or not on Windows)".into(),
    ))
}

struct IoSpec {
    width: usize,
    height: usize,
    state_shape: Option<Vec<usize>>,
}

fn find_outlet<'a>(outlets: &'a [ort::value::Outlet], name: &str) -> Option<&'a ort::value::Outlet> {
    outlets.iter().find(|outlet| outlet.name() == name)
}

/// Checks the graph's contract:
/// - stateless: `bgra` u8 `[1,H,W,4]` -> `depth` f32 `[1,H,W]`
/// - recurrent: `bgra` + `prefeature` f32 `[1,...]` -> `depth` + `feature` f32 `[1,...]`
fn check_io(session: &Session, model: &Path) -> Result<IoSpec> {
    let bad = |reason: String| Error::Model {
        path: model.to_path_buf(),
        reason,
    };
    let input = find_outlet(session.inputs(), INPUT)
        .ok_or_else(|| bad(format!("missing required input `{INPUT}`")))?;
    let output = find_outlet(session.outputs(), OUTPUT)
        .ok_or_else(|| bad(format!("missing required output `{OUTPUT}`")))?;

    let (
        ValueType::Tensor {
            ty: input_ty,
            shape: input_shape,
            ..
        },
        ValueType::Tensor {
            ty: output_ty,
            shape: output_shape,
            ..
        },
    ) = (input.dtype(), output.dtype())
    else {
        return Err(bad("input and output must be tensors".into()));
    };
    let fixed = input_shape.len() == 4
        && input_shape[0] == 1
        && input_shape[1] > 0
        && input_shape[2] > 0
        && input_shape[3] == 4;
    if *input_ty != TensorElementType::Uint8 || !fixed {
        return Err(bad(format!(
            "input must be u8 [1,H,W,4] with fixed H and W, found {input_ty:?} {:?}",
            &input_shape[..]
        )));
    }
    let (height, width) = (input_shape[1], input_shape[2]);
    if *output_ty != TensorElementType::Float32 || output_shape[..] != [1, height, width] {
        return Err(bad(format!(
            "output must be f32 [1,{height},{width}], found {output_ty:?} {:?}",
            &output_shape[..]
        )));
    }

    let state_shape = match (session.inputs().len(), session.outputs().len()) {
        (1, 1) => None,
        (2, 2) => {
            let state_in = find_outlet(session.inputs(), STATE_INPUT)
                .ok_or_else(|| bad(format!("2-input model must have `{STATE_INPUT}`")))?;
            let state_out = find_outlet(session.outputs(), STATE_OUTPUT)
                .ok_or_else(|| bad(format!("2-output model must have `{STATE_OUTPUT}`")))?;
            let (
                ValueType::Tensor {
                    ty: in_ty,
                    shape: in_shape,
                    ..
                },
                ValueType::Tensor {
                    ty: out_ty,
                    shape: out_shape,
                    ..
                },
            ) = (state_in.dtype(), state_out.dtype())
            else {
                return Err(bad("recurrent state input/output must be tensors".into()));
            };
            if *in_ty != TensorElementType::Float32
                || *out_ty != TensorElementType::Float32
                || in_shape[..] != out_shape[..]
                || in_shape.is_empty()
                || in_shape.iter().any(|&d| d <= 0)
            {
                return Err(bad(format!(
                    "`{STATE_INPUT}` / `{STATE_OUTPUT}` must be matching fixed f32 tensors, found {in_ty:?} {:?} / {out_ty:?} {:?}",
                    &in_shape[..],
                    &out_shape[..]
                )));
            }
            Some(in_shape.iter().map(|&d| d as usize).collect())
        }
        (ni, no) => {
            return Err(bad(format!(
                "expected 1 or 2 inputs/outputs (`{INPUT}`[, `{STATE_INPUT}`] -> `{OUTPUT}`[, `{STATE_OUTPUT}`]), found {ni} and {no}"
            )));
        }
    };

    Ok(IoSpec {
        width: width as usize,
        height: height as usize,
        state_shape,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send<T: Send>() {}

    #[test]
    fn engine_can_move_to_an_inference_thread() {
        assert_send::<DepthEngine>();
    }

    #[test]
    fn model_choice_follows_provider() {
        let files = ModelFiles {
            fp16: Some("a_fp16.onnx".into()),
            fp32: Some("a_fp32.onnx".into()),
        };
        assert_eq!(
            files.for_provider(Provider::TensorRt),
            Some(Path::new("a_fp32.onnx"))
        );
        assert_eq!(
            files.for_provider(Provider::Cpu),
            Some(Path::new("a_fp32.onnx"))
        );
        assert_eq!(
            files.for_provider(Provider::Cuda),
            Some(Path::new("a_fp16.onnx"))
        );
        let only16 = ModelFiles {
            fp16: Some("b.onnx".into()),
            fp32: None,
        };
        assert_eq!(
            only16.for_provider(Provider::TensorRt),
            Some(Path::new("b.onnx"))
        );
    }

    #[test]
    fn missing_models_are_reported() {
        let error = ModelFiles::in_dir(Path::new("does/not/exist"), 518, 294).unwrap_err();
        assert!(error.to_string().contains("dav2s_518x294"));
    }
}
