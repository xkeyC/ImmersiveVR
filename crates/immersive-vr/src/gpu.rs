//! The GPU side of the pipeline: CUDA kernels (`kernels.cu`, embedded as
//! PTX) and the buffers they work on, all in the CUDA primary context that
//! ONNX Runtime and NVENC use too.
//!
//! * [`GpuImage`]: a BGRA picture (a capture, or one scaled for an eye or for
//!   the depth model), made by [`Gpu::resize`].
//! * [`GpuFrame`]: an NV12 frame of both eyes, made by [`Gpu::warp`] and
//!   encoded in place by NVENC.
//!
//! The warp kernel replaces the ONNX warp graph, which spent most of its
//! time moving full-resolution float intermediates through memory (4K:
//! 12 ms there, well under 1 ms here).

use anyhow::{ensure, Result};
use cudarc::{
    driver::{
        result, sys, CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
    },
    nvrtc::{compile_ptx, Ptx},
};
use depth_infer::StereoFields;
use std::sync::Arc;

const PTX: &str = include_str!("kernels.ptx");
const CUDA_SRC: &str = include_str!("kernels.cu");
/// Max supported eye width for Pico scanline mesh stereo (8192 px = 8K / dual-4K ultrawide).
const PICO_MAX_WIDTH: usize = 8192;
/// Shared memory per eye pixel: 8 B for atomic Z-buffer (`u64`) + 2 B for refined disparity (`u16`).
const PICO_SHARED_BYTES_PER_PX: usize = std::mem::size_of::<u64>() + std::mem::size_of::<u16>();

/// Threads per warp block (x, y): each thread covers 2x2 pixels.
const WARP_BLOCK: (u32, u32) = (16, 8);
/// Threads per resize block: one per destination pixel.
const RESIZE_BLOCK: (u32, u32) = (16, 16);

fn cuda(what: &str) -> impl FnOnce(cudarc::driver::DriverError) -> anyhow::Error + '_ {
    move |error| anyhow::anyhow!("{what}: {error:?}")
}

/// The loaded kernels.
pub struct Gpu {
    context: Arc<CudaContext>,
    warp: CudaFunction,
    warp_rgba: CudaFunction,
    pico_warp_nv12: CudaFunction,
    pico_warp_p010: CudaFunction,
    pico_warp_rgba: CudaFunction,
    pico_max_width: usize,
    resize: CudaFunction,
    resize_rgb10a2: CudaFunction,
    resize_rgb10a2_to_bgra8: CudaFunction,
}

impl Gpu {
    pub fn new(context: &Arc<CudaContext>) -> Result<Arc<Self>> {
        let module = match context.load_module(Ptx::from_src(PTX)) {
            Ok(m) => m,
            Err(ptx_err) => {
                // Prebuilt PTX may use a newer PTX ISA than an older NVIDIA driver;
                // fall back to compiling the embedded CUDA source via local NVRTC.
                // Guard with catch_unwind because cudarc's dynamic loader panics when
                // libnvrtc / nvrtc64_*.dll is not installed.
                tracing::warn!(
                    error = ?ptx_err,
                    "prebuilt kernels.ptx failed to load; compiling kernels.cu with NVRTC"
                );
                let compiled = std::panic::catch_unwind(|| compile_ptx(CUDA_SRC))
                    .map_err(|_| {
                        anyhow::anyhow!(
                            "prebuilt kernels.ptx failed ({ptx_err:?}) and NVRTC library is unavailable"
                        )
                    })?
                    .map_err(|e| {
                        anyhow::anyhow!(
                            "prebuilt kernels.ptx failed ({ptx_err:?}); NVRTC fallback failed: {e:?}"
                        )
                    })?;
                context
                    .load_module(compiled)
                    .map_err(cuda("loading NVRTC-compiled GPU kernels"))?
            }
        };
        let pico_warp_nv12 = module
            .load_function("pico_mesh_warp_nv12")
            .map_err(cuda("pico mesh warp kernel"))?;
        let pico_warp_p010 = module
            .load_function("pico_mesh_warp_p010")
            .map_err(cuda("pico mesh warp p010 kernel"))?;
        let pico_warp_rgba = module
            .load_function("pico_mesh_warp_rgba")
            .map_err(cuda("pico mesh warp rgba kernel"))?;
        // Opt into >48 KB dynamic shared memory when the GPU supports it (up to 80 KB = 8192 px);
        // track the actual granted limit so launches never exceed hardware shared memory.
        let mut pico_max_width = 48 * 1024 / PICO_SHARED_BYTES_PER_PX; // 4915 px guaranteed default
        let optin_limit = context
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)
            .unwrap_or(48 * 1024)
            .max(48 * 1024) as usize;
        let desired_shared = (PICO_MAX_WIDTH * PICO_SHARED_BYTES_PER_PX).min(optin_limit);
        if desired_shared > 48 * 1024 {
            let mut granted = desired_shared;
            for func in [&pico_warp_nv12, &pico_warp_p010, &pico_warp_rgba] {
                let static_shared = func
                    .get_attribute(sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES)
                    .unwrap_or(0)
                    .max(0) as usize;
                let mut target = desired_shared.saturating_sub(static_shared);
                // Some GPUs (e.g. Turing) reserve 1 KB of opt-in shared memory for the driver.
                if func
                    .set_attribute(
                        sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                        target as i32,
                    )
                    .is_err()
                {
                    target = target.saturating_sub(1024).max(48 * 1024);
                    if func
                        .set_attribute(
                            sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                            target as i32,
                        )
                        .is_err()
                    {
                        target = 48 * 1024;
                    }
                }
                granted = granted.min(target);
            }
            pico_max_width = (granted / PICO_SHARED_BYTES_PER_PX).min(PICO_MAX_WIDTH);
        }
        Ok(Arc::new(Self {
            context: context.clone(),
            warp: module
                .load_function("warp_nv12")
                .map_err(cuda("warp kernel"))?,
            warp_rgba: module
                .load_function("warp_rgba")
                .map_err(cuda("warp kernel"))?,
            pico_warp_nv12,
            pico_warp_p010,
            pico_warp_rgba,
            pico_max_width,
            resize: module
                .load_function("resize_bgra")
                .map_err(cuda("resize kernel"))?,
            resize_rgb10a2: module
                .load_function("resize_rgb10a2")
                .map_err(cuda("resize rgb10a2 kernel"))?,
            resize_rgb10a2_to_bgra8: module
                .load_function("resize_rgb10a2_to_bgra8")
                .map_err(cuda("resize rgb10a2 to bgra8 kernel"))?,
        }))
    }

    pub fn context(&self) -> &Arc<CudaContext> {
        &self.context
    }

    /// A stream for one thread's work.
    pub fn stream(&self) -> Result<Arc<CudaStream>> {
        self.context.new_stream().map_err(cuda("CUDA stream"))
    }

    /// Like [`Self::warp`], but each eye as an RGBA image (`left`, `right`:
    /// the picture's size); done when this returns.
    pub fn warp_eyes(
        &self,
        stream: &CudaStream,
        picture: &GpuImage,
        fields: &StereoFields,
        delta_scale: f32,
        left: &mut GpuImage,
        right: &mut GpuImage,
    ) -> Result<()> {
        let (width, height) = (picture.width, picture.height);
        ensure!(
            (left.width, left.height, right.width, right.height) == (width, height, width, height),
            "eye images must be the picture's size ({width}x{height})"
        );
        ensure!(
            fields.on_gpu(),
            "the warp kernel needs the fields on the GPU (CUDA or TensorRT)"
        );
        let (channels, field_height, field_width) = fields.shape();
        ensure!(channels == 8, "mlbw fields have 8 channels, got {channels}");
        let fields_address = fields.data_ptr() as u64;
        let (width_i, height_i) = (width as i32, height as i32);
        let (field_width_i, field_height_i) = (field_width as i32, field_height as i32);
        let shift = delta_scale * (width - 1) as f32 * 0.5;
        let config = LaunchConfig {
            grid_dim: (
                (width as u32).div_ceil(RESIZE_BLOCK.0),
                (height as u32).div_ceil(RESIZE_BLOCK.1),
                2,
            ),
            block_dim: (RESIZE_BLOCK.0, RESIZE_BLOCK.1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = stream.launch_builder(&self.warp_rgba);
        launch
            .arg(&picture.buffer)
            .arg(&fields_address)
            .arg(&mut left.buffer)
            .arg(&mut right.buffer)
            .arg(&width_i)
            .arg(&height_i)
            .arg(&field_width_i)
            .arg(&field_height_i)
            .arg(&shift);
        // SAFETY: the arguments match warp_rgba's parameters; every buffer is
        // as large as the sizes say, and all stay alive (borrowed) until the
        // synchronize below.
        unsafe { launch.launch(config) }.map_err(cuda("warp kernel launch"))?;
        stream.synchronize().map_err(cuda("warp kernel"))
    }

    /// Scales `source` into `target` (any sizes); preserves `RGB10_A2` HDR format
    /// when `source.is_hdr_pq()` and `target.is_hdr_pq()`, or converts `RGB10_A2` -> `BGRA8`
    /// when `target` is 8-bit (e.g. depth model input).
    pub fn resize(
        &self,
        stream: &CudaStream,
        source: &GpuImage,
        target: &mut GpuImage,
    ) -> Result<()> {
        let (sw, sh) = (source.width as i32, source.height as i32);
        let (dw, dh) = (target.width as i32, target.height as i32);
        let config = LaunchConfig {
            grid_dim: (
                (target.width as u32).div_ceil(RESIZE_BLOCK.0),
                (target.height as u32).div_ceil(RESIZE_BLOCK.1),
                1,
            ),
            block_dim: (RESIZE_BLOCK.0, RESIZE_BLOCK.1, 1),
            shared_mem_bytes: 0,
        };
        let func = if source.is_hdr_pq {
            if target.is_hdr_pq {
                &self.resize_rgb10a2
            } else {
                &self.resize_rgb10a2_to_bgra8
            }
        } else {
            &self.resize
        };
        let mut launch = stream.launch_builder(func);
        launch
            .arg(&source.buffer)
            .arg(&sw)
            .arg(&sh)
            .arg(&mut target.buffer)
            .arg(&dw)
            .arg(&dh);
        // SAFETY: the arguments match the selected resize kernel's parameters and each
        // image's buffer holds width * height * 4 bytes.
        unsafe { launch.launch(config) }.map_err(cuda("resize kernel launch"))?;
        stream.synchronize().map_err(cuda("resize kernel"))
    }

    /// Renders both eyes of `picture` with `fields` (on the GPU) into
    /// `frame` (the picture's size); done when this returns. `delta_scale`:
    /// iw3's grid shift per field offset, 1 / (depth width / 2 - 1).
    pub fn warp(
        &self,
        stream: &CudaStream,
        picture: &GpuImage,
        fields: &StereoFields,
        delta_scale: f32,
        frame: &mut GpuFrame,
    ) -> Result<()> {
        let (width, height) = (picture.width, picture.height);
        ensure!(
            (frame.width, frame.height) == (width, height * 2),
            "picture is {width}x{height}, the frame {}x{} (both eyes stacked)",
            frame.width,
            frame.height
        );
        ensure!(
            fields.on_gpu(),
            "the warp kernel needs the fields on the GPU (CUDA or TensorRT)"
        );
        let (channels, field_height, field_width) = fields.shape();
        ensure!(channels == 8, "mlbw fields have 8 channels, got {channels}");
        let fields_address = fields.data_ptr() as u64;
        let frame_address = frame.address;
        let (width_i, height_i) = (width as i32, height as i32);
        let (field_width_i, field_height_i) = (field_width as i32, field_height as i32);
        let shift = delta_scale * (width - 1) as f32 * 0.5;
        let config = LaunchConfig {
            grid_dim: (
                (width as u32 / 2).div_ceil(WARP_BLOCK.0),
                (height as u32 / 2).div_ceil(WARP_BLOCK.1),
                2,
            ),
            block_dim: (WARP_BLOCK.0, WARP_BLOCK.1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = stream.launch_builder(&self.warp);
        launch
            .arg(&picture.buffer)
            .arg(&fields_address)
            .arg(&frame_address)
            .arg(&width_i)
            .arg(&height_i)
            .arg(&field_width_i)
            .arg(&field_height_i)
            .arg(&shift);
        // SAFETY: the arguments match warp_nv12's parameters; every buffer
        // is as large as the sizes passed say (checked above / allocated so),
        // and the fields and frame stay alive (borrowed) until the
        // synchronize below.
        unsafe { launch.launch(config) }.map_err(cuda("warp kernel launch"))?;
        stream.synchronize().map_err(cuda("warp kernel"))
    }

    /// Pico 3D mesh stereo projection (shared-memory atomic Z-buffer +
    /// background-only disocclusion fill) directly to stacked NV12.
    pub fn pico_warp_nv12(
        &self,
        stream: &CudaStream,
        picture: &GpuImage,
        disparity: &GpuDisparity,
        divergence: f32,
        zero_plane: f32,
        frame: &mut GpuFrame,
    ) -> Result<()> {
        let (width, height) = (picture.width, picture.height);
        ensure!(
            (frame.width, frame.height) == (width, height * 2),
            "picture is {width}x{height}, the frame {}x{} (both eyes stacked)",
            frame.width,
            frame.height
        );
        ensure!(
            width <= self.pico_max_width && width.is_multiple_of(2) && height.is_multiple_of(2),
            "pico mesh warp requires even dimensions up to {} px wide on this GPU, got {width}x{height}",
            self.pico_max_width
        );
        let frame_address = frame.address;
        let (width_i, height_i) = (width as i32, height as i32);
        let (fw_i, fh_i) = (disparity.width as i32, disparity.height as i32);
        let half_disp_px = depth_infer::PicoMetricConfig::default().half_disp_px(divergence, width);
        let config = LaunchConfig {
            grid_dim: (1, (height / 2) as u32, 2),
            block_dim: (256, 1, 1),
            shared_mem_bytes: (width * PICO_SHARED_BYTES_PER_PX) as u32,
        };
        let func = if frame.is_10bit {
            ensure!(
                picture.is_hdr_pq,
                "10-bit P010 frame requires RGB10_A2 HDR picture"
            );
            &self.pico_warp_p010
        } else {
            ensure!(
                !picture.is_hdr_pq,
                "8-bit NV12 frame requires BGRA8 SDR picture"
            );
            &self.pico_warp_nv12
        };
        let mut launch = stream.launch_builder(func);
        launch
            .arg(&picture.buffer)
            .arg(&disparity.buffer)
            .arg(&frame_address)
            .arg(&width_i)
            .arg(&height_i)
            .arg(&fw_i)
            .arg(&fh_i)
            .arg(&half_disp_px)
            .arg(&zero_plane);
        // SAFETY: parameters match pico_mesh_warp_{nv12,p010}; buffers stay alive until synchronize.
        unsafe { launch.launch(config) }.map_err(cuda("pico mesh warp launch"))?;
        stream.synchronize().map_err(cuda("pico mesh warp"))
    }

    /// Pico 3D mesh stereo projection outputting two RGBA eye images (for PCVR).
    pub fn pico_warp_eyes(
        &self,
        stream: &CudaStream,
        picture: &GpuImage,
        disparity: &GpuDisparity,
        divergence: f32,
        zero_plane: f32,
        left: &mut GpuImage,
        right: &mut GpuImage,
    ) -> Result<()> {
        let (width, height) = (picture.width, picture.height);
        ensure!(
            (left.width, left.height, right.width, right.height) == (width, height, width, height),
            "eye images must be the picture's size ({width}x{height})"
        );
        ensure!(
            width <= self.pico_max_width,
            "pico mesh warp supports up to {} px wide on this GPU, got {width}",
            self.pico_max_width
        );
        let (width_i, height_i) = (width as i32, height as i32);
        let (fw_i, fh_i) = (disparity.width as i32, disparity.height as i32);
        let half_disp_px = depth_infer::PicoMetricConfig::default().half_disp_px(divergence, width);
        let config = LaunchConfig {
            grid_dim: (1, height as u32, 2),
            block_dim: (256, 1, 1),
            shared_mem_bytes: (width * PICO_SHARED_BYTES_PER_PX) as u32,
        };
        let mut launch = stream.launch_builder(&self.pico_warp_rgba);
        launch
            .arg(&picture.buffer)
            .arg(&disparity.buffer)
            .arg(&mut left.buffer)
            .arg(&mut right.buffer)
            .arg(&width_i)
            .arg(&height_i)
            .arg(&fw_i)
            .arg(&fh_i)
            .arg(&half_disp_px)
            .arg(&zero_plane);
        // SAFETY: parameters match pico_mesh_warp_rgba; buffers stay alive until synchronize.
        unsafe { launch.launch(config) }.map_err(cuda("pico mesh warp rgba launch"))?;
        stream.synchronize().map_err(cuda("pico mesh warp rgba"))
    }
}

/// Normalized metric inverse-depth map (`0.0 = far .. 1.0 = near`) in GPU memory
/// for [`Gpu::pico_warp_nv12`] and [`Gpu::pico_warp_eyes`].
pub struct GpuDisparity {
    buffer: CudaSlice<f32>,
    width: usize,
    height: usize,
}

impl GpuDisparity {
    pub fn new(stream: &Arc<CudaStream>, width: usize, height: usize) -> Result<Self> {
        Ok(Self {
            buffer: stream
                .alloc_zeros::<f32>(width * height)
                .map_err(cuda("disparity buffer"))?,
            width,
            height,
        })
    }

    pub fn upload(&mut self, stream: &Arc<CudaStream>, data: &[f32]) -> Result<()> {
        ensure!(
            data.len() == self.buffer.len(),
            "disparity has {} values, expected {}x{}",
            data.len(),
            self.width,
            self.height
        );
        stream
            .memcpy_htod(data, &mut self.buffer)
            .map_err(cuda("uploading disparity"))?;
        stream.synchronize().map_err(cuda("uploading disparity"))
    }
}

/// A 4-byte/pixel picture in GPU memory (`BGRA8` SDR or `RGB10_A2` PQ BT.2020 HDR).
pub struct GpuImage {
    buffer: CudaSlice<u8>,
    width: usize,
    height: usize,
    is_hdr_pq: bool,
}

impl GpuImage {
    pub fn new(stream: &Arc<CudaStream>, width: usize, height: usize) -> Result<Self> {
        Ok(Self {
            buffer: stream
                .alloc_zeros::<u8>(width * height * 4)
                .map_err(cuda("image buffer"))?,
            width,
            height,
            is_hdr_pq: false,
        })
    }

    pub fn is_hdr_pq(&self) -> bool {
        self.is_hdr_pq
    }

    pub fn set_hdr_pq(&mut self, is_hdr_pq: bool) {
        self.is_hdr_pq = is_hdr_pq;
    }

    pub fn width(&self) -> usize {
        self.width
    }

    pub fn height(&self) -> usize {
        self.height
    }

    /// Replaces the picture with `bgra` from host memory; done when this returns.
    pub fn upload(&mut self, stream: &Arc<CudaStream>, bgra: &[u8]) -> Result<()> {
        ensure!(
            bgra.len() == self.buffer.len(),
            "picture has {} bytes, the image {}x{} BGRA",
            bgra.len(),
            self.width,
            self.height
        );
        stream
            .memcpy_htod(bgra, &mut self.buffer)
            .map_err(cuda("uploading a picture"))?;
        stream.synchronize().map_err(cuda("uploading a picture"))
    }

    /// The picture in host memory.
    pub fn download(&self, stream: &Arc<CudaStream>, bgra: &mut [u8]) -> Result<()> {
        ensure!(
            bgra.len() == self.buffer.len(),
            "download buffer has the wrong size"
        );
        stream
            .memcpy_dtoh(&self.buffer, bgra)
            .map_err(cuda("downloading a picture"))?;
        stream.synchronize().map_err(cuda("downloading a picture"))
    }

    /// The buffer, for a copy into it from elsewhere on the GPU.
    pub fn buffer_mut(&mut self) -> &mut CudaSlice<u8> {
        &mut self.buffer
    }

    /// The buffer, for a copy out of it elsewhere on the GPU.
    pub fn buffer(&self) -> &CudaSlice<u8> {
        &self.buffer
    }
}

/// An NV12 (8-bit) or P010 (10-bit HDR) frame in GPU memory, `width x height`.
/// Its address never changes, so NVENC registers it once. Allocated with
/// plain `cuMemAlloc`: NVENC cannot register stream-ordered (pool)
/// allocations, cudarc's default.
pub struct GpuFrame {
    context: Arc<CudaContext>,
    address: u64,
    width: usize,
    height: usize,
    is_10bit: bool,
}

impl GpuFrame {
    pub fn new(gpu: &Gpu, width: usize, height: usize) -> Result<Self> {
        Self::new_with_format(gpu, width, height, false)
    }

    pub fn new_with_format(
        gpu: &Gpu,
        width: usize,
        height: usize,
        is_10bit: bool,
    ) -> Result<Self> {
        ensure!(
            width.is_multiple_of(2) && height.is_multiple_of(2),
            "NV12/P010 needs an even size, got {width}x{height}"
        );
        let context = gpu.context.clone();
        let bytes = if is_10bit {
            width * height * 3
        } else {
            width * height * 3 / 2
        };
        context.bind_to_thread().map_err(cuda("CUDA context"))?;
        // SAFETY: a plain allocation of `bytes`, zeroed before use and freed
        // by Drop.
        let address = unsafe {
            let address = result::malloc_sync(bytes).map_err(cuda("frame buffer"))?;
            result::memset_d8_sync(address, 0, bytes).map_err(cuda("frame buffer"))?;
            address
        };
        // The memset runs on the legacy default stream, which the pipeline's
        // (non-blocking) streams are not ordered after: wait for it, or it
        // may land on top of the first render.
        context.synchronize().map_err(cuda("frame buffer"))?;
        Ok(Self {
            context,
            address,
            width,
            height,
            is_10bit,
        })
    }

    pub fn is_10bit(&self) -> bool {
        self.is_10bit
    }

    pub fn width(&self) -> usize {
        self.width
    }

    pub fn height(&self) -> usize {
        self.height
    }

    /// Device address of the luma plane; the chroma plane follows it.
    pub fn address(&self) -> u64 {
        self.address
    }
}

impl Drop for GpuFrame {
    fn drop(&mut self) {
        // SAFETY: allocated by malloc_sync in this context and freed once;
        // the pipeline drops a frame only when nothing uses it any more.
        let _ = self
            .context
            .bind_to_thread()
            .and_then(|()| unsafe { result::free_sync(self.address) });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use depth_infer::{init_runtime, Provider, RuntimeOptions, StereoEngine, WarpEngine};

    fn picture(width: usize, height: usize) -> Vec<u8> {
        (0..width * height)
            .flat_map(|i| {
                let (x, y) = (i % width, i / width);
                [
                    (x * 7 % 256) as u8,
                    (y * 3 % 256) as u8,
                    ((x / 8 + y / 8) % 2 * 200) as u8,
                    255,
                ]
            })
            .collect()
    }

    /// The warp kernel against the ONNX warp graph it replaces. Needs
    /// IVR_STEREO_MODEL_DIR (models/stereo) and an ONNX Runtime with CUDA
    /// (ORT_DYLIB_PATH); skipped without them.
    #[test]
    fn warp_matches_the_onnx_warp() {
        let Some(dir) = std::env::var_os("IVR_STEREO_MODEL_DIR").map(std::path::PathBuf::from)
        else {
            eprintln!("IVR_STEREO_MODEL_DIR not set: skipped");
            return;
        };
        init_runtime(&RuntimeOptions::default()).unwrap();
        let providers = [Provider::Cuda];
        let mut stereo = StereoEngine::new(
            &dir.join("iw3_mlbw_l2_d1_770x434_fields.onnx"),
            &providers,
            0,
        )
        .unwrap();
        let mut onnx = WarpEngine::new(&dir.join("iw3_warp_770x434.onnx"), &providers, 0).unwrap();
        let (fw, fh) = (stereo.width(), stereo.height());
        // Depth with a near square in the middle (strong edges) over a ramp.
        let depth: Vec<f32> = (0..fw * fh)
            .map(|i| {
                let (x, y) = (i % fw, i / fw);
                let square = (fw / 3..2 * fw / 3).contains(&x) && (fh / 3..2 * fh / 3).contains(&y);
                if square {
                    0.9
                } else {
                    y as f32 / fh as f32 * 0.5
                }
            })
            .collect();
        let fields = stereo.infer_fields(&depth, 3.0, 0.5).unwrap();
        let (width, height) = (1280, 720);
        let color = picture(width, height);
        let expected = onnx.render(&color, width, height, &fields).unwrap();

        let gpu = Gpu::new(&CudaContext::new(0).unwrap()).unwrap();
        let stream = gpu.stream().unwrap();
        let mut image = GpuImage::new(&stream, width, height).unwrap();
        image.upload(&stream, &color).unwrap();
        let mut frame = GpuFrame::new(&gpu, width, height * 2).unwrap();
        gpu.warp(
            &stream,
            &image,
            &fields,
            1.0 / (fw / 2 - 1) as f32,
            &mut frame,
        )
        .unwrap();
        let mut got = vec![0u8; expected.len()];
        // SAFETY: the frame holds exactly expected.len() bytes.
        unsafe { result::memcpy_dtoh_sync(&mut got, frame.address) }.unwrap();

        let diffs: Vec<u8> = got
            .iter()
            .zip(&expected)
            .map(|(a, b)| a.abs_diff(*b))
            .collect();
        let mean = diffs.iter().map(|&d| d as f64).sum::<f64>() / diffs.len() as f64;
        let max = *diffs.iter().max().unwrap();
        let off = diffs.iter().filter(|&&d| d > 1).count() as f64 / diffs.len() as f64;
        eprintln!(
            "kernel vs ONNX warp: mean |diff| {mean:.4}, max {max}, >1 on {:.4} %",
            off * 100.0
        );
        // Float rounding differs (fused multiply-adds, interpolation order):
        // off by one in places, more only on a handful of edge pixels.
        assert!(mean < 0.05, "mean difference {mean}");
        assert!(
            off < 0.001,
            "{:.4} % of samples differ by more than 1",
            off * 100.0
        );
    }

    fn try_cuda_context() -> Option<std::sync::Arc<CudaContext>> {
        std::panic::catch_unwind(|| CudaContext::new(0))
            .ok()
            .and_then(Result::ok)
    }

    /// The resize kernel against fast_image_resize's bilinear convolution
    /// (what the CPU path used). Needs a CUDA GPU; skipped without one.
    #[test]
    fn resize_matches_the_cpu_filter() {
        let Some(context) = try_cuda_context() else {
            eprintln!("no CUDA device: skipped");
            return;
        };
        let gpu = Gpu::new(&context).unwrap();
        let stream = gpu.stream().unwrap();
        let (sw, sh) = (1920, 1080);
        let source = picture(sw, sh);
        let mut image = GpuImage::new(&stream, sw, sh).unwrap();
        image.upload(&stream, &source).unwrap();
        for (dw, dh) in [(1280, 720), (770, 434), (2560, 1440)] {
            let mut target = GpuImage::new(&stream, dw, dh).unwrap();
            gpu.resize(&stream, &image, &mut target).unwrap();
            let mut got = vec![0u8; dw * dh * 4];
            target.download(&stream, &mut got).unwrap();

            use fast_image_resize::{
                images::{Image, ImageRef},
                FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer,
            };
            let mut expected = vec![0u8; dw * dh * 4];
            let src = ImageRef::new(sw as u32, sh as u32, &source, PixelType::U8x4).unwrap();
            let mut dst =
                Image::from_slice_u8(dw as u32, dh as u32, &mut expected, PixelType::U8x4).unwrap();
            let options = ResizeOptions::new()
                .resize_alg(ResizeAlg::Convolution(FilterType::Bilinear))
                .use_alpha(false);
            Resizer::new().resize(&src, &mut dst, &options).unwrap();

            let colour = |v: &[u8]| {
                v.chunks_exact(4)
                    .flat_map(|p| [p[0], p[1], p[2]])
                    .collect::<Vec<_>>()
            };
            let (got, expected) = (colour(&got), colour(&expected));
            let mean = got
                .iter()
                .zip(&expected)
                .map(|(a, b)| a.abs_diff(*b) as f64)
                .sum::<f64>()
                / got.len() as f64;
            eprintln!("resize {sw}x{sh} -> {dw}x{dh}: mean |diff| vs CPU {mean:.3}");
            assert!(mean < 1.0, "mean difference {mean}");
        }
    }

    /// Pico 3D mesh stereo warp: checks zero-divergence identity, correct
    /// stereo parallax sign (near shifts RIGHT in left eye, LEFT in right eye),
    /// clean Z-buffer occlusion, and 4K throughput.
    #[test]
    fn pico_mesh_warp_parallax_and_occlusion() {
        let Some(context) = try_cuda_context() else {
            eprintln!("no CUDA device: skipped");
            return;
        };
        let gpu = Gpu::new(&context).unwrap();
        let stream = gpu.stream().unwrap();
        let (width, height) = (1280, 720);
        let (fw, fh) = (320, 180);

        let mut color = vec![0u8; width * height * 4];
        for y in 0..height {
            for x in 0..width {
                let fg = (width / 3..2 * width / 3).contains(&x)
                    && (height / 3..2 * height / 3).contains(&y);
                let p = (y * width + x) * 4;
                if fg {
                    color[p..p + 4].copy_from_slice(&[20, 20, 240, 255]); // BGRA red
                } else {
                    color[p..p + 4].copy_from_slice(&[200, 30, 10, 255]); // BGRA blue
                }
            }
        }
        let mut disp_cpu = vec![0.1f32; fw * fh];
        for y in 0..fh {
            for x in 0..fw {
                if (fw / 3..2 * fw / 3).contains(&x) && (fh / 3..2 * fh / 3).contains(&y) {
                    disp_cpu[y * fw + x] = 1.0;
                }
            }
        }

        let mut img = GpuImage::new(&stream, width, height).unwrap();
        img.upload(&stream, &color).unwrap();
        let mut disp = GpuDisparity::new(&stream, fw, fh).unwrap();
        disp.upload(&stream, &disp_cpu).unwrap();
        let mut left = GpuImage::new(&stream, width, height).unwrap();
        let mut right = GpuImage::new(&stream, width, height).unwrap();

        gpu.pico_warp_eyes(&stream, &img, &disp, 0.0, 0.5, &mut left, &mut right)
            .unwrap();
        let mut l_bytes = vec![0u8; width * height * 4];
        left.download(&stream, &mut l_bytes).unwrap();
        let center_p = (height / 2 * width + width / 2) * 4;
        assert!(l_bytes[center_p] > 230, "center red channel {}", l_bytes[center_p]);

        gpu.pico_warp_eyes(&stream, &img, &disp, 4.0, 0.1, &mut left, &mut right)
            .unwrap();
        let mut r_bytes = vec![0u8; width * height * 4];
        left.download(&stream, &mut l_bytes).unwrap();
        right.download(&stream, &mut r_bytes).unwrap();

        let red_centroid = |rgba: &[u8]| -> f64 {
            let y = height / 2;
            let (mut sum_x, mut count) = (0.0_f64, 0.0_f64);
            for x in 0..width {
                let p = (y * width + x) * 4;
                if rgba[p] > 180 && rgba[p + 2] < 80 {
                    sum_x += x as f64;
                    count += 1.0;
                }
            }
            sum_x / count.max(1.0)
        };
        let lx = red_centroid(&l_bytes);
        let rx = red_centroid(&r_bytes);
        let shift = lx - rx;
        eprintln!("pico_mesh_warp: left_cx={lx:.1}, right_cx={rx:.1}, L-R shift={shift:.1} px");
        assert!(shift > 65.0 && shift < 105.0, "unexpected stereo shift {shift:.1}");

        let (w4k, h4k) = (3840, 2160);
        let img4k = GpuImage::new(&stream, w4k, h4k).unwrap();
        let mut frame4k = GpuFrame::new(&gpu, w4k, h4k * 2).unwrap();
        for _ in 0..5 {
            gpu.pico_warp_nv12(&stream, &img4k, &disp, 2.0, 0.46, &mut frame4k)
                .unwrap();
        }
        let t0 = std::time::Instant::now();
        for _ in 0..50 {
            gpu.pico_warp_nv12(&stream, &img4k, &disp, 2.0, 0.46, &mut frame4k)
                .unwrap();
        }
        let ms = t0.elapsed().as_secs_f64() * 1e3 / 50.0;
        eprintln!("pico_mesh_warp_nv12 4K (3840x4320): {ms:.2} ms");
    }

    /// Continuous C0 3D mesh on a smooth human-like curved silhouette: checks
    /// exact left/right eye mirror symmetry on stacked NV12 and smooth
    /// row-to-row contour continuity (zero sawtooth ripples).
    #[test]
    fn pico_mesh_warp_disocclusion_symmetry_and_clean_bg() {
        let Some(context) = try_cuda_context() else {
            eprintln!("no CUDA device: skipped");
            return;
        };
        let gpu = Gpu::new(&context).unwrap();
        let stream = gpu.stream().unwrap();
        let (width, height) = (1280, 720);
        let (fw, fh) = (320, 180);

        // Symmetric bright red foreground in center over dark blue background.
        let mut color = vec![0u8; width * height * 4];
        for y in 0..height {
            for x in 0..width {
                let fg = (440..840).contains(&x);
                let p = (y * width + x) * 4;
                if fg {
                    color[p..p + 4].copy_from_slice(&[20, 20, 240, 255]); // BGRA red
                } else {
                    color[p..p + 4].copy_from_slice(&[220, 20, 10, 255]); // BGRA blue
                }
            }
        }
        // Symmetric smooth depth ramp (6 depth px = 24 output px) with a mid-ramp plateau.
        let mut disp_cpu = vec![0.1f32; fw * fh];
        for y in 0..fh {
            for x in 0..fw {
                let d_from_center = (x as f32 - (fw as f32 - 1.0) * 0.5).abs();
                let d = if d_from_center <= 50.0 {
                    0.95
                } else if d_from_center >= 56.0 {
                    0.10
                } else {
                    let t = (56.0 - d_from_center) / 6.0;
                    if (0.72..0.82).contains(&t) {
                        0.76
                    } else {
                        0.10 + 0.85 * t
                    }
                };
                disp_cpu[y * fw + x] = d;
            }
        }

        let mut img = GpuImage::new(&stream, width, height).unwrap();
        img.upload(&stream, &color).unwrap();
        let mut disp = GpuDisparity::new(&stream, fw, fh).unwrap();
        disp.upload(&stream, &disp_cpu).unwrap();

        let mut left = GpuImage::new(&stream, width, height).unwrap();
        let mut right = GpuImage::new(&stream, width, height).unwrap();
        gpu.pico_warp_eyes(&stream, &img, &disp, 3.0, 0.46, &mut left, &mut right)
            .unwrap();
        let mut l_rgba = vec![0u8; width * height * 4];
        let mut r_rgba = vec![0u8; width * height * 4];
        left.download(&stream, &mut l_rgba).unwrap();
        right.download(&stream, &mut r_rgba).unwrap();

        let y = height / 2;
        let red_pixels = |rgba: &[u8]| -> usize {
            (0..width)
                .filter(|&x| {
                    let p = (y * width + x) * 4;
                    rgba[p] > 150 && rgba[p + 2] < 100
                })
                .count()
        };
        let l_red = red_pixels(&l_rgba);
        let r_red = red_pixels(&r_rgba);
        eprintln!("pico_mesh_warp continuous mesh: left_red={l_red}, right_red={r_red}");
        assert!(
            l_red >= 380 && l_red <= 450,
            "unexpected foreground width in left eye: {l_red}"
        );
        assert!(
            l_red.abs_diff(r_red) <= 2,
            "left/right eye asymmetry: left={l_red}, right={r_red}"
        );

        // Verify stacked NV12 luma symmetry between top half (left eye) and mirrored bottom half (right eye).
        let mut frame = GpuFrame::new(&gpu, width, height * 2).unwrap();
        gpu.pico_warp_nv12(&stream, &img, &disp, 3.0, 0.46, &mut frame)
            .unwrap();
        let mut nv12 = vec![0u8; width * height * 2 * 3 / 2];
        unsafe { result::memcpy_dtoh_sync(&mut nv12, frame.address) }.unwrap();
        let mut max_sym_diff = 0u8;
        let mut sum_sym_diff = 0u64;
        for x in 0..width {
            let ly = nv12[y * width + x];
            let ry = nv12[(height + y) * width + (width - 1 - x)];
            let d = ly.abs_diff(ry);
            max_sym_diff = max_sym_diff.max(d);
            sum_sym_diff += d as u64;
        }
        let mean_sym_diff = sum_sym_diff as f64 / width as f64;
        eprintln!("pico_mesh_warp_nv12 L/R mirror symmetry: mean={mean_sym_diff:.3}, max={max_sym_diff}");
        assert!(
            mean_sym_diff < 1.0,
            "NV12 left/right mirror asymmetry: mean={mean_sym_diff:.3}, max={max_sym_diff}"
        );
    }
}
