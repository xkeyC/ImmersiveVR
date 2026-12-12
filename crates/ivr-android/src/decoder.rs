//! Zero-copy Android hardware video decoder (`AMediaCodec` -> `AImageReader` ->
//! `AHardwareBuffer` -> Vulkan `VK_ANDROID_external_memory_android_hardware_buffer`
//! + `VK_KHR_sampler_ycbcr_conversion` -> fullscreen stereo eye blit).
//!
//! Decodes high-resolution (up to 4K per eye = 3840x4320 stacked) H.265 / AV1
//! frames directly on the headset's hardware video engine with zero CPU copies.

#![cfg(target_os = "android")]

use crate::net::VideoChunk;
use crate::protocol::{StreamInfo, StreamLayout};
use anyhow::{anyhow, bail, Context as _, Result};
use ash::vk::{self, Handle as _};
use ivr_xr_core::{
    vk_ctx::as_bytes, BlitPushConstants, EyeTarget, StreamCodec, VkContext, BLIT_FRAG_SPV,
    BLIT_VERT_SPV,
};
use std::collections::{HashMap, VecDeque};
use std::ffi::{c_char, c_void, CString};
use std::ptr;
use std::sync::{
    atomic::{AtomicBool, AtomicU64, Ordering},
    Arc, Mutex,
};
use std::time::{Duration, Instant};
use tokio::sync::mpsc;

// ---- Android NDK MediaCodec & ImageReader FFI (API 29+) --------------------

#[repr(C)]
struct AMediaCodec {
    _private: [u8; 0],
}
#[repr(C)]
struct AMediaFormat {
    _private: [u8; 0],
}
#[repr(C)]
struct AImageReader {
    _private: [u8; 0],
}
#[repr(C)]
pub struct AImage {
    _private: [u8; 0],
}
#[repr(C)]
struct ANativeWindow {
    _private: [u8; 0],
}
#[repr(C)]
struct AHardwareBuffer {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Default)]
struct AMediaCodecBufferInfo {
    offset: i32,
    size: i32,
    presentation_time_us: i64,
    flags: u32,
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
struct AImageCropRect {
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
}

const AMEDIA_OK: i32 = 0;
const AMEDIA_IMGREADER_MAX_IMAGES_ACQUIRED: i32 = -10004;
const AMEDIACODEC_INFO_OUTPUT_BUFFERS_CHANGED: isize = -3;
const AMEDIACODEC_INFO_OUTPUT_FORMAT_CHANGED: isize = -2;
const AIMAGE_FORMAT_PRIVATE: i32 = 0x22;
const AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE: u64 = 1 << 8;

#[link(name = "android")]
extern "C" {
    fn AHardwareBuffer_acquire(buffer: *mut AHardwareBuffer);
    fn AHardwareBuffer_release(buffer: *mut AHardwareBuffer);
}

#[link(name = "mediandk")]
extern "C" {
    fn AMediaCodec_createDecoderByType(mime_type: *const c_char) -> *mut AMediaCodec;
    fn AMediaCodec_configure(
        codec: *mut AMediaCodec,
        format: *const AMediaFormat,
        surface: *mut ANativeWindow,
        crypto: *mut c_void,
        flags: u32,
    ) -> i32;
    fn AMediaCodec_start(codec: *mut AMediaCodec) -> i32;
    fn AMediaCodec_stop(codec: *mut AMediaCodec) -> i32;
    fn AMediaCodec_delete(codec: *mut AMediaCodec) -> i32;
    fn AMediaCodec_dequeueInputBuffer(codec: *mut AMediaCodec, timeout_us: i64) -> isize;
    fn AMediaCodec_getInputBuffer(
        codec: *mut AMediaCodec,
        idx: usize,
        out_size: *mut usize,
    ) -> *mut u8;
    fn AMediaCodec_queueInputBuffer(
        codec: *mut AMediaCodec,
        idx: usize,
        offset: usize,
        size: usize,
        time_us: u64,
        flags: u32,
    ) -> i32;
    fn AMediaCodec_dequeueOutputBuffer(
        codec: *mut AMediaCodec,
        info: *mut AMediaCodecBufferInfo,
        timeout_us: i64,
    ) -> isize;
    fn AMediaCodec_releaseOutputBuffer(
        codec: *mut AMediaCodec,
        idx: usize,
        render: bool,
    ) -> i32;

    fn AMediaFormat_new() -> *mut AMediaFormat;
    fn AMediaFormat_delete(format: *mut AMediaFormat) -> i32;
    fn AMediaFormat_setString(
        format: *mut AMediaFormat,
        name: *const c_char,
        value: *const c_char,
    );
    fn AMediaFormat_setInt32(format: *mut AMediaFormat, name: *const c_char, value: i32);

    fn AImageReader_newWithUsage(
        width: i32,
        height: i32,
        format: i32,
        usage: u64,
        max_images: i32,
        reader: *mut *mut AImageReader,
    ) -> i32;
    fn AImageReader_getWindow(
        reader: *mut AImageReader,
        window: *mut *mut ANativeWindow,
    ) -> i32;
    fn AImageReader_acquireLatestImage(
        reader: *mut AImageReader,
        image: *mut *mut AImage,
    ) -> i32;
    fn AImageReader_delete(reader: *mut AImageReader);

    fn AImage_getHardwareBuffer(
        image: *const AImage,
        buffer: *mut *mut AHardwareBuffer,
    ) -> i32;
    fn AImage_getWidth(image: *const AImage, width: *mut i32) -> i32;
    fn AImage_getHeight(image: *const AImage, height: *mut i32) -> i32;
    fn AImage_getCropRect(image: *const AImage, rect: *mut AImageCropRect) -> i32;
    fn AImage_delete(image: *mut AImage);
}

// ---- Decoded frame handoff from decode thread -> XR Vulkan thread ----------

pub struct DecodedFrame {
    generation: u64,
    is_hdr: bool,
    image: *mut AImage,
    ahb: *mut AHardwareBuffer,
    buf_w: u32,
    buf_h: u32,
    crop: AImageCropRect,
    layout: StreamLayout,
    timestamp_us: u64,
}

// SAFETY: ownership of `AImage` passes atomically from decoder thread to XR thread and is deleted once.
unsafe impl Send for DecodedFrame {}

impl Drop for DecodedFrame {
    fn drop(&mut self) {
        if !self.image.is_null() {
            unsafe { AImage_delete(self.image) };
            self.image = ptr::null_mut();
        }
    }
}

pub struct DecoderShared {
    latest: Mutex<Option<DecodedFrame>>,
    pub frame_seq: AtomicU64,
    pub decoded_fps: Mutex<f32>,
    pub error: Mutex<Option<String>>,
    pub last_shown_ts_us: AtomicU64,
}

impl Default for DecoderShared {
    fn default() -> Self {
        Self {
            latest: Mutex::new(None),
            frame_seq: AtomicU64::new(0),
            decoded_fps: Mutex::new(0.0),
            error: Mutex::new(None),
            last_shown_ts_us: AtomicU64::new(0),
        }
    }
}

impl DecoderShared {
    pub fn take_latest(&self) -> Option<DecodedFrame> {
        self.latest.lock().unwrap_or_else(|e| e.into_inner()).take()
    }
}

/// Spawns the dedicated hardware decode thread feeding `AMediaCodec` -> `AImageReader`.
pub fn spawn_decoder_thread(
    mut video_rx: mpsc::Receiver<VideoChunk>,
    mut info_rx: tokio::sync::watch::Receiver<Option<StreamInfo>>,
    shared: Arc<DecoderShared>,
    dropped_video: Arc<AtomicBool>,
    request_keyframe: Arc<dyn Fn() + Send + Sync>,
    stop: Arc<AtomicBool>,
) -> std::thread::JoinHandle<()> {
    std::thread::Builder::new()
        .name("ivr-mediacodec".into())
        .spawn(move || {
            let mut active: Option<ActiveCodec> = None;
            let mut active_gen: u64 = 0;
            let mut active_hdr: bool = false;
            let mut active_layout: Option<StreamLayout> = None;
            let mut waiting_key = true;
            let mut decoded_count: u32 = 0;
            let mut dropped_count: u32 = 0;
            let mut fps_since = Instant::now();

            let publish_drained = |codec: &mut ActiveCodec,
                                   layout: StreamLayout,
                                   generation: u64,
                                   is_hdr: bool,
                                   ts_us: u64,
                                   shared: &DecoderShared,
                                   decoded_count: &mut u32| {
                // Acquire the new AImage BEFORE dropping any previous unconsumed frame in
                // `shared.latest` so the XR thread never sees a transient `None` gap while
                // `frame_seq` has already advanced (which previously caused old swapchain flashes).
                let acquired = match codec.acquire_latest_image(generation, is_hdr, layout, ts_us) {
                    Ok(frame) => Ok(frame),
                    Err(AMEDIA_IMGREADER_MAX_IMAGES_ACQUIRED) => {
                        let dropped_old = shared.latest.lock().unwrap_or_else(|e| e.into_inner()).take();
                        drop(dropped_old);
                        codec.acquire_latest_image(generation, is_hdr, layout, ts_us)
                    }
                    Err(st) => Err(st),
                };
                match acquired {
                    Ok(Some(frame)) => {
                        let prev = {
                            let mut guard = shared.latest.lock().unwrap_or_else(|e| e.into_inner());
                            guard.replace(frame)
                        };
                        drop(prev);
                        shared.frame_seq.fetch_add(1, Ordering::AcqRel);
                        *decoded_count += 1;
                    }
                    Ok(None) => {}
                    Err(st) => {
                        log::warn!("AImageReader_acquireLatestImage failed: {st}");
                    }
                }
            };

            while !stop.load(Ordering::Acquire) {
                // Check for stream reconfiguration (codec or resolution changed)
                if info_rx.has_changed().unwrap_or(false) {
                    let info = info_rx.borrow_and_update().clone();
                    if let Some(info) = info {
                        if info.generation != active_gen || active.is_none() {
                            active = None;
                            // Clear stale decoded image before deleting its AImageReader
                            *shared.latest.lock().unwrap_or_else(|e| e.into_inner()) = None;
                            match ActiveCodec::new(&info) {
                                Ok(codec) => {
                                    log::info!(
                                        "AMediaCodec configured gen={} codec={} hdr={} {}x{} @{}fps",
                                        info.generation,
                                        info.codec.label(),
                                        info.hdr,
                                        info.layout.width,
                                        info.layout.height,
                                        info.fps
                                    );
                                    active = Some(codec);
                                    active_gen = info.generation;
                                    active_hdr = info.hdr;
                                    active_layout = Some(info.layout);
                                    waiting_key = true;
                                    dropped_video.store(false, Ordering::Release);
                                    *shared.error.lock().unwrap_or_else(|e| e.into_inner()) = None;
                                    request_keyframe();
                                }
                                Err(err) => {
                                    let msg = format!(
                                        "硬件解码器初始化失败 ({} {}×{}): {err:#}",
                                        info.codec.label(),
                                        info.layout.width,
                                        info.layout.height
                                    );
                                    log::error!("{msg}");
                                    *shared.error.lock().unwrap_or_else(|e| e.into_inner()) =
                                        Some(msg);
                                }
                            }
                        }
                    }
                }

                // If network queue overflowed, skip P-frames cleanly until the next IDR.
                if dropped_video.swap(false, Ordering::AcqRel) {
                    waiting_key = true;
                    dropped_count += 1;
                }

                // 1. Drain any immediately ready decoded frames first to keep output slots free.
                if let (Some(codec), Some(layout)) = (active.as_mut(), active_layout) {
                    let mut latest_ts = None;
                    while let Some(ts_us) = codec.drain_output(0) {
                        latest_ts = Some(ts_us);
                    }
                    if let Some(ts_us) = latest_ts {
                        publish_drained(
                            codec,
                            layout,
                            active_gen,
                            active_hdr,
                            ts_us,
                            &shared,
                            &mut decoded_count,
                        );
                    }
                }

                // 2. Feed queued video packets for the active generation.
                match video_rx.try_recv() {
                    Ok(chunk) => {
                        if chunk.generation == active_gen {
                            if let (Some(codec), Some(layout)) = (active.as_mut(), active_layout) {
                                if waiting_key && !chunk.keyframe {
                                    continue;
                                }
                                waiting_key = false;
                                if let Err(err) = codec.queue_input_with_drain(
                                    &chunk,
                                    active_gen,
                                    active_hdr,
                                    layout,
                                    &shared,
                                    &mut decoded_count,
                                ) {
                                    log::warn!("AMediaCodec input stalled ({err}); requesting keyframe");
                                    waiting_key = true;
                                    dropped_count += 1;
                                    request_keyframe();
                                }
                            }
                        }
                    }
                    Err(mpsc::error::TryRecvError::Empty) => {
                        // Instead of blind sleeping, wait up to 1 ms on MediaCodec output so
                        // newly decoded frames are published to Vulkan with minimal wakeup jitter.
                        if let (Some(codec), Some(layout)) = (active.as_mut(), active_layout) {
                            if let Some(first_ts) = codec.drain_output(1_000) {
                                let mut latest_ts = first_ts;
                                while let Some(ts_us) = codec.drain_output(0) {
                                    latest_ts = ts_us;
                                }
                                publish_drained(
                                    codec,
                                    layout,
                                    active_gen,
                                    active_hdr,
                                    latest_ts,
                                    &shared,
                                    &mut decoded_count,
                                );
                            }
                        } else {
                            std::thread::sleep(Duration::from_millis(2));
                        }
                    }
                    Err(mpsc::error::TryRecvError::Disconnected) => break,
                }

                // 3. Drain any decoded output ready right after queuing input.
                if let (Some(codec), Some(layout)) = (active.as_mut(), active_layout) {
                    let mut latest_ts = None;
                    while let Some(ts_us) = codec.drain_output(0) {
                        latest_ts = Some(ts_us);
                    }
                    if let Some(ts_us) = latest_ts {
                        publish_drained(
                            codec,
                            layout,
                            active_gen,
                            active_hdr,
                            ts_us,
                            &shared,
                            &mut decoded_count,
                        );
                    }
                }

                let elapsed = fps_since.elapsed().as_secs_f32();
                if elapsed >= 1.0 {
                    let fps = decoded_count as f32 / elapsed;
                    *shared.decoded_fps.lock().unwrap_or_else(|e| e.into_inner()) = fps;
                    if dropped_count > 0 {
                        log::warn!("decoder fps={fps:.1} dropped_stalls={dropped_count}");
                    }
                    decoded_count = 0;
                    dropped_count = 0;
                    fps_since = Instant::now();
                }
            }

            // Ensure all acquired AImages are dropped before deleting AImageReader
            *shared.latest.lock().unwrap_or_else(|e| e.into_inner()) = None;
            drop(active);
        })
        .expect("spawn mediacodec thread")
}

struct ActiveCodec {
    codec: *mut AMediaCodec,
    reader: *mut AImageReader,
}

impl ActiveCodec {
    fn new(info: &StreamInfo) -> Result<Self> {
        let mut reader: *mut AImageReader = ptr::null_mut();
        let w = info.layout.width as i32;
        let h = info.layout.height as i32;
        // max_images = 10: 2 in-flight XR command buffers + 1 staged in RemoteStreamSource
        // + 1 pending in DecoderShared::latest + 2 simultaneous locks inside acquireLatestImage
        // = 6 max, leaving 4 spare slots so we can acquire the newest image BEFORE replacing latest.
        let st = unsafe {
            AImageReader_newWithUsage(
                w,
                h,
                AIMAGE_FORMAT_PRIVATE,
                AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE,
                10,
                &mut reader,
            )
        };
        if st != AMEDIA_OK || reader.is_null() {
            bail!("AImageReader_newWithUsage({w}x{h}) failed: {st}");
        }
        let mut window: *mut ANativeWindow = ptr::null_mut();
        let st = unsafe { AImageReader_getWindow(reader, &mut window) };
        if st != AMEDIA_OK || window.is_null() {
            unsafe { AImageReader_delete(reader) };
            bail!("AImageReader_getWindow failed: {st}");
        }

        let mime = match info.codec {
            StreamCodec::Hevc => CString::new("video/hevc")?,
            StreamCodec::Av1 => CString::new("video/av01")?,
        };
        let codec = unsafe { AMediaCodec_createDecoderByType(mime.as_ptr()) };
        if codec.is_null() {
            unsafe { AImageReader_delete(reader) };
            bail!("no hardware decoder for {:?}", info.codec);
        }

        let fmt = unsafe { AMediaFormat_new() };
        unsafe {
            AMediaFormat_setString(fmt, c"mime".as_ptr(), mime.as_ptr());
            AMediaFormat_setInt32(fmt, c"width".as_ptr(), w);
            AMediaFormat_setInt32(fmt, c"height".as_ptr(), h);
            AMediaFormat_setInt32(fmt, c"low-latency".as_ptr(), 1);
            AMediaFormat_setInt32(fmt, c"vendor.qti-ext-dec-low-latency.enable".as_ptr(), 1);
            AMediaFormat_setInt32(fmt, c"priority".as_ptr(), 0);
            // Request 2x content fps (e.g. 120) so Qualcomm Venus/Iris video DSP stays
            // clocked high enough to decode 3840x4320@60fps without DVFS frame drops.
            AMediaFormat_setInt32(
                fmt,
                c"operating-rate".as_ptr(),
                (info.fps.max(60) * 2).min(240) as i32,
            );
            if info.hdr {
                // Signal BT.2020 + SMPTE ST 2084 PQ + limited range to Android MediaCodec.
                AMediaFormat_setInt32(fmt, c"color-standard".as_ptr(), 6);
                AMediaFormat_setInt32(fmt, c"color-transfer".as_ptr(), 6);
                AMediaFormat_setInt32(fmt, c"color-range".as_ptr(), 2);
            }
        }
        let cfg_res = unsafe { AMediaCodec_configure(codec, fmt, window, ptr::null_mut(), 0) };
        unsafe { AMediaFormat_delete(fmt) };
        if cfg_res != AMEDIA_OK {
            unsafe {
                AMediaCodec_delete(codec);
                AImageReader_delete(reader);
            }
            bail!("AMediaCodec_configure failed: {cfg_res}");
        }
        let start_res = unsafe { AMediaCodec_start(codec) };
        if start_res != AMEDIA_OK {
            unsafe {
                AMediaCodec_delete(codec);
                AImageReader_delete(reader);
            }
            bail!("AMediaCodec_start failed: {start_res}");
        }

        Ok(Self { codec, reader })
    }

    /// Queues an encoded frame into `AMediaCodec`, draining output buffers between short
    /// input-dequeue retries so the decoder never deadlocks or silently drops a P-frame.
    fn queue_input_with_drain(
        &mut self,
        chunk: &VideoChunk,
        generation: u64,
        is_hdr: bool,
        layout: StreamLayout,
        shared: &DecoderShared,
        decoded_count: &mut u32,
    ) -> Result<()> {
        let mut idx = -1isize;
        for _ in 0..12 {
            idx = unsafe { AMediaCodec_dequeueInputBuffer(self.codec, 2_000) };
            if idx >= 0 {
                break;
            }
            // Input pool busy — drain decoded output buffers to unblock the hardware pipeline.
            let mut latest_ts = None;
            while let Some(ts_us) = self.drain_output(0) {
                latest_ts = Some(ts_us);
            }
            if let Some(ts_us) = latest_ts {
                let acquired = match self.acquire_latest_image(generation, is_hdr, layout, ts_us) {
                    Ok(frame) => Ok(frame),
                    Err(AMEDIA_IMGREADER_MAX_IMAGES_ACQUIRED) => {
                        let dropped_old = shared.latest.lock().unwrap_or_else(|e| e.into_inner()).take();
                        drop(dropped_old);
                        self.acquire_latest_image(generation, is_hdr, layout, ts_us)
                    }
                    Err(st) => Err(st),
                };
                if let Ok(Some(frame)) = acquired {
                    let prev = {
                        let mut guard = shared.latest.lock().unwrap_or_else(|e| e.into_inner());
                        guard.replace(frame)
                    };
                    drop(prev);
                    shared.frame_seq.fetch_add(1, Ordering::AcqRel);
                    *decoded_count += 1;
                }
            }
        }
        if idx < 0 {
            bail!("AMediaCodec_dequeueInputBuffer timed out after 24 ms");
        }
        let mut cap = 0usize;
        let buf = unsafe { AMediaCodec_getInputBuffer(self.codec, idx as usize, &mut cap) };
        if buf.is_null() || cap < chunk.payload.len() {
            bail!("input buffer too small ({cap} < {})", chunk.payload.len());
        }
        unsafe {
            ptr::copy_nonoverlapping(chunk.payload.as_ptr(), buf, chunk.payload.len());
            let res = AMediaCodec_queueInputBuffer(
                self.codec,
                idx as usize,
                0,
                chunk.payload.len(),
                chunk.timestamp_us,
                0,
            );
            if res != AMEDIA_OK {
                bail!("AMediaCodec_queueInputBuffer: {res}");
            }
        }
        Ok(())
    }

    fn drain_output(&mut self, mut timeout_us: i64) -> Option<u64> {
        loop {
            let mut info = AMediaCodecBufferInfo::default();
            let idx = unsafe { AMediaCodec_dequeueOutputBuffer(self.codec, &mut info, timeout_us) };
            if idx >= 0 {
                let render = info.size > 0;
                unsafe {
                    AMediaCodec_releaseOutputBuffer(self.codec, idx as usize, render);
                }
                if render {
                    return Some(info.presentation_time_us.max(0) as u64);
                }
                timeout_us = 0;
                continue;
            }
            if idx == AMEDIACODEC_INFO_OUTPUT_FORMAT_CHANGED
                || idx == AMEDIACODEC_INFO_OUTPUT_BUFFERS_CHANGED
            {
                timeout_us = 0;
                continue;
            }
            return None;
        }
    }

    fn acquire_latest_image(
        &mut self,
        generation: u64,
        is_hdr: bool,
        layout: StreamLayout,
        timestamp_us: u64,
    ) -> std::result::Result<Option<DecodedFrame>, i32> {
        let mut image: *mut AImage = ptr::null_mut();
        let st = unsafe { AImageReader_acquireLatestImage(self.reader, &mut image) };
        if st != AMEDIA_OK || image.is_null() {
            if st == AMEDIA_IMGREADER_MAX_IMAGES_ACQUIRED {
                return Err(st);
            }
            return Ok(None);
        }
        let mut ahb: *mut AHardwareBuffer = ptr::null_mut();
        if unsafe { AImage_getHardwareBuffer(image, &mut ahb) } != AMEDIA_OK || ahb.is_null() {
            unsafe { AImage_delete(image) };
            return Ok(None);
        }
        let mut bw = layout.width as i32;
        let mut bh = layout.height as i32;
        unsafe {
            let _ = AImage_getWidth(image, &mut bw);
            let _ = AImage_getHeight(image, &mut bh);
        }
        let mut crop = AImageCropRect {
            left: 0,
            top: 0,
            right: layout.width as i32,
            bottom: layout.height as i32,
        };
        unsafe {
            let _ = AImage_getCropRect(image, &mut crop);
        }
        Ok(Some(DecodedFrame {
            generation,
            is_hdr,
            image,
            ahb,
            buf_w: bw.max(1) as u32,
            buf_h: bh.max(1) as u32,
            crop,
            layout,
            timestamp_us,
        }))
    }
}

impl Drop for ActiveCodec {
    fn drop(&mut self) {
        unsafe {
            let _ = AMediaCodec_stop(self.codec);
            let _ = AMediaCodec_delete(self.codec);
            AImageReader_delete(self.reader);
        }
    }
}

// ---- Vulkan AHardwareBuffer YCbCr -> Stereo Eye Blitter --------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct YcbcrKey {
    vk_format: vk::Format,
    external_format: u64,
    target_format: vk::Format,
    is_hdr: bool,
}

struct YcbcrBlitPipeline {
    key: YcbcrKey,
    conversion: vk::SamplerYcbcrConversion,
    sampler: vk::Sampler,
    ds_layout: vk::DescriptorSetLayout,
    pipe_layout: vk::PipelineLayout,
    render_pass: vk::RenderPass,
    pipeline: vk::Pipeline,
    descriptor: vk::DescriptorSet,
}

impl YcbcrBlitPipeline {
    fn new(
        vk: &VkContext,
        key: YcbcrKey,
        fmt_props: &vk::AndroidHardwareBufferFormatPropertiesANDROID<'_>,
    ) -> Result<Self> {
        let chroma_filter = if fmt_props
            .format_features
            .contains(vk::FormatFeatureFlags::SAMPLED_IMAGE_YCBCR_CONVERSION_LINEAR_FILTER)
        {
            vk::Filter::LINEAR
        } else {
            vk::Filter::NEAREST
        };

        let ycbcr_model = if key.is_hdr {
            vk::SamplerYcbcrModelConversion::YCBCR_2020
        } else {
            fmt_props.suggested_ycbcr_model
        };
        let ycbcr_range = if key.is_hdr {
            vk::SamplerYcbcrRange::ITU_NARROW
        } else {
            fmt_props.suggested_ycbcr_range
        };
        log::info!(
            "YcbcrBlitPipeline: vk_fmt={:?} ext_fmt=0x{:x} target={:?} hdr={} suggested_model={:?} used_model={:?} suggested_range={:?} used_range={:?} swizzle={:?} chroma=({:?},{:?})",
            fmt_props.format,
            fmt_props.external_format,
            key.target_format,
            key.is_hdr,
            fmt_props.suggested_ycbcr_model,
            ycbcr_model,
            fmt_props.suggested_ycbcr_range,
            ycbcr_range,
            fmt_props.sampler_ycbcr_conversion_components,
            fmt_props.suggested_x_chroma_offset,
            fmt_props.suggested_y_chroma_offset,
        );
        let mut ext_fmt =
            vk::ExternalFormatANDROID::default().external_format(fmt_props.external_format);
        let mut conv_info = vk::SamplerYcbcrConversionCreateInfo::default()
            .format(fmt_props.format)
            .ycbcr_model(ycbcr_model)
            .ycbcr_range(ycbcr_range)
            .components(fmt_props.sampler_ycbcr_conversion_components)
            .x_chroma_offset(fmt_props.suggested_x_chroma_offset)
            .y_chroma_offset(fmt_props.suggested_y_chroma_offset)
            .chroma_filter(chroma_filter)
            .force_explicit_reconstruction(false);
        if fmt_props.format == vk::Format::UNDEFINED {
            conv_info = conv_info.push_next(&mut ext_fmt);
        }
        let conversion = unsafe { vk.device.create_sampler_ycbcr_conversion(&conv_info, None) }
            .context("create_sampler_ycbcr_conversion")?;

        let mut conv_bind = vk::SamplerYcbcrConversionInfo::default().conversion(conversion);
        let sampler = unsafe {
            vk.device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR)
                    .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .unnormalized_coordinates(false)
                    .push_next(&mut conv_bind),
                None,
            )
        }
        .context("create YCbCr immutable sampler")?;

        let immutable_samplers = [sampler];
        let binding = vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT)
            .immutable_samplers(&immutable_samplers);
        let bindings = [binding];
        let ds_layout = unsafe {
            vk.device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )
        }?;

        let pc_range = [vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
            offset: 0,
            size: std::mem::size_of::<BlitPushConstants>() as u32,
        }];
        let set_layouts = [ds_layout];
        let pipe_layout = unsafe {
            vk.device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&set_layouts)
                    .push_constant_ranges(&pc_range),
                None,
            )
        }?;

        let attachment = vk::AttachmentDescription::default()
            .format(key.target_format)
            .samples(vk::SampleCountFlags::TYPE_1)
            .load_op(vk::AttachmentLoadOp::DONT_CARE)
            .store_op(vk::AttachmentStoreOp::STORE)
            .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
            .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .final_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL);
        let color_refs = [vk::AttachmentReference::default()
            .attachment(0)
            .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
        let subpasses = [vk::SubpassDescription::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(&color_refs)];
        let atts = [attachment];
        let render_pass = unsafe {
            vk.device.create_render_pass(
                &vk::RenderPassCreateInfo::default()
                    .attachments(&atts)
                    .subpasses(&subpasses),
                None,
            )
        }?;

        let vs = vk.create_shader_module(BLIT_VERT_SPV)?;
        let fs = vk.create_shader_module(BLIT_FRAG_SPV)?;
        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(vs)
                .name(c"main"),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(fs)
                .name(c"main"),
        ];
        let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
        let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let viewport_state = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(vk::CullModeFlags::NONE)
            .line_width(1.0);
        let multisample = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let blend_atts = [vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(false)
            .color_write_mask(vk::ColorComponentFlags::RGBA)];
        let color_blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_atts);
        let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dynamic_state =
            vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);

        let pipe_info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&input_assembly)
            .viewport_state(&viewport_state)
            .rasterization_state(&rasterizer)
            .multisample_state(&multisample)
            .color_blend_state(&color_blend)
            .dynamic_state(&dynamic_state)
            .layout(pipe_layout)
            .render_pass(render_pass)
            .subpass(0);

        let pipe_res = unsafe {
            vk.device
                .create_graphics_pipelines(vk::PipelineCache::null(), &[pipe_info], None)
        };
        unsafe {
            vk.device.destroy_shader_module(vs, None);
            vk.device.destroy_shader_module(fs, None);
        }
        let pipeline = match pipe_res {
            Ok(p) => p[0],
            Err((_, e)) => return Err(anyhow!("create YCbCr blit pipeline: {e:?}")),
        };

        let descriptor = unsafe {
            vk.device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(vk.descriptor_pool)
                    .set_layouts(&set_layouts),
            )
        }?[0];

        Ok(Self {
            key,
            conversion,
            sampler,
            ds_layout,
            pipe_layout,
            render_pass,
            pipeline,
            descriptor,
        })
    }

    fn destroy(&self, vk: &VkContext) {
        unsafe {
            let _ = vk
                .device
                .free_descriptor_sets(vk.descriptor_pool, &[self.descriptor]);
            vk.device.destroy_pipeline(self.pipeline, None);
            vk.device.destroy_render_pass(self.render_pass, None);
            vk.device.destroy_pipeline_layout(self.pipe_layout, None);
            vk.device.destroy_descriptor_set_layout(self.ds_layout, None);
            vk.device.destroy_sampler(self.sampler, None);
            vk.device
                .destroy_sampler_ycbcr_conversion(self.conversion, None);
        }
    }
}

struct CachedAhbImport {
    ahb: *mut AHardwareBuffer,
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
    descriptor: vk::DescriptorSet,
    buf_w: u32,
    buf_h: u32,
    key: YcbcrKey,
}

impl CachedAhbImport {
    fn destroy(self, vk: &VkContext) {
        unsafe {
            let _ = vk
                .device
                .free_descriptor_sets(vk.descriptor_pool, &[self.descriptor]);
            vk.device.destroy_image_view(self.view, None);
            vk.device.destroy_image(self.image, None);
            vk.device.free_memory(self.memory, None);
            AHardwareBuffer_release(self.ahb);
        }
    }
}

pub struct AhbBlitter {
    ahb_fn: ash::android::external_memory_android_hardware_buffer::Device,
    pipe: Option<YcbcrBlitPipeline>,
    /// Stream generation of cached `ahb_cache` entries (cleared cleanly on decoder reconfig).
    active_generation: u64,
    /// Imported Vulkan handles cached by `AHardwareBuffer*` address (up to 32 slots to cover
    /// Qualcomm HEVC 4K DPB + AImageReader BufferQueue without SMMU eviction thrashing).
    ahb_cache: HashMap<usize, CachedAhbImport>,
    /// Cached VkFramebuffers keyed by destination EyeTarget `vk::ImageView` raw handle.
    fb_cache: HashMap<u64, vk::Framebuffer>,
    /// FIFO queue of decoded `AImage`s currently referenced by in-flight GPU command buffers
    /// (released in `release_in_flight` after the corresponding frame fence signals).
    in_flight_frames: VecDeque<DecodedFrame>,
    /// Number of previously submitted frames already dropped via `device_wait_idle()` so
    /// subsequent `release_in_flight()` callbacks don't prematurely pop newer frames.
    already_released: usize,
}

impl AhbBlitter {
    pub fn new(vk: &VkContext) -> Result<Self> {
        if !vk.has_android_ahb || !vk.has_ycbcr {
            bail!("Vulkan device lacks VK_ANDROID_external_memory_android_hardware_buffer or VK_KHR_sampler_ycbcr_conversion");
        }
        let ahb_fn = ash::android::external_memory_android_hardware_buffer::Device::new(
            &vk.instance,
            &vk.device,
        );
        Ok(Self {
            ahb_fn,
            pipe: None,
            active_generation: 0,
            ahb_cache: HashMap::new(),
            fb_cache: HashMap::new(),
            in_flight_frames: VecDeque::with_capacity(4),
            already_released: 0,
        })
    }

    fn flush_in_flight_idle(&mut self, vk: &VkContext) {
        unsafe {
            let _ = vk.device.device_wait_idle();
        }
        self.already_released += self.in_flight_frames.len();
        self.in_flight_frames.clear();
    }

    fn clear_caches(&mut self, vk: &VkContext) {
        for (_, item) in self.ahb_cache.drain() {
            item.destroy(vk);
        }
        for (_, fb) in self.fb_cache.drain() {
            unsafe { vk.device.destroy_framebuffer(fb, None) };
        }
    }

    /// Import (or look up cached) `AHardwareBuffer` and record GPU fullscreen blits for left & right eyes.
    #[allow(clippy::too_many_arguments)]
    pub fn record_blit(
        &mut self,
        vk: &VkContext,
        cmd: vk::CommandBuffer,
        frame: DecodedFrame,
        left: EyeTarget,
        right: EyeTarget,
        hdr_min_nits: f32,
        hdr_max_nits: f32,
    ) -> Result<u64> {
        if self.active_generation != frame.generation {
            self.flush_in_flight_idle(vk);
            for (_, item) in self.ahb_cache.drain() {
                item.destroy(vk);
            }
            self.active_generation = frame.generation;
        }

        let ahb_key = frame.ahb as usize;
        let cache_hit = self.ahb_cache.get(&ahb_key).is_some_and(|c| {
            c.buf_w == frame.buf_w
                && c.buf_h == frame.buf_h
                && c.key.target_format == left.format
                && c.key.is_hdr == frame.is_hdr
        });

        if !cache_hit {
            let mut fmt_props = vk::AndroidHardwareBufferFormatPropertiesANDROID::default();
            let (ahb_alloc_size, ahb_mem_bits) = {
                let mut ahb_props =
                    vk::AndroidHardwareBufferPropertiesANDROID::default().push_next(&mut fmt_props);
                unsafe {
                    self.ahb_fn
                        .get_android_hardware_buffer_properties(frame.ahb.cast(), &mut ahb_props)
                }
                .context("vkGetAndroidHardwareBufferPropertiesANDROID")?;
                (ahb_props.allocation_size, ahb_props.memory_type_bits)
            };

            let key = YcbcrKey {
                vk_format: fmt_props.format,
                external_format: fmt_props.external_format,
                target_format: left.format,
                is_hdr: frame.is_hdr,
            };
            if self.pipe.as_ref().is_none_or(|p| p.key != key) {
                self.flush_in_flight_idle(vk);
                self.clear_caches(vk);
                if let Some(old) = self.pipe.take() {
                    old.destroy(vk);
                }
                self.pipe = Some(YcbcrBlitPipeline::new(vk, key, &fmt_props)?);
            } else if self.ahb_cache.len() >= 32 {
                // Evict stale entries only if buffer pool unexpectedly exceeds 32 slots.
                self.flush_in_flight_idle(vk);
                for (_, item) in self.ahb_cache.drain() {
                    item.destroy(vk);
                }
            }
            let pipe = self.pipe.as_ref().unwrap();

            // Retain the AHardwareBuffer while cached in Vulkan.
            unsafe { AHardwareBuffer_acquire(frame.ahb) };

            let mut ext_mem_img = vk::ExternalMemoryImageCreateInfo::default()
                .handle_types(vk::ExternalMemoryHandleTypeFlags::ANDROID_HARDWARE_BUFFER_ANDROID);
            let mut ext_fmt =
                vk::ExternalFormatANDROID::default().external_format(fmt_props.external_format);
            let mut img_info = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(fmt_props.format)
                .extent(vk::Extent3D {
                    width: frame.buf_w,
                    height: frame.buf_h,
                    depth: 1,
                })
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(vk::ImageUsageFlags::SAMPLED)
                .sharing_mode(vk::SharingMode::EXCLUSIVE)
                .initial_layout(vk::ImageLayout::UNDEFINED)
                .push_next(&mut ext_mem_img);
            if fmt_props.format == vk::Format::UNDEFINED {
                img_info = img_info.push_next(&mut ext_fmt);
            }
            let src_image = unsafe { vk.device.create_image(&img_info, None) }
                .inspect_err(|_| unsafe { AHardwareBuffer_release(frame.ahb) })
                .context("create imported AHB VkImage")?;

            let mem_type =
                vk.find_memory_type(ahb_mem_bits, vk::MemoryPropertyFlags::empty())?;
            let mut import_info =
                vk::ImportAndroidHardwareBufferInfoANDROID::default().buffer(frame.ahb.cast());
            let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(src_image);
            let alloc_info = vk::MemoryAllocateInfo::default()
                .allocation_size(ahb_alloc_size)
                .memory_type_index(mem_type)
                .push_next(&mut import_info)
                .push_next(&mut dedicated);
            let src_mem = unsafe { vk.device.allocate_memory(&alloc_info, None) }
                .context("import AHB memory")?;
            unsafe { vk.device.bind_image_memory(src_image, src_mem, 0) }?;

            let mut conv_info =
                vk::SamplerYcbcrConversionInfo::default().conversion(pipe.conversion);
            let src_view = unsafe {
                vk.device.create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(src_image)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(fmt_props.format)
                        .subresource_range(vk::ImageSubresourceRange {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            base_mip_level: 0,
                            level_count: 1,
                            base_array_layer: 0,
                            layer_count: 1,
                        })
                        .push_next(&mut conv_info),
                    None,
                )
            }
            .context("create AHB VkImageView")?;

            let set_layouts = [pipe.ds_layout];
            let descriptor = unsafe {
                vk.device.allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(vk.descriptor_pool)
                        .set_layouts(&set_layouts),
                )
            }?[0];
            let img_desc = [vk::DescriptorImageInfo::default()
                .image_view(src_view)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
            let write = vk::WriteDescriptorSet::default()
                .dst_set(descriptor)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&img_desc);
            unsafe { vk.device.update_descriptor_sets(&[write], &[]) };

            if let Some(old) = self.ahb_cache.insert(
                ahb_key,
                CachedAhbImport {
                    ahb: frame.ahb,
                    image: src_image,
                    memory: src_mem,
                    view: src_view,
                    descriptor,
                    buf_w: frame.buf_w,
                    buf_h: frame.buf_h,
                    key,
                },
            ) {
                old.destroy(vk);
            }
        }

        let pipe = self.pipe.as_ref().unwrap();
        let cached = self.ahb_cache.get(&ahb_key).unwrap();
        let src_image = cached.image;
        let descriptor = cached.descriptor;

        // Cache destination VkFramebuffers per swapchain/eye VkImageView (reused across all frames).
        if self.fb_cache.len() > 24 {
            unsafe { let _ = vk.device.device_wait_idle(); }
            for (_, fb) in self.fb_cache.drain() {
                unsafe { vk.device.destroy_framebuffer(fb, None) };
            }
        }
        let get_or_create_fb = |cache: &mut HashMap<u64, vk::Framebuffer>,
                                target: EyeTarget|
         -> Result<vk::Framebuffer> {
            let k = target.view.as_raw();
            if let Some(&fb) = cache.get(&k) {
                return Ok(fb);
            }
            let atts = [target.view];
            let fb = unsafe {
                vk.device.create_framebuffer(
                    &vk::FramebufferCreateInfo::default()
                        .render_pass(pipe.render_pass)
                        .attachments(&atts)
                        .width(target.width)
                        .height(target.height)
                        .layers(1),
                    None,
                )
            }
            .context("create blit framebuffer")?;
            cache.insert(k, fb);
            Ok(fb)
        };
        let fb_left = get_or_create_fb(&mut self.fb_cache, left)?;
        let fb_right = get_or_create_fb(&mut self.fb_cache, right)?;

        // Transition imported AHB image -> SHADER_READ_ONLY_OPTIMAL
        vk.transition_image_layout(
            cmd,
            src_image,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            0,
            1,
        );

        let bw = frame.buf_w as f32;
        let bh = frame.buf_h as f32;
        let crop_x = frame.crop.left.max(0) as f32;
        let crop_y = frame.crop.top.max(0) as f32;
        let uv_rect = |r: crate::protocol::LayoutRect| -> [f32; 4] {
            [
                (crop_x + r.x as f32) / bw,
                (crop_y + r.y as f32) / bh,
                r.width as f32 / bw,
                r.height as f32 / bh,
            ]
        };

        let left_uv = uv_rect(frame.layout.left);
        let right_uv = uv_rect(frame.layout.right);
        let linearize = if left.expects_linear() { 1.0 } else { 0.0 };
        let target_gamut = left.target_gamut as f32;

        for (fb, target, region) in [(fb_left, left, left_uv), (fb_right, right, right_uv)] {
            let rp_begin = vk::RenderPassBeginInfo::default()
                .render_pass(pipe.render_pass)
                .framebuffer(fb)
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: vk::Extent2D {
                        width: target.width,
                        height: target.height,
                    },
                });
            let vp = vk::Viewport {
                x: 0.0,
                y: 0.0,
                width: target.width as f32,
                height: target.height as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            };
            let sc = vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D {
                    width: target.width,
                    height: target.height,
                },
            };
            let pc = BlitPushConstants {
                region,
                linearize,
                hdr_mode: if frame.is_hdr { 1.0 } else { 0.0 },
                hdr_min_nits,
                hdr_max_nits,
                target_gamut,
            };
            unsafe {
                vk.device
                    .cmd_begin_render_pass(cmd, &rp_begin, vk::SubpassContents::INLINE);
                vk.device.cmd_set_viewport(cmd, 0, &[vp]);
                vk.device.cmd_set_scissor(cmd, 0, &[sc]);
                vk.device.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    pipe.pipeline,
                );
                vk.device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    pipe.pipe_layout,
                    0,
                    &[descriptor],
                    &[],
                );
                vk.device.cmd_push_constants(
                    cmd,
                    pipe.pipe_layout,
                    vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                    0,
                    as_bytes(&pc),
                );
                vk.device.cmd_draw(cmd, 3, 1, 0, 0);
                vk.device.cmd_end_render_pass(cmd);
            }
        }

        let ts_us = frame.timestamp_us;
        self.in_flight_frames.push_back(frame);
        Ok(ts_us)
    }

    pub fn release_in_flight(&mut self, _vk: &VkContext) {
        if self.already_released > 0 {
            self.already_released -= 1;
            return;
        }
        // Release the oldest GPU-completed `AImage` back to `AImageReader`.
        let _ = self.in_flight_frames.pop_front();
    }

    pub fn destroy(&mut self, vk: &VkContext) {
        self.in_flight_frames.clear();
        self.clear_caches(vk);
        if let Some(pipe) = self.pipe.take() {
            pipe.destroy(vk);
        }
    }
}
