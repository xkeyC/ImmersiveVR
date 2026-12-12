//! ImmersiveVR: the Windows / Linux desktop as real-time stereo 3D.
//!
//! capture (WGC on Windows, DRM/KMS or PipeWire on Linux, into CUDA) -> depth
//! (Pico FP16 or Depth-Anything-V2-Small) -> stereo eyes rendered on the GPU.
//! From there the frames go either to NVENC and a WebSocket for the Android
//! OpenXR APK / WebXR browser (`immersive-vr`), or, as RGBA eye images, to the
//! native OpenXR + Vulkan PCVR client (`ivr-pcvr`).

pub mod audio;
pub mod capture;
#[cfg(target_os = "linux")]
pub(crate) mod capture_kms;
pub mod codec;
pub mod encoder;
pub mod engines;
pub mod gpu;
#[cfg(target_os = "linux")]
pub(crate) mod kms_drm;
pub mod pipeline;
pub mod server;
pub mod tls;
pub mod web;
