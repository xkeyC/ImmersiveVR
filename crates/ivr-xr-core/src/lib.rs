//! Shared OpenXR + Vulkan core for ImmersiveVR.
//!
//! Used by both:
//! - `ivr-pcvr`: Native PCVR client (Linux & Windows, zero Unity dependency)
//! - `ivr-android`: Standalone OpenXR APK client (Quest / PICO / Android XR)

pub mod font;
pub mod input;
pub mod math;
pub mod panel;
pub mod screen;
pub mod session;
pub mod settings;
pub mod vk_ctx;

pub use panel::{DiscoveredServer, PanelStatus};
pub use session::{run_xr_session, FrameInfo, FrameSource, XrAppConfig};
pub use settings::{Language, StreamCodec, XrSettings};
pub use vk_ctx::{BlitPushConstants, EyeTarget, VkContext, BLIT_FRAG_SPV, BLIT_VERT_SPV};
