//! Complete OpenXR + Vulkan session loop shared by the PCVR client (`ivr-pcvr`)
//! and the standalone Android OpenXR APK client (`ivr-android`).

use crate::input::XrInput;
use crate::math::{projection_vulkan, view_from_pose, xr_vec3, yaw_of};
use crate::panel::{
    apply_settings_action, normalize_server_url, Panel, PanelAction, PanelCapabilities,
    PanelStatus, PANEL_HEIGHT, PANEL_WIDTH, PANEL_WORLD_H, PANEL_WORLD_W,
};
use crate::screen::{
    build_screen_vertices, cylinder_placement, quad_placement, ScreenAnchor, ScreenMeshKey,
    TexturedVertex, FLAT_CURVATURE,
};
use crate::settings::XrSettings;
use crate::vk_ctx::{
    as_bytes, EyeTarget, PanelPushConstants, RayPushConstants, RenderPipelines,
    ScreenPushConstants, VkContext,
};
use anyhow::{anyhow, Context as _, Result};
use ash::vk::{self, Handle as _};
use glam::{Mat4, Vec3};
use openxr::{self as xr, sys::Handle as _};
use std::path::PathBuf;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};
use std::time::Instant;

/// Configuration for launching an ImmersiveVR OpenXR session.
pub struct XrAppConfig {
    pub app_name: String,
    pub settings_path: PathBuf,
    pub is_remote_stream: bool,
    pub initial_settings: Option<XrSettings>,
    /// Optional external stop flag (e.g. Ctrl-C on desktop or Activity destroy on Android).
    pub stop: Arc<AtomicBool>,
}

/// Snapshot returned by [`FrameSource::poll`] every XR frame.
#[derive(Debug, Clone)]
pub struct FrameInfo {
    /// Monotonically increasing frame counter (0 = no frame yet).
    pub frame: u64,
    /// Single eye image width & height in pixels.
    pub width: u32,
    pub height: u32,
    /// Status lines & server discovery info shown in the in-VR panel.
    pub status: PanelStatus,
    /// Content frame rate (e.g. 60) used to pick an integer-multiple headset refresh rate (e.g. 120 Hz).
    pub target_fps: u32,
}

impl Default for FrameInfo {
    fn default() -> Self {
        Self {
            frame: 0,
            width: 0,
            height: 0,
            status: PanelStatus::default(),
            target_fps: 60,
        }
    }
}

/// Abstraction implemented by both the local CUDA PCVR pipeline and the remote
/// Android MediaCodec/WebSocket stream receiver.
pub trait FrameSource {
    fn attach(&mut self, vk: &VkContext) -> Result<()>;
    fn on_settings_changed(&mut self, settings: &XrSettings, effective_fps: u32);
    /// Fast local hook for 90 Hz HDR min/max slider feedback without flooding the network.
    fn on_local_hdr_changed(&mut self, _min_nits: f32, _max_nits: f32) {}
    fn on_connect_server(&mut self, _url: &str) {}
    fn poll(&mut self) -> FrameInfo;

    /// Record GPU commands to populate `left` and `right` eye targets (same size).
    ///
    /// Returns `Ok(Some(layout))` if a new frame was copied and both targets are
    /// now in `layout`, or `Ok(None)` if nothing was copied.
    fn record_copy_eyes(
        &mut self,
        vk: &VkContext,
        cmd: vk::CommandBuffer,
        left: EyeTarget,
        right: EyeTarget,
    ) -> Result<Option<vk::ImageLayout>>;

    /// Called after the frame's command buffer has finished executing on the GPU.
    fn after_gpu_submit(&mut self, _vk: &VkContext) {}

    /// Release GPU resources before `VkContext` is destroyed.
    fn detach(&mut self, _vk: &VkContext) {}
}

struct SwapchainEye {
    handle: xr::Swapchain<xr::Vulkan>,
    width: u32,
    height: u32,
    format: vk::Format,
    images: Vec<vk::Image>,
    views: Vec<vk::ImageView>,
    framebuffers: Vec<vk::Framebuffer>,
}

impl SwapchainEye {
    fn create_projection(
        vk: &VkContext,
        session: &xr::Session<xr::Vulkan>,
        render_pass: vk::RenderPass,
        width: u32,
        height: u32,
        format: vk::Format,
    ) -> Result<Self> {
        let handle = session
            .create_swapchain(&xr::SwapchainCreateInfo {
                create_flags: xr::SwapchainCreateFlags::EMPTY,
                usage_flags: xr::SwapchainUsageFlags::COLOR_ATTACHMENT
                    | xr::SwapchainUsageFlags::SAMPLED,
                format: format.as_raw() as _,
                sample_count: 1,
                width,
                height,
                face_count: 1,
                array_size: 1,
                mip_count: 1,
            })
            .context("create projection swapchain")?;
        let raw_images = handle.enumerate_images()?;
        let mut images = Vec::with_capacity(raw_images.len());
        let mut views = Vec::with_capacity(raw_images.len());
        let mut framebuffers = Vec::with_capacity(raw_images.len());
        for raw in raw_images {
            let image = vk::Image::from_raw(raw);
            let view = unsafe {
                vk.device.create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(image)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(format)
                        .subresource_range(vk::ImageSubresourceRange {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            base_mip_level: 0,
                            level_count: 1,
                            base_array_layer: 0,
                            layer_count: 1,
                        }),
                    None,
                )
            }?;
            let atts = [view];
            let fb = unsafe {
                vk.device.create_framebuffer(
                    &vk::FramebufferCreateInfo::default()
                        .render_pass(render_pass)
                        .attachments(&atts)
                        .width(width)
                        .height(height)
                        .layers(1),
                    None,
                )
            }?;
            images.push(image);
            views.push(view);
            framebuffers.push(fb);
        }
        Ok(Self {
            handle,
            width,
            height,
            format,
            images,
            views,
            framebuffers,
        })
    }

    fn create_layer(
        vk: &VkContext,
        session: &xr::Session<xr::Vulkan>,
        render_pass: Option<vk::RenderPass>,
        width: u32,
        height: u32,
        format: vk::Format,
        want_transfer_dst: bool,
    ) -> Result<Self> {
        let base_usage =
            xr::SwapchainUsageFlags::COLOR_ATTACHMENT | xr::SwapchainUsageFlags::SAMPLED;
        let usage_flags = if want_transfer_dst {
            base_usage | xr::SwapchainUsageFlags::TRANSFER_DST
        } else {
            base_usage
        };
        let make_info = |flags| xr::SwapchainCreateInfo {
            create_flags: xr::SwapchainCreateFlags::EMPTY,
            usage_flags: flags,
            format: format.as_raw() as _,
            sample_count: 1,
            width,
            height,
            face_count: 1,
            array_size: 1,
            mip_count: 1,
        };
        let handle = match session.create_swapchain(&make_info(usage_flags)) {
            Ok(h) => h,
            Err(_) if want_transfer_dst => session
                .create_swapchain(&make_info(base_usage))
                .context("create screen layer swapchain (fallback without TRANSFER_DST)")?,
            Err(e) => return Err(e).context("create screen layer swapchain"),
        };
        let raw_images = handle.enumerate_images()?;
        let mut images = Vec::with_capacity(raw_images.len());
        let mut views = Vec::with_capacity(raw_images.len());
        let mut framebuffers = Vec::new();
        for raw in raw_images {
            let image = vk::Image::from_raw(raw);
            let view = unsafe {
                vk.device.create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(image)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(format)
                        .subresource_range(vk::ImageSubresourceRange {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            base_mip_level: 0,
                            level_count: 1,
                            base_array_layer: 0,
                            layer_count: 1,
                        }),
                    None,
                )
            }?;
            if let Some(rp) = render_pass {
                let atts = [view];
                let fb = unsafe {
                    vk.device.create_framebuffer(
                        &vk::FramebufferCreateInfo::default()
                            .render_pass(rp)
                            .attachments(&atts)
                            .width(width)
                            .height(height)
                            .layers(1),
                        None,
                    )
                }?;
                framebuffers.push(fb);
            }
            images.push(image);
            views.push(view);
        }
        Ok(Self {
            handle,
            width,
            height,
            format,
            images,
            views,
            framebuffers,
        })
    }

    fn destroy(&mut self, device: &ash::Device) {
        unsafe {
            for fb in self.framebuffers.drain(..) {
                device.destroy_framebuffer(fb, None);
            }
            for view in self.views.drain(..) {
                device.destroy_image_view(view, None);
            }
        }
    }
}

struct EyeTexture {
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
    sampler: vk::Sampler,
    descriptor: vk::DescriptorSet,
    width: u32,
    height: u32,
    format: vk::Format,
    mip_levels: u32,
}

impl EyeTexture {
    fn new(
        vk: &VkContext,
        sampler_layout: vk::DescriptorSetLayout,
        width: u32,
        height: u32,
        format: vk::Format,
    ) -> Result<Self> {
        let mip_levels = if vk.supports_linear_blit(format) {
            (width.max(height) as f32).log2().floor() as u32 + 1
        } else {
            1
        };
        let (image, memory, view) = vk.create_image_2d(
            width,
            height,
            format,
            mip_levels,
            vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::TRANSFER_DST
                | vk::ImageUsageFlags::COLOR_ATTACHMENT
                | vk::ImageUsageFlags::SAMPLED,
        )?;
        let sampler = unsafe {
            vk.device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR)
                    .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .anisotropy_enable(vk.max_anisotropy > 1.0)
                    .max_anisotropy(vk.max_anisotropy)
                    .max_lod(mip_levels as f32),
                None,
            )
        }?;
        let layouts = [sampler_layout];
        let descriptor = unsafe {
            vk.device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(vk.descriptor_pool)
                    .set_layouts(&layouts),
            )
        }?[0];
        let img_info = [vk::DescriptorImageInfo::default()
            .sampler(sampler)
            .image_view(view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
        let write = vk::WriteDescriptorSet::default()
            .dst_set(descriptor)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(&img_info);
        unsafe { vk.device.update_descriptor_sets(&[write], &[]) };
        Ok(Self {
            image,
            memory,
            view,
            sampler,
            descriptor,
            width,
            height,
            format,
            mip_levels,
        })
    }

    fn target(&self, target_gamut: u32) -> EyeTarget {
        EyeTarget {
            image: self.image,
            view: self.view,
            width: self.width,
            height: self.height,
            format: self.format,
            mip_levels: self.mip_levels,
            target_gamut,
        }
    }

    fn destroy(&self, vk: &VkContext) {
        unsafe {
            let _ = vk
                .device
                .free_descriptor_sets(vk.descriptor_pool, &[self.descriptor]);
            vk.device.destroy_sampler(self.sampler, None);
            vk.device.destroy_image_view(self.view, None);
            vk.device.destroy_image(self.image, None);
            vk.device.free_memory(self.memory, None);
        }
    }
}

struct PanelGpu {
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
    sampler: vk::Sampler,
    descriptor: vk::DescriptorSet,
    staging_buf: vk::Buffer,
    staging_mem: vk::DeviceMemory,
    quad_buf: vk::Buffer,
    quad_mem: vk::DeviceMemory,
}

impl PanelGpu {
    fn new(vk: &VkContext, sampler_layout: vk::DescriptorSetLayout) -> Result<Self> {
        let (image, memory, view) = vk.create_image_2d(
            PANEL_WIDTH,
            PANEL_HEIGHT,
            vk::Format::R8G8B8A8_SRGB,
            1,
            vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED,
        )?;
        let sampler = unsafe {
            vk.device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE),
                None,
            )
        }?;
        let layouts = [sampler_layout];
        let descriptor = unsafe {
            vk.device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(vk.descriptor_pool)
                    .set_layouts(&layouts),
            )
        }?[0];
        let img_info = [vk::DescriptorImageInfo::default()
            .sampler(sampler)
            .image_view(view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
        let write = vk::WriteDescriptorSet::default()
            .dst_set(descriptor)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(&img_info);
        unsafe { vk.device.update_descriptor_sets(&[write], &[]) };

        let staging_size = (PANEL_WIDTH * PANEL_HEIGHT * 4) as vk::DeviceSize;
        let (staging_buf, staging_mem) = vk.create_buffer(
            staging_size,
            vk::BufferUsageFlags::TRANSFER_SRC,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;

        let quad_verts = [
            TexturedVertex {
                pos: [-1.0, 1.0, 0.0],
                uv: [0.0, 0.0],
            },
            TexturedVertex {
                pos: [-1.0, -1.0, 0.0],
                uv: [0.0, 1.0],
            },
            TexturedVertex {
                pos: [1.0, 1.0, 0.0],
                uv: [1.0, 0.0],
            },
            TexturedVertex {
                pos: [1.0, -1.0, 0.0],
                uv: [1.0, 1.0],
            },
        ];
        let quad_size = std::mem::size_of_val(&quad_verts) as vk::DeviceSize;
        let (quad_buf, quad_mem) = vk.create_buffer(
            quad_size,
            vk::BufferUsageFlags::VERTEX_BUFFER,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        unsafe {
            let ptr = vk
                .device
                .map_memory(quad_mem, 0, quad_size, vk::MemoryMapFlags::empty())?
                .cast::<TexturedVertex>();
            std::ptr::copy_nonoverlapping(quad_verts.as_ptr(), ptr, quad_verts.len());
            vk.device.unmap_memory(quad_mem);
        }

        Ok(Self {
            image,
            memory,
            view,
            sampler,
            descriptor,
            staging_buf,
            staging_mem,
            quad_buf,
            quad_mem,
        })
    }

    fn record_upload(&self, vk: &VkContext, cmd: vk::CommandBuffer, rgba: &[u8]) -> Result<()> {
        self.copy_staging_to_image(vk, cmd, rgba, self.image, true)
    }

    fn copy_staging_to_image(
        &self,
        vk: &VkContext,
        cmd: vk::CommandBuffer,
        rgba: &[u8],
        dst_image: vk::Image,
        write_staging: bool,
    ) -> Result<()> {
        if write_staging {
            let size = rgba.len() as vk::DeviceSize;
            unsafe {
                let ptr = vk
                    .device
                    .map_memory(self.staging_mem, 0, size, vk::MemoryMapFlags::empty())?
                    .cast::<u8>();
                std::ptr::copy_nonoverlapping(rgba.as_ptr(), ptr, rgba.len());
                vk.device.unmap_memory(self.staging_mem);
            }
        }
        vk.transition_image_layout(
            cmd,
            dst_image,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            0,
            1,
        );
        let region = vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_extent(vk::Extent3D {
                width: PANEL_WIDTH,
                height: PANEL_HEIGHT,
                depth: 1,
            });
        unsafe {
            vk.device.cmd_copy_buffer_to_image(
                cmd,
                self.staging_buf,
                dst_image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[region],
            );
        }
        vk.transition_image_layout(
            cmd,
            dst_image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            0,
            1,
        );
        Ok(())
    }

    fn destroy(&self, vk: &VkContext) {
        unsafe {
            let _ = vk
                .device
                .free_descriptor_sets(vk.descriptor_pool, &[self.descriptor]);
            vk.device.destroy_buffer(self.quad_buf, None);
            vk.device.free_memory(self.quad_mem, None);
            vk.device.destroy_buffer(self.staging_buf, None);
            vk.device.free_memory(self.staging_mem, None);
            vk.device.destroy_sampler(self.sampler, None);
            vk.device.destroy_image_view(self.view, None);
            vk.device.destroy_image(self.image, None);
            vk.device.free_memory(self.memory, None);
        }
    }
}

/// Tiny solid-color 16x8 Equirect2 swapchain used to dim passthrough behind
/// the screen when using compositor layers (matching WebXR `layers.js`).
struct DimLayerGpu {
    swapchain: SwapchainEye,
    drawn_alpha: Option<u8>,
}

const DIM_W: u32 = 16;
const DIM_H: u32 = 8;

impl DimLayerGpu {
    fn new(
        vk: &VkContext,
        session: &xr::Session<xr::Vulkan>,
        render_pass: vk::RenderPass,
        format: vk::Format,
    ) -> Result<Self> {
        let swapchain =
            SwapchainEye::create_layer(vk, session, Some(render_pass), DIM_W, DIM_H, format, false)?;
        Ok(Self {
            swapchain,
            drawn_alpha: None,
        })
    }

    fn record_fill_if_needed(
        &mut self,
        vk: &VkContext,
        cmd: vk::CommandBuffer,
        render_pass: vk::RenderPass,
        alpha: u8,
    ) -> Result<bool> {
        if self.drawn_alpha == Some(alpha) {
            return Ok(false);
        }
        let idx = self.swapchain.handle.acquire_image()? as usize;
        self.swapchain.handle.wait_image(xr::Duration::INFINITE)?;
        let clear_values = [vk::ClearValue {
            color: vk::ClearColorValue {
                float32: [0.0, 0.0, 0.0, alpha as f32 / 255.0],
            },
        }];
        let rp_begin = vk::RenderPassBeginInfo::default()
            .render_pass(render_pass)
            .framebuffer(self.swapchain.framebuffers[idx])
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D {
                    width: DIM_W,
                    height: DIM_H,
                },
            })
            .clear_values(&clear_values);
        unsafe {
            vk.device
                .cmd_begin_render_pass(cmd, &rp_begin, vk::SubpassContents::INLINE);
            vk.device.cmd_end_render_pass(cmd);
        }
        self.drawn_alpha = Some(alpha);
        Ok(true)
    }

    fn destroy(&mut self, vk: &VkContext) {
        self.swapchain.destroy(&vk.device);
    }
}

#[derive(Debug, Clone, Copy)]
struct ScreenDrag {
    hand: usize,
    start_ray_yaw: f32,
    start_ray_pitch: f32,
    start_anchor_yaw: f32,
    start_height: f32,
}

fn dir_yaw_pitch(dir: Vec3) -> (f32, f32) {
    let d = dir.normalize_or_zero();
    let yaw = (-d.x).atan2(-d.z);
    let pitch = d.y.clamp(-1.0, 1.0).asin();
    (yaw, pitch)
}

/// Optional Meta/Quest `XR_FB_passthrough` handle (bypassing openxr 0.23's `start()` typo).
struct FbPassthrough {
    passthrough: xr::sys::PassthroughFB,
    layer: xr::sys::PassthroughLayerFB,
    running: bool,
}

impl FbPassthrough {
    fn try_create(instance: &xr::Instance, session: &xr::Session<xr::Vulkan>) -> Option<Self> {
        let fp = instance.exts().fb_passthrough.as_ref()?;
        let mut pt = xr::sys::PassthroughFB::NULL;
        let pt_info = xr::sys::PassthroughCreateInfoFB {
            ty: xr::sys::PassthroughCreateInfoFB::TYPE,
            next: std::ptr::null(),
            flags: xr::PassthroughFlagsFB::EMPTY,
        };
        let res = unsafe { (fp.create_passthrough)(session.as_raw(), &pt_info, &mut pt) };
        if res != xr::sys::Result::SUCCESS {
            tracing::warn!(?res, "xrCreatePassthroughFB failed");
            return None;
        }
        let mut layer = xr::sys::PassthroughLayerFB::NULL;
        let layer_info = xr::sys::PassthroughLayerCreateInfoFB {
            ty: xr::sys::PassthroughLayerCreateInfoFB::TYPE,
            next: std::ptr::null(),
            passthrough: pt,
            flags: xr::PassthroughFlagsFB::EMPTY,
            purpose: xr::PassthroughLayerPurposeFB::RECONSTRUCTION,
        };
        let res = unsafe { (fp.create_passthrough_layer)(session.as_raw(), &layer_info, &mut layer) };
        if res != xr::sys::Result::SUCCESS {
            tracing::warn!(?res, "xrCreatePassthroughLayerFB failed");
            unsafe { (fp.destroy_passthrough)(pt) };
            return None;
        }
        Some(Self {
            passthrough: pt,
            layer,
            running: false,
        })
    }

    fn set_active(&mut self, instance: &xr::Instance, active: bool) {
        if self.running == active {
            return;
        }
        let Some(fp) = instance.exts().fb_passthrough.as_ref() else {
            return;
        };
        unsafe {
            if active {
                let _ = (fp.passthrough_start)(self.passthrough);
                let _ = (fp.passthrough_layer_resume)(self.layer);
            } else {
                let _ = (fp.passthrough_layer_pause)(self.layer);
                let _ = (fp.passthrough_pause)(self.passthrough);
            }
        }
        self.running = active;
    }

    fn composition_layer(&self) -> xr::sys::CompositionLayerPassthroughFB {
        xr::sys::CompositionLayerPassthroughFB {
            ty: xr::sys::CompositionLayerPassthroughFB::TYPE,
            next: std::ptr::null(),
            flags: xr::CompositionLayerFlags::BLEND_TEXTURE_SOURCE_ALPHA,
            space: xr::sys::Space::NULL,
            layer_handle: self.layer,
        }
    }

    fn destroy(self, instance: &xr::Instance) {
        if let Some(fp) = instance.exts().fb_passthrough.as_ref() {
            unsafe {
                let _ = (fp.destroy_passthrough_layer)(self.layer);
                let _ = (fp.destroy_passthrough)(self.passthrough);
            }
        }
    }
}

/// Run the full OpenXR + Vulkan session until exit.
pub fn run_xr_session<P, F>(
    platform_info: &P,
    config: XrAppConfig,
    source: &mut F,
    mut pump_platform: impl FnMut() -> bool,
) -> Result<()>
where
    P: xr::PlatformInfo + ?Sized,
    F: FrameSource,
{
    let entry = unsafe { xr::Entry::load(platform_info) }
        .context("loading OpenXR loader (is an OpenXR runtime installed?)")?;
    let available = entry
        .enumerate_extensions()
        .context("xrEnumerateInstanceExtensionProperties")?;

    let mut exts = xr::ExtensionSet::default();
    if available.khr_vulkan_enable2 {
        exts.khr_vulkan_enable2 = true;
    } else if available.khr_vulkan_enable {
        exts.khr_vulkan_enable = true;
    } else {
        return Err(anyhow!(
            "active OpenXR runtime supports neither XR_KHR_vulkan_enable2 nor XR_KHR_vulkan_enable"
        ));
    }

    #[cfg(target_os = "android")]
    {
        if available.khr_android_create_instance {
            exts.khr_android_create_instance = true;
        }
    }

    let has_cylinder = available.khr_composition_layer_cylinder;
    if has_cylinder {
        exts.khr_composition_layer_cylinder = true;
    }
    let has_equirect2 = available.khr_composition_layer_equirect2;
    if has_equirect2 {
        exts.khr_composition_layer_equirect2 = true;
    }
    let has_refresh_rate = available.fb_display_refresh_rate;
    if has_refresh_rate {
        exts.fb_display_refresh_rate = true;
    }
    let has_color_space = available.fb_color_space;
    if has_color_space {
        exts.fb_color_space = true;
    }
    let has_fb_passthrough = available.fb_passthrough;
    if has_fb_passthrough {
        exts.fb_passthrough = true;
    }
    let has_pico_profile = available.bd_controller_interaction;
    if has_pico_profile {
        exts.bd_controller_interaction = true;
    }
    let has_hand_interaction = available.ext_hand_interaction;
    if has_hand_interaction {
        exts.ext_hand_interaction = true;
    }

    let instance = entry
        .create_instance(
            &xr::ApplicationInfo {
                application_name: &config.app_name,
                application_version: 2,
                engine_name: "ImmersiveVR",
                engine_version: 2,
                api_version: xr::Version::new(1, 0, 0),
            },
            &exts,
            &[],
            platform_info,
        )
        .context("xrCreateInstance")?;

    let props = instance.properties()?;
    let runtime_name = props.runtime_name.clone();
    tracing::info!(
        runtime = %runtime_name,
        version = %props.runtime_version,
        cylinder = has_cylinder,
        refresh_rate = has_refresh_rate,
        color_space = has_color_space,
        fb_passthrough = has_fb_passthrough,
        pico_controller = has_pico_profile,
        "OpenXR instance created"
    );

    let system = instance
        .system(xr::FormFactor::HEAD_MOUNTED_DISPLAY)
        .context("no VR headset / OpenXR HMD system found")?;

    let blend_modes =
        instance.enumerate_environment_blend_modes(system, xr::ViewConfigurationType::PRIMARY_STEREO)?;
    let supports_alpha_blend = blend_modes.contains(&xr::EnvironmentBlendMode::ALPHA_BLEND);

    let views_cfg = instance.enumerate_view_configuration_views(
        system,
        xr::ViewConfigurationType::PRIMARY_STEREO,
    )?;
    if views_cfg.len() < 2 {
        return Err(anyhow!("OpenXR runtime reported fewer than 2 stereo views"));
    }
    let proj_w = views_cfg[0].recommended_image_rect_width;
    let proj_h = views_cfg[0].recommended_image_rect_height;
    tracing::info!(proj_w, proj_h, ?blend_modes, "stereo view configuration");

    let vk = VkContext::new(&instance, system)?;
    source.attach(&vk)?;

    let (session, mut frame_wait, mut frame_stream) = unsafe {
        instance
            .create_session::<xr::Vulkan>(system, &vk.session_create_info())
            .context("xrCreateSession")?
    };

    let stage_space = session
        .create_reference_space(xr::ReferenceSpaceType::LOCAL, xr::Posef::IDENTITY)
        .context("create LOCAL reference space")?;
    let view_space = session
        .create_reference_space(xr::ReferenceSpaceType::VIEW, xr::Posef::IDENTITY)
        .context("create VIEW reference space")?;

    let mut fb_passthrough = if has_fb_passthrough {
        FbPassthrough::try_create(&instance, &session)
    } else {
        None
    };

    let supports_passthrough = supports_alpha_blend || fb_passthrough.is_some();

    let mut input = XrInput::new(&instance, &session, has_pico_profile, has_hand_interaction)?;

    // Query supported OpenXR color spaces (XR_FB_color_space) for wide-gamut HDR mode.
    let supported_color_spaces: Vec<xr::ColorSpaceFB> = if has_color_space {
        session.enumerate_color_spaces().unwrap_or_default()
    } else {
        Vec::new()
    };

    // Choose swapchain format (prefer R8G8B8A8_SRGB for SDR/UI; FP16 linear first for HDR layers
    // to avoid 10-bit linear shadow banding, falling back to A2B10G10R10_UNORM_PACK32 -> SDR).
    let supported_formats = session.enumerate_swapchain_formats()?;
    let swapchain_format = [
        vk::Format::R8G8B8A8_SRGB,
        vk::Format::B8G8R8A8_SRGB,
        vk::Format::R8G8B8A8_UNORM,
        vk::Format::B8G8R8A8_UNORM,
    ]
    .into_iter()
    .find(|f| supported_formats.contains(&(f.as_raw() as _)))
    .unwrap_or_else(|| vk::Format::from_raw(supported_formats[0] as _));
    let hdr_layer_formats: Vec<vk::Format> = [
        vk::Format::R16G16B16A16_SFLOAT,
        vk::Format::A2B10G10R10_UNORM_PACK32,
    ]
    .into_iter()
    .filter(|f| supported_formats.contains(&(f.as_raw() as _)))
    .collect();
    let hdr_layer_format = hdr_layer_formats.first().copied().unwrap_or(swapchain_format);
    tracing::info!(
        ?swapchain_format,
        ?hdr_layer_format,
        ?hdr_layer_formats,
        ?supported_formats,
        ?supported_color_spaces,
        "OpenXR swapchain & color space capabilities"
    );

    let pipelines = RenderPipelines::new(&vk, swapchain_format)?;
    let mut proj_swapchains = [
        SwapchainEye::create_projection(&vk, &session, pipelines.render_pass, proj_w, proj_h, swapchain_format)?,
        SwapchainEye::create_projection(&vk, &session, pipelines.render_pass, proj_w, proj_h, swapchain_format)?,
    ];
    // Lightweight half-res overlay swapchains used only for controller laser rays when both
    // the screen and UI panel are already in crisp native OpenXR compositor layers (4x less GPU bandwidth).
    let overlay_w = (proj_w / 2).max(512);
    let overlay_h = (proj_h / 2).max(512);
    let mut ray_overlay_swapchains = match (
        SwapchainEye::create_projection(&vk, &session, pipelines.render_pass, overlay_w, overlay_h, swapchain_format),
        SwapchainEye::create_projection(&vk, &session, pipelines.render_pass, overlay_w, overlay_h, swapchain_format),
    ) {
        (Ok(l), Ok(r)) => Some([l, r]),
        _ => None,
    };

    let panel_gpu = PanelGpu::new(&vk, pipelines.sampler_layout)?;
    // Dedicated OpenXR Quad swapchain for crisp single-sampled UI panel text in layer mode.
    // Uses COLOR_ATTACHMENT | SAMPLED (no TRANSFER_DST) so PICO/Quest runtimes always accept it.
    let mut panel_layer_sc = SwapchainEye::create_layer(
        &vk,
        &session,
        Some(pipelines.render_pass),
        PANEL_WIDTH,
        PANEL_HEIGHT,
        swapchain_format,
        false,
    )
    .ok();
    let mut panel_layer_uploaded = false;

    // Optional Equirect2 dim layer for dimming passthrough background beneath screen layers.
    let mut dim_layer_gpu = if has_equirect2 && supports_passthrough {
        DimLayerGpu::new(&vk, &session, pipelines.render_pass, swapchain_format).ok()
    } else {
        None
    };

    // Dynamic vertex buffers for the curved screen mesh and controller laser rays.
    let max_screen_verts = (crate::screen::SCREEN_COLUMNS + 1) * 2;
    let screen_vb_size = (max_screen_verts * std::mem::size_of::<TexturedVertex>()) as vk::DeviceSize;
    let (screen_vb, screen_vb_mem) = vk.create_buffer(
        screen_vb_size,
        vk::BufferUsageFlags::VERTEX_BUFFER,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )?;

    let ray_vb_size = (4 * 3 * std::mem::size_of::<f32>()) as vk::DeviceSize;
    let (ray_vb0, ray_vb_mem0) = vk.create_buffer(
        ray_vb_size,
        vk::BufferUsageFlags::VERTEX_BUFFER,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )?;
    let (ray_vb1, ray_vb_mem1) = vk.create_buffer(
        ray_vb_size,
        vk::BufferUsageFlags::VERTEX_BUFFER,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )?;
    let ray_vbs = [ray_vb0, ray_vb1];
    let ray_vb_mems = [ray_vb_mem0, ray_vb_mem1];

    // Double-buffered command buffers & fences so CPU, GPU, and OpenXR compositor overlap
    // without blocking in vkWaitForFences before xrEndFrame.
    let cmds = [vk.alloc_command_buffer()?, vk.alloc_command_buffer()?];
    let fences = [
        unsafe {
            vk.device.create_fence(
                &vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED),
                None,
            )
        }?,
        unsafe {
            vk.device.create_fence(
                &vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED),
                None,
            )
        }?,
    ];
    let mut frame_slot: usize = 0;
    let mut slot_copied_frame = [false, false];

    // Load settings
    let mut settings = config
        .initial_settings
        .unwrap_or_else(|| XrSettings::load(&config.settings_path));
    settings.clamp_all();
    // SteamVR composites Quad/Cylinder layers as overlays ON TOP of Projection layers regardless
    // of xrEndFrame submission order, which would hide projection-rendered controller laser rays
    // behind the UI panel and screen. Use single-pass Projection Mesh on SteamVR (where the
    // recommended projection resolution is already 4K-5.6K per eye) so screen -> panel -> rays
    // always render in strict back-to-front order.
    let is_steamvr = runtime_name.to_ascii_lowercase().contains("steamvr");
    let supports_layers = has_cylinder && !is_steamvr;
    if !supports_layers {
        settings.use_layers = false;
    }
    let server_settings_key = |s: &XrSettings, eff_fps: u32| {
        (
            s.divergence.to_bits(),
            s.convergence.to_bits(),
            s.resolution,
            eff_fps,
            s.codec,
            s.bitrate_mbps,
            s.mute_pc,
            s.hdr,
            s.hdr_max_nits.to_bits(),
            s.hdr_min_nits.to_bits(),
        )
    };
    let initial_eff_fps = settings.effective_fps(None);
    let mut last_sent_server_settings = server_settings_key(&settings, initial_eff_fps);
    let mut settings_save_pending = false;
    let mut last_settings_dirty_at = Instant::now();
    let mut last_server_send_at = Instant::now();
    source.on_local_hdr_changed(settings.hdr_min_nits, settings.hdr_max_nits);
    source.on_settings_changed(&settings, initial_eff_fps);

    let caps = PanelCapabilities {
        is_remote_stream: config.is_remote_stream,
        supports_passthrough,
        supports_layers,
        supports_hdr_output: config.is_remote_stream,
    };

    let initial_ip = settings
        .server_url
        .trim_start_matches("wss://")
        .trim_start_matches("ws://")
        .trim_end_matches("/ws")
        .to_string();
    let mut panel = Panel::new(initial_ip);
    if config.is_remote_stream && settings.server_url.is_empty() {
        panel.show_server_page = true;
    }

    let mut anchor = ScreenAnchor::default();
    let mut screen_mesh_key: Option<ScreenMeshKey> = None;
    let mut screen_vert_count: u32 = 0;

    // Lazy stereo eye targets: either compositor layer swapchains OR projection eye textures.
    let mut layer_swapchains: Option<[SwapchainEye; 2]> = None;
    let mut layer_has_content = false;
    let mut eye_textures: Option<[EyeTexture; 2]> = None;
    let mut last_uploaded_frame: u64 = 0;
    let mut last_layer_mode = settings.use_layers;
    let mut current_eye_size: (u32, u32) = (0, 0);
    let mut current_hdr_swapchain: bool = false;
    let mut active_color_space: Option<xr::ColorSpaceFB> = None;
    let mut active_target_gamut: u32 = 0; // 0 = Rec.709, 1 = BT.2020, 2 = Display P3

    let mut session_running = false;
    let mut session_state = xr::SessionState::UNKNOWN;
    let mut exit_requested = false;
    let mut event_storage = xr::EventDataBuffer::new();

    let mut refresh_configured = false;
    let mut last_requested_fps_setting: Option<u32> = None;
    let mut active_refresh_hz: Option<f32> = None;
    let mut fps_frames: u32 = 0;
    let mut fps_since = Instant::now();
    let mut render_fps: f32 = 0.0;
    let mut last_panel_status = PanelStatus::default();
    let mut last_status_tick = Instant::now();
    let mut panel_uploaded = false;
    let mut active_drag: Option<ScreenDrag> = None;
    let mut last_frame_instant = Instant::now();

    while !exit_requested && !config.stop.load(Ordering::Acquire) {
        if !pump_platform() {
            break;
        }

        // 1. Poll OpenXR events
        while let Some(event) = instance.poll_event(&mut event_storage)? {
            match event {
                xr::Event::SessionStateChanged(e) => {
                    session_state = e.state();
                    tracing::info!(?session_state, "OpenXR session state");
                    match session_state {
                        xr::SessionState::READY => {
                            session.begin(xr::ViewConfigurationType::PRIMARY_STEREO)?;
                            session_running = true;
                            refresh_configured = false;
                            if has_refresh_rate {
                                active_refresh_hz = session.get_display_refresh_rate().ok().or(active_refresh_hz);
                            }
                        }
                        xr::SessionState::SYNCHRONIZED => {
                            if settings_save_pending {
                                settings.save(&config.settings_path);
                                settings_save_pending = false;
                            }
                        }
                        xr::SessionState::STOPPING => {
                            if settings_save_pending {
                                settings.save(&config.settings_path);
                                settings_save_pending = false;
                            }
                            if session_running {
                                // Wait for any in-flight GPU frames and release their AImages/buffers
                                // so MediaCodec's AImageReader doesn't stay pinned while paused.
                                for s in 0..2 {
                                    if slot_copied_frame[s] {
                                        unsafe {
                                            let _ = vk.device.wait_for_fences(&[fences[s]], true, u64::MAX);
                                        }
                                        source.after_gpu_submit(&vk);
                                        slot_copied_frame[s] = false;
                                    }
                                }
                                session.end()?;
                                session_running = false;
                            }
                        }
                        xr::SessionState::EXITING | xr::SessionState::LOSS_PENDING => {
                            exit_requested = true;
                        }
                        xr::SessionState::FOCUSED => {
                            // If headset was taken off and put back on, recenter once if never anchored
                            if !anchor.set {
                                panel.placed = false;
                            }
                        }
                        _ => {}
                    }
                }
                xr::Event::InstanceLossPending(_) => {
                    exit_requested = true;
                }
                xr::Event::DisplayRefreshRateChangedFB(e) => {
                    active_refresh_hz = Some(e.to_display_refresh_rate());
                    panel.dirty = true;
                }
                xr::Event::ReferenceSpaceChangePending(_) => {
                    anchor.set = false;
                    panel.placed = false;
                }
                _ => {}
            }
        }

        if !session_running {
            std::thread::sleep(std::time::Duration::from_millis(16));
            continue;
        }

        // 2. Wait & begin XR frame
        let frame_state = frame_wait.wait()?;
        frame_stream.begin()?;

        // Sync headset display refresh rate with the user's Capture FPS choice:
        // - fps == 0 (Auto / default): keep the headset's current refresh rate and capture at it.
        // - fps > 0 (30/60/120/144/240): request an exact match / integer multiple on the HMD.
        let info = source.poll();
        if has_refresh_rate
            && (!refresh_configured || last_requested_fps_setting != Some(settings.fps))
        {
            refresh_configured = true;
            last_requested_fps_setting = Some(settings.fps);
            if settings.fps == 0 {
                active_refresh_hz = session
                    .get_display_refresh_rate()
                    .ok()
                    .or(active_refresh_hz);
                tracing::info!(
                    hz = ?active_refresh_hz,
                    "Capture FPS = Auto: following headset current display refresh rate"
                );
            } else if let Ok(rates) = session.enumerate_display_refresh_rates() {
                let target = settings.fps.max(30);
                let chosen = rates
                    .iter()
                    .copied()
                    .find(|&r| r.round() as u32 == target)
                    .or_else(|| {
                        rates
                            .iter()
                            .copied()
                            .filter(|&r| (r.round() as u32) % target == 0)
                            .min_by(|a, b| a.total_cmp(b))
                    })
                    .or_else(|| rates.iter().copied().max_by(|a, b| a.total_cmp(b)));
                if let Some(hz) = chosen {
                    tracing::info!(target_fps = target, hz, ?rates, "requesting OpenXR display refresh rate");
                    let _ = session.request_display_refresh_rate(hz);
                    active_refresh_hz = Some(hz);
                }
            }
            if active_refresh_hz.is_none() {
                active_refresh_hz = session.get_display_refresh_rate().ok();
            }
            panel.dirty = true;
        }
        // Keep server/pipeline FPS synced whenever headset refresh rate becomes known or changes.
        let eff_fps_now = settings.effective_fps(active_refresh_hz);
        let srv_key_now = server_settings_key(&settings, eff_fps_now);
        if srv_key_now != last_sent_server_settings
            && last_server_send_at.elapsed().as_millis() >= 60
        {
            last_sent_server_settings = srv_key_now;
            last_server_send_at = Instant::now();
            source.on_settings_changed(&settings, eff_fps_now);
        }

        // Update passthrough active state
        if let Some(pt) = fb_passthrough.as_mut() {
            pt.set_active(&instance, settings.passthrough);
        }

        if !frame_state.should_render {
            // Release any completed in-flight decoded images while hidden/paused so
            // AImageReader slots don't stay locked while the XR thread isn't blitting.
            for s in 0..2 {
                if slot_copied_frame[s] {
                    if unsafe { vk.device.get_fence_status(fences[s]) }.unwrap_or(false) {
                        source.after_gpu_submit(&vk);
                        slot_copied_frame[s] = false;
                    }
                }
            }
            let env_blend = select_blend_mode(
                settings.passthrough,
                supports_alpha_blend,
                fb_passthrough.is_some(),
            );
            frame_stream.end(frame_state.predicted_display_time, env_blend, &[])?;
            continue;
        }

        fps_frames += 1;
        let fps_elapsed = fps_since.elapsed().as_secs_f32();
        if fps_elapsed >= 1.0 {
            render_fps = fps_frames as f32 / fps_elapsed;
            fps_frames = 0;
            fps_since = Instant::now();
        }

        // 3. Locate eyes & head
        let (_view_flags, views) = session.locate_views(
            xr::ViewConfigurationType::PRIMARY_STEREO,
            frame_state.predicted_display_time,
            &stage_space,
        )?;
        let head_pose = view_space
            .locate(&stage_space, frame_state.predicted_display_time)
            .ok()
            .filter(|l| {
                l.location_flags
                    .contains(xr::SpaceLocationFlags::POSITION_VALID | xr::SpaceLocationFlags::ORIENTATION_VALID)
            })
            .map(|l| l.pose)
            .unwrap_or_else(|| views[0].pose);
        let viewer_pos = xr_vec3(head_pose.position);
        let viewer_yaw = yaw_of(head_pose.orientation);

        if !anchor.set {
            anchor = ScreenAnchor {
                position: viewer_pos,
                yaw: viewer_yaw,
                set: true,
            };
        }
        if !panel.placed {
            panel.place_in_front(viewer_pos, viewer_yaw);
        }

        // 4. Poll controller input & handle panel interactions
        let input_frame = if session_state == xr::SessionState::FOCUSED {
            input.sync_and_poll(&session, &stage_space, frame_state.predicted_display_time)
        } else {
            Default::default()
        };

        if input_frame.recenter {
            anchor = ScreenAnchor {
                position: viewer_pos,
                yaw: viewer_yaw,
                set: true,
            };
            panel.place_in_front(viewer_pos, viewer_yaw);
        }

        if input_frame.toggle_panel {
            panel.visible = !panel.visible;
            if panel.visible {
                panel.place_in_front(viewer_pos, viewer_yaw);
            }
            panel.dirty = true;
        }

        let frame_dt = last_frame_instant.elapsed().as_secs_f32().clamp(0.001, 0.1);
        last_frame_instant = Instant::now();

        let ray_pairs: Vec<(Vec3, Vec3)> = input_frame
            .rays
            .iter()
            .map(|r| (r.origin, r.direction))
            .collect();
        let ray_lengths = panel.update_hover(&ray_pairs);

        let mut settings_dirty = false;
        let mut discrete_setting_changed = false;
        let mut slider_dragging = false;
        let mut bitrate_slider_dragging = false;

        // Handle long-press Grip screen drag (yaw + height from controller aim, distance/width from thumbstick)
        let dragging_ray = input_frame
            .rays
            .iter()
            .find(|r| r.grip_dragging)
            .copied();
        if let Some(ray) = dragging_ray {
            let (ray_yaw, ray_pitch) = dir_yaw_pitch(ray.direction);
            let drag = match active_drag {
                Some(d) if d.hand == ray.hand => d,
                _ => {
                    let d = ScreenDrag {
                        hand: ray.hand,
                        start_ray_yaw: ray_yaw,
                        start_ray_pitch: ray_pitch,
                        start_anchor_yaw: anchor.yaw,
                        start_height: settings.height,
                    };
                    active_drag = Some(d);
                    d
                }
            };
            let mut dyaw = ray_yaw - drag.start_ray_yaw;
            while dyaw > std::f32::consts::PI {
                dyaw -= std::f32::consts::TAU;
            }
            while dyaw < -std::f32::consts::PI {
                dyaw += std::f32::consts::TAU;
            }
            anchor.yaw = drag.start_anchor_yaw + dyaw;
            let dpitch = ray_pitch - drag.start_ray_pitch;
            let new_h = (drag.start_height + dpitch * settings.distance).clamp(-1.5, 1.5);
            if (new_h - settings.height).abs() > 1e-3 {
                settings.height = new_h;
                settings_dirty = true;
            }
            // Thumbstick Y pushes/pulls distance, X widens/narrows screen while dragging
            if ray.thumbstick[1].abs() > 0.15 {
                settings.distance =
                    (settings.distance + ray.thumbstick[1] * 1.8 * frame_dt).clamp(0.75, 8.0);
                settings_dirty = true;
            }
            if ray.thumbstick[0].abs() > 0.15 {
                settings.width =
                    (settings.width + ray.thumbstick[0] * 1.6 * frame_dt).clamp(0.6, 8.0);
                settings_dirty = true;
            }
        } else if active_drag.is_some() {
            active_drag = None;
            settings.clamp_all();
            settings.save(&config.settings_path);
            panel.dirty = true;
        }

        for ray in &input_frame.rays {
            if active_drag.is_some() {
                continue;
            }
            if !ray.trigger_pressed && !(ray.trigger_held && panel.visible) {
                continue;
            }
            if !panel.visible {
                if ray.trigger_pressed {
                    panel.visible = true;
                    panel.place_in_front(viewer_pos, viewer_yaw);
                    panel.dirty = true;
                }
                continue;
            }
            if let Some(hit) = panel.hit_ray(ray.origin, ray.direction) {
                if let Some((_id, action)) = panel.hit_action(hit) {
                    let is_slider = matches!(
                        action,
                        PanelAction::SlideBitrate(_)
                            | PanelAction::SlideBackground(_)
                            | PanelAction::SlideHdrMax(_)
                            | PanelAction::SlideHdrMin(_)
                    );
                    if !ray.trigger_pressed && !is_slider {
                        continue;
                    }
                    if is_slider {
                        slider_dragging = true;
                        if matches!(action, PanelAction::SlideBitrate(_)) {
                            bitrate_slider_dragging = true;
                        }
                    } else {
                        tracing::info!(?action, "panel action");
                    }
                    match action {
                        PanelAction::Recenter => {
                            anchor = ScreenAnchor {
                                position: viewer_pos,
                                yaw: viewer_yaw,
                                set: true,
                            };
                            panel.place_in_front(viewer_pos, viewer_yaw);
                        }
                        PanelAction::Hide => {
                            panel.visible = false;
                        }
                        PanelAction::Exit => {
                            exit_requested = true;
                        }
                        PanelAction::ToggleServerPage => {
                            panel.show_server_page = !panel.show_server_page;
                        }
                        PanelAction::ConnectServer(url) => {
                            settings.server_url = url.clone();
                            settings_dirty = true;
                            discrete_setting_changed = true;
                            source.on_connect_server(&url);
                        }
                        PanelAction::KeypadChar(ch) => {
                            if panel.ip_input.len() < 48 {
                                panel.ip_input.push(ch);
                            }
                        }
                        PanelAction::KeypadBackspace => {
                            panel.ip_input.pop();
                        }
                        PanelAction::KeypadClear => {
                            panel.ip_input.clear();
                        }
                        PanelAction::KeypadConnect => {
                            if let Some(url) = normalize_server_url(&panel.ip_input) {
                                settings.server_url = url.clone();
                                settings_dirty = true;
                                discrete_setting_changed = true;
                                source.on_connect_server(&url);
                            }
                        }
                        other => {
                            if apply_settings_action(&mut settings, &other) {
                                settings_dirty = true;
                                if !is_slider {
                                    discrete_setting_changed = true;
                                }
                            }
                        }
                    }
                    panel.dirty = true;
                }
            }
        }

        if settings_dirty {
            settings.clamp_all();
            source.on_local_hdr_changed(settings.hdr_min_nits, settings.hdr_max_nits);
            if discrete_setting_changed {
                settings.save(&config.settings_path);
                settings_save_pending = false;
            } else {
                settings_save_pending = true;
                last_settings_dirty_at = Instant::now();
            }
            panel.dirty = true;
        } else if settings_save_pending
            && active_drag.is_none()
            && last_settings_dirty_at.elapsed().as_millis() >= 250
        {
            settings.save(&config.settings_path);
            settings_save_pending = false;
        }

        // Push server settings updates. While dragging the bitrate slider, defer sending until
        // trigger release so NVENC only restarts once at the final chosen bitrate.
        let eff_fps = settings.effective_fps(active_refresh_hz);
        let srv_key = server_settings_key(&settings, eff_fps);
        if srv_key != last_sent_server_settings
            && !bitrate_slider_dragging
            && (!slider_dragging || last_server_send_at.elapsed().as_millis() >= 60)
        {
            last_sent_server_settings = srv_key;
            last_server_send_at = Instant::now();
            source.on_settings_changed(&settings, eff_fps);
        }

        // 5. Decide whether to display screen via compositor layer or curved projection mesh.
        // If passthrough dimming is requested (<100%) on a runtime without Equirect2 layers,
        // fall back to projection mesh so the dimming slider works smoothly everywhere.
        let need_dim = settings.passthrough && settings.background < 0.995;
        let can_dim_in_layer = !need_dim || dim_layer_gpu.is_some();
        let use_layer_now = supports_layers && settings.use_layers && can_dim_in_layer;
        if use_layer_now != last_layer_mode {
            last_layer_mode = use_layer_now;
            // Force a fresh upload into the newly selected target on the next frame
            last_uploaded_frame = 0;
            layer_has_content = false;
        }

        // Switch OpenXR XR_FB_color_space (BT.2020 / P3 wide gamut in HDR, Rec.709 in SDR).
        if has_color_space {
            let (desired_cs, desired_gamut) = if info.status.hdr_active {
                if supported_color_spaces.contains(&xr::ColorSpaceFB::REC2020) {
                    (Some(xr::ColorSpaceFB::REC2020), 1u32)
                } else if supported_color_spaces.contains(&xr::ColorSpaceFB::P3) {
                    (Some(xr::ColorSpaceFB::P3), 2u32)
                } else {
                    (None, 0u32)
                }
            } else if supported_color_spaces.contains(&xr::ColorSpaceFB::REC709) {
                (Some(xr::ColorSpaceFB::REC709), 0u32)
            } else {
                (None, 0u32)
            };
            if desired_cs != active_color_space {
                if let Some(cs) = desired_cs {
                    match session.set_color_space(cs) {
                        Ok(()) => {
                            tracing::info!(?cs, hdr = info.status.hdr_active, "switched OpenXR color space");
                            active_color_space = Some(cs);
                            active_target_gamut = desired_gamut;
                        }
                        Err(e) => {
                            tracing::warn!(?cs, %e, "xrSetColorSpaceFB failed");
                            active_color_space = desired_cs;
                            active_target_gamut = 0;
                        }
                    }
                } else {
                    active_color_space = None;
                    active_target_gamut = 0;
                }
            }
        }

        // Recreate screen targets if source eye resolution or HDR swapchain mode changed
        let want_hdr_sc = info.status.hdr_active && hdr_layer_format != swapchain_format;
        if info.width > 0
            && info.height > 0
            && ((info.width, info.height) != current_eye_size || want_hdr_sc != current_hdr_swapchain)
        {
            unsafe { vk.device.device_wait_idle()? };
            if let Some(mut old) = layer_swapchains.take() {
                old[0].destroy(&vk.device);
                old[1].destroy(&vk.device);
            }
            if let Some(old) = eye_textures.take() {
                old[0].destroy(&vk);
                old[1].destroy(&vk);
            }
            current_eye_size = (info.width, info.height);
            current_hdr_swapchain = want_hdr_sc;
            last_uploaded_frame = 0;
            layer_has_content = false;
        }

        if current_eye_size.0 > 0 && current_eye_size.1 > 0 {
            if use_layer_now && layer_swapchains.is_none() {
                let (w, h) = current_eye_size;
                let want_xfer = !config.is_remote_stream;
                let mut candidates: Vec<vk::Format> = Vec::with_capacity(3);
                if current_hdr_swapchain {
                    candidates.extend_from_slice(&hdr_layer_formats);
                }
                if !candidates.contains(&swapchain_format) {
                    candidates.push(swapchain_format);
                }
                let mut last_err = None;
                for layer_fmt in candidates {
                    match (
                        SwapchainEye::create_layer(&vk, &session, None, w, h, layer_fmt, want_xfer),
                        SwapchainEye::create_layer(&vk, &session, None, w, h, layer_fmt, want_xfer),
                    ) {
                        (Ok(l), Ok(r)) => {
                            layer_swapchains = Some([l, r]);
                            tracing::info!(w, h, ?layer_fmt, "created stereo compositor layer swapchains");
                            last_err = None;
                            break;
                        }
                        (Err(e), _) | (_, Err(e)) => {
                            tracing::warn!(%e, ?layer_fmt, "compositor layer swapchain creation failed; trying fallback format");
                            last_err = Some((layer_fmt, e));
                        }
                    }
                }
                if let Some((layer_fmt, e)) = last_err {
                    tracing::warn!(%e, ?layer_fmt, "all compositor layer formats failed; falling back to projection mesh");
                    settings.use_layers = false;
                }
            }
            if (!use_layer_now || layer_swapchains.is_none()) && eye_textures.is_none() {
                let (w, h) = current_eye_size;
                // Projection mesh shader samples linearly; use R8G8B8A8_SRGB so hardware linearizes on sample.
                eye_textures = Some([
                    EyeTexture::new(&vk, pipelines.sampler_layout, w, h, swapchain_format)?,
                    EyeTexture::new(&vk, pipelines.sampler_layout, w, h, swapchain_format)?,
                ]);
                tracing::info!(w, h, "created stereo mipmapped eye textures");
            }
        }

        // Update screen curved mesh vertices if geometry or aspect changed
        let aspect = if current_eye_size.0 > 0 && current_eye_size.1 > 0 {
            current_eye_size.0 as f32 / current_eye_size.1 as f32
        } else {
            16.0 / 9.0
        };
        let desired_key = ScreenMeshKey::from_settings(&settings, aspect);
        if screen_mesh_key != Some(desired_key) {
            let verts = build_screen_vertices(&settings, aspect);
            screen_vert_count = verts.len() as u32;
            unsafe {
                let ptr = vk
                    .device
                    .map_memory(screen_vb_mem, 0, screen_vb_size, vk::MemoryMapFlags::empty())?
                    .cast::<TexturedVertex>();
                std::ptr::copy_nonoverlapping(verts.as_ptr(), ptr, verts.len());
                vk.device.unmap_memory(screen_vb_mem);
            }
            screen_mesh_key = Some(desired_key);
        }

        // Refresh panel diagnostics ~1x per second (only when panel is visible!)
        let mut panel_redrawn = false;
        if panel.visible {
            let mut status = info.status;
            status.hmd_refresh_hz = active_refresh_hz.map(|h| h.round() as u32);
            let hz_str = active_refresh_hz
                .map(|h| format!("{h:.0} Hz"))
                .unwrap_or_else(|| "? Hz".into());
            let mode_str = if use_layer_now && layer_swapchains.is_some() {
                "Layer"
            } else {
                "Mesh"
            };
            let base_diag = format!(
                "{runtime_name} · {hz_str} · XR {render_fps:.0} fps · {mode_str} · {proj_w}×{proj_h}"
            );
            status.diagnostics = if status.diagnostics.is_empty() {
                base_diag
            } else {
                format!("{base_diag} · {}", status.diagnostics)
            };
            if status != last_panel_status && last_status_tick.elapsed().as_millis() >= 1000 {
                last_panel_status = status.clone();
                last_status_tick = Instant::now();
                panel.dirty = true;
            }
            if panel.dirty {
                panel.redraw(&settings, &caps, &status);
                panel_redrawn = true;
            }
        }

        // 6. Wait only for THIS slot's fence (submitted 2 frames ago -> normally 0 ms wait)
        // and release any AImage/staging resource from that completed slot.
        let slot = frame_slot;
        frame_slot = (frame_slot + 1) & 1;
        let cmd = cmds[slot];
        let fence = fences[slot];
        let ray_vb = ray_vbs[slot];
        let ray_vb_mem = ray_vb_mems[slot];
        unsafe {
            vk.device.wait_for_fences(&[fence], true, u64::MAX)?;
            vk.device.reset_fences(&[fence])?;
        }
        if slot_copied_frame[slot] {
            source.after_gpu_submit(&vk);
            slot_copied_frame[slot] = false;
        }

        unsafe {
            vk.device
                .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())?;
            vk.device.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
        }

        // Upload panel texture / dedicated Quad layer swapchain only when panel is visible & dirty
        let use_panel_quad = use_layer_now && panel_layer_sc.is_some();
        let mut acquired_panel_sc = false;
        let panel_needs_upload = panel.visible
            && (!panel_uploaded || panel_redrawn || (use_panel_quad && !panel_layer_uploaded));
        if panel_needs_upload {
            panel_gpu.record_upload(&vk, cmd, &panel.rgba)?;
            panel_uploaded = true;
            if use_panel_quad {
                if let Some(psc) = panel_layer_sc.as_mut() {
                    let idx = psc.handle.acquire_image()? as usize;
                    psc.handle.wait_image(xr::Duration::INFINITE)?;
                    acquired_panel_sc = true;
                    // Draw panel quad fullscreen into the panel layer swapchain via render pass
                    // (uses COLOR_ATTACHMENT, compatible with all OpenXR runtimes incl. PICO).
                    let clear_values = [vk::ClearValue {
                        color: vk::ClearColorValue {
                            float32: [0.0, 0.0, 0.0, 0.0],
                        },
                    }];
                    let rp_begin = vk::RenderPassBeginInfo::default()
                        .render_pass(pipelines.render_pass)
                        .framebuffer(psc.framebuffers[idx])
                        .render_area(vk::Rect2D {
                            offset: vk::Offset2D { x: 0, y: 0 },
                            extent: vk::Extent2D {
                                width: PANEL_WIDTH,
                                height: PANEL_HEIGHT,
                            },
                        })
                        .clear_values(&clear_values);
                    let vp = vk::Viewport {
                        x: 0.0,
                        y: 0.0,
                        width: PANEL_WIDTH as f32,
                        height: PANEL_HEIGHT as f32,
                        min_depth: 0.0,
                        max_depth: 1.0,
                    };
                    let sc = vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D {
                            width: PANEL_WIDTH,
                            height: PANEL_HEIGHT,
                        },
                    };
                    // Vulkan NDC is Y-down, whereas panel_gpu.quad_buf has +Y up; flip Y so top stays top.
                    let flip_y = Mat4::from_scale(Vec3::new(1.0, -1.0, 1.0));
                    let pc = PanelPushConstants {
                        mvp: flip_y.to_cols_array_2d(),
                    };
                    unsafe {
                        vk.device.cmd_begin_render_pass(
                            cmd,
                            &rp_begin,
                            vk::SubpassContents::INLINE,
                        );
                        vk.device.cmd_set_viewport(cmd, 0, &[vp]);
                        vk.device.cmd_set_scissor(cmd, 0, &[sc]);
                        vk.device.cmd_bind_pipeline(
                            cmd,
                            vk::PipelineBindPoint::GRAPHICS,
                            pipelines.panel_pipeline,
                        );
                        vk.device.cmd_bind_descriptor_sets(
                            cmd,
                            vk::PipelineBindPoint::GRAPHICS,
                            pipelines.panel_layout,
                            0,
                            &[panel_gpu.descriptor],
                            &[],
                        );
                        vk.device.cmd_push_constants(
                            cmd,
                            pipelines.panel_layout,
                            vk::ShaderStageFlags::VERTEX,
                            0,
                            as_bytes(&pc),
                        );
                        vk.device.cmd_bind_vertex_buffers(
                            cmd,
                            0,
                            &[panel_gpu.quad_buf],
                            &[0],
                        );
                        vk.device.cmd_draw(cmd, 4, 1, 0, 0);
                        vk.device.cmd_end_render_pass(cmd);
                    }
                    panel_layer_uploaded = true;
                }
            }
        }

        // Update Equirect2 dim layer only when passthrough background opacity changes
        let mut acquired_dim_sc = false;
        let show_dim_layer = use_layer_now && need_dim && dim_layer_gpu.is_some();
        if show_dim_layer {
            if let Some(dim) = dim_layer_gpu.as_mut() {
                let alpha = ((1.0 - settings.background).clamp(0.0, 1.0) * 255.0).round() as u8;
                acquired_dim_sc = dim.record_fill_if_needed(&vk, cmd, pipelines.render_pass, alpha)?;
            }
        }

        // Upload new desktop/video frame if frame counter advanced
        let mut acquired_layer_swapchains = false;
        let mut copied_new_frame = false;
        let need_frame_upload = info.frame > 0 && info.frame != last_uploaded_frame;
        if need_frame_upload {
            if use_layer_now {
                if let Some(sc) = layer_swapchains.as_mut() {
                    let idx_l = sc[0].handle.acquire_image()? as usize;
                    let idx_r = sc[1].handle.acquire_image()? as usize;
                    sc[0].handle.wait_image(xr::Duration::INFINITE)?;
                    sc[1].handle.wait_image(xr::Duration::INFINITE)?;
                    acquired_layer_swapchains = true;
                    let target_l = EyeTarget {
                        image: sc[0].images[idx_l],
                        view: sc[0].views[idx_l],
                        width: sc[0].width,
                        height: sc[0].height,
                        format: sc[0].format,
                        mip_levels: 1,
                        target_gamut: active_target_gamut,
                    };
                    let target_r = EyeTarget {
                        image: sc[1].images[idx_r],
                        view: sc[1].views[idx_r],
                        width: sc[1].width,
                        height: sc[1].height,
                        format: sc[1].format,
                        mip_levels: 1,
                        target_gamut: active_target_gamut,
                    };
                    if let Some(layout) = source.record_copy_eyes(&vk, cmd, target_l, target_r)? {
                        vk.transition_image_layout(
                            cmd,
                            target_l.image,
                            layout,
                            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                            0,
                            1,
                        );
                        vk.transition_image_layout(
                            cmd,
                            target_r.image,
                            layout,
                            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                            0,
                            1,
                        );
                        last_uploaded_frame = info.frame;
                        layer_has_content = true;
                        copied_new_frame = true;
                    }
                }
            } else if let Some(eyes) = eye_textures.as_ref() {
                if let Some(layout) = source.record_copy_eyes(
                    &vk,
                    cmd,
                    eyes[0].target(active_target_gamut),
                    eyes[1].target(active_target_gamut),
                )? {
                    vk.generate_mipmaps(
                        cmd,
                        eyes[0].image,
                        eyes[0].width,
                        eyes[0].height,
                        eyes[0].mip_levels,
                        layout,
                    );
                    vk.generate_mipmaps(
                        cmd,
                        eyes[1].image,
                        eyes[1].width,
                        eyes[1].height,
                        eyes[1].mip_levels,
                        layout,
                    );
                    last_uploaded_frame = info.frame;
                    copied_new_frame = true;
                }
            }
        }

        // Update controller ray vertex buffer
        let ray_count = input_frame.rays.len().min(2);
        if ray_count > 0 {
            let mut ray_data = [[0.0f32; 3]; 4];
            for i in 0..ray_count {
                let r = input_frame.rays[i];
                let len = ray_lengths.get(i).copied().unwrap_or(2.5);
                let end = r.origin + r.direction * len;
                ray_data[i * 2] = r.origin.to_array();
                ray_data[i * 2 + 1] = end.to_array();
            }
            unsafe {
                let ptr = vk
                    .device
                    .map_memory(ray_vb_mem, 0, ray_vb_size, vk::MemoryMapFlags::empty())?
                    .cast::<[f32; 3]>();
                std::ptr::copy_nonoverlapping(ray_data.as_ptr(), ptr, ray_count * 2);
                vk.device.unmap_memory(ray_vb_mem);
            }
        }

        // 7. Decide whether we need to render a projection layer at all this frame.
        // In Layer mode with panel hidden (or in Quad layer) and no active laser rays,
        // skip the projection swapchain completely (0 GPU rendering overhead!).
        let screen_in_layer = use_layer_now && layer_swapchains.is_some() && layer_has_content;
        let panel_in_layer = panel.visible && use_panel_quad && panel_layer_uploaded;
        let has_under_layer = screen_in_layer || panel_in_layer || show_dim_layer;
        let need_panel_in_proj = panel.visible && !panel_in_layer;
        let need_screen_in_proj = !screen_in_layer;
        let need_rays_in_proj = ray_count > 0 && (panel.visible || active_drag.is_some());
        let need_proj_layer = need_screen_in_proj || need_panel_in_proj || need_rays_in_proj;
        let use_ray_overlay =
            need_proj_layer && !need_screen_in_proj && !need_panel_in_proj && ray_overlay_swapchains.is_some();

        let clear_color = if has_under_layer {
            // Transparent overlay on top of compositor layers (screen / panel quad / dim layer)
            [0.0, 0.0, 0.0, 0.0]
        } else if settings.passthrough {
            [0.0, 0.0, 0.0, 1.0 - settings.background]
        } else {
            [0.015, 0.015, 0.02, 1.0]
        };

        let screen_model = anchor.model_matrix();
        let panel_model = panel.model_matrix();

        if need_proj_layer {
            let active_proj = if use_ray_overlay {
                ray_overlay_swapchains.as_mut().unwrap()
            } else {
                &mut proj_swapchains
            };
            for eye_idx in 0..2 {
                let sc = &mut active_proj[eye_idx];
                let img_idx = sc.handle.acquire_image()? as usize;
                sc.handle.wait_image(xr::Duration::INFINITE)?;

                let clear_values = [vk::ClearValue {
                    color: vk::ClearColorValue {
                        float32: clear_color,
                    },
                }];
                let rp_begin = vk::RenderPassBeginInfo::default()
                    .render_pass(pipelines.render_pass)
                    .framebuffer(sc.framebuffers[img_idx])
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D {
                            width: sc.width,
                            height: sc.height,
                        },
                    })
                    .clear_values(&clear_values);

                let viewport = vk::Viewport {
                    x: 0.0,
                    y: 0.0,
                    width: sc.width as f32,
                    height: sc.height as f32,
                    min_depth: 0.0,
                    max_depth: 1.0,
                };
                let scissor = vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: vk::Extent2D {
                        width: sc.width,
                        height: sc.height,
                    },
                };

                let proj = projection_vulkan(views[eye_idx].fov, 0.05, 100.0);
                let view_mat = view_from_pose(views[eye_idx].pose);
                let vp = proj * view_mat;

                unsafe {
                    vk.device
                        .cmd_begin_render_pass(cmd, &rp_begin, vk::SubpassContents::INLINE);
                    vk.device.cmd_set_viewport(cmd, 0, &[viewport]);
                    vk.device.cmd_set_scissor(cmd, 0, &[scissor]);

                    // Draw stereo curved screen in projection mode
                    if need_screen_in_proj && last_uploaded_frame > 0 {
                        if let Some(eyes) = eye_textures.as_ref() {
                            let mvp = vp * screen_model;
                            let pc = ScreenPushConstants {
                                mvp: mvp.to_cols_array_2d(),
                                region: [0.0, 0.0, 1.0, 1.0],
                                sharpen: settings.sharpness,
                                mip_bias: -settings.sharpness * 0.75,
                            };
                            vk.device.cmd_bind_pipeline(
                                cmd,
                                vk::PipelineBindPoint::GRAPHICS,
                                pipelines.screen_pipeline,
                            );
                            vk.device.cmd_bind_descriptor_sets(
                                cmd,
                                vk::PipelineBindPoint::GRAPHICS,
                                pipelines.screen_layout,
                                0,
                                &[eyes[eye_idx].descriptor],
                                &[],
                            );
                            vk.device.cmd_push_constants(
                                cmd,
                                pipelines.screen_layout,
                                vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                                0,
                                as_bytes(&pc),
                            );
                            vk.device.cmd_bind_vertex_buffers(cmd, 0, &[screen_vb], &[0]);
                            vk.device.cmd_draw(cmd, screen_vert_count, 1, 0, 0);
                        }
                    }

                    // Draw floating UI panel inside projection layer when not using dedicated Quad layer
                    if need_panel_in_proj {
                        let mvp: Mat4 = vp * panel_model;
                        let pc = PanelPushConstants {
                            mvp: mvp.to_cols_array_2d(),
                        };
                        vk.device.cmd_bind_pipeline(
                            cmd,
                            vk::PipelineBindPoint::GRAPHICS,
                            pipelines.panel_pipeline,
                        );
                        vk.device.cmd_bind_descriptor_sets(
                            cmd,
                            vk::PipelineBindPoint::GRAPHICS,
                            pipelines.panel_layout,
                            0,
                            &[panel_gpu.descriptor],
                            &[],
                        );
                        vk.device.cmd_push_constants(
                            cmd,
                            pipelines.panel_layout,
                            vk::ShaderStageFlags::VERTEX,
                            0,
                            as_bytes(&pc),
                        );
                        vk.device
                            .cmd_bind_vertex_buffers(cmd, 0, &[panel_gpu.quad_buf], &[0]);
                        vk.device.cmd_draw(cmd, 4, 1, 0, 0);
                    }

                    // Draw controller laser pointer rays (cyan-green while dragging screen, blue otherwise)
                    if need_rays_in_proj {
                        let tint = if active_drag.is_some() {
                            [0.35, 0.95, 0.72, 0.9]
                        } else {
                            [0.55, 0.75, 1.0, 0.85]
                        };
                        let pc = RayPushConstants {
                            mvp: vp.to_cols_array_2d(),
                            tint,
                        };
                        vk.device.cmd_bind_pipeline(
                            cmd,
                            vk::PipelineBindPoint::GRAPHICS,
                            pipelines.ray_pipeline,
                        );
                        vk.device.cmd_push_constants(
                            cmd,
                            pipelines.ray_layout,
                            vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                            0,
                            as_bytes(&pc),
                        );
                        vk.device.cmd_bind_vertex_buffers(cmd, 0, &[ray_vb], &[0]);
                        vk.device.cmd_draw(cmd, (ray_count * 2) as u32, 1, 0, 0);
                    }

                    vk.device.cmd_end_render_pass(cmd);
                }
            }
        }

        // Submit GPU work asynchronously (do NOT stall CPU waiting for fence before xrEndFrame!).
        unsafe {
            vk.device.end_command_buffer(cmd)?;
            let submit_cmds = [cmd];
            let submit = vk::SubmitInfo::default().command_buffers(&submit_cmds);
            vk.device.queue_submit(vk.queue, &[submit], fence)?;
        }
        slot_copied_frame[slot] = copied_new_frame;

        if acquired_dim_sc {
            if let Some(dim) = dim_layer_gpu.as_mut() {
                dim.swapchain.handle.release_image()?;
            }
        }
        if acquired_panel_sc {
            if let Some(psc) = panel_layer_sc.as_mut() {
                psc.handle.release_image()?;
            }
        }
        if acquired_layer_swapchains {
            if let Some(sc) = layer_swapchains.as_mut() {
                sc[0].handle.release_image()?;
                sc[1].handle.release_image()?;
            }
        }
        if need_proj_layer {
            let active_proj = if use_ray_overlay {
                ray_overlay_swapchains.as_mut().unwrap()
            } else {
                &mut proj_swapchains
            };
            active_proj[0].handle.release_image()?;
            active_proj[1].handle.release_image()?;
        }

        // 8. Submit OpenXR composition layers bottom-to-top
        let active_proj_ref = if use_ray_overlay {
            ray_overlay_swapchains.as_ref().unwrap()
        } else {
            &proj_swapchains
        };
        let proj_views = [
            xr::CompositionLayerProjectionView::new()
                .pose(views[0].pose)
                .fov(views[0].fov)
                .sub_image(
                    xr::SwapchainSubImage::new()
                        .swapchain(&active_proj_ref[0].handle)
                        .image_rect(xr::Rect2Di {
                            offset: xr::Offset2Di { x: 0, y: 0 },
                            extent: xr::Extent2Di {
                                width: active_proj_ref[0].width as i32,
                                height: active_proj_ref[0].height as i32,
                            },
                        }),
                ),
            xr::CompositionLayerProjectionView::new()
                .pose(views[1].pose)
                .fov(views[1].fov)
                .sub_image(
                    xr::SwapchainSubImage::new()
                        .swapchain(&active_proj_ref[1].handle)
                        .image_rect(xr::Rect2Di {
                            offset: xr::Offset2Di { x: 0, y: 0 },
                            extent: xr::Extent2Di {
                                width: active_proj_ref[1].width as i32,
                                height: active_proj_ref[1].height as i32,
                            },
                        }),
                ),
        ];

        let proj_flags = if has_under_layer || settings.passthrough {
            xr::CompositionLayerFlags::BLEND_TEXTURE_SOURCE_ALPHA
        } else {
            xr::CompositionLayerFlags::EMPTY
        };
        let proj_layer = xr::CompositionLayerProjection::new()
            .layer_flags(proj_flags)
            .space(&stage_space)
            .views(&proj_views);

        // Optional passthrough layer (Meta Quest)
        let pt_layer = fb_passthrough
            .as_ref()
            .filter(|pt| pt.running)
            .map(|pt| pt.composition_layer());

        // Optional stereo cylinder or quad screen layers
        let mut cyl_layers: Option<[xr::CompositionLayerCylinderKHR<'_, xr::Vulkan>; 2]> = None;
        let mut quad_layers: Option<[xr::CompositionLayerQuad<'_, xr::Vulkan>; 2]> = None;

        if screen_in_layer {
            if let Some(sc) = layer_swapchains.as_ref() {
                let rect = xr::Rect2Di {
                    offset: xr::Offset2Di { x: 0, y: 0 },
                    extent: xr::Extent2Di {
                        width: sc[0].width as i32,
                        height: sc[0].height as i32,
                    },
                };
                if settings.curvature < FLAT_CURVATURE {
                    let qp = quad_placement(&anchor, &settings, aspect);
                    quad_layers = Some([
                        xr::CompositionLayerQuad::new()
                            .space(&stage_space)
                            .eye_visibility(xr::EyeVisibility::LEFT)
                            .pose(qp.pose)
                            .size(qp.size)
                            .sub_image(
                                xr::SwapchainSubImage::new()
                                    .swapchain(&sc[0].handle)
                                    .image_rect(rect),
                            ),
                        xr::CompositionLayerQuad::new()
                            .space(&stage_space)
                            .eye_visibility(xr::EyeVisibility::RIGHT)
                            .pose(qp.pose)
                            .size(qp.size)
                            .sub_image(
                                xr::SwapchainSubImage::new()
                                    .swapchain(&sc[1].handle)
                                    .image_rect(rect),
                            ),
                    ]);
                } else {
                    let cp = cylinder_placement(&anchor, &settings, aspect);
                    cyl_layers = Some([
                        xr::CompositionLayerCylinderKHR::new()
                            .space(&stage_space)
                            .eye_visibility(xr::EyeVisibility::LEFT)
                            .pose(cp.pose)
                            .radius(cp.radius)
                            .central_angle(cp.central_angle)
                            .aspect_ratio(cp.aspect_ratio)
                            .sub_image(
                                xr::SwapchainSubImage::new()
                                    .swapchain(&sc[0].handle)
                                    .image_rect(rect),
                            ),
                        xr::CompositionLayerCylinderKHR::new()
                            .space(&stage_space)
                            .eye_visibility(xr::EyeVisibility::RIGHT)
                            .pose(cp.pose)
                            .radius(cp.radius)
                            .central_angle(cp.central_angle)
                            .aspect_ratio(cp.aspect_ratio)
                            .sub_image(
                                xr::SwapchainSubImage::new()
                                    .swapchain(&sc[1].handle)
                                    .image_rect(rect),
                            ),
                    ]);
                }
            }
        }

        // Optional Equirect2 dim layer beneath screen layers (dims passthrough room)
        let dim_layer = if show_dim_layer {
            dim_layer_gpu.as_ref().map(|dim| {
                xr::CompositionLayerEquirect2KHR::new()
                    .layer_flags(xr::CompositionLayerFlags::BLEND_TEXTURE_SOURCE_ALPHA)
                    .space(&stage_space)
                    .eye_visibility(xr::EyeVisibility::BOTH)
                    .pose(xr::Posef::IDENTITY)
                    .radius(0.0)
                    .central_horizontal_angle(std::f32::consts::TAU)
                    .upper_vertical_angle(std::f32::consts::FRAC_PI_2)
                    .lower_vertical_angle(-std::f32::consts::FRAC_PI_2)
                    .sub_image(
                        xr::SwapchainSubImage::new()
                            .swapchain(&dim.swapchain.handle)
                            .image_rect(xr::Rect2Di {
                                offset: xr::Offset2Di { x: 0, y: 0 },
                                extent: xr::Extent2Di {
                                    width: DIM_W as i32,
                                    height: DIM_H as i32,
                                },
                            }),
                    )
            })
        } else {
            None
        };

        // Optional dedicated Quad compositor layer for the UI panel (crisp single-sampled text)
        let panel_quad_layer = if panel.visible && use_panel_quad && panel_layer_uploaded {
            panel_layer_sc.as_ref().map(|psc| {
                xr::CompositionLayerQuad::new()
                    .layer_flags(xr::CompositionLayerFlags::BLEND_TEXTURE_SOURCE_ALPHA)
                    .space(&stage_space)
                    .eye_visibility(xr::EyeVisibility::BOTH)
                    .pose(panel.xr_pose())
                    .size(xr::Extent2Df {
                        width: PANEL_WORLD_W,
                        height: PANEL_WORLD_H,
                    })
                    .sub_image(
                        xr::SwapchainSubImage::new()
                            .swapchain(&psc.handle)
                            .image_rect(xr::Rect2Di {
                                offset: xr::Offset2Di { x: 0, y: 0 },
                                extent: xr::Extent2Di {
                                    width: PANEL_WIDTH as i32,
                                    height: PANEL_HEIGHT as i32,
                                },
                            }),
                    )
            })
        } else {
            None
        };

        let mut submitted: Vec<&xr::CompositionLayerBase<'_, xr::Vulkan>> = Vec::with_capacity(6);
        if let Some(pt) = pt_layer.as_ref() {
            // SAFETY: CompositionLayerPassthroughFB begins with CompositionLayerBaseHeader
            // and CompositionLayerBase is #[repr(transparent)] over it.
            let base: &xr::CompositionLayerBase<'_, xr::Vulkan> =
                unsafe { &*(pt as *const _ as *const xr::CompositionLayerBase<'_, xr::Vulkan>) };
            submitted.push(base);
        }
        if let Some(dim) = dim_layer.as_ref() {
            submitted.push(dim);
        }
        if let Some(cyl) = cyl_layers.as_ref() {
            submitted.push(&cyl[0]);
            submitted.push(&cyl[1]);
        } else if let Some(quad) = quad_layers.as_ref() {
            submitted.push(&quad[0]);
            submitted.push(&quad[1]);
        }
        if let Some(pq) = panel_quad_layer.as_ref() {
            submitted.push(pq);
        }
        if need_proj_layer {
            submitted.push(&proj_layer);
        }

        let env_blend = select_blend_mode(
            settings.passthrough,
            supports_alpha_blend,
            fb_passthrough.is_some(),
        );
        frame_stream.end(frame_state.predicted_display_time, env_blend, &submitted)?;
    }

    // Clean teardown in strict reverse order
    if settings_save_pending {
        settings.save(&config.settings_path);
    }
    unsafe {
        let _ = vk.device.device_wait_idle();
    }
    source.detach(&vk);
    if let Some(pt) = fb_passthrough.take() {
        pt.destroy(&instance);
    }
    if let Some(mut dim) = dim_layer_gpu.take() {
        dim.destroy(&vk);
    }
    if let Some(mut psc) = panel_layer_sc.take() {
        psc.destroy(&vk.device);
    }
    if let Some(mut sc) = layer_swapchains.take() {
        sc[0].destroy(&vk.device);
        sc[1].destroy(&vk.device);
    }
    if let Some(eyes) = eye_textures.take() {
        eyes[0].destroy(&vk);
        eyes[1].destroy(&vk);
    }
    if let Some(mut ray_sc) = ray_overlay_swapchains.take() {
        ray_sc[0].destroy(&vk.device);
        ray_sc[1].destroy(&vk.device);
    }
    proj_swapchains[0].destroy(&vk.device);
    proj_swapchains[1].destroy(&vk.device);
    panel_gpu.destroy(&vk);
    unsafe {
        for f in fences {
            vk.device.destroy_fence(f, None);
        }
        for i in 0..2 {
            vk.device.destroy_buffer(ray_vbs[i], None);
            vk.device.free_memory(ray_vb_mems[i], None);
        }
        vk.device.destroy_buffer(screen_vb, None);
        vk.device.free_memory(screen_vb_mem, None);
    }
    pipelines.destroy(&vk.device);
    // Drop OpenXR handles before VkContext destroys the Vulkan device
    drop(input);
    drop(proj_swapchains);
    drop(view_space);
    drop(stage_space);
    drop(frame_stream);
    drop(frame_wait);
    drop(session);
    drop(vk);
    drop(instance);
    tracing::info!("OpenXR session shut down cleanly");
    Ok(())
}

fn select_blend_mode(
    passthrough: bool,
    supports_alpha_blend: bool,
    has_fb_passthrough: bool,
) -> xr::EnvironmentBlendMode {
    if passthrough && supports_alpha_blend && !has_fb_passthrough {
        xr::EnvironmentBlendMode::ALPHA_BLEND
    } else {
        xr::EnvironmentBlendMode::OPAQUE
    }
}
