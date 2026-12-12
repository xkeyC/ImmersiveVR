//! Vulkan context created through OpenXR (`XR_KHR_vulkan_enable2` with
//! `XR_KHR_vulkan_enable` fallback) plus shared pipelines and GPU helpers.

use crate::screen::TexturedVertex;
use anyhow::{anyhow, bail, Context as _, Result};
use ash::vk::{self, Handle};
use openxr as xr;
use std::collections::HashSet;
use std::ffi::{CStr, CString};

pub const SCREEN_VERT_SPV: &[u8] = include_bytes!("../shaders/screen.vert.spv");
pub const SCREEN_FRAG_SPV: &[u8] = include_bytes!("../shaders/screen.frag.spv");
pub const PANEL_VERT_SPV: &[u8] = include_bytes!("../shaders/panel.vert.spv");
pub const PANEL_FRAG_SPV: &[u8] = include_bytes!("../shaders/panel.frag.spv");
pub const RAY_VERT_SPV: &[u8] = include_bytes!("../shaders/ray.vert.spv");
pub const RAY_FRAG_SPV: &[u8] = include_bytes!("../shaders/ray.frag.spv");
pub const BLIT_VERT_SPV: &[u8] = include_bytes!("../shaders/blit.vert.spv");
pub const BLIT_FRAG_SPV: &[u8] = include_bytes!("../shaders/blit.frag.spv");

/// Push constants for `screen.vert` / `screen.frag`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ScreenPushConstants {
    pub mvp: [[f32; 4]; 4],
    pub region: [f32; 4],
    pub sharpen: f32,
    pub mip_bias: f32,
}

/// Push constants for `panel.vert`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PanelPushConstants {
    pub mvp: [[f32; 4]; 4],
}

/// Push constants for `ray.vert` / `ray.frag`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RayPushConstants {
    pub mvp: [[f32; 4]; 4],
    pub tint: [f32; 4],
}

/// Push constants for `blit.vert` / `blit.frag`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct BlitPushConstants {
    pub region: [f32; 4],
    pub linearize: f32,
    pub hdr_mode: f32,
    pub hdr_min_nits: f32,
    pub hdr_max_nits: f32,
    /// Target swapchain color primaries: 0.0 = Rec.709, 1.0 = BT.2020, 2.0 = Display P3.
    pub target_gamut: f32,
}

/// Destination image passed to [`crate::FrameSource::record_copy_eyes`].
#[derive(Debug, Clone, Copy)]
pub struct EyeTarget {
    pub image: vk::Image,
    pub view: vk::ImageView,
    pub width: u32,
    pub height: u32,
    pub format: vk::Format,
    pub mip_levels: u32,
    /// Active OpenXR color primaries: 0 = Rec.709, 1 = BT.2020, 2 = Display P3.
    pub target_gamut: u32,
}

impl EyeTarget {
    pub fn is_srgb(self) -> bool {
        matches!(
            self.format,
            vk::Format::R8G8B8A8_SRGB | vk::Format::B8G8R8A8_SRGB
        )
    }

    /// True when the render target expects linear RGB values (hardware applies sRGB OETF
    /// on SRGB formats, and OpenXR/Vulkan runtimes such as PICO/Quest/Monado sample
    /// FP16 and 10-bit/16-bit UNORM swapchains as linear light with `IsLinear = 1.0`).
    pub fn expects_linear(self) -> bool {
        matches!(
            self.format,
            vk::Format::R8G8B8A8_SRGB
                | vk::Format::B8G8R8A8_SRGB
                | vk::Format::R16G16B16A16_SFLOAT
                | vk::Format::R16G16B16A16_UNORM
                | vk::Format::A2B10G10R10_UNORM_PACK32
                | vk::Format::A2R10G10B10_UNORM_PACK32
        )
    }
}

/// Vulkan device and core pools shared across the XR session and frame sources.
pub struct VkContext {
    pub entry: ash::Entry,
    pub instance: ash::Instance,
    pub physical_device: vk::PhysicalDevice,
    pub device: ash::Device,
    pub queue_family_index: u32,
    pub queue: vk::Queue,
    pub command_pool: vk::CommandPool,
    pub descriptor_pool: vk::DescriptorPool,
    pub device_uuid: [u8; 16],
    pub max_anisotropy: f32,
    pub has_external_memory_fd: bool,
    pub has_external_memory_win32: bool,
    pub has_android_ahb: bool,
    pub has_ycbcr: bool,
}

impl VkContext {
    /// Initialize Vulkan through OpenXR (`khr_vulkan_enable2` preferred, `khr_vulkan_enable` fallback).
    pub fn new(xr_instance: &xr::Instance, system: xr::SystemId) -> Result<Self> {
        let reqs = xr_instance
            .graphics_requirements::<xr::Vulkan>(system)
            .context("xrGetVulkanGraphicsRequirements")?;
        let target_vk_version = vk::make_api_version(0, 1, 1, 0);
        let min_ver = reqs.min_api_version_supported;
        tracing::info!(
            min_vk = %min_ver,
            max_vk = %reqs.max_api_version_supported,
            "OpenXR Vulkan requirements"
        );
        let api_version = target_vk_version.max(vk::make_api_version(
            0,
            min_ver.major() as u32,
            min_ver.minor() as u32,
            0,
        ));

        let entry = unsafe { ash::Entry::load() }.context("loading Vulkan loader")?;
        let use_v2 = xr_instance.exts().khr_vulkan_enable2.is_some();

        let app_name = CString::new("ImmersiveVR")?;
        let app_info = vk::ApplicationInfo::default()
            .application_name(&app_name)
            .application_version(vk::make_api_version(0, 0, 2, 0))
            .engine_name(&app_name)
            .engine_version(vk::make_api_version(0, 0, 2, 0))
            .api_version(api_version);

        // Create VkInstance via OpenXR v2 or legacy v1.
        let instance = if use_v2 {
            let create_info = vk::InstanceCreateInfo::default().application_info(&app_info);
            let vk_inst_raw = unsafe {
                xr_instance
                    .create_vulkan_instance(
                        system,
                        std::mem::transmute(entry.static_fn().get_instance_proc_addr),
                        &create_info as *const _ as *const _,
                    )
                    .context("xrCreateVulkanInstanceKHR")?
                    .map_err(vk::Result::from_raw)
                    .context("vkCreateInstance via OpenXR")?
            };
            let handle = vk::Instance::from_raw(vk_inst_raw as _);
            unsafe { ash::Instance::load(entry.static_fn(), handle) }
        } else {
            let ext_str = xr_instance
                .vulkan_legacy_instance_extensions(system)
                .context("xrGetVulkanInstanceExtensionsKHR")?;
            let ext_cstrings: Vec<CString> = ext_str
                .split_whitespace()
                .map(CString::new)
                .collect::<std::result::Result<_, _>>()?;
            let ext_ptrs: Vec<*const std::ffi::c_char> =
                ext_cstrings.iter().map(|s| s.as_ptr()).collect();
            let create_info = vk::InstanceCreateInfo::default()
                .application_info(&app_info)
                .enabled_extension_names(&ext_ptrs);
            unsafe { entry.create_instance(&create_info, None) }.context("vkCreateInstance")?
        };

        // Pick physical device mandated by OpenXR.
        let phys_raw = unsafe {
            xr_instance
                .vulkan_graphics_device(system, instance.handle().as_raw() as _)
                .context("xrGetVulkanGraphicsDevice")?
        };
        let physical_device = vk::PhysicalDevice::from_raw(phys_raw as _);

        // Query GPU name, UUID, anisotropy limit, and available extensions.
        let mut id_props = vk::PhysicalDeviceIDProperties::default();
        let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut id_props);
        unsafe { instance.get_physical_device_properties2(physical_device, &mut props2) };
        let gpu_name = unsafe { CStr::from_ptr(props2.properties.device_name.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        let max_aniso_limit = props2.properties.limits.max_sampler_anisotropy;
        let device_uuid = id_props.device_uuid;
        let features = unsafe { instance.get_physical_device_features(physical_device) };
        let max_anisotropy = if features.sampler_anisotropy == vk::TRUE {
            max_aniso_limit.min(16.0)
        } else {
            1.0
        };
        tracing::info!(gpu = %gpu_name, max_anisotropy, "selected OpenXR Vulkan GPU");

        // Find a graphics queue family.
        let queue_families =
            unsafe { instance.get_physical_device_queue_family_properties(physical_device) };
        let queue_family_index = queue_families
            .iter()
            .position(|qf| qf.queue_flags.contains(vk::QueueFlags::GRAPHICS))
            .ok_or_else(|| anyhow!("Vulkan physical device has no graphics queue family"))?
            as u32;

        // Enumerate supported device extensions so we only enable ones actually supported.
        let avail_exts: HashSet<String> = unsafe {
            instance
                .enumerate_device_extension_properties(physical_device)
                .unwrap_or_default()
        }
        .into_iter()
        .filter_map(|p| {
            unsafe { CStr::from_ptr(p.extension_name.as_ptr()) }
                .to_str()
                .ok()
                .map(str::to_owned)
        })
        .collect();

        let mut desired_exts: Vec<String> = Vec::new();
        if !use_v2 {
            let legacy_exts = xr_instance
                .vulkan_legacy_device_extensions(system)
                .context("xrGetVulkanDeviceExtensionsKHR")?;
            for ext in legacy_exts.split_whitespace() {
                desired_exts.push(ext.to_string());
            }
        }

        let mut try_add = |name: &str| -> bool {
            if avail_exts.contains(name) {
                if !desired_exts.iter().any(|e| e == name) {
                    desired_exts.push(name.to_string());
                }
                true
            } else {
                false
            }
        };

        let _ = try_add("VK_KHR_external_memory");
        #[cfg(target_os = "linux")]
        let has_external_memory_fd = try_add("VK_KHR_external_memory_fd");
        #[cfg(not(target_os = "linux"))]
        let has_external_memory_fd = false;

        #[cfg(windows)]
        let has_external_memory_win32 = try_add("VK_KHR_external_memory_win32");
        #[cfg(not(windows))]
        let has_external_memory_win32 = false;

        #[cfg(target_os = "android")]
        let (has_android_ahb, has_ycbcr) = {
            let _ = try_add("VK_KHR_bind_memory2");
            let _ = try_add("VK_KHR_get_memory_requirements2");
            let _ = try_add("VK_KHR_dedicated_allocation");
            let _ = try_add("VK_KHR_maintenance1");
            let _ = try_add("VK_EXT_queue_family_foreign");
            let ycbcr = try_add("VK_KHR_sampler_ycbcr_conversion");
            let ahb = try_add("VK_ANDROID_external_memory_android_hardware_buffer");
            (ahb, ycbcr)
        };
        #[cfg(not(target_os = "android"))]
        let (has_android_ahb, has_ycbcr) = (false, false);

        let ext_cstrings: Vec<CString> = desired_exts
            .iter()
            .map(|s| CString::new(s.as_str()))
            .collect::<std::result::Result<_, _>>()?;
        let ext_ptrs: Vec<*const std::ffi::c_char> =
            ext_cstrings.iter().map(|s| s.as_ptr()).collect();

        let priorities = [1.0f32];
        let queue_infos = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family_index)
            .queue_priorities(&priorities)];

        let mut enabled_features = vk::PhysicalDeviceFeatures::default();
        if features.sampler_anisotropy == vk::TRUE {
            enabled_features.sampler_anisotropy = vk::TRUE;
        }

        let mut ycbcr_features =
            vk::PhysicalDeviceSamplerYcbcrConversionFeatures::default().sampler_ycbcr_conversion(true);

        let mut device_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_infos)
            .enabled_extension_names(&ext_ptrs)
            .enabled_features(&enabled_features);
        if has_ycbcr {
            device_info = device_info.push_next(&mut ycbcr_features);
        }

        let device = if use_v2 {
            let vk_dev_raw = unsafe {
                xr_instance
                    .create_vulkan_device(
                        system,
                        std::mem::transmute(entry.static_fn().get_instance_proc_addr),
                        physical_device.as_raw() as _,
                        &device_info as *const _ as *const _,
                    )
                    .context("xrCreateVulkanDeviceKHR")?
                    .map_err(vk::Result::from_raw)
                    .context("vkCreateDevice via OpenXR")?
            };
            let handle = vk::Device::from_raw(vk_dev_raw as _);
            unsafe { ash::Device::load(instance.fp_v1_0(), handle) }
        } else {
            unsafe { instance.create_device(physical_device, &device_info, None) }
                .context("vkCreateDevice")?
        };

        let queue = unsafe { device.get_device_queue(queue_family_index, 0) };

        let command_pool = unsafe {
            device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(queue_family_index)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )
        }
        .context("vkCreateCommandPool")?;

        let pool_sizes = [vk::DescriptorPoolSize {
            ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            descriptor_count: 128,
        }];
        let descriptor_pool = unsafe {
            device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(128)
                    .pool_sizes(&pool_sizes)
                    .flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET),
                None,
            )
        }
        .context("vkCreateDescriptorPool")?;

        Ok(Self {
            entry,
            instance,
            physical_device,
            device,
            queue_family_index,
            queue,
            command_pool,
            descriptor_pool,
            device_uuid,
            max_anisotropy,
            has_external_memory_fd,
            has_external_memory_win32,
            has_android_ahb,
            has_ycbcr,
        })
    }

    pub fn session_create_info(&self) -> xr::vulkan::SessionCreateInfo {
        xr::vulkan::SessionCreateInfo {
            instance: self.instance.handle().as_raw() as _,
            physical_device: self.physical_device.as_raw() as _,
            device: self.device.handle().as_raw() as _,
            queue_family_index: self.queue_family_index,
            queue_index: 0,
        }
    }

    pub fn find_memory_type(
        &self,
        type_bits: u32,
        required: vk::MemoryPropertyFlags,
    ) -> Result<u32> {
        let mem_props = unsafe {
            self.instance
                .get_physical_device_memory_properties(self.physical_device)
        };
        for i in 0..mem_props.memory_type_count {
            let flags = mem_props.memory_types[i as usize].property_flags;
            if (type_bits & (1 << i)) != 0 && flags.contains(required) {
                return Ok(i);
            }
        }
        bail!("no suitable Vulkan memory type (bits=0x{type_bits:x}, flags={required:?})")
    }

    pub fn create_shader_module(&self, spv_bytes: &[u8]) -> Result<vk::ShaderModule> {
        if spv_bytes.len() % 4 != 0 {
            bail!("SPIR-V byte length must be multiple of 4");
        }
        let words: Vec<u32> = spv_bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let info = vk::ShaderModuleCreateInfo::default().code(&words);
        unsafe { self.device.create_shader_module(&info, None) }.context("create_shader_module")
    }

    pub fn alloc_command_buffer(&self) -> Result<vk::CommandBuffer> {
        let info = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let cmds = unsafe { self.device.allocate_command_buffers(&info) }
            .context("allocate_command_buffers")?;
        Ok(cmds[0])
    }

    pub fn submit_and_wait(&self, cmd: vk::CommandBuffer, fence: vk::Fence) -> Result<()> {
        unsafe {
            self.device.reset_fences(&[fence])?;
            let cmds = [cmd];
            let submit = vk::SubmitInfo::default().command_buffers(&cmds);
            self.device.queue_submit(self.queue, &[submit], fence)?;
            self.device.wait_for_fences(&[fence], true, u64::MAX)?;
        }
        Ok(())
    }

    pub fn transition_image_layout(
        &self,
        cmd: vk::CommandBuffer,
        image: vk::Image,
        old_layout: vk::ImageLayout,
        new_layout: vk::ImageLayout,
        base_mip: u32,
        level_count: u32,
    ) {
        if old_layout == new_layout {
            return;
        }
        let (src_access, src_stage) = layout_access_stage(old_layout);
        let (dst_access, dst_stage) = layout_access_stage(new_layout);
        let barrier = vk::ImageMemoryBarrier::default()
            .old_layout(old_layout)
            .new_layout(new_layout)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(image)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: base_mip,
                level_count,
                base_array_layer: 0,
                layer_count: 1,
            })
            .src_access_mask(src_access)
            .dst_access_mask(dst_access);
        unsafe {
            self.device.cmd_pipeline_barrier(
                cmd,
                src_stage,
                dst_stage,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[barrier],
            );
        }
    }

    /// Generate a full mipmap chain for `image` (level 0 is currently in `mip0_layout`)
    /// and leave all mip levels in `SHADER_READ_ONLY_OPTIMAL`.
    pub fn generate_mipmaps(
        &self,
        cmd: vk::CommandBuffer,
        image: vk::Image,
        width: u32,
        height: u32,
        mip_levels: u32,
        mip0_layout: vk::ImageLayout,
    ) {
        if mip_levels <= 1 {
            self.transition_image_layout(
                cmd,
                image,
                mip0_layout,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                0,
                1,
            );
            return;
        }
        // Transition mip 0 -> TRANSFER_SRC_OPTIMAL
        self.transition_image_layout(
            cmd,
            image,
            mip0_layout,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            0,
            1,
        );
        // Transition remaining mips -> TRANSFER_DST_OPTIMAL
        self.transition_image_layout(
            cmd,
            image,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            1,
            mip_levels - 1,
        );

        let mut mip_w = width as i32;
        let mut mip_h = height as i32;
        for i in 1..mip_levels {
            let next_w = (mip_w / 2).max(1);
            let next_h = (mip_h / 2).max(1);
            let blit = vk::ImageBlit::default()
                .src_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: i - 1,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .src_offsets([
                    vk::Offset3D { x: 0, y: 0, z: 0 },
                    vk::Offset3D {
                        x: mip_w,
                        y: mip_h,
                        z: 1,
                    },
                ])
                .dst_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: i,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .dst_offsets([
                    vk::Offset3D { x: 0, y: 0, z: 0 },
                    vk::Offset3D {
                        x: next_w,
                        y: next_h,
                        z: 1,
                    },
                ]);
            unsafe {
                self.device.cmd_blit_image(
                    cmd,
                    image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[blit],
                    vk::Filter::LINEAR,
                );
            }
            // Previous mip is now done -> SHADER_READ_ONLY_OPTIMAL
            self.transition_image_layout(
                cmd,
                image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                i - 1,
                1,
            );
            // Newly blitted mip becomes src for the next level (except the very last)
            let target_layout = if i + 1 < mip_levels {
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL
            } else {
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
            };
            self.transition_image_layout(
                cmd,
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                target_layout,
                i,
                1,
            );
            mip_w = next_w;
            mip_h = next_h;
        }
    }

    pub fn create_buffer(
        &self,
        size: vk::DeviceSize,
        usage: vk::BufferUsageFlags,
        props: vk::MemoryPropertyFlags,
    ) -> Result<(vk::Buffer, vk::DeviceMemory)> {
        let buf = unsafe {
            self.device.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(size)
                    .usage(usage)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )
        }
        .context("create_buffer")?;
        let req = unsafe { self.device.get_buffer_memory_requirements(buf) };
        let mem_type = self.find_memory_type(req.memory_type_bits, props)?;
        let mem = unsafe {
            self.device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(mem_type),
                None,
            )
        }
        .context("allocate buffer memory")?;
        unsafe { self.device.bind_buffer_memory(buf, mem, 0) }.context("bind_buffer_memory")?;
        Ok((buf, mem))
    }

    pub fn create_image_2d(
        &self,
        width: u32,
        height: u32,
        format: vk::Format,
        mip_levels: u32,
        usage: vk::ImageUsageFlags,
    ) -> Result<(vk::Image, vk::DeviceMemory, vk::ImageView)> {
        let image = unsafe {
            self.device.create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(format)
                    .extent(vk::Extent3D {
                        width,
                        height,
                        depth: 1,
                    })
                    .mip_levels(mip_levels)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(usage)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE)
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            )
        }
        .context("create_image")?;
        let req = unsafe { self.device.get_image_memory_requirements(image) };
        let mem_type =
            self.find_memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
        let mem = unsafe {
            self.device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(mem_type),
                None,
            )
        }
        .context("allocate image memory")?;
        unsafe { self.device.bind_image_memory(image, mem, 0) }.context("bind_image_memory")?;
        let view = unsafe {
            self.device.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(format)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: mip_levels,
                        base_array_layer: 0,
                        layer_count: 1,
                    }),
                None,
            )
        }
        .context("create_image_view")?;
        Ok((image, mem, view))
    }

    pub fn supports_linear_blit(&self, format: vk::Format) -> bool {
        let props = unsafe {
            self.instance
                .get_physical_device_format_properties(self.physical_device, format)
        };
        props
            .optimal_tiling_features
            .contains(vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR)
            && props
                .optimal_tiling_features
                .contains(vk::FormatFeatureFlags::BLIT_SRC)
            && props
                .optimal_tiling_features
                .contains(vk::FormatFeatureFlags::BLIT_DST)
    }
}

impl Drop for VkContext {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_descriptor_pool(self.descriptor_pool, None);
            self.device.destroy_command_pool(self.command_pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

fn layout_access_stage(layout: vk::ImageLayout) -> (vk::AccessFlags, vk::PipelineStageFlags) {
    match layout {
        vk::ImageLayout::UNDEFINED => (
            vk::AccessFlags::empty(),
            vk::PipelineStageFlags::TOP_OF_PIPE,
        ),
        vk::ImageLayout::TRANSFER_DST_OPTIMAL => (
            vk::AccessFlags::TRANSFER_WRITE,
            vk::PipelineStageFlags::TRANSFER,
        ),
        vk::ImageLayout::TRANSFER_SRC_OPTIMAL => (
            vk::AccessFlags::TRANSFER_READ,
            vk::PipelineStageFlags::TRANSFER,
        ),
        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL => (
            vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
            vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
        ),
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL => (
            vk::AccessFlags::SHADER_READ,
            vk::PipelineStageFlags::FRAGMENT_SHADER,
        ),
        _ => (
            vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
            vk::PipelineStageFlags::ALL_COMMANDS,
        ),
    }
}

/// Core graphics pipelines used by the projection renderer.
pub struct RenderPipelines {
    pub render_pass: vk::RenderPass,
    pub sampler_layout: vk::DescriptorSetLayout,
    pub screen_layout: vk::PipelineLayout,
    pub screen_pipeline: vk::Pipeline,
    pub panel_layout: vk::PipelineLayout,
    pub panel_pipeline: vk::Pipeline,
    pub ray_layout: vk::PipelineLayout,
    pub ray_pipeline: vk::Pipeline,
}

impl RenderPipelines {
    pub fn new(vk: &VkContext, color_format: vk::Format) -> Result<Self> {
        // Render pass targeting one projection eye swapchain image.
        let attachment = vk::AttachmentDescription::default()
            .format(color_format)
            .samples(vk::SampleCountFlags::TYPE_1)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
            .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .final_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL);
        let color_ref = vk::AttachmentReference::default()
            .attachment(0)
            .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL);
        let color_refs = [color_ref];
        let subpass = vk::SubpassDescription::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(&color_refs);
        let dep = vk::SubpassDependency::default()
            .src_subpass(vk::SUBPASS_EXTERNAL)
            .dst_subpass(0)
            .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
            .dst_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
            .dst_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE);
        let attachments = [attachment];
        let subpasses = [subpass];
        let deps = [dep];
        let render_pass = unsafe {
            vk.device.create_render_pass(
                &vk::RenderPassCreateInfo::default()
                    .attachments(&attachments)
                    .subpasses(&subpasses)
                    .dependencies(&deps),
                None,
            )
        }
        .context("create projection render pass")?;

        let binding = vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT);
        let bindings = [binding];
        let sampler_layout = unsafe {
            vk.device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )
        }
        .context("create sampler descriptor set layout")?;

        // Pipeline layouts
        let screen_pc = [vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
            offset: 0,
            size: std::mem::size_of::<ScreenPushConstants>() as u32,
        }];
        let set_layouts = [sampler_layout];
        let screen_layout = unsafe {
            vk.device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&set_layouts)
                    .push_constant_ranges(&screen_pc),
                None,
            )
        }?;

        let panel_pc = [vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::VERTEX,
            offset: 0,
            size: std::mem::size_of::<PanelPushConstants>() as u32,
        }];
        let panel_layout = unsafe {
            vk.device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&set_layouts)
                    .push_constant_ranges(&panel_pc),
                None,
            )
        }?;

        let ray_pc = [vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
            offset: 0,
            size: std::mem::size_of::<RayPushConstants>() as u32,
        }];
        let ray_layout = unsafe {
            vk.device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&ray_pc),
                None,
            )
        }?;

        let screen_pipeline = create_textured_pipeline(
            vk,
            render_pass,
            screen_layout,
            SCREEN_VERT_SPV,
            SCREEN_FRAG_SPV,
            false,
        )?;
        let panel_pipeline = create_textured_pipeline(
            vk,
            render_pass,
            panel_layout,
            PANEL_VERT_SPV,
            PANEL_FRAG_SPV,
            true,
        )?;
        let ray_pipeline = create_ray_pipeline(vk, render_pass, ray_layout)?;

        Ok(Self {
            render_pass,
            sampler_layout,
            screen_layout,
            screen_pipeline,
            panel_layout,
            panel_pipeline,
            ray_layout,
            ray_pipeline,
        })
    }

    pub fn destroy(&self, device: &ash::Device) {
        unsafe {
            device.destroy_pipeline(self.screen_pipeline, None);
            device.destroy_pipeline(self.panel_pipeline, None);
            device.destroy_pipeline(self.ray_pipeline, None);
            device.destroy_pipeline_layout(self.screen_layout, None);
            device.destroy_pipeline_layout(self.panel_layout, None);
            device.destroy_pipeline_layout(self.ray_layout, None);
            device.destroy_descriptor_set_layout(self.sampler_layout, None);
            device.destroy_render_pass(self.render_pass, None);
        }
    }
}

fn create_textured_pipeline(
    vk: &VkContext,
    render_pass: vk::RenderPass,
    layout: vk::PipelineLayout,
    vs_spv: &[u8],
    fs_spv: &[u8],
    alpha_blend: bool,
) -> Result<vk::Pipeline> {
    let vs = vk.create_shader_module(vs_spv)?;
    let fs = vk.create_shader_module(fs_spv)?;
    let entry_name = c"main";
    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vs)
            .name(entry_name),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(fs)
            .name(entry_name),
    ];

    let binding_desc = [vk::VertexInputBindingDescription {
        binding: 0,
        stride: std::mem::size_of::<TexturedVertex>() as u32,
        input_rate: vk::VertexInputRate::VERTEX,
    }];
    let attr_desc = [
        vk::VertexInputAttributeDescription {
            location: 0,
            binding: 0,
            format: vk::Format::R32G32B32_SFLOAT,
            offset: 0,
        },
        vk::VertexInputAttributeDescription {
            location: 1,
            binding: 0,
            format: vk::Format::R32G32_SFLOAT,
            offset: 12,
        },
    ];
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(&binding_desc)
        .vertex_attribute_descriptions(&attr_desc);
    let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_STRIP);
    let viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::NONE)
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
        .line_width(1.0);
    let multisample = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let blend_att = if alpha_blend {
        vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(true)
            .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
            .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .color_blend_op(vk::BlendOp::ADD)
            .src_alpha_blend_factor(vk::BlendFactor::ONE)
            .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .alpha_blend_op(vk::BlendOp::ADD)
            .color_write_mask(vk::ColorComponentFlags::RGBA)
    } else {
        vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(false)
            .color_write_mask(vk::ColorComponentFlags::RGBA)
    };
    let blend_atts = [blend_att];
    let color_blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_atts);
    let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic_state = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);

    let info = vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&input_assembly)
        .viewport_state(&viewport_state)
        .rasterization_state(&rasterizer)
        .multisample_state(&multisample)
        .color_blend_state(&color_blend)
        .dynamic_state(&dynamic_state)
        .layout(layout)
        .render_pass(render_pass)
        .subpass(0);

    let result = unsafe {
        vk.device
            .create_graphics_pipelines(vk::PipelineCache::null(), &[info], None)
    };
    unsafe {
        vk.device.destroy_shader_module(vs, None);
        vk.device.destroy_shader_module(fs, None);
    }
    match result {
        Ok(pipes) => Ok(pipes[0]),
        Err((_, e)) => Err(anyhow!("create_graphics_pipelines: {e:?}")),
    }
}

fn create_ray_pipeline(
    vk: &VkContext,
    render_pass: vk::RenderPass,
    layout: vk::PipelineLayout,
) -> Result<vk::Pipeline> {
    let vs = vk.create_shader_module(RAY_VERT_SPV)?;
    let fs = vk.create_shader_module(RAY_FRAG_SPV)?;
    let entry_name = c"main";
    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vs)
            .name(entry_name),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(fs)
            .name(entry_name),
    ];
    let binding_desc = [vk::VertexInputBindingDescription {
        binding: 0,
        stride: 12,
        input_rate: vk::VertexInputRate::VERTEX,
    }];
    let attr_desc = [vk::VertexInputAttributeDescription {
        location: 0,
        binding: 0,
        format: vk::Format::R32G32B32_SFLOAT,
        offset: 0,
    }];
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(&binding_desc)
        .vertex_attribute_descriptions(&attr_desc);
    let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::LINE_LIST);
    let viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::NONE)
        .line_width(1.0);
    let multisample = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let blend_att = vk::PipelineColorBlendAttachmentState::default()
        .blend_enable(true)
        .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
        .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
        .color_blend_op(vk::BlendOp::ADD)
        .src_alpha_blend_factor(vk::BlendFactor::ONE)
        .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
        .alpha_blend_op(vk::BlendOp::ADD)
        .color_write_mask(vk::ColorComponentFlags::RGBA);
    let blend_atts = [blend_att];
    let color_blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_atts);
    let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic_state = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);

    let info = vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&input_assembly)
        .viewport_state(&viewport_state)
        .rasterization_state(&rasterizer)
        .multisample_state(&multisample)
        .color_blend_state(&color_blend)
        .dynamic_state(&dynamic_state)
        .layout(layout)
        .render_pass(render_pass)
        .subpass(0);

    let result = unsafe {
        vk.device
            .create_graphics_pipelines(vk::PipelineCache::null(), &[info], None)
    };
    unsafe {
        vk.device.destroy_shader_module(vs, None);
        vk.device.destroy_shader_module(fs, None);
    }
    match result {
        Ok(pipes) => Ok(pipes[0]),
        Err((_, e)) => Err(anyhow!("create ray pipeline: {e:?}")),
    }
}

/// Helper to cast any `#[repr(C)]` value to bytes for `vkCmdPushConstants`.
pub fn as_bytes<T: Sized>(val: &T) -> &[u8] {
    unsafe { std::slice::from_raw_parts((val as *const T).cast::<u8>(), std::mem::size_of::<T>()) }
}
