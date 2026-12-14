//! Zero-copy CUDA -> Vulkan GPU buffer bridge for Linux (`OPAQUE_FD`) and
//! Windows (`OPAQUE_WIN32`), with an automatic host-staging fallback if the
//! OpenXR Vulkan GPU differs from the CUDA device or external memory is unavailable.

use anyhow::{anyhow, bail, Context as _, Result};
use ash::vk;
use cudarc::driver::{sys, CudaContext, CudaStream, DevicePtr};
use immersive_vr::pipeline::Eyes;
use ivr_xr_core::{EyeTarget, VkContext};
use std::sync::Arc;

enum Backing {
    /// Zero-copy VRAM buffer exported from Vulkan and imported into CUDA.
    External {
        ext_mem: sys::CUexternalMemory,
        dev_ptr: sys::CUdeviceptr,
    },
    /// Portable fallback: host-visible mapped Vulkan staging buffer + cuMemcpyDtoH.
    Staging {
        mapped: *mut u8,
    },
}

// SAFETY: accessed exclusively on the single OpenXR render thread.
unsafe impl Send for Backing {}

/// Reusable transfer buffer holding one stereo pair (`left` then `right`, tightly packed RGBA8).
pub struct CudaVkTransfer {
    width: u32,
    height: u32,
    eye_bytes: usize,
    vk_buffer: vk::Buffer,
    vk_memory: vk::DeviceMemory,
    backing: Backing,
    stream: Arc<CudaStream>,
}

impl CudaVkTransfer {
    pub fn new(
        vk: &VkContext,
        cuda: &Arc<CudaContext>,
        width: u32,
        height: u32,
    ) -> Result<Self> {
        cuda.bind_to_thread()
            .map_err(|e| anyhow!("CUDA bind_to_thread: {e:?}"))?;
        let stream = cuda
            .new_stream()
            .map_err(|e| anyhow!("CUDA new_stream: {e:?}"))?;
        let eye_bytes = width as usize * height as usize * 4;
        let total_bytes = (eye_bytes * 2) as vk::DeviceSize;

        if same_gpu_uuid(cuda, &vk.device_uuid) {
            match try_create_external(vk, total_bytes) {
                Ok((vk_buffer, vk_memory, ext_mem, dev_ptr)) => {
                    tracing::info!(
                        width,
                        height,
                        "CUDA <-> Vulkan zero-copy external memory transfer enabled"
                    );
                    return Ok(Self {
                        width,
                        height,
                        eye_bytes,
                        vk_buffer,
                        vk_memory,
                        backing: Backing::External { ext_mem, dev_ptr },
                        stream,
                    });
                }
                Err(err) => {
                    tracing::warn!(
                        %err,
                        "CUDA <-> Vulkan external memory unavailable; falling back to staging copy"
                    );
                }
            }
        } else {
            tracing::warn!(
                "OpenXR Vulkan GPU UUID differs from CUDA GPU UUID; using host-staging copy"
            );
        }

        let (vk_buffer, vk_memory) = vk.create_buffer(
            total_bytes,
            vk::BufferUsageFlags::TRANSFER_SRC,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        let mapped = unsafe {
            vk.device
                .map_memory(vk_memory, 0, total_bytes, vk::MemoryMapFlags::empty())?
                .cast::<u8>()
        };
        Ok(Self {
            width,
            height,
            eye_bytes,
            vk_buffer,
            vk_memory,
            backing: Backing::Staging { mapped },
            stream,
        })
    }

    pub fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    pub fn is_zero_copy(&self) -> bool {
        matches!(self.backing, Backing::External { .. })
    }

    /// Copy `eyes` (CUDA RGBA8) into `left` and `right` Vulkan images via `cmd`.
    /// Leaves both destination images in `TRANSFER_DST_OPTIMAL`.
    pub fn record_copy(
        &self,
        vk: &VkContext,
        cuda: &Arc<CudaContext>,
        cmd: vk::CommandBuffer,
        eyes: &Eyes,
        left: EyeTarget,
        right: EyeTarget,
    ) -> Result<()> {
        cuda.bind_to_thread()
            .map_err(|e| anyhow!("CUDA bind_to_thread: {e:?}"))?;
        let cu_stream = self.stream.cu_stream();
        let (left_ptr, left_guard) = eyes.left.buffer().device_ptr(&self.stream);
        let (right_ptr, right_guard) = eyes.right.buffer().device_ptr(&self.stream);

        match &self.backing {
            Backing::External { dev_ptr, .. } => unsafe {
                check_cu(
                    sys::cuMemcpyDtoDAsync_v2(*dev_ptr, left_ptr, self.eye_bytes, cu_stream),
                    "cuMemcpyDtoDAsync left",
                )?;
                check_cu(
                    sys::cuMemcpyDtoDAsync_v2(
                        *dev_ptr + self.eye_bytes as u64,
                        right_ptr,
                        self.eye_bytes,
                        cu_stream,
                    ),
                    "cuMemcpyDtoDAsync right",
                )?;
                check_cu(
                    sys::cuStreamSynchronize(cu_stream),
                    "cuStreamSynchronize external transfer",
                )?;
            },
            Backing::Staging { mapped } => unsafe {
                check_cu(
                    sys::cuMemcpyDtoHAsync_v2(
                        (*mapped).cast(),
                        left_ptr,
                        self.eye_bytes,
                        cu_stream,
                    ),
                    "cuMemcpyDtoHAsync left",
                )?;
                check_cu(
                    sys::cuMemcpyDtoHAsync_v2(
                        mapped.add(self.eye_bytes).cast(),
                        right_ptr,
                        self.eye_bytes,
                        cu_stream,
                    ),
                    "cuMemcpyDtoHAsync right",
                )?;
                check_cu(
                    sys::cuStreamSynchronize(cu_stream),
                    "cuStreamSynchronize staging transfer",
                )?;
            },
        }
        drop(left_guard);
        drop(right_guard);

        // Transition destination images -> TRANSFER_DST_OPTIMAL and copy both eyes from our VkBuffer.
        vk.transition_image_layout(
            cmd,
            left.image,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            0,
            1,
        );
        vk.transition_image_layout(
            cmd,
            right.image,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            0,
            1,
        );

        let left_copy = vk::BufferImageCopy::default()
            .buffer_offset(0)
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_extent(vk::Extent3D {
                width: self.width,
                height: self.height,
                depth: 1,
            });
        let right_copy = vk::BufferImageCopy::default()
            .buffer_offset(self.eye_bytes as vk::DeviceSize)
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_extent(vk::Extent3D {
                width: self.width,
                height: self.height,
                depth: 1,
            });

        unsafe {
            vk.device.cmd_copy_buffer_to_image(
                cmd,
                self.vk_buffer,
                left.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[left_copy],
            );
            vk.device.cmd_copy_buffer_to_image(
                cmd,
                self.vk_buffer,
                right.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[right_copy],
            );
        }
        Ok(())
    }

    pub fn destroy(self, vk: &VkContext, cuda: &Arc<CudaContext>) {
        let _ = cuda.bind_to_thread();
        match self.backing {
            Backing::External { ext_mem, dev_ptr } => unsafe {
                let _ = sys::cuMemFree_v2(dev_ptr);
                let _ = sys::cuDestroyExternalMemory(ext_mem);
            },
            Backing::Staging { .. } => unsafe {
                vk.device.unmap_memory(self.vk_memory);
            },
        }
        unsafe {
            vk.device.destroy_buffer(self.vk_buffer, None);
            vk.device.free_memory(self.vk_memory, None);
        }
    }
}

fn check_cu(res: sys::CUresult, what: &str) -> Result<()> {
    if res == sys::CUresult::CUDA_SUCCESS {
        Ok(())
    } else {
        bail!("{what}: {res:?}")
    }
}

fn same_gpu_uuid(cuda: &Arc<CudaContext>, vk_uuid: &[u8; 16]) -> bool {
    let mut cu_uuid = sys::CUuuid { bytes: [0; 16] };
    let res = unsafe { sys::cuDeviceGetUuid(&mut cu_uuid, cuda.cu_device()) };
    if res != sys::CUresult::CUDA_SUCCESS {
        return false;
    }
    let bytes: [u8; 16] = std::array::from_fn(|i| cu_uuid.bytes[i] as u8);
    bytes == *vk_uuid
}

#[cfg(target_os = "linux")]
fn try_create_external(
    vk: &VkContext,
    size: vk::DeviceSize,
) -> Result<(vk::Buffer, vk::DeviceMemory, sys::CUexternalMemory, sys::CUdeviceptr)> {
    if !vk.has_external_memory_fd {
        bail!("VK_KHR_external_memory_fd not enabled");
    }
    let handle_type = vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD;
    let mut ext_buf_info = vk::ExternalMemoryBufferCreateInfo::default().handle_types(handle_type);
    let buf_info = vk::BufferCreateInfo::default()
        .size(size)
        .usage(vk::BufferUsageFlags::TRANSFER_SRC)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .push_next(&mut ext_buf_info);
    let vk_buffer = unsafe { vk.device.create_buffer(&buf_info, None) }.context("create ext buf")?;
    let req = unsafe { vk.device.get_buffer_memory_requirements(vk_buffer) };
    let mem_type = vk.find_memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;

    let mut export_info = vk::ExportMemoryAllocateInfo::default().handle_types(handle_type);
    let alloc_info = vk::MemoryAllocateInfo::default()
        .allocation_size(req.size)
        .memory_type_index(mem_type)
        .push_next(&mut export_info);
    let vk_memory = unsafe { vk.device.allocate_memory(&alloc_info, None) }
        .inspect_err(|_| unsafe { vk.device.destroy_buffer(vk_buffer, None) })
        .context("alloc ext mem")?;
    if let Err(err) = unsafe { vk.device.bind_buffer_memory(vk_buffer, vk_memory, 0) } {
        unsafe {
            vk.device.free_memory(vk_memory, None);
            vk.device.destroy_buffer(vk_buffer, None);
        }
        return Err(err.into());
    }

    let ext_fd_fn = ash::khr::external_memory_fd::Device::new(&vk.instance, &vk.device);
    let fd = unsafe {
        ext_fd_fn.get_memory_fd(
            &vk::MemoryGetFdInfoKHR::default()
                .memory(vk_memory)
                .handle_type(handle_type),
        )
    }
    .inspect_err(|_| unsafe {
        vk.device.free_memory(vk_memory, None);
        vk.device.destroy_buffer(vk_buffer, None);
    })
    .context("vkGetMemoryFdKHR")?;

    let mut desc_uninit = std::mem::MaybeUninit::<sys::CUDA_EXTERNAL_MEMORY_HANDLE_DESC>::zeroed();
    let desc = unsafe {
        let p = desc_uninit.as_mut_ptr();
        std::ptr::addr_of_mut!((*p).type_)
            .write(sys::CUexternalMemoryHandleType::CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD);
        std::ptr::addr_of_mut!((*p).handle.fd).write(fd);
        std::ptr::addr_of_mut!((*p).size).write(req.size);
        desc_uninit.assume_init()
    };

    let mut ext_mem: sys::CUexternalMemory = std::ptr::null_mut();
    let import_res = unsafe { sys::cuImportExternalMemory(&mut ext_mem, &desc) };
    if import_res != sys::CUresult::CUDA_SUCCESS {
        unsafe {
            vk.device.free_memory(vk_memory, None);
            vk.device.destroy_buffer(vk_buffer, None);
        }
        bail!("cuImportExternalMemory(OPAQUE_FD): {import_res:?}");
    }

    let mut buf_desc: sys::CUDA_EXTERNAL_MEMORY_BUFFER_DESC = unsafe { std::mem::zeroed() };
    buf_desc.offset = 0;
    buf_desc.size = size;
    let mut dev_ptr: sys::CUdeviceptr = 0;
    let map_res = unsafe { sys::cuExternalMemoryGetMappedBuffer(&mut dev_ptr, ext_mem, &buf_desc) };
    if map_res != sys::CUresult::CUDA_SUCCESS {
        unsafe {
            let _ = sys::cuDestroyExternalMemory(ext_mem);
            vk.device.free_memory(vk_memory, None);
            vk.device.destroy_buffer(vk_buffer, None);
        }
        bail!("cuExternalMemoryGetMappedBuffer: {map_res:?}");
    }
    Ok((vk_buffer, vk_memory, ext_mem, dev_ptr))
}

#[cfg(windows)]
fn try_create_external(
    vk: &VkContext,
    size: vk::DeviceSize,
) -> Result<(vk::Buffer, vk::DeviceMemory, sys::CUexternalMemory, sys::CUdeviceptr)> {
    if !vk.has_external_memory_win32 {
        bail!("VK_KHR_external_memory_win32 not enabled");
    }
    let handle_type = vk::ExternalMemoryHandleTypeFlags::OPAQUE_WIN32;
    let mut ext_buf_info = vk::ExternalMemoryBufferCreateInfo::default().handle_types(handle_type);
    let buf_info = vk::BufferCreateInfo::default()
        .size(size)
        .usage(vk::BufferUsageFlags::TRANSFER_SRC)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .push_next(&mut ext_buf_info);
    let vk_buffer = unsafe { vk.device.create_buffer(&buf_info, None) }.context("create ext buf")?;
    let req = unsafe { vk.device.get_buffer_memory_requirements(vk_buffer) };
    let mem_type = vk.find_memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;

    let mut export_info = vk::ExportMemoryAllocateInfo::default().handle_types(handle_type);
    let alloc_info = vk::MemoryAllocateInfo::default()
        .allocation_size(req.size)
        .memory_type_index(mem_type)
        .push_next(&mut export_info);
    let vk_memory = unsafe { vk.device.allocate_memory(&alloc_info, None) }
        .inspect_err(|_| unsafe { vk.device.destroy_buffer(vk_buffer, None) })
        .context("alloc ext mem")?;
    if let Err(err) = unsafe { vk.device.bind_buffer_memory(vk_buffer, vk_memory, 0) } {
        unsafe {
            vk.device.free_memory(vk_memory, None);
            vk.device.destroy_buffer(vk_buffer, None);
        }
        return Err(err.into());
    }

    let ext_win32_fn = ash::khr::external_memory_win32::Device::new(&vk.instance, &vk.device);
    let handle = unsafe {
        ext_win32_fn.get_memory_win32_handle(
            &vk::MemoryGetWin32HandleInfoKHR::default()
                .memory(vk_memory)
                .handle_type(handle_type),
        )
    }
    .inspect_err(|_| unsafe {
        vk.device.free_memory(vk_memory, None);
        vk.device.destroy_buffer(vk_buffer, None);
    })
    .context("vkGetMemoryWin32HandleKHR")?;

    let mut desc_uninit = std::mem::MaybeUninit::<sys::CUDA_EXTERNAL_MEMORY_HANDLE_DESC>::zeroed();
    let desc = unsafe {
        let p = desc_uninit.as_mut_ptr();
        std::ptr::addr_of_mut!((*p).type_)
            .write(sys::CUexternalMemoryHandleType::CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32);
        std::ptr::addr_of_mut!((*p).handle.win32.handle).write(handle as *mut std::ffi::c_void);
        std::ptr::addr_of_mut!((*p).size).write(req.size);
        desc_uninit.assume_init()
    };

    let mut ext_mem: sys::CUexternalMemory = std::ptr::null_mut();
    let import_res = unsafe { sys::cuImportExternalMemory(&mut ext_mem, &desc) };
    if import_res != sys::CUresult::CUDA_SUCCESS {
        unsafe {
            vk.device.free_memory(vk_memory, None);
            vk.device.destroy_buffer(vk_buffer, None);
        }
        bail!("cuImportExternalMemory(OPAQUE_WIN32): {import_res:?}");
    }

    let mut buf_desc: sys::CUDA_EXTERNAL_MEMORY_BUFFER_DESC = unsafe { std::mem::zeroed() };
    buf_desc.offset = 0;
    buf_desc.size = size;
    let mut dev_ptr: sys::CUdeviceptr = 0;
    let map_res = unsafe { sys::cuExternalMemoryGetMappedBuffer(&mut dev_ptr, ext_mem, &buf_desc) };
    if map_res != sys::CUresult::CUDA_SUCCESS {
        unsafe {
            let _ = sys::cuDestroyExternalMemory(ext_mem);
            vk.device.free_memory(vk_memory, None);
            vk.device.destroy_buffer(vk_buffer, None);
        }
        bail!("cuExternalMemoryGetMappedBuffer: {map_res:?}");
    }
    Ok((vk_buffer, vk_memory, ext_mem, dev_ptr))
}

#[cfg(not(any(target_os = "linux", windows)))]
fn try_create_external(
    _vk: &VkContext,
    _size: vk::DeviceSize,
) -> Result<(vk::Buffer, vk::DeviceMemory, sys::CUexternalMemory, sys::CUdeviceptr)> {
    bail!("external memory not supported on this platform")
}
