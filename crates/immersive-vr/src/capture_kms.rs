//! Zero-copy Linux DRM/KMS desktop capture (Sunshine-style):
//! DRM scanout FB (`DRM_IOCTL_MODE_GETFB2` + `PRIME_HANDLE_TO_FD`) ->
//! headless NVIDIA EGL (`EGL_PLATFORM_DEVICE_EXT` + `EGL_LINUX_DMA_BUF_EXT`) ->
//! OpenGL 3.3 HDR PQ/HLG-to-SDR tone-mapping & hardware cursor overlay ->
//! CUDA-GL interop (`cuGraphicsGLRegisterImage` + `cuMemcpy2DAsync_v2`) -> `GpuImage`.
//!
//! Never touches KWin/Wayland PipeWire screencast, avoiding compositor readback
//! overhead and KWin+NVIDIA HDR monitor black-screen flashes completely.

#![cfg(target_os = "linux")]

use crate::{
    capture::{Capture, ImagePool, LatestFrame},
    gpu::{Gpu, GpuImage},
    kms_drm::{
        read_fixed_str, recv_kms_frame, recv_with_fds, socketpair_seqpacket, DrmKmsReader,
        ExportedPlane, KmsFrame, WireInitHeader, DRM_COLORSPACE_BT2020_RGB,
        DRM_MODE_FB_MODIFIERS,
    },
};
use anyhow::{anyhow, bail, Context as _, Result};
use cudarc::driver::{sys, CudaStream, DevicePtrMut};
use std::{
    ffi::{c_char, c_uint, c_void, CStr, CString},
    os::{
        fd::{AsRawFd, OwnedFd},
        unix::process::CommandExt,
    },
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    ptr,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, OnceLock,
    },
    time::{Duration, Instant},
};

// ---- Minimal EGL / GL / CUDA-GL FFI constants & function types -------------

type EGLDisplay = *mut c_void;
type EGLContext = *mut c_void;
type EGLSurface = *mut c_void;
type EGLConfig = *mut c_void;
type EGLImageKHR = *mut c_void;
type EGLDeviceEXT = *mut c_void;
type EGLBoolean = c_uint;
type EGLint = i32;
type EGLenum = c_uint;

const EGL_FALSE: EGLBoolean = 0;
const EGL_NONE: EGLint = 0x3038;
const EGL_NO_DISPLAY: EGLDisplay = ptr::null_mut();
const EGL_NO_CONTEXT: EGLContext = ptr::null_mut();
const EGL_NO_SURFACE: EGLSurface = ptr::null_mut();
const EGL_NO_IMAGE_KHR: EGLImageKHR = ptr::null_mut();
const EGL_VENDOR: EGLint = 0x3053;
const EGL_RED_SIZE: EGLint = 0x3024;
const EGL_GREEN_SIZE: EGLint = 0x3023;
const EGL_BLUE_SIZE: EGLint = 0x3022;
const EGL_ALPHA_SIZE: EGLint = 0x3021;
const EGL_SURFACE_TYPE: EGLint = 0x3033;
const EGL_PBUFFER_BIT: EGLint = 0x0001;
const EGL_RENDERABLE_TYPE: EGLint = 0x3040;
const EGL_OPENGL_BIT: EGLint = 0x0008;
const EGL_OPENGL_API: EGLenum = 0x30A2;
const EGL_CONTEXT_MAJOR_VERSION: EGLint = 0x3098;
const EGL_CONTEXT_MINOR_VERSION: EGLint = 0x30FB;
const EGL_CONTEXT_OPENGL_PROFILE_MASK: EGLint = 0x30FD;
const EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT: EGLint = 0x0001;
const EGL_PLATFORM_DEVICE_EXT: EGLenum = 0x313F;
const EGL_DRM_DEVICE_FILE_EXT: EGLint = 0x3233;
const EGL_LINUX_DMA_BUF_EXT: EGLenum = 0x3270;
const EGL_WIDTH: EGLint = 0x3057;
const EGL_HEIGHT: EGLint = 0x3056;
const EGL_LINUX_DRM_FOURCC_EXT: EGLint = 0x3271;
const EGL_DMA_BUF_PLANE0_FD_EXT: EGLint = 0x3272;
const EGL_DMA_BUF_PLANE0_OFFSET_EXT: EGLint = 0x3273;
const EGL_DMA_BUF_PLANE0_PITCH_EXT: EGLint = 0x3274;
const EGL_DMA_BUF_PLANE1_FD_EXT: EGLint = 0x3275;
const EGL_DMA_BUF_PLANE1_OFFSET_EXT: EGLint = 0x3276;
const EGL_DMA_BUF_PLANE1_PITCH_EXT: EGLint = 0x3277;
const EGL_DMA_BUF_PLANE2_FD_EXT: EGLint = 0x3278;
const EGL_DMA_BUF_PLANE2_OFFSET_EXT: EGLint = 0x3279;
const EGL_DMA_BUF_PLANE2_PITCH_EXT: EGLint = 0x327A;
const EGL_DMA_BUF_PLANE3_FD_EXT: EGLint = 0x3440;
const EGL_DMA_BUF_PLANE3_OFFSET_EXT: EGLint = 0x3441;
const EGL_DMA_BUF_PLANE3_PITCH_EXT: EGLint = 0x3442;
const EGL_DMA_BUF_PLANE0_MODIFIER_LO_EXT: EGLint = 0x3443;
const EGL_DMA_BUF_PLANE0_MODIFIER_HI_EXT: EGLint = 0x3444;
const EGL_DMA_BUF_PLANE1_MODIFIER_LO_EXT: EGLint = 0x3445;
const EGL_DMA_BUF_PLANE1_MODIFIER_HI_EXT: EGLint = 0x3446;
const EGL_DMA_BUF_PLANE2_MODIFIER_LO_EXT: EGLint = 0x3447;
const EGL_DMA_BUF_PLANE2_MODIFIER_HI_EXT: EGLint = 0x3448;
const EGL_DMA_BUF_PLANE3_MODIFIER_LO_EXT: EGLint = 0x3449;
const EGL_DMA_BUF_PLANE3_MODIFIER_HI_EXT: EGLint = 0x344A;

const GL_TEXTURE_2D: u32 = 0x0DE1;
const GL_TEXTURE0: u32 = 0x84C0;
const GL_TEXTURE1: u32 = 0x84C1;
const GL_TEXTURE_MIN_FILTER: u32 = 0x2801;
const GL_TEXTURE_MAG_FILTER: u32 = 0x2800;
const GL_TEXTURE_WRAP_S: u32 = 0x2802;
const GL_TEXTURE_WRAP_T: u32 = 0x2803;
const GL_NEAREST: i32 = 0x2600;
const GL_LINEAR: i32 = 0x2601;
const GL_CLAMP_TO_EDGE: i32 = 0x812F;
const GL_RGBA: u32 = 0x1908;
const GL_BGRA: u32 = 0x80E1;
const GL_RGBA8: i32 = 0x8058;
const DRM_FORMAT_ARGB8888: u32 = 0x3432_5241;
const DRM_FORMAT_ABGR8888: u32 = 0x3432_4241;
const GL_R32UI: i32 = 0x8236;
const GL_RED_INTEGER: u32 = 0x8D94;
const GL_UNSIGNED_BYTE: u32 = 0x1401;
const GL_UNSIGNED_INT: u32 = 0x1405;
const GL_FRAMEBUFFER: u32 = 0x8D40;
const GL_COLOR_ATTACHMENT0: u32 = 0x8CE0;
const GL_FRAMEBUFFER_COMPLETE: u32 = 0x8CD5;
const GL_VERTEX_SHADER: u32 = 0x8B31;
const GL_FRAGMENT_SHADER: u32 = 0x8B30;
const GL_COMPILE_STATUS: u32 = 0x8B81;
const GL_LINK_STATUS: u32 = 0x8B82;
const GL_TRIANGLES: u32 = 0x0004;
const GL_TRIANGLE_STRIP: u32 = 0x0005;
const GL_BLEND: u32 = 0x0BE2;
const GL_ONE: u32 = 1;
const GL_ONE_MINUS_SRC_ALPHA: u32 = 0x0303;
const GL_DITHER: u32 = 0x0BD0;
const GL_DEPTH_TEST: u32 = 0x0B71;

const CU_GRAPHICS_REGISTER_FLAGS_READ_ONLY: u32 = 1;

type CuGraphicsGLRegisterImageFn =
    unsafe extern "C" fn(*mut sys::CUgraphicsResource, u32, u32, u32) -> sys::CUresult;

fn register_gl_image_fn() -> Result<CuGraphicsGLRegisterImageFn> {
    static FN: OnceLock<std::result::Result<CuGraphicsGLRegisterImageFn, String>> = OnceLock::new();
    FN.get_or_init(|| unsafe {
        let lib = libloading::Library::new("libcuda.so.1").map_err(|e| e.to_string())?;
        let f = *lib
            .get::<CuGraphicsGLRegisterImageFn>(b"cuGraphicsGLRegisterImage\0")
            .map_err(|e| e.to_string())?;
        std::mem::forget(lib);
        Ok(f)
    })
    .clone()
    .map_err(|e| anyhow!("cuGraphicsGLRegisterImage: {e}"))
}

fn check_cu(res: sys::CUresult, what: &str) -> Result<()> {
    if res == sys::CUresult::CUDA_SUCCESS {
        Ok(())
    } else {
        bail!("{what}: {res:?}")
    }
}

struct EglGl {
    _egl_lib: libloading::Library,
    _gl_lib: libloading::Library,
    egl_get_error: unsafe extern "C" fn() -> EGLint,
    egl_initialize: unsafe extern "C" fn(EGLDisplay, *mut EGLint, *mut EGLint) -> EGLBoolean,
    egl_terminate: unsafe extern "C" fn(EGLDisplay) -> EGLBoolean,
    egl_query_string: unsafe extern "C" fn(EGLDisplay, EGLint) -> *const c_char,
    egl_bind_api: unsafe extern "C" fn(EGLenum) -> EGLBoolean,
    egl_choose_config:
        unsafe extern "C" fn(EGLDisplay, *const EGLint, *mut EGLConfig, EGLint, *mut EGLint) -> EGLBoolean,
    egl_create_context:
        unsafe extern "C" fn(EGLDisplay, EGLConfig, EGLContext, *const EGLint) -> EGLContext,
    egl_destroy_context: unsafe extern "C" fn(EGLDisplay, EGLContext) -> EGLBoolean,
    egl_make_current:
        unsafe extern "C" fn(EGLDisplay, EGLSurface, EGLSurface, EGLContext) -> EGLBoolean,
    egl_query_devices:
        unsafe extern "C" fn(EGLint, *mut EGLDeviceEXT, *mut EGLint) -> EGLBoolean,
    egl_query_device_string: unsafe extern "C" fn(EGLDeviceEXT, EGLint) -> *const c_char,
    egl_get_platform_display:
        unsafe extern "C" fn(EGLenum, *mut c_void, *const EGLint) -> EGLDisplay,
    egl_create_image:
        unsafe extern "C" fn(EGLDisplay, EGLContext, EGLenum, *mut c_void, *const EGLint) -> EGLImageKHR,
    egl_destroy_image: unsafe extern "C" fn(EGLDisplay, EGLImageKHR) -> EGLBoolean,

    gl_egl_image_target_tex_2d: unsafe extern "C" fn(u32, EGLImageKHR),
    gl_gen_textures: unsafe extern "C" fn(i32, *mut u32),
    gl_delete_textures: unsafe extern "C" fn(i32, *const u32),
    gl_active_texture: unsafe extern "C" fn(u32),
    gl_bind_texture: unsafe extern "C" fn(u32, u32),
    gl_tex_parameteri: unsafe extern "C" fn(u32, u32, i32),
    gl_tex_image_2d:
        unsafe extern "C" fn(u32, i32, i32, i32, i32, i32, u32, u32, *const c_void),
    gl_gen_framebuffers: unsafe extern "C" fn(i32, *mut u32),
    gl_delete_framebuffers: unsafe extern "C" fn(i32, *const u32),
    gl_bind_framebuffer: unsafe extern "C" fn(u32, u32),
    gl_framebuffer_texture_2d: unsafe extern "C" fn(u32, u32, u32, u32, i32),
    gl_check_framebuffer_status: unsafe extern "C" fn(u32) -> u32,
    gl_gen_vertex_arrays: unsafe extern "C" fn(i32, *mut u32),
    gl_delete_vertex_arrays: unsafe extern "C" fn(i32, *const u32),
    gl_bind_vertex_array: unsafe extern "C" fn(u32),
    gl_create_shader: unsafe extern "C" fn(u32) -> u32,
    gl_shader_source: unsafe extern "C" fn(u32, i32, *const *const c_char, *const i32),
    gl_compile_shader: unsafe extern "C" fn(u32),
    gl_get_shaderiv: unsafe extern "C" fn(u32, u32, *mut i32),
    gl_get_shader_info_log: unsafe extern "C" fn(u32, i32, *mut i32, *mut c_char),
    gl_delete_shader: unsafe extern "C" fn(u32),
    gl_create_program: unsafe extern "C" fn() -> u32,
    gl_attach_shader: unsafe extern "C" fn(u32, u32),
    gl_link_program: unsafe extern "C" fn(u32),
    gl_get_programiv: unsafe extern "C" fn(u32, u32, *mut i32),
    gl_get_program_info_log: unsafe extern "C" fn(u32, i32, *mut i32, *mut c_char),
    gl_use_program: unsafe extern "C" fn(u32),
    gl_delete_program: unsafe extern "C" fn(u32),
    gl_get_uniform_location: unsafe extern "C" fn(u32, *const c_char) -> i32,
    gl_uniform1i: unsafe extern "C" fn(i32, i32),
    gl_uniform1f: unsafe extern "C" fn(i32, f32),
    gl_uniform4f: unsafe extern "C" fn(i32, f32, f32, f32, f32),
    gl_viewport: unsafe extern "C" fn(i32, i32, i32, i32),
    gl_disable: unsafe extern "C" fn(u32),
    gl_enable: unsafe extern "C" fn(u32),
    gl_blend_func: unsafe extern "C" fn(u32, u32),
    gl_draw_arrays: unsafe extern "C" fn(u32, i32, i32),
    gl_flush: unsafe extern "C" fn(),
}

macro_rules! load_egl_proc {
    ($get_proc:expr, $name:literal, $ty:ty) => {{
        let cname = CString::new($name).unwrap();
        let ptr = ($get_proc)(cname.as_ptr());
        if ptr.is_null() {
            bail!("missing EGL/GL proc {}", $name);
        }
        std::mem::transmute::<*const c_void, $ty>(ptr)
    }};
}

impl EglGl {
    fn load() -> Result<Self> {
        let egl_lib = unsafe { libloading::Library::new("libEGL.so.1") }
            .context("loading libEGL.so.1")?;
        let gl_lib = unsafe { libloading::Library::new("libGL.so.1") }
            .context("loading libGL.so.1")?;

        unsafe {
            let egl_get_error = *egl_lib.get(b"eglGetError\0")?;
            let egl_get_proc_address: unsafe extern "C" fn(*const c_char) -> *const c_void =
                *egl_lib.get(b"eglGetProcAddress\0")?;
            let egl_initialize = *egl_lib.get(b"eglInitialize\0")?;
            let egl_terminate = *egl_lib.get(b"eglTerminate\0")?;
            let egl_query_string = *egl_lib.get(b"eglQueryString\0")?;
            let egl_bind_api = *egl_lib.get(b"eglBindAPI\0")?;
            let egl_choose_config = *egl_lib.get(b"eglChooseConfig\0")?;
            let egl_create_context = *egl_lib.get(b"eglCreateContext\0")?;
            let egl_destroy_context = *egl_lib.get(b"eglDestroyContext\0")?;
            let egl_make_current = *egl_lib.get(b"eglMakeCurrent\0")?;

            let egl_query_devices = load_egl_proc!(egl_get_proc_address, "eglQueryDevicesEXT", _);
            let egl_query_device_string =
                load_egl_proc!(egl_get_proc_address, "eglQueryDeviceStringEXT", _);
            let egl_get_platform_display =
                load_egl_proc!(egl_get_proc_address, "eglGetPlatformDisplayEXT", _);
            let egl_create_image = load_egl_proc!(egl_get_proc_address, "eglCreateImageKHR", _);
            let egl_destroy_image = load_egl_proc!(egl_get_proc_address, "eglDestroyImageKHR", _);

            let gl_egl_image_target_tex_2d =
                load_egl_proc!(egl_get_proc_address, "glEGLImageTargetTexture2DOES", _);
            let gl_gen_textures = load_egl_proc!(egl_get_proc_address, "glGenTextures", _);
            let gl_delete_textures = load_egl_proc!(egl_get_proc_address, "glDeleteTextures", _);
            let gl_active_texture = load_egl_proc!(egl_get_proc_address, "glActiveTexture", _);
            let gl_bind_texture = load_egl_proc!(egl_get_proc_address, "glBindTexture", _);
            let gl_tex_parameteri = load_egl_proc!(egl_get_proc_address, "glTexParameteri", _);
            let gl_tex_image_2d = load_egl_proc!(egl_get_proc_address, "glTexImage2D", _);
            let gl_gen_framebuffers = load_egl_proc!(egl_get_proc_address, "glGenFramebuffers", _);
            let gl_delete_framebuffers =
                load_egl_proc!(egl_get_proc_address, "glDeleteFramebuffers", _);
            let gl_bind_framebuffer =
                load_egl_proc!(egl_get_proc_address, "glBindFramebuffer", _);
            let gl_framebuffer_texture_2d =
                load_egl_proc!(egl_get_proc_address, "glFramebufferTexture2D", _);
            let gl_check_framebuffer_status =
                load_egl_proc!(egl_get_proc_address, "glCheckFramebufferStatus", _);
            let gl_gen_vertex_arrays =
                load_egl_proc!(egl_get_proc_address, "glGenVertexArrays", _);
            let gl_delete_vertex_arrays =
                load_egl_proc!(egl_get_proc_address, "glDeleteVertexArrays", _);
            let gl_bind_vertex_array =
                load_egl_proc!(egl_get_proc_address, "glBindVertexArray", _);
            let gl_create_shader = load_egl_proc!(egl_get_proc_address, "glCreateShader", _);
            let gl_shader_source = load_egl_proc!(egl_get_proc_address, "glShaderSource", _);
            let gl_compile_shader = load_egl_proc!(egl_get_proc_address, "glCompileShader", _);
            let gl_get_shaderiv = load_egl_proc!(egl_get_proc_address, "glGetShaderiv", _);
            let gl_get_shader_info_log =
                load_egl_proc!(egl_get_proc_address, "glGetShaderInfoLog", _);
            let gl_delete_shader = load_egl_proc!(egl_get_proc_address, "glDeleteShader", _);
            let gl_create_program = load_egl_proc!(egl_get_proc_address, "glCreateProgram", _);
            let gl_attach_shader = load_egl_proc!(egl_get_proc_address, "glAttachShader", _);
            let gl_link_program = load_egl_proc!(egl_get_proc_address, "glLinkProgram", _);
            let gl_get_programiv = load_egl_proc!(egl_get_proc_address, "glGetProgramiv", _);
            let gl_get_program_info_log =
                load_egl_proc!(egl_get_proc_address, "glGetProgramInfoLog", _);
            let gl_use_program = load_egl_proc!(egl_get_proc_address, "glUseProgram", _);
            let gl_delete_program = load_egl_proc!(egl_get_proc_address, "glDeleteProgram", _);
            let gl_get_uniform_location =
                load_egl_proc!(egl_get_proc_address, "glGetUniformLocation", _);
            let gl_uniform1i = load_egl_proc!(egl_get_proc_address, "glUniform1i", _);
            let gl_uniform1f = load_egl_proc!(egl_get_proc_address, "glUniform1f", _);
            let gl_uniform4f = load_egl_proc!(egl_get_proc_address, "glUniform4f", _);
            let gl_viewport = load_egl_proc!(egl_get_proc_address, "glViewport", _);
            let gl_disable = load_egl_proc!(egl_get_proc_address, "glDisable", _);
            let gl_enable = load_egl_proc!(egl_get_proc_address, "glEnable", _);
            let gl_blend_func = load_egl_proc!(egl_get_proc_address, "glBlendFunc", _);
            let gl_draw_arrays = load_egl_proc!(egl_get_proc_address, "glDrawArrays", _);
            let gl_flush = load_egl_proc!(egl_get_proc_address, "glFlush", _);

            Ok(Self {
                _egl_lib: egl_lib,
                _gl_lib: gl_lib,
                egl_get_error,
                egl_initialize,
                egl_terminate,
                egl_query_string,
                egl_bind_api,
                egl_choose_config,
                egl_create_context,
                egl_destroy_context,
                egl_make_current,
                egl_query_devices,
                egl_query_device_string,
                egl_get_platform_display,
                egl_create_image,
                egl_destroy_image,
                gl_egl_image_target_tex_2d,
                gl_gen_textures,
                gl_delete_textures,
                gl_active_texture,
                gl_bind_texture,
                gl_tex_parameteri,
                gl_tex_image_2d,
                gl_gen_framebuffers,
                gl_delete_framebuffers,
                gl_bind_framebuffer,
                gl_framebuffer_texture_2d,
                gl_check_framebuffer_status,
                gl_gen_vertex_arrays,
                gl_delete_vertex_arrays,
                gl_bind_vertex_array,
                gl_create_shader,
                gl_shader_source,
                gl_compile_shader,
                gl_get_shaderiv,
                gl_get_shader_info_log,
                gl_delete_shader,
                gl_create_program,
                gl_attach_shader,
                gl_link_program,
                gl_get_programiv,
                gl_get_program_info_log,
                gl_use_program,
                gl_delete_program,
                gl_get_uniform_location,
                gl_uniform1i,
                gl_uniform1f,
                gl_uniform4f,
                gl_viewport,
                gl_disable,
                gl_enable,
                gl_blend_func,
                gl_draw_arrays,
                gl_flush,
            })
        }
    }
}

const MAIN_VERT_SRC: &str = r#"#version 330 core
out vec2 v_uv;
void main() {
    // Fullscreen triangle; row 0 in GL FBO matches row 0 (top) in DRM DMA-BUF & CUDA GpuImage.
    vec2 p = vec2((gl_VertexID == 1) ? 3.0 : -1.0, (gl_VertexID == 2) ? 3.0 : -1.0);
    v_uv = p * 0.5 + 0.5;
    gl_Position = vec4(p, 0.0, 1.0);
}
"#;

const MAIN_FRAG_SRC: &str = r#"#version 330 core
uniform sampler2D u_tex;
uniform int u_eotf;         // 0 = SDR, 2 = SMPTE ST 2084 PQ, 3 = HLG
uniform int u_bt2020;       // 1 = source is BT.2020
uniform int u_out_hdr;      // 1 = output 10-bit PQ BT.2020 (RGB10_A2); 0 = output SDR BGRA8
uniform float u_sdr_nits;   // KDE/desktop SDR reference white in nits
uniform float u_hdr_min;    // User-calibrated HDR black floor (0..1000 nits)
uniform float u_hdr_max;    // User-calibrated HDR peak white (0..1000 nits)
in vec2 v_uv;
out vec4 o_color;

vec3 pq_to_linear_nits(vec3 pq) {
    const float m1 = 0.1593017578125;
    const float m2 = 78.84375;
    const float c1 = 0.8359375;
    const float c2 = 18.8515625;
    const float c3 = 18.6875;
    vec3 p = pow(clamp(pq, 0.0, 1.0), vec3(1.0 / m2));
    vec3 num = max(p - vec3(c1), vec3(0.0));
    vec3 den = max(vec3(c2) - vec3(c3) * p, vec3(1e-6));
    return pow(num / den, vec3(1.0 / m1)) * 10000.0;
}

vec3 linear_nits_to_pq(vec3 nits) {
    const float m1 = 0.1593017578125;
    const float m2 = 78.84375;
    const float c1 = 0.8359375;
    const float c2 = 18.8515625;
    const float c3 = 18.6875;
    vec3 y = clamp(nits / 10000.0, 0.0, 1.0);
    vec3 ym = pow(y, vec3(m1));
    return pow((vec3(c1) + vec3(c2) * ym) / (vec3(1.0) + vec3(c3) * ym), vec3(m2));
}

vec3 hlg_to_linear_nits(vec3 e) {
    const float a = 0.17883277;
    const float b = 0.28466892;
    const float c = 0.55991073;
    vec3 v = clamp(e, 0.0, 1.0);
    vec3 lo = (v * v) / 3.0;
    vec3 hi = (exp((v - vec3(c)) / a) + vec3(b)) / 12.0;
    return mix(lo, hi, greaterThan(v, vec3(0.5))) * 1000.0;
}

float nits_to_pq_scalar(float nits) {
    const float m1 = 0.1593017578125;
    const float m2 = 78.84375;
    const float c1 = 0.8359375;
    const float c2 = 18.8515625;
    const float c3 = 18.6875;
    float y = clamp(nits / 10000.0, 0.0, 1.0);
    float ym = pow(y, m1);
    return pow((c1 + c2 * ym) / (1.0 + c3 * ym), m2);
}

float srgb_to_linear_scalar(float c) {
    float x = clamp(c, 0.0, 1.0);
    return (x <= 0.04045) ? (x / 12.92) : pow((x + 0.055) / 1.055, 2.4);
}

vec3 linear_to_srgb(vec3 l) {
    vec3 x = clamp(l, 0.0, 1.0);
    vec3 lo = 12.92 * x;
    vec3 hi = 1.055 * pow(x, vec3(1.0 / 2.4)) - 0.055;
    return mix(lo, hi, greaterThan(x, vec3(0.0031308)));
}

float pq_to_nits_scalar(float pq) {
    const float m1 = 0.1593017578125;
    const float m2 = 78.84375;
    const float c1 = 0.8359375;
    const float c2 = 18.8515625;
    const float c3 = 18.6875;
    float p = pow(clamp(pq, 0.0, 1.0), 1.0 / m2);
    float num = max(p - c1, 0.0);
    float den = max(c2 - c3 * p, 1e-6);
    return pow(num / den, 1.0 / m1) * 10000.0;
}

// ITU-R BT.2390-9 EETF (libplacebo knee_offset = 1.0) for fixed HDR -> SDR mapping.
// Maps [0..src_max_nits] smoothly into linear SDR [0..1] anchored to desktop SDR white,
// preventing highlight overexposure up to 1000 nits without darkening normal desktop UI.
float bt2390_hdr_to_sdr(float sig_nits, float dst_max_nits, float src_max_nits) {
    if (sig_nits <= 0.0) {
        return 0.0;
    }
    float s_max = nits_to_pq_scalar(src_max_nits);
    float d_max = nits_to_pq_scalar(dst_max_nits);
    float e_in = nits_to_pq_scalar(min(sig_nits, src_max_nits));
    float E1 = clamp(e_in / max(s_max, 1e-6), 0.0, 1.0);
    float maxLum = clamp(d_max / max(s_max, 1e-6), 0.05, 1.0);
    float KS = clamp(2.0 * maxLum - 1.0, 0.0, maxLum); // libplacebo knee_offset = 1.0
    float E2 = E1;
    if (E1 >= KS) {
        float T = (E1 - KS) / max(1.0 - KS, 1e-6);
        float T2 = T * T;
        float T3 = T2 * T;
        E2 = (2.0 * T3 - 3.0 * T2 + 1.0) * KS
           + (T3 - 2.0 * T2 + T) * (1.0 - KS)
           + (-2.0 * T3 + 3.0 * T2) * maxLum;
    }
    float out_nits = pq_to_nits_scalar(E2 * s_max);
    return clamp(out_nits / max(dst_max_nits, 1.0), 0.0, 1.0);
}

vec3 gamut_clip(vec3 rgb, float luma) {
    float lo = min(min(rgb.r, rgb.g), rgb.b);
    if (lo < 0.0) {
        float t = luma / max(luma - lo, 1e-5);
        rgb = mix(vec3(luma), rgb, clamp(t, 0.0, 1.0));
    }
    float hi = max(max(rgb.r, rgb.g), rgb.b);
    if (hi > 1.0) {
        float t = (1.0 - luma) / max(hi - luma, 1e-5);
        rgb = mix(vec3(luma), rgb, clamp(t, 0.0, 1.0));
    }
    return clamp(rgb, 0.0, 1.0);
}

void main() {
    vec3 rgb = texture(u_tex, v_uv).rgb;
    if (u_out_hdr != 0) {
        // Output 10-bit PQ BT.2020 directly into GL_RGB10_A2 (R, G, B, 1).
        if (u_eotf == 3) {
            vec3 nits = hlg_to_linear_nits(rgb);
            rgb = linear_nits_to_pq(nits);
        }
        o_color = vec4(clamp(rgb, 0.0, 1.0), 1.0);
        return;
    }

    // Fixed HDR -> SDR mapping (BGRA8): ITU-R BT.2390-9 EETF on MaxRGB with
    // luminance-preserving BT.2020 -> Rec.709 colorimetric gamut clipping.
    if (u_eotf == 2 || u_eotf == 3) {
        vec3 nits = (u_eotf == 2) ? pq_to_linear_nits(rgb) : hlg_to_linear_nits(rgb);
        nits = max(nits, vec3(0.0));
        float sig = max(max(nits.r, nits.g), nits.b);
        float dst_max = max(u_sdr_nits * 1.35, 145.0);
        vec3 lin = vec3(0.0);
        if (sig > 1e-5) {
            float mapped = bt2390_hdr_to_sdr(sig, dst_max, 1000.0);
            lin = nits * (mapped / sig);
        }
        if (u_bt2020 != 0) {
            float luma = dot(lin, vec3(0.2627, 0.6780, 0.0593));
            const mat3 m = mat3(
                 1.6604910, -0.1245505, -0.0181508,
                -0.5876411,  1.1328999, -0.1005789,
                -0.0728499, -0.0083494,  1.1187297
            );
            lin = gamut_clip(m * lin, luma);
        }
        rgb = linear_to_srgb(clamp(lin, 0.0, 1.0));
    }
    // GL_RGBA8 target read by CUDA as BGRA bytes -> swizzle to (B, G, R, 1).
    o_color = vec4(rgb.b, rgb.g, rgb.r, 1.0);
}
"#;

const CURSOR_VERT_SRC: &str = r#"#version 330 core
uniform vec4 u_rect; // (x0_ndc, y0_ndc, w_ndc, h_ndc)
out vec2 v_uv;
void main() {
    vec2 uv = vec2(float(gl_VertexID & 1), float((gl_VertexID >> 1) & 1));
    v_uv = uv;
    gl_Position = vec4(u_rect.xy + uv * u_rect.zw, 0.0, 1.0);
}
"#;

const CURSOR_FRAG_SRC: &str = r#"#version 330 core
uniform sampler2D u_tex;
uniform int u_out_hdr;
uniform float u_sdr_nits;
in vec2 v_uv;
out vec4 o_color;

vec3 srgb_to_linear(vec3 c) {
    vec3 x = clamp(c, 0.0, 1.0);
    return mix(x / 12.92, pow((x + 0.055) / 1.055, vec3(2.4)), greaterThan(x, vec3(0.04045)));
}

vec3 linear_nits_to_pq(vec3 nits) {
    const float m1 = 0.1593017578125;
    const float m2 = 78.84375;
    const float c1 = 0.8359375;
    const float c2 = 18.8515625;
    const float c3 = 18.6875;
    vec3 y = clamp(nits / 10000.0, 0.0, 1.0);
    vec3 ym = pow(y, vec3(m1));
    return pow((vec3(c1) + vec3(c2) * ym) / (vec3(1.0) + vec3(c3) * ym), vec3(m2));
}

void main() {
    vec4 c = texture(u_tex, v_uv);
    if (u_out_hdr != 0) {
        // Convert premultiplied sRGB cursor -> BT.2020 PQ at SDR white nits.
        float a = max(c.a, 1e-4);
        vec3 straight = clamp(c.rgb / a, 0.0, 1.0);
        vec3 lin709 = srgb_to_linear(straight) * max(u_sdr_nits, 80.0);
        const mat3 m709_to_2020 = mat3(
            0.6274040, 0.0690970, 0.0163916,
            0.3292820, 0.9195400, 0.0880132,
            0.0433136, 0.0113612, 0.8955950
        );
        vec3 pq = linear_nits_to_pq(max(m709_to_2020 * lin709, vec3(0.0)));
        o_color = vec4(pq * c.a, c.a);
    } else {
        // DRM cursor buffers are premultiplied ARGB/ABGR -> swizzle to BGRA.
        o_color = vec4(c.b, c.g, c.r, c.a);
    }
}
"#;

const MAIN_HDR_FRAG_SRC: &str = r#"#version 330 core
uniform sampler2D u_tex;
uniform sampler2D u_cursor_tex;
uniform int u_eotf;         // 0 = SDR, 2 = SMPTE ST 2084 PQ, 3 = HLG
uniform int u_has_cursor;
uniform vec4 u_cursor_uv;   // (x0_uv, y0_uv, w_uv, h_uv)
uniform float u_sdr_nits;
in vec2 v_uv;
out uint o_packed;

vec3 srgb_to_linear(vec3 c) {
    vec3 x = clamp(c, 0.0, 1.0);
    return mix(x / 12.92, pow((x + 0.055) / 1.055, vec3(2.4)), greaterThan(x, vec3(0.04045)));
}

vec3 hlg_to_linear_nits(vec3 e) {
    const float a = 0.17883277;
    const float b = 0.28466892;
    const float c = 0.55991073;
    vec3 v = clamp(e, 0.0, 1.0);
    vec3 lo = (v * v) / 3.0;
    vec3 hi = (exp((v - vec3(c)) / a) + vec3(b)) / 12.0;
    return mix(lo, hi, greaterThan(v, vec3(0.5))) * 1000.0;
}

vec3 linear_nits_to_pq(vec3 nits) {
    const float m1 = 0.1593017578125;
    const float m2 = 78.84375;
    const float c1 = 0.8359375;
    const float c2 = 18.8515625;
    const float c3 = 18.6875;
    vec3 y = clamp(nits / 10000.0, 0.0, 1.0);
    vec3 ym = pow(y, vec3(m1));
    return pow((vec3(c1) + vec3(c2) * ym) / (vec3(1.0) + vec3(c3) * ym), vec3(m2));
}

void main() {
    vec3 pq = texture(u_tex, v_uv).rgb;
    if (u_eotf == 3) {
        pq = linear_nits_to_pq(hlg_to_linear_nits(pq));
    }
    if (u_has_cursor != 0) {
        vec2 cuv = (v_uv - u_cursor_uv.xy) / u_cursor_uv.zw;
        if (cuv.x >= 0.0 && cuv.x <= 1.0 && cuv.y >= 0.0 && cuv.y <= 1.0) {
            vec4 c = texture(u_cursor_tex, cuv);
            if (c.a > 0.002) {
                vec3 straight = clamp(c.rgb / max(c.a, 1e-4), 0.0, 1.0);
                vec3 lin709 = srgb_to_linear(straight) * max(u_sdr_nits, 80.0);
                const mat3 m709_to_2020 = mat3(
                    0.6274040, 0.0690970, 0.0163916,
                    0.3292820, 0.9195400, 0.0880132,
                    0.0433136, 0.0113612, 0.8955950
                );
                vec3 cpq = linear_nits_to_pq(max(m709_to_2020 * lin709, vec3(0.0)));
                pq = pq * (1.0 - c.a) + cpq * c.a;
            }
        }
    }
    vec3 q = clamp(pq, 0.0, 1.0) * 1023.0 + 0.5;
    uint r10 = uint(q.r) & 0x3FFu;
    uint g10 = uint(q.g) & 0x3FFu;
    uint b10 = uint(q.b) & 0x3FFu;
    o_packed = r10 | (g10 << 10u) | (b10 << 20u) | (3u << 30u);
}
"#;

/// Headless EGL + OpenGL 3.3 + CUDA-GL interop blitter for DMA-BUF scanout frames
/// supporting both 8-bit SDR (`GL_RGBA8`) and 10-bit PQ BT.2020 HDR (`GL_R32UI` packed `RGB10_A2`).
struct EglCudaBlitter {
    api: EglGl,
    dpy: EGLDisplay,
    ctx: EGLContext,
    vao: u32,
    main_prog: u32,
    u_eotf: i32,
    u_bt2020: i32,
    u_out_hdr: i32,
    u_sdr_nits: i32,
    u_hdr_min: i32,
    u_hdr_max: i32,
    hdr_prog: u32,
    u_hdr_eotf: i32,
    u_hdr_has_cursor: i32,
    u_hdr_cursor_uv: i32,
    u_hdr_sdr_nits: i32,
    cursor_prog: u32,
    u_cursor_rect: i32,
    u_cursor_out_hdr: i32,
    u_cursor_sdr_nits: i32,
    src_tex: u32,
    cursor_tex: u32,
    last_cursor_fb_id: u32,
    dst_tex_sdr: u32,
    fbo_sdr: u32,
    cuda_res_sdr: sys::CUgraphicsResource,
    dst_tex_hdr: u32,
    fbo_hdr: u32,
    cuda_res_hdr: sys::CUgraphicsResource,
    width: usize,
    height: usize,
}

impl EglCudaBlitter {
    fn new(card_path: &str, width: usize, height: usize, gpu: &Gpu) -> Result<Self> {
        let api = EglGl::load()?;

        // Pick the EGL device matching `card_path` (or NVIDIA vendor on hybrid systems).
        let mut num_devs: EGLint = 0;
        let ok = unsafe { (api.egl_query_devices)(0, ptr::null_mut(), &mut num_devs) };
        if ok == EGL_FALSE || num_devs <= 0 {
            bail!("eglQueryDevicesEXT returned no devices");
        }
        let mut devs = vec![ptr::null_mut(); num_devs as usize];
        let ok = unsafe { (api.egl_query_devices)(num_devs, devs.as_mut_ptr(), &mut num_devs) };
        if ok == EGL_FALSE || num_devs <= 0 {
            bail!("eglQueryDevicesEXT failed");
        }

        let mut chosen_dpy = EGL_NO_DISPLAY;
        let mut fallback_nv_dpy = EGL_NO_DISPLAY;
        for &dev in &devs[..num_devs as usize] {
            let drm_file = unsafe {
                let p = (api.egl_query_device_string)(dev, EGL_DRM_DEVICE_FILE_EXT);
                (!p.is_null())
                    .then(|| CStr::from_ptr(p).to_string_lossy().into_owned())
                    .unwrap_or_default()
            };
            let dpy =
                unsafe { (api.egl_get_platform_display)(EGL_PLATFORM_DEVICE_EXT, dev, ptr::null()) };
            if dpy == EGL_NO_DISPLAY {
                continue;
            }
            let (mut maj, mut min) = (0, 0);
            if unsafe { (api.egl_initialize)(dpy, &mut maj, &mut min) } == EGL_FALSE {
                continue;
            }
            let vendor = unsafe {
                let p = (api.egl_query_string)(dpy, EGL_VENDOR);
                (!p.is_null())
                    .then(|| CStr::from_ptr(p).to_string_lossy().into_owned())
                    .unwrap_or_default()
            };
            let matches_card = !card_path.is_empty() && drm_file == card_path;
            let is_nv = vendor.to_ascii_lowercase().contains("nvidia");
            if matches_card && is_nv {
                chosen_dpy = dpy;
                break;
            }
            if is_nv && fallback_nv_dpy == EGL_NO_DISPLAY {
                fallback_nv_dpy = dpy;
            } else {
                unsafe { (api.egl_terminate)(dpy) };
            }
        }
        let dpy = if chosen_dpy != EGL_NO_DISPLAY {
            if fallback_nv_dpy != EGL_NO_DISPLAY && fallback_nv_dpy != chosen_dpy {
                unsafe { (api.egl_terminate)(fallback_nv_dpy) };
            }
            chosen_dpy
        } else if fallback_nv_dpy != EGL_NO_DISPLAY {
            fallback_nv_dpy
        } else {
            bail!("no NVIDIA EGL device found for KMS capture (card={card_path})");
        };

        if unsafe { (api.egl_bind_api)(EGL_OPENGL_API) } == EGL_FALSE {
            unsafe { (api.egl_terminate)(dpy) };
            bail!("eglBindAPI(EGL_OPENGL_API) failed");
        }
        let cfg_attrs = [
            EGL_SURFACE_TYPE,
            EGL_PBUFFER_BIT,
            EGL_RENDERABLE_TYPE,
            EGL_OPENGL_BIT,
            EGL_RED_SIZE,
            8,
            EGL_GREEN_SIZE,
            8,
            EGL_BLUE_SIZE,
            8,
            EGL_ALPHA_SIZE,
            8,
            EGL_NONE,
        ];
        let mut cfg: EGLConfig = ptr::null_mut();
        let mut num_cfg: EGLint = 0;
        let ok = unsafe {
            (api.egl_choose_config)(dpy, cfg_attrs.as_ptr(), &mut cfg, 1, &mut num_cfg)
        };
        if ok == EGL_FALSE || num_cfg == 0 {
            unsafe { (api.egl_terminate)(dpy) };
            bail!("eglChooseConfig failed");
        }
        let ctx_attrs = [
            EGL_CONTEXT_MAJOR_VERSION,
            3,
            EGL_CONTEXT_MINOR_VERSION,
            3,
            EGL_CONTEXT_OPENGL_PROFILE_MASK,
            EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT,
            EGL_NONE,
        ];
        let ctx = unsafe { (api.egl_create_context)(dpy, cfg, EGL_NO_CONTEXT, ctx_attrs.as_ptr()) };
        if ctx == EGL_NO_CONTEXT {
            unsafe { (api.egl_terminate)(dpy) };
            bail!("eglCreateContext(OpenGL 3.3 Core) failed");
        }
        if unsafe { (api.egl_make_current)(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, ctx) } == EGL_FALSE {
            unsafe {
                (api.egl_destroy_context)(dpy, ctx);
                (api.egl_terminate)(dpy);
            }
            bail!("eglMakeCurrent(surfaceless) failed");
        }

        let main_prog = build_program(&api, MAIN_VERT_SRC, MAIN_FRAG_SRC)?;
        let hdr_prog = build_program(&api, MAIN_VERT_SRC, MAIN_HDR_FRAG_SRC)?;
        let cursor_prog = build_program(&api, CURSOR_VERT_SRC, CURSOR_FRAG_SRC)?;

        let (
            mut vao,
            mut src_tex,
            mut cursor_tex,
            mut dst_tex_sdr,
            mut fbo_sdr,
            mut dst_tex_hdr,
            mut fbo_hdr,
        ) = (0, 0, 0, 0, 0, 0, 0);
        unsafe {
            (api.gl_gen_vertex_arrays)(1, &mut vao);
            (api.gl_bind_vertex_array)(vao);

            (api.gl_gen_textures)(1, &mut src_tex);
            (api.gl_bind_texture)(GL_TEXTURE_2D, src_tex);
            (api.gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
            (api.gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
            (api.gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
            (api.gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);

            (api.gl_gen_textures)(1, &mut cursor_tex);
            (api.gl_bind_texture)(GL_TEXTURE_2D, cursor_tex);
            (api.gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
            (api.gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
            (api.gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
            (api.gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);

            // SDR target: GL_RGBA8 (swizzled BGRA bytes)
            (api.gl_gen_textures)(1, &mut dst_tex_sdr);
            (api.gl_bind_texture)(GL_TEXTURE_2D, dst_tex_sdr);
            (api.gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
            (api.gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
            (api.gl_tex_image_2d)(
                GL_TEXTURE_2D,
                0,
                GL_RGBA8,
                width as i32,
                height as i32,
                0,
                GL_RGBA,
                GL_UNSIGNED_BYTE,
                ptr::null(),
            );
            (api.gl_gen_framebuffers)(1, &mut fbo_sdr);
            (api.gl_bind_framebuffer)(GL_FRAMEBUFFER, fbo_sdr);
            (api.gl_framebuffer_texture_2d)(
                GL_FRAMEBUFFER,
                GL_COLOR_ATTACHMENT0,
                GL_TEXTURE_2D,
                dst_tex_sdr,
                0,
            );
            let status = (api.gl_check_framebuffer_status)(GL_FRAMEBUFFER);
            if status != GL_FRAMEBUFFER_COMPLETE {
                bail!("KMS SDR FBO incomplete: 0x{status:x}");
            }

            // HDR target: GL_R32UI (CUDA-GL interop compatible packed 10-bit PQ RGB10_A2, 4 bytes/px)
            (api.gl_gen_textures)(1, &mut dst_tex_hdr);
            (api.gl_bind_texture)(GL_TEXTURE_2D, dst_tex_hdr);
            (api.gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
            (api.gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
            (api.gl_tex_image_2d)(
                GL_TEXTURE_2D,
                0,
                GL_R32UI,
                width as i32,
                height as i32,
                0,
                GL_RED_INTEGER,
                GL_UNSIGNED_INT,
                ptr::null(),
            );
            (api.gl_gen_framebuffers)(1, &mut fbo_hdr);
            (api.gl_bind_framebuffer)(GL_FRAMEBUFFER, fbo_hdr);
            (api.gl_framebuffer_texture_2d)(
                GL_FRAMEBUFFER,
                GL_COLOR_ATTACHMENT0,
                GL_TEXTURE_2D,
                dst_tex_hdr,
                0,
            );
            let status = (api.gl_check_framebuffer_status)(GL_FRAMEBUFFER);
            if status != GL_FRAMEBUFFER_COMPLETE {
                bail!("KMS HDR FBO incomplete: 0x{status:x}");
            }

            (api.gl_disable)(GL_DEPTH_TEST);
            (api.gl_disable)(GL_DITHER);
        }

        // Bind CUDA context on this thread and register both FBO textures once for zero-copy copy.
        gpu.context()
            .bind_to_thread()
            .map_err(|e| anyhow!("CUDA bind_to_thread: {e:?}"))?;
        let mut cuda_res_sdr: sys::CUgraphicsResource = ptr::null_mut();
        let mut cuda_res_hdr: sys::CUgraphicsResource = ptr::null_mut();
        let reg = register_gl_image_fn()?;
        unsafe {
            check_cu(
                reg(
                    &mut cuda_res_sdr,
                    dst_tex_sdr,
                    GL_TEXTURE_2D,
                    CU_GRAPHICS_REGISTER_FLAGS_READ_ONLY,
                ),
                "cuGraphicsGLRegisterImage(SDR)",
            )?;
            check_cu(
                sys::cuGraphicsResourceSetMapFlags_v2(
                    cuda_res_sdr,
                    sys::CUgraphicsMapResourceFlags::CU_GRAPHICS_MAP_RESOURCE_FLAGS_READ_ONLY as u32,
                ),
                "cuGraphicsResourceSetMapFlags_v2(SDR)",
            )?;
            check_cu(
                reg(
                    &mut cuda_res_hdr,
                    dst_tex_hdr,
                    GL_TEXTURE_2D,
                    CU_GRAPHICS_REGISTER_FLAGS_READ_ONLY,
                ),
                "cuGraphicsGLRegisterImage(HDR RGB10_A2)",
            )?;
            check_cu(
                sys::cuGraphicsResourceSetMapFlags_v2(
                    cuda_res_hdr,
                    sys::CUgraphicsMapResourceFlags::CU_GRAPHICS_MAP_RESOURCE_FLAGS_READ_ONLY as u32,
                ),
                "cuGraphicsResourceSetMapFlags_v2(HDR)",
            )?;
        }

        let u_eotf = unsafe { (api.gl_get_uniform_location)(main_prog, c"u_eotf".as_ptr()) };
        let u_bt2020 = unsafe { (api.gl_get_uniform_location)(main_prog, c"u_bt2020".as_ptr()) };
        let u_out_hdr = unsafe { (api.gl_get_uniform_location)(main_prog, c"u_out_hdr".as_ptr()) };
        let u_sdr_nits = unsafe { (api.gl_get_uniform_location)(main_prog, c"u_sdr_nits".as_ptr()) };
        let u_hdr_min = unsafe { (api.gl_get_uniform_location)(main_prog, c"u_hdr_min".as_ptr()) };
        let u_hdr_max = unsafe { (api.gl_get_uniform_location)(main_prog, c"u_hdr_max".as_ptr()) };
        let u_hdr_eotf = unsafe { (api.gl_get_uniform_location)(hdr_prog, c"u_eotf".as_ptr()) };
        let u_hdr_has_cursor =
            unsafe { (api.gl_get_uniform_location)(hdr_prog, c"u_has_cursor".as_ptr()) };
        let u_hdr_cursor_uv =
            unsafe { (api.gl_get_uniform_location)(hdr_prog, c"u_cursor_uv".as_ptr()) };
        let u_hdr_sdr_nits =
            unsafe { (api.gl_get_uniform_location)(hdr_prog, c"u_sdr_nits".as_ptr()) };
        let u_cursor_rect =
            unsafe { (api.gl_get_uniform_location)(cursor_prog, c"u_rect".as_ptr()) };
        let u_cursor_out_hdr =
            unsafe { (api.gl_get_uniform_location)(cursor_prog, c"u_out_hdr".as_ptr()) };
        let u_cursor_sdr_nits =
            unsafe { (api.gl_get_uniform_location)(cursor_prog, c"u_sdr_nits".as_ptr()) };
        unsafe {
            (api.gl_use_program)(main_prog);
            let u_tex = (api.gl_get_uniform_location)(main_prog, c"u_tex".as_ptr());
            (api.gl_uniform1i)(u_tex, 0);
            (api.gl_use_program)(hdr_prog);
            let u_htex = (api.gl_get_uniform_location)(hdr_prog, c"u_tex".as_ptr());
            let u_hctex = (api.gl_get_uniform_location)(hdr_prog, c"u_cursor_tex".as_ptr());
            (api.gl_uniform1i)(u_htex, 0);
            (api.gl_uniform1i)(u_hctex, 1);
            (api.gl_use_program)(cursor_prog);
            let u_ctex = (api.gl_get_uniform_location)(cursor_prog, c"u_tex".as_ptr());
            (api.gl_uniform1i)(u_ctex, 0);
        }

        Ok(Self {
            api,
            dpy,
            ctx,
            vao,
            main_prog,
            u_eotf,
            u_bt2020,
            u_out_hdr,
            u_sdr_nits,
            u_hdr_min,
            u_hdr_max,
            hdr_prog,
            u_hdr_eotf,
            u_hdr_has_cursor,
            u_hdr_cursor_uv,
            u_hdr_sdr_nits,
            cursor_prog,
            u_cursor_rect,
            u_cursor_out_hdr,
            u_cursor_sdr_nits,
            src_tex,
            cursor_tex,
            last_cursor_fb_id: 0,
            dst_tex_sdr,
            fbo_sdr,
            cuda_res_sdr,
            dst_tex_hdr,
            fbo_hdr,
            cuda_res_hdr,
            width,
            height,
        })
    }

    fn create_dmabuf_image(&self, plane: &ExportedPlane) -> Result<EGLImageKHR> {
        let mut attrs: Vec<EGLint> = Vec::with_capacity(48);
        attrs.extend_from_slice(&[
            EGL_WIDTH,
            plane.width as EGLint,
            EGL_HEIGHT,
            plane.height as EGLint,
            EGL_LINUX_DRM_FOURCC_EXT,
            plane.fourcc as EGLint,
        ]);
        let has_mod = (plane.flags & DRM_MODE_FB_MODIFIERS) != 0;
        const PLANE_KEYS: [(EGLint, EGLint, EGLint, EGLint, EGLint); 4] = [
            (
                EGL_DMA_BUF_PLANE0_FD_EXT,
                EGL_DMA_BUF_PLANE0_OFFSET_EXT,
                EGL_DMA_BUF_PLANE0_PITCH_EXT,
                EGL_DMA_BUF_PLANE0_MODIFIER_LO_EXT,
                EGL_DMA_BUF_PLANE0_MODIFIER_HI_EXT,
            ),
            (
                EGL_DMA_BUF_PLANE1_FD_EXT,
                EGL_DMA_BUF_PLANE1_OFFSET_EXT,
                EGL_DMA_BUF_PLANE1_PITCH_EXT,
                EGL_DMA_BUF_PLANE1_MODIFIER_LO_EXT,
                EGL_DMA_BUF_PLANE1_MODIFIER_HI_EXT,
            ),
            (
                EGL_DMA_BUF_PLANE2_FD_EXT,
                EGL_DMA_BUF_PLANE2_OFFSET_EXT,
                EGL_DMA_BUF_PLANE2_PITCH_EXT,
                EGL_DMA_BUF_PLANE2_MODIFIER_LO_EXT,
                EGL_DMA_BUF_PLANE2_MODIFIER_HI_EXT,
            ),
            (
                EGL_DMA_BUF_PLANE3_FD_EXT,
                EGL_DMA_BUF_PLANE3_OFFSET_EXT,
                EGL_DMA_BUF_PLANE3_PITCH_EXT,
                EGL_DMA_BUF_PLANE3_MODIFIER_LO_EXT,
                EGL_DMA_BUF_PLANE3_MODIFIER_HI_EXT,
            ),
        ];
        for i in 0..(plane.num_planes as usize).min(plane.fds.len()).min(4) {
            let (k_fd, k_off, k_pitch, k_mlo, k_mhi) = PLANE_KEYS[i];
            attrs.extend_from_slice(&[
                k_fd,
                plane.fds[i].as_raw_fd(),
                k_off,
                plane.offsets[i] as EGLint,
                k_pitch,
                plane.pitches[i] as EGLint,
            ]);
            if has_mod {
                let m = plane.modifiers[i];
                attrs.extend_from_slice(&[k_mlo, (m & 0xFFFF_FFFF) as EGLint, k_mhi, (m >> 32) as EGLint]);
            }
        }
        attrs.push(EGL_NONE);
        let img = unsafe {
            (self.api.egl_create_image)(
                self.dpy,
                EGL_NO_CONTEXT,
                EGL_LINUX_DMA_BUF_EXT,
                ptr::null_mut(),
                attrs.as_ptr(),
            )
        };
        if img == EGL_NO_IMAGE_KHR {
            let err = unsafe { (self.api.egl_get_error)() };
            bail!(
                "eglCreateImageKHR(DMA_BUF {}x{} fourcc=0x{:08x} mod=0x{:x}) failed: 0x{err:x}",
                plane.width,
                plane.height,
                plane.fourcc,
                plane.modifiers[0]
            );
        }
        Ok(img)
    }

    /// Upload a linear AR24/AB24 cursor DMA-BUF via mmap + glTexImage2D (cached by `fb_id` so
    /// steady-state frames incur zero PCIe readback while keeping cursor alpha 100% intact).
    fn upload_linear_cursor(&mut self, cur: &ExportedPlane) -> bool {
        if cur.fds.is_empty() || cur.width == 0 || cur.height == 0 {
            return false;
        }
        let has_mod = (cur.flags & DRM_MODE_FB_MODIFIERS) != 0;
        if has_mod && cur.modifiers[0] != 0 {
            return false;
        }
        if cur.fb_id != 0 && cur.fb_id == self.last_cursor_fb_id {
            return true;
        }
        let gl_fmt = match cur.fourcc {
            DRM_FORMAT_ARGB8888 => GL_BGRA,
            DRM_FORMAT_ABGR8888 => GL_RGBA,
            _ => return false,
        };
        let pitch = cur.pitches[0] as usize;
        let row_bytes = cur.width as usize * 4;
        if pitch < row_bytes {
            return false;
        }
        let map_len = cur.offsets[0] as usize + pitch * cur.height as usize;
        // SAFETY: read-only mmap of a valid linear DMA-BUF fd, unmapped immediately after upload.
        let ptr = unsafe {
            libc::mmap(
                ptr::null_mut(),
                map_len,
                libc::PROT_READ,
                libc::MAP_SHARED,
                cur.fds[0].as_raw_fd(),
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return false;
        }
        let base = unsafe { (ptr as *const u8).add(cur.offsets[0] as usize) };
        unsafe {
            (self.api.gl_active_texture)(GL_TEXTURE1);
            (self.api.gl_bind_texture)(GL_TEXTURE_2D, self.cursor_tex);
            if pitch == row_bytes {
                (self.api.gl_tex_image_2d)(
                    GL_TEXTURE_2D,
                    0,
                    GL_RGBA8,
                    cur.width as i32,
                    cur.height as i32,
                    0,
                    gl_fmt,
                    GL_UNSIGNED_BYTE,
                    base.cast(),
                );
            } else {
                let mut tight = vec![0u8; row_bytes * cur.height as usize];
                for y in 0..cur.height as usize {
                    ptr::copy_nonoverlapping(
                        base.add(y * pitch),
                        tight.as_mut_ptr().add(y * row_bytes),
                        row_bytes,
                    );
                }
                (self.api.gl_tex_image_2d)(
                    GL_TEXTURE_2D,
                    0,
                    GL_RGBA8,
                    cur.width as i32,
                    cur.height as i32,
                    0,
                    gl_fmt,
                    GL_UNSIGNED_BYTE,
                    tight.as_ptr().cast(),
                );
            }
            (self.api.gl_active_texture)(GL_TEXTURE0);
            libc::munmap(ptr, map_len);
        }
        self.last_cursor_fb_id = cur.fb_id;
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn import_and_copy(
        &mut self,
        frame: &KmsFrame,
        out_hdr: bool,
        sdr_white_nits: f32,
        hdr_min_nits: f32,
        hdr_max_nits: f32,
        stream: &CudaStream,
        target: &mut GpuImage,
    ) -> Result<()> {
        let primary_img = self.create_dmabuf_image(&frame.primary)?;
        let mut cursor_img: Option<EGLImageKHR> = None;
        let mut cursor_ready = false;
        if let Some(cur) = frame.cursor.as_ref() {
            if frame.cursor_w > 0 && frame.cursor_h > 0 {
                if self.upload_linear_cursor(cur) {
                    cursor_ready = true;
                } else if let Ok(cimg) = self.create_dmabuf_image(cur) {
                    unsafe {
                        (self.api.gl_active_texture)(GL_TEXTURE1);
                        (self.api.gl_bind_texture)(GL_TEXTURE_2D, self.cursor_tex);
                        (self.api.gl_egl_image_target_tex_2d)(GL_TEXTURE_2D, cimg);
                        (self.api.gl_active_texture)(GL_TEXTURE0);
                    }
                    cursor_img = Some(cimg);
                    cursor_ready = true;
                }
            }
        }

        let fbo = if out_hdr { self.fbo_hdr } else { self.fbo_sdr };
        let mut cuda_res = if out_hdr {
            self.cuda_res_hdr
        } else {
            self.cuda_res_sdr
        };

        unsafe {
            (self.api.gl_bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (self.api.gl_viewport)(0, 0, self.width as i32, self.height as i32);
            (self.api.gl_bind_vertex_array)(self.vao);
            (self.api.gl_disable)(GL_BLEND);

            // 1. Primary scanout plane -> 10-bit PQ BT.2020 HDR (GL_R32UI) or fixed SDR BGRA8.
            (self.api.gl_active_texture)(GL_TEXTURE0);
            (self.api.gl_bind_texture)(GL_TEXTURE_2D, self.src_tex);
            (self.api.gl_egl_image_target_tex_2d)(GL_TEXTURE_2D, primary_img);

            if out_hdr {
                (self.api.gl_use_program)(self.hdr_prog);
                (self.api.gl_uniform1i)(self.u_hdr_eotf, frame.hdr_eotf as i32);
                (self.api.gl_uniform1i)(self.u_hdr_has_cursor, i32::from(cursor_ready));
                if cursor_ready {
                    let x0 = frame.cursor_x as f32 / self.width as f32;
                    let y0 = frame.cursor_y as f32 / self.height as f32;
                    let w = frame.cursor_w as f32 / self.width as f32;
                    let h = frame.cursor_h as f32 / self.height as f32;
                    (self.api.gl_uniform4f)(self.u_hdr_cursor_uv, x0, y0, w, h);
                }
                (self.api.gl_uniform1f)(self.u_hdr_sdr_nits, sdr_white_nits);
                (self.api.gl_draw_arrays)(GL_TRIANGLES, 0, 3);
            } else {
                (self.api.gl_use_program)(self.main_prog);
                (self.api.gl_uniform1i)(self.u_eotf, frame.hdr_eotf as i32);
                (self.api.gl_uniform1i)(
                    self.u_bt2020,
                    i32::from(frame.colorspace == DRM_COLORSPACE_BT2020_RGB),
                );
                (self.api.gl_uniform1i)(self.u_out_hdr, 0);
                (self.api.gl_uniform1f)(self.u_sdr_nits, sdr_white_nits);
                (self.api.gl_uniform1f)(self.u_hdr_min, hdr_min_nits);
                (self.api.gl_uniform1f)(self.u_hdr_max, hdr_max_nits);
                (self.api.gl_draw_arrays)(GL_TRIANGLES, 0, 3);

                // 2. Optional hardware cursor plane overlay (premultiplied alpha).
                if cursor_ready {
                    let x0 = (frame.cursor_x as f32 / self.width as f32) * 2.0 - 1.0;
                    let y0 = (frame.cursor_y as f32 / self.height as f32) * 2.0 - 1.0;
                    let w = (frame.cursor_w as f32 / self.width as f32) * 2.0;
                    let h = (frame.cursor_h as f32 / self.height as f32) * 2.0;
                    (self.api.gl_enable)(GL_BLEND);
                    (self.api.gl_blend_func)(GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
                    (self.api.gl_active_texture)(GL_TEXTURE0);
                    (self.api.gl_bind_texture)(GL_TEXTURE_2D, self.cursor_tex);
                    (self.api.gl_use_program)(self.cursor_prog);
                    (self.api.gl_uniform4f)(self.u_cursor_rect, x0, y0, w, h);
                    (self.api.gl_uniform1i)(self.u_cursor_out_hdr, 0);
                    (self.api.gl_uniform1f)(self.u_cursor_sdr_nits, sdr_white_nits);
                    (self.api.gl_draw_arrays)(GL_TRIANGLE_STRIP, 0, 4);
                    (self.api.gl_disable)(GL_BLEND);
                }
            }

            (self.api.gl_flush)();

            if let Some(cimg) = cursor_img {
                (self.api.egl_destroy_image)(self.dpy, cimg);
            }
            (self.api.egl_destroy_image)(self.dpy, primary_img);
        }

        // 3. Zero-copy GPU transfer: GL FBO texture -> CUDA GpuImage.
        target.set_hdr_pq(out_hdr);
        let pitch = self.width * 4;
        let (dst_ptr, _guard) = target.buffer_mut().device_ptr_mut(stream);
        let cu_stream = stream.cu_stream();
        unsafe {
            check_cu(
                sys::cuGraphicsMapResources(1, &mut cuda_res, cu_stream),
                "cuGraphicsMapResources",
            )?;
            let mut array = ptr::null_mut();
            let copy_res = check_cu(
                sys::cuGraphicsSubResourceGetMappedArray(&mut array, cuda_res, 0, 0),
                "cuGraphicsSubResourceGetMappedArray",
            )
            .and_then(|()| {
                let copy = sys::CUDA_MEMCPY2D {
                    srcXInBytes: 0,
                    srcY: 0,
                    srcMemoryType: sys::CUmemorytype::CU_MEMORYTYPE_ARRAY,
                    srcHost: ptr::null(),
                    srcDevice: 0,
                    srcArray: array,
                    srcPitch: 0,
                    dstXInBytes: 0,
                    dstY: 0,
                    dstMemoryType: sys::CUmemorytype::CU_MEMORYTYPE_DEVICE,
                    dstHost: ptr::null_mut(),
                    dstDevice: dst_ptr,
                    dstArray: ptr::null_mut(),
                    dstPitch: pitch,
                    WidthInBytes: pitch,
                    Height: self.height,
                };
                check_cu(
                    sys::cuMemcpy2DAsync_v2(&copy, cu_stream),
                    "cuMemcpy2DAsync_v2(KMS)",
                )
            });
            let unmap_res = check_cu(
                sys::cuGraphicsUnmapResources(1, &mut cuda_res, cu_stream),
                "cuGraphicsUnmapResources",
            );
            copy_res?;
            unmap_res?;
        }
        stream
            .synchronize()
            .map_err(|e| anyhow!("KMS CUDA copy sync: {e:?}"))?;
        Ok(())
    }
}

impl Drop for EglCudaBlitter {
    fn drop(&mut self) {
        unsafe {
            if !self.cuda_res_hdr.is_null() {
                let _ = sys::cuGraphicsUnregisterResource(self.cuda_res_hdr);
            }
            if !self.cuda_res_sdr.is_null() {
                let _ = sys::cuGraphicsUnregisterResource(self.cuda_res_sdr);
            }
            (self.api.gl_delete_framebuffers)(1, &self.fbo_hdr);
            (self.api.gl_delete_textures)(1, &self.dst_tex_hdr);
            (self.api.gl_delete_framebuffers)(1, &self.fbo_sdr);
            (self.api.gl_delete_textures)(1, &self.dst_tex_sdr);
            (self.api.gl_delete_textures)(1, &self.cursor_tex);
            (self.api.gl_delete_textures)(1, &self.src_tex);
            (self.api.gl_delete_vertex_arrays)(1, &self.vao);
            (self.api.gl_delete_program)(self.cursor_prog);
            (self.api.gl_delete_program)(self.hdr_prog);
            (self.api.gl_delete_program)(self.main_prog);
            let _ = (self.api.egl_make_current)(
                self.dpy,
                EGL_NO_SURFACE,
                EGL_NO_SURFACE,
                EGL_NO_CONTEXT,
            );
            let _ = (self.api.egl_destroy_context)(self.dpy, self.ctx);
            let _ = (self.api.egl_terminate)(self.dpy);
        }
    }
}

fn compile_shader(api: &EglGl, ty: u32, src: &str) -> Result<u32> {
    let csrc = CString::new(src)?;
    let ptr = csrc.as_ptr();
    unsafe {
        let s = (api.gl_create_shader)(ty);
        (api.gl_shader_source)(s, 1, &ptr, ptr::null());
        (api.gl_compile_shader)(s);
        let mut ok = 0i32;
        (api.gl_get_shaderiv)(s, GL_COMPILE_STATUS, &mut ok);
        if ok == 0 {
            let mut buf = [0u8; 512];
            let mut len = 0i32;
            (api.gl_get_shader_info_log)(s, buf.len() as i32, &mut len, buf.as_mut_ptr().cast());
            (api.gl_delete_shader)(s);
            let msg = String::from_utf8_lossy(&buf[..len.max(0) as usize]);
            bail!("GL shader compile failed: {msg}");
        }
        Ok(s)
    }
}

fn build_program(api: &EglGl, vert: &str, frag: &str) -> Result<u32> {
    let vs = compile_shader(api, GL_VERTEX_SHADER, vert)?;
    let fs = match compile_shader(api, GL_FRAGMENT_SHADER, frag) {
        Ok(s) => s,
        Err(e) => {
            unsafe { (api.gl_delete_shader)(vs) };
            return Err(e);
        }
    };
    unsafe {
        let prog = (api.gl_create_program)();
        (api.gl_attach_shader)(prog, vs);
        (api.gl_attach_shader)(prog, fs);
        (api.gl_link_program)(prog);
        (api.gl_delete_shader)(vs);
        (api.gl_delete_shader)(fs);
        let mut ok = 0i32;
        (api.gl_get_programiv)(prog, GL_LINK_STATUS, &mut ok);
        if ok == 0 {
            let mut buf = [0u8; 512];
            let mut len = 0i32;
            (api.gl_get_program_info_log)(prog, buf.len() as i32, &mut len, buf.as_mut_ptr().cast());
            (api.gl_delete_program)(prog);
            let msg = String::from_utf8_lossy(&buf[..len.max(0) as usize]);
            bail!("GL program link failed: {msg}");
        }
        Ok(prog)
    }
}

// ---- KMS Frame Source: direct in-process OR via `ivr-kms-fd` helper --------

enum KmsSource {
    Direct(DrmKmsReader),
    Helper {
        sock: OwnedFd,
        child: Child,
    },
}

impl KmsSource {
    fn next_frame(&mut self) -> Result<KmsFrame> {
        match self {
            KmsSource::Direct(reader) => reader.capture_frame().map_err(Into::into),
            KmsSource::Helper { sock, .. } => {
                let cmd = [b'F'];
                let rc = unsafe {
                    libc::send(
                        sock.as_raw_fd(),
                        cmd.as_ptr().cast(),
                        1,
                        libc::MSG_NOSIGNAL,
                    )
                };
                if rc != 1 {
                    bail!("KMS helper request failed: {}", std::io::Error::last_os_error());
                }
                recv_kms_frame(sock.as_raw_fd()).map_err(Into::into)
            }
        }
    }
}

impl Drop for KmsSource {
    fn drop(&mut self) {
        if let KmsSource::Helper { sock, child } = self {
            let cmd = [b'Q'];
            unsafe {
                let _ = libc::send(sock.as_raw_fd(), cmd.as_ptr().cast(), 1, libc::MSG_NOSIGNAL);
            }
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

pub(super) fn find_kms_helper() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("IVR_KMS_HELPER") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let candidate = dir.join("ivr-kms-fd");
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    for p in [
        "/run/wrappers/bin/ivr-kms-fd",
        "/usr/local/bin/ivr-kms-fd",
        "/usr/bin/ivr-kms-fd",
    ] {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    None
}

fn spawn_kms_helper(helper: &Path, monitor_name: &str) -> Result<(KmsSource, String, String, u32, u32)> {
    let (parent_sock, child_sock) = socketpair_seqpacket()?;
    let child_raw = child_sock.as_raw_fd();
    let mut cmd = Command::new(helper);
    cmd.arg(monitor_name)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::inherit());
    // SAFETY: only async-signal-safe dup2/fcntl/prctl between fork and exec.
    unsafe {
        cmd.pre_exec(move || {
            let _ = libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM);
            if child_raw == 3 {
                let flags = libc::fcntl(3, libc::F_GETFD);
                if flags < 0 || libc::fcntl(3, libc::F_SETFD, flags & !libc::FD_CLOEXEC) < 0 {
                    return Err(std::io::Error::last_os_error());
                }
            } else if libc::dup2(child_raw, 3) < 0 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }
    let mut child = cmd
        .spawn()
        .with_context(|| format!("spawning KMS helper {}", helper.display()))?;
    drop(child_sock);

    let (init, _) = match recv_with_fds::<WireInitHeader>(parent_sock.as_raw_fd()) {
        Ok(ok) => ok,
        Err(err) => {
            let _ = child.kill();
            let _ = child.wait();
            return Err(err).context("reading KMS helper init handshake");
        }
    };
    if init.status != 0 {
        let _ = child.kill();
        let _ = child.wait();
        let os_err = if init.status > 0 {
            std::io::Error::from_raw_os_error(init.status).to_string()
        } else {
            format!("status {}", init.status)
        };
        bail!(
            "KMS helper {} could not export DRM framebuffer ({os_err}). Grant CAP_SYS_ADMIN once:\n  sudo setcap cap_sys_admin+ep {}",
            helper.display(),
            helper.display()
        );
    }
    let card_path = read_fixed_str(&init.card_path);
    let connector = read_fixed_str(&init.connector_name);
    Ok((
        KmsSource::Helper {
            sock: parent_sock,
            child,
        },
        card_path,
        connector,
        init.width,
        init.height,
    ))
}

fn open_kms_source(monitor_name: &str) -> Result<(KmsSource, String, String, u32, u32)> {
    // 1. Try direct in-process KMS first (works immediately if running with CAP_SYS_ADMIN).
    if let Ok(mut direct) = DrmKmsReader::open(monitor_name) {
        if direct.capture_frame().is_ok() {
            let card = direct.card_path.to_string_lossy().into_owned();
            let conn = direct.connector_name.clone();
            let (w, h) = (direct.width, direct.height);
            return Ok((KmsSource::Direct(direct), card, conn, w, h));
        }
    }
    // 2. Otherwise use the minimal `ivr-kms-fd` helper binary with `cap_sys_admin+ep`.
    let helper = find_kms_helper().ok_or_else(|| {
        anyhow!("ivr-kms-fd helper binary not found (build with `cargo build --release -p immersive-vr --bins`)")
    })?;
    spawn_kms_helper(&helper, monitor_name)
}

fn detect_sdr_white_nits(monitor_name: &str) -> f32 {
    if let Ok(v) = std::env::var("IVR_HDR_SDR_NITS") {
        if let Ok(n) = v.parse::<f32>() {
            if n.is_finite() && (40.0..=1000.0).contains(&n) {
                return n;
            }
        }
    }
    // On KDE Plasma 6 HDR, `kscreen-doctor -j` reports `sdr-brightness` (nits of SDR white in PQ).
    if let Ok(out) = Command::new("kscreen-doctor").arg("-j").output() {
        if out.status.success() {
            if let Ok(root) = serde_json::from_slice::<serde_json::Value>(&out.stdout) {
                if let Some(outputs) = root.get("outputs").and_then(|v| v.as_array()) {
                    for o in outputs {
                        let name = o.get("name").and_then(|v| v.as_str()).unwrap_or("");
                        let enabled = o.get("enabled").and_then(|v| v.as_bool()).unwrap_or(false);
                        if enabled && (monitor_name.is_empty() || name == monitor_name) {
                            if let Some(nits) = o.get("sdr-brightness").and_then(|v| v.as_f64()) {
                                return (nits as f32).clamp(80.0, 500.0);
                            }
                        }
                    }
                }
            }
        }
    }
    203.0
}

/// Starts Sunshine-style zero-copy DRM/KMS capture for `monitor_name` with
/// dynamic capture FPS and HDR mode/calibration read live from `latest`.
pub(crate) fn start_kms(
    monitor_name: &str,
    initial_fps: u32,
    latest: Arc<LatestFrame>,
    gpu: Arc<Gpu>,
) -> Result<Capture> {
    latest.set_target_fps(initial_fps);
    let monitor_owned = monitor_name.to_string();

    let stop = Arc::new(AtomicBool::new(false));
    let stopping = stop.clone();
    let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel::<Result<(usize, usize)>>(1);

    // Spawn the KMS helper (`ivr-kms-fd`) INSIDE the long-lived `kms-capture` thread!
    // Linux's `PR_SET_PDEATHSIG` fires when the *spawning thread* exits, not the process:
    // spawning from a short-lived init thread (such as `ivr-pcvr-init`) would immediately
    // SIGTERM `ivr-kms-fd` as soon as initialization returns.
    let thread = std::thread::Builder::new()
        .name("kms-capture".into())
        .spawn(move || -> Result<()> {
            let (mut source, card_path, connector_name, width_u32, height_u32) =
                match open_kms_source(&monitor_owned) {
                    Ok(v) => v,
                    Err(err) => {
                        let _ = ready_tx.send(Err(anyhow!("{err:#}")));
                        return Err(err);
                    }
                };
            let (width, height) = (width_u32 as usize, height_u32 as usize);
            let sdr_white_nits = detect_sdr_white_nits(&connector_name);

            tracing::info!(
                monitor = %connector_name,
                card = %card_path,
                width,
                height,
                fps = initial_fps,
                sdr_white_nits,
                backend = "drm-kms(egl-cuda)",
                "capturing Linux desktop via zero-copy DRM/KMS"
            );

            let mut blitter = match EglCudaBlitter::new(&card_path, width, height, &gpu) {
                Ok(b) => b,
                Err(err) => {
                    let _ = ready_tx.send(Err(anyhow!("{err:#}")));
                    return Err(err);
                }
            };
            let mut pool = match ImagePool::new(&gpu) {
                Ok(p) => p,
                Err(err) => {
                    let _ = ready_tx.send(Err(anyhow!("{err:#}")));
                    return Err(err);
                }
            };
            let _ = ready_tx.send(Ok((width, height)));

            let mut dropped = 0u64;
            let mut captured = 0u64;
            let mut last_state = (255u8, 0u32, false);
            let mut report = Instant::now();
            let mut next_tick = Instant::now();

            while !stopping.load(Ordering::Acquire) {
                let fps = latest.target_fps();
                let interval = Duration::from_secs_f64(1.0 / fps as f64);
                let now = Instant::now();
                if next_tick > now {
                    let rem = next_tick - now;
                    // Hybrid sleep + sub-ms spin pacing eliminates Linux timer-slack jitter
                    // so 90/120 Hz UFO test cadence stays locked to exact frame intervals.
                    const SPIN_MARGIN: Duration = Duration::from_micros(1_500);
                    if rem > SPIN_MARGIN {
                        std::thread::sleep(rem - SPIN_MARGIN);
                    }
                    while Instant::now() < next_tick {
                        std::hint::spin_loop();
                    }
                } else if now.saturating_duration_since(next_tick) > interval * 2 {
                    next_tick = now;
                }
                next_tick += interval;

                let frame = match source.next_frame() {
                    Ok(f) => f,
                    Err(err) => {
                        if stopping.load(Ordering::Acquire) {
                            break;
                        }
                        tracing::warn!(%err, "KMS frame export failed; retrying");
                        std::thread::sleep(Duration::from_millis(5));
                        continue;
                    }
                };
                let at = Instant::now();
                let source_is_hdr = frame.hdr_eotf == crate::kms_drm::HDR_EOTF_PQ
                    || frame.hdr_eotf == crate::kms_drm::HDR_EOTF_HLG;
                latest.set_source_hdr(source_is_hdr);
                let out_hdr = source_is_hdr && latest.want_hdr();
                let (hdr_min_nits, hdr_max_nits) = latest.hdr_calibration();

                if (frame.hdr_eotf, frame.colorspace, out_hdr) != last_state {
                    last_state = (frame.hdr_eotf, frame.colorspace, out_hdr);
                    tracing::info!(
                        fourcc = %String::from_utf8_lossy(&frame.primary.fourcc.to_le_bytes()),
                        modifier = format!("0x{:x}", frame.primary.modifiers[0]),
                        hdr_eotf = frame.hdr_eotf,
                        colorspace = frame.colorspace,
                        source_is_hdr,
                        out_hdr,
                        sdr_white_nits,
                        "KMS framebuffer state active"
                    );
                }

                let Some(slot) = pool.take(width, height)? else {
                    dropped += 1;
                    if dropped.is_power_of_two() {
                        tracing::warn!(dropped, "no free capture buffer: KMS frame dropped");
                    }
                    continue;
                };
                let image = Arc::get_mut(&mut pool.images[slot]).expect("free means unshared");
                if let Err(err) = blitter.import_and_copy(
                    &frame,
                    out_hdr,
                    sdr_white_nits,
                    hdr_min_nits,
                    hdr_max_nits,
                    &pool.stream,
                    image,
                ) {
                    tracing::warn!(%err, "KMS EGL/CUDA import failed");
                    continue;
                }
                latest.store(pool.images[slot].clone(), at);
                captured += 1;

                if report.elapsed() >= Duration::from_secs(5) {
                    let rate = captured as f64 / report.elapsed().as_secs_f64();
                    tracing::info!(
                        fps = format!("{rate:.1}"),
                        target_fps = fps,
                        hdr = out_hdr,
                        backend = "drm-kms(egl-cuda)",
                        "desktop capture (last 5 s)"
                    );
                    captured = 0;
                    report = Instant::now();
                }
            }
            Ok(())
        })
        .context("spawning KMS capture thread")?;

    match ready_rx.recv() {
        Ok(Ok((width, height))) => Ok(Capture {
            size: (width, height),
            stop,
            on_stop: None,
            thread: Some(thread),
        }),
        Ok(Err(err)) => {
            stop.store(true, Ordering::Release);
            let _ = thread.join();
            Err(err)
        }
        Err(_) => {
            stop.store(true, Ordering::Release);
            let _ = thread.join();
            bail!("KMS capture thread exited during initialization")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn headless_nvidia_egl_gl_cuda_interop_initializes() {
        let ctx = match std::panic::catch_unwind(|| cudarc::driver::CudaContext::new(0)) {
            Ok(Ok(c)) => c,
            Ok(Err(e)) => {
                eprintln!("skipping EGL/CUDA test (no CUDA GPU): {e:?}");
                return;
            }
            Err(_) => {
                eprintln!("skipping EGL/CUDA test (libcuda not available)");
                return;
            }
        };
        let gpu = Gpu::new(&ctx).expect("Gpu::new");
        let blitter = EglCudaBlitter::new("/dev/dri/card0", 640, 360, &gpu)
            .expect("headless EGL + GL 3.3 + CUDA-GL interop (SDR RGBA8 & HDR RGB10_A2) should initialize");
        drop(blitter);
    }

    #[test]
    #[ignore]
    fn probe_live_kms_frame() {
        let cuda = cudarc::driver::CudaContext::new(0).expect("CUDA ctx");
        let gpu = Gpu::new(&cuda).expect("Gpu");
        let helper = find_kms_helper().expect("IVR_KMS_HELPER");
        let (mut src, card, _conn, w32, h32) =
            spawn_kms_helper(&helper, "HDMI-A-1").expect("spawn_kms_helper");
        let (w, h) = (w32 as usize, h32 as usize);
        let mut blitter = EglCudaBlitter::new(&card, w, h, &gpu).expect("blitter");
        let frame = src.next_frame().expect("next_frame");
        eprintln!(
            "LIVE FRAME: {}x{} primary_fourcc=0x{:08x} mod=0x{:x} eotf={} cs={} max_lum={} cursor={} cur=({},{},{}x{})",
            w, h, frame.primary.fourcc, frame.primary.modifiers[0],
            frame.hdr_eotf, frame.colorspace, frame.max_luminance_nits,
            frame.cursor.is_some(), frame.cursor_x, frame.cursor_y, frame.cursor_w, frame.cursor_h
        );
        if let Some(cur) = &frame.cursor {
            let cimg = blitter.create_dmabuf_image(cur);
            eprintln!(
                "CURSOR: {}x{} fourcc=0x{:08x} flags=0x{:x} pitch={} mod=0x{:x} egl_ok={:?}",
                cur.width, cur.height, cur.fourcc, cur.flags, cur.pitches[0], cur.modifiers[0], cimg.as_ref().map(|_| "ok")
            );
            if let Ok(img) = cimg {
                unsafe { (blitter.api.egl_destroy_image)(blitter.dpy, img) };
            }
        }
        let stream = gpu.stream().expect("stream");
        let mut img_hdr = GpuImage::new(&stream, w, h).expect("img_hdr");
        blitter
            .import_and_copy(&frame, true, 110.0, 0.0, 400.0, &stream, &mut img_hdr)
            .expect("import_and_copy HDR");
        let mut bytes = vec![0u8; w * h * 4];
        img_hdr.download(&stream, &mut bytes).expect("download");
        let mut rs = Vec::new();
        for y in (0..h).step_by(8) {
            for x in (0..w).step_by(8) {
                let off = (y * w + x) * 4;
                let p = u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]);
                rs.push((p & 0x3FF) as f32 / 1023.0);
            }
        }
        rs.sort_by(f32::total_cmp);
        let n = rs.len();
        eprintln!(
            "HDR RGB10_A2 R stats: min={:.4} p10={:.4} p50={:.4} p90={:.4} p99={:.4} max={:.4}",
            rs[0], rs[n / 10], rs[n / 2], rs[n * 9 / 10], rs[n * 99 / 100], rs[n - 1]
        );
        if frame.cursor.is_some() && frame.cursor_w > 0 && frame.cursor_h > 0 {
            let cx0 = frame.cursor_x.clamp(0, w as i32 - 1) as usize;
            let cy0 = frame.cursor_y.clamp(0, h as i32 - 1) as usize;
            let mut img_hdr_nocur = GpuImage::new(&stream, w, h).expect("img_hdr_nocur");
            let mut frame_nocur = frame;
            frame_nocur.cursor = None;
            blitter
                .import_and_copy(&frame_nocur, true, 110.0, 0.0, 400.0, &stream, &mut img_hdr_nocur)
                .expect("import_and_copy nocur");
            let mut bytes_nc = vec![0u8; w * h * 4];
            img_hdr_nocur.download(&stream, &mut bytes_nc).expect("download nc");
            let mut diff_px = 0usize;
            for dy in 0..(frame_nocur.cursor_h as usize).min(h - cy0) {
                for dx in 0..(frame_nocur.cursor_w as usize).min(w - cx0) {
                    let off = ((cy0 + dy) * w + (cx0 + dx)) * 4;
                    if bytes[off..off + 4] != bytes_nc[off..off + 4] {
                        diff_px += 1;
                    }
                }
            }
            eprintln!(
                "CURSOR DIFF PIXELS inside {}x{} box: {diff_px}/{}",
                frame_nocur.cursor_w,
                frame_nocur.cursor_h,
                frame_nocur.cursor_w * frame_nocur.cursor_h
            );
        }
    }
}
