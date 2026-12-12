//! Pure-Rust Linux DRM/KMS framebuffer exporter (Sunshine-style KMS capture)
//! and `SCM_RIGHTS` DMA-BUF FD wire protocol.
//!
//! Uses only `std` and `libc` Linux kernel DRM ioctls (no `libdrm`, GL, or CUDA
//! linkage) so the companion `ivr-kms-fd` helper binary has zero `LD_LIBRARY_PATH`
//! dependencies and works cleanly with `setcap cap_sys_admin+ep` (`AT_SECURE=1`)
//! on NixOS and all standard Linux distros.

#![cfg(target_os = "linux")]
#![allow(dead_code)]

use std::{
    ffi::CString,
    fs,
    io::{self, Error, ErrorKind, Result},
    mem::{size_of, zeroed},
    os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd},
    path::PathBuf,
};

// ---- Linux x86_64/arm64 DRM ioctl numbers (verified against linux/drm.h) ---

const DRM_IOCTL_GEM_CLOSE: libc::c_ulong = 0x4008_6409;
const DRM_IOCTL_SET_CLIENT_CAP: libc::c_ulong = 0x4010_640d;
const DRM_IOCTL_PRIME_HANDLE_TO_FD: libc::c_ulong = 0xc00c_642d;
const DRM_IOCTL_MODE_GETRESOURCES: libc::c_ulong = 0xc040_64a0;
const DRM_IOCTL_MODE_GETCRTC: libc::c_ulong = 0xc068_64a1;
const DRM_IOCTL_MODE_GETENCODER: libc::c_ulong = 0xc014_64a6;
const DRM_IOCTL_MODE_GETCONNECTOR: libc::c_ulong = 0xc050_64a7;
const DRM_IOCTL_MODE_GETPROPERTY: libc::c_ulong = 0xc040_64aa;
const DRM_IOCTL_MODE_GETPROPBLOB: libc::c_ulong = 0xc010_64ac;
const DRM_IOCTL_MODE_GETPLANERESOURCES: libc::c_ulong = 0xc010_64b5;
const DRM_IOCTL_MODE_GETPLANE: libc::c_ulong = 0xc020_64b6;
const DRM_IOCTL_MODE_OBJ_GETPROPERTIES: libc::c_ulong = 0xc020_64b9;
const DRM_IOCTL_MODE_GETFB2: libc::c_ulong = 0xc068_64ce;

const DRM_CLIENT_CAP_UNIVERSAL_PLANES: u64 = 2;
const DRM_CLIENT_CAP_ATOMIC: u64 = 3;
const DRM_CLOEXEC: u32 = libc::O_CLOEXEC as u32;
pub const DRM_MODE_FB_MODIFIERS: u32 = 1 << 1;

const DRM_MODE_OBJECT_CRTC: u32 = 0xcccc_cccc;
const DRM_MODE_OBJECT_CONNECTOR: u32 = 0xc0c0_c0c0;
const DRM_MODE_OBJECT_PLANE: u32 = 0xeeee_eeee;

const DRM_PLANE_TYPE_PRIMARY: u64 = 1;
const DRM_PLANE_TYPE_CURSOR: u64 = 2;

/// `Colorspace` property value for `BT2020_RGB` (standard Linux DRM enum).
pub const DRM_COLORSPACE_BT2020_RGB: u32 = 9;
/// `HDR_OUTPUT_METADATA` `eotf` values (HDMI Type 1 static metadata).
pub const HDR_EOTF_SDR: u8 = 0;
pub const HDR_EOTF_PQ: u8 = 2;
pub const HDR_EOTF_HLG: u8 = 3;

#[repr(C)]
#[derive(Default)]
struct DrmSetClientCap {
    capability: u64,
    value: u64,
}

#[repr(C)]
#[derive(Default)]
struct DrmGemClose {
    handle: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Default)]
struct DrmPrimeHandle {
    handle: u32,
    flags: u32,
    fd: i32,
}

#[repr(C)]
#[derive(Default)]
struct DrmModeCardRes {
    fb_id_ptr: u64,
    crtc_id_ptr: u64,
    connector_id_ptr: u64,
    encoder_id_ptr: u64,
    count_fbs: u32,
    count_crtcs: u32,
    count_connectors: u32,
    count_encoders: u32,
    min_width: u32,
    max_width: u32,
    min_height: u32,
    max_height: u32,
}

#[repr(C)]
#[derive(Default)]
struct DrmModeGetConnector {
    encoders_ptr: u64,
    modes_ptr: u64,
    props_ptr: u64,
    prop_values_ptr: u64,
    count_modes: u32,
    count_props: u32,
    count_encoders: u32,
    encoder_id: u32,
    connector_id: u32,
    connector_type: u32,
    connector_type_id: u32,
    connection: u32,
    mm_width: u32,
    mm_height: u32,
    subpixel: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Default)]
struct DrmModeGetEncoder {
    encoder_id: u32,
    encoder_type: u32,
    crtc_id: u32,
    possible_crtcs: u32,
    possible_clones: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DrmModeModeInfo {
    clock: u32,
    hdisplay: u16,
    hsync_start: u16,
    hsync_end: u16,
    htotal: u16,
    hskew: u16,
    vdisplay: u16,
    vsync_start: u16,
    vsync_end: u16,
    vtotal: u16,
    vscan: u16,
    vrefresh: u32,
    flags: u32,
    type_: u32,
    name: [u8; 32],
}

impl Default for DrmModeModeInfo {
    fn default() -> Self {
        // SAFETY: POD struct of integers and byte array.
        unsafe { zeroed() }
    }
}

#[repr(C)]
#[derive(Default)]
struct DrmModeCrtc {
    set_connectors_ptr: u64,
    count_connectors: u32,
    crtc_id: u32,
    fb_id: u32,
    x: u32,
    y: u32,
    gamma_size: u32,
    mode_valid: u32,
    mode: DrmModeModeInfo,
}

#[repr(C)]
#[derive(Default)]
struct DrmModeGetPlaneRes {
    plane_id_ptr: u64,
    count_planes: u32,
}

#[repr(C)]
#[derive(Default)]
struct DrmModeGetPlane {
    plane_id: u32,
    crtc_id: u32,
    fb_id: u32,
    possible_crtcs: u32,
    gamma_size: u32,
    count_format_types: u32,
    format_type_ptr: u64,
}

#[repr(C)]
#[derive(Default)]
struct DrmModeObjGetProperties {
    props_ptr: u64,
    prop_values_ptr: u64,
    count_props: u32,
    obj_id: u32,
    obj_type: u32,
}

#[repr(C)]
struct DrmModeGetProperty {
    values_ptr: u64,
    enum_blob_ptr: u64,
    prop_id: u32,
    flags: u32,
    name: [u8; 32],
    count_values: u32,
    count_enum_blobs: u32,
}

impl Default for DrmModeGetProperty {
    fn default() -> Self {
        unsafe { zeroed() }
    }
}

#[repr(C)]
#[derive(Default)]
struct DrmModeGetBlob {
    blob_id: u32,
    length: u32,
    data: u64,
}

#[repr(C)]
#[derive(Default)]
struct DrmModeFbCmd2 {
    fb_id: u32,
    width: u32,
    height: u32,
    pixel_format: u32,
    flags: u32,
    handles: [u32; 4],
    pitches: [u32; 4],
    offsets: [u32; 4],
    modifier: [u64; 4],
}

// Compile-time ABI checks matching linux/drm_mode.h on 64-bit Linux.
const _: () = assert!(size_of::<DrmSetClientCap>() == 16);
const _: () = assert!(size_of::<DrmGemClose>() == 8);
const _: () = assert!(size_of::<DrmPrimeHandle>() == 12);
const _: () = assert!(size_of::<DrmModeCardRes>() == 64);
const _: () = assert!(size_of::<DrmModeGetConnector>() == 80);
const _: () = assert!(size_of::<DrmModeGetEncoder>() == 20);
const _: () = assert!(size_of::<DrmModeCrtc>() == 104);
const _: () = assert!(size_of::<DrmModeGetPlaneRes>() == 16);
const _: () = assert!(size_of::<DrmModeGetPlane>() == 32);
const _: () = assert!(size_of::<DrmModeObjGetProperties>() == 32);
const _: () = assert!(size_of::<DrmModeGetProperty>() == 64);
const _: () = assert!(size_of::<DrmModeGetBlob>() == 16);
const _: () = assert!(size_of::<DrmModeFbCmd2>() == 104);

fn drm_ioctl<T>(fd: RawFd, req: libc::c_ulong, arg: &mut T) -> Result<()> {
    loop {
        // SAFETY: `fd` is a valid DRM file descriptor and `arg` matches `req`.
        let rc = unsafe { libc::ioctl(fd, req as _, arg as *mut T) };
        if rc == 0 {
            return Ok(());
        }
        let err = Error::last_os_error();
        if err.raw_os_error() == Some(libc::EINTR) || err.raw_os_error() == Some(libc::EAGAIN) {
            continue;
        }
        return Err(err);
    }
}

fn connector_type_name(ty: u32) -> &'static str {
    match ty {
        1 => "VGA",
        2 => "DVI-I",
        3 => "DVI-D",
        4 => "DVI-A",
        5 => "Composite",
        6 => "SVIDEO",
        7 => "LVDS",
        8 => "Component",
        9 => "DIN",
        10 => "DP",
        11 => "HDMI-A",
        12 => "HDMI-B",
        13 => "TV",
        14 => "eDP",
        15 => "Virtual",
        16 => "DSI",
        17 => "DPI",
        18 => "Writeback",
        19 => "SPI",
        20 => "USB",
        _ => "Unknown",
    }
}

fn prop_name_str(name: &[u8; 32]) -> &str {
    let end = name.iter().position(|&b| b == 0).unwrap_or(name.len());
    std::str::from_utf8(&name[..end]).unwrap_or("")
}

fn get_obj_props(fd: RawFd, obj_id: u32, obj_type: u32) -> Result<Vec<(String, u64)>> {
    let mut req = DrmModeObjGetProperties {
        obj_id,
        obj_type,
        ..Default::default()
    };
    drm_ioctl(fd, DRM_IOCTL_MODE_OBJ_GETPROPERTIES, &mut req)?;
    if req.count_props == 0 {
        return Ok(Vec::new());
    }
    let mut ids = vec![0u32; req.count_props as usize];
    let mut vals = vec![0u64; req.count_props as usize];
    req.props_ptr = ids.as_mut_ptr() as u64;
    req.prop_values_ptr = vals.as_mut_ptr() as u64;
    drm_ioctl(fd, DRM_IOCTL_MODE_OBJ_GETPROPERTIES, &mut req)?;

    let mut out = Vec::with_capacity(ids.len());
    for (id, val) in ids.into_iter().zip(vals) {
        let mut p = DrmModeGetProperty {
            prop_id: id,
            ..Default::default()
        };
        if drm_ioctl(fd, DRM_IOCTL_MODE_GETPROPERTY, &mut p).is_ok() {
            out.push((prop_name_str(&p.name).to_string(), val));
        }
    }
    Ok(out)
}

fn get_blob(fd: RawFd, blob_id: u32) -> Result<Vec<u8>> {
    if blob_id == 0 {
        return Ok(Vec::new());
    }
    let mut req = DrmModeGetBlob {
        blob_id,
        ..Default::default()
    };
    drm_ioctl(fd, DRM_IOCTL_MODE_GETPROPBLOB, &mut req)?;
    if req.length == 0 {
        return Ok(Vec::new());
    }
    let mut data = vec![0u8; req.length as usize];
    req.data = data.as_mut_ptr() as u64;
    drm_ioctl(fd, DRM_IOCTL_MODE_GETPROPBLOB, &mut req)?;
    Ok(data)
}

fn gem_close(fd: RawFd, handle: u32) {
    if handle != 0 {
        let mut req = DrmGemClose { handle, pad: 0 };
        let _ = drm_ioctl(fd, DRM_IOCTL_GEM_CLOSE, &mut req);
    }
}

fn prime_handle_to_fd(fd: RawFd, handle: u32) -> Result<OwnedFd> {
    let mut req = DrmPrimeHandle {
        handle,
        flags: DRM_CLOEXEC,
        fd: -1,
    };
    drm_ioctl(fd, DRM_IOCTL_PRIME_HANDLE_TO_FD, &mut req)?;
    if req.fd < 0 {
        return Err(Error::other("DRM_IOCTL_PRIME_HANDLE_TO_FD returned invalid fd"));
    }
    // SAFETY: kernel returned a newly created owned fd with O_CLOEXEC.
    Ok(unsafe { OwnedFd::from_raw_fd(req.fd) })
}

/// Exported DRM plane framebuffer (metadata + DMA-BUF FDs).
pub struct ExportedPlane {
    pub fb_id: u32,
    pub width: u32,
    pub height: u32,
    pub fourcc: u32,
    pub flags: u32,
    pub num_planes: u32,
    pub pitches: [u32; 4],
    pub offsets: [u32; 4],
    pub modifiers: [u64; 4],
    pub fds: Vec<OwnedFd>,
}

/// One captured DRM/KMS frame (primary scanout plane + optional cursor plane + HDR info).
pub struct KmsFrame {
    pub primary: ExportedPlane,
    pub cursor: Option<ExportedPlane>,
    pub cursor_x: i32,
    pub cursor_y: i32,
    pub cursor_w: u32,
    pub cursor_h: u32,
    pub hdr_eotf: u8,
    pub colorspace: u32,
    pub max_luminance_nits: u16,
}

/// Live DRM/KMS monitor reader bound to one `/dev/dri/cardX` connector + CRTC.
pub struct DrmKmsReader {
    fd: OwnedFd,
    pub card_path: PathBuf,
    pub connector_name: String,
    pub connector_id: u32,
    pub crtc_id: u32,
    pub width: u32,
    pub height: u32,
    pub primary_plane_id: u32,
    pub cursor_plane_id: Option<u32>,
    hdr_eotf: u8,
    colorspace: u32,
    max_luminance_nits: u16,
    meta_counter: u64,
}

impl DrmKmsReader {
    /// Opens the DRM card driving `monitor_name` (e.g. `"HDMI-A-1"`), or the
    /// first connected active CRTC if `monitor_name` is empty or unmatched.
    pub fn open(monitor_name: &str) -> Result<Self> {
        let mut cards: Vec<PathBuf> = fs::read_dir("/dev/dri")?
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with("card") && n[4..].bytes().all(|b| b.is_ascii_digit()))
            })
            .collect();
        cards.sort();

        let mut fallback: Option<Self> = None;
        for card_path in cards {
            let Ok(cpath) = CString::new(card_path.to_string_lossy().as_bytes()) else {
                continue;
            };
            // SAFETY: valid NUL-terminated path.
            let raw_fd = unsafe {
                let fd = libc::open(cpath.as_ptr(), libc::O_RDWR | libc::O_CLOEXEC);
                if fd >= 0 {
                    fd
                } else {
                    libc::open(cpath.as_ptr(), libc::O_RDONLY | libc::O_CLOEXEC)
                }
            };
            if raw_fd < 0 {
                continue;
            }
            // SAFETY: fresh owned fd.
            let fd = unsafe { OwnedFd::from_raw_fd(raw_fd) };
            let mut cap = DrmSetClientCap {
                capability: DRM_CLIENT_CAP_UNIVERSAL_PLANES,
                value: 1,
            };
            if drm_ioctl(fd.as_raw_fd(), DRM_IOCTL_SET_CLIENT_CAP, &mut cap).is_err() {
                continue;
            }
            let mut cap_atomic = DrmSetClientCap {
                capability: DRM_CLIENT_CAP_ATOMIC,
                value: 1,
            };
            let _ = drm_ioctl(fd.as_raw_fd(), DRM_IOCTL_SET_CLIENT_CAP, &mut cap_atomic);

            let Ok(mut res) = get_card_resources(fd.as_raw_fd()) else {
                continue;
            };
            if res.connectors.is_empty() || res.crtcs.is_empty() {
                continue;
            }

            let mut found_match = None;
            let mut first_active = None;
            for &conn_id in &res.connectors {
                let mut conn = DrmModeGetConnector {
                    connector_id: conn_id,
                    ..Default::default()
                };
                if drm_ioctl(fd.as_raw_fd(), DRM_IOCTL_MODE_GETCONNECTOR, &mut conn).is_err() {
                    continue;
                }
                if conn.connection != 1 || conn.encoder_id == 0 {
                    continue;
                }
                let mut enc = DrmModeGetEncoder {
                    encoder_id: conn.encoder_id,
                    ..Default::default()
                };
                if drm_ioctl(fd.as_raw_fd(), DRM_IOCTL_MODE_GETENCODER, &mut enc).is_err()
                    || enc.crtc_id == 0
                {
                    continue;
                }
                let mut crtc = DrmModeCrtc {
                    crtc_id: enc.crtc_id,
                    ..Default::default()
                };
                if drm_ioctl(fd.as_raw_fd(), DRM_IOCTL_MODE_GETCRTC, &mut crtc).is_err() {
                    continue;
                }
                let (w, h) = if crtc.mode_valid != 0 {
                    (crtc.mode.hdisplay as u32, crtc.mode.vdisplay as u32)
                } else {
                    (0, 0)
                };
                if w == 0 || h == 0 {
                    continue;
                }
                let name = format!(
                    "{}-{}",
                    connector_type_name(conn.connector_type),
                    conn.connector_type_id
                );
                let crtc_idx = res
                    .crtcs
                    .iter()
                    .position(|&c| c == enc.crtc_id)
                    .unwrap_or(0);
                let candidate = (name.clone(), conn_id, enc.crtc_id, crtc_idx, w, h);
                if first_active.is_none() {
                    first_active = Some(candidate.clone());
                }
                if !monitor_name.is_empty() && name == monitor_name {
                    found_match = Some(candidate);
                    break;
                }
            }

            let chosen = found_match.or(first_active);
            let Some((conn_name, conn_id, crtc_id, crtc_idx, width, height)) = chosen else {
                continue;
            };
            let is_exact = !monitor_name.is_empty() && conn_name == monitor_name;
            res.crtcs.clear(); // unused below

            let (primary_plane_id, cursor_plane_id) =
                find_planes(fd.as_raw_fd(), crtc_id, crtc_idx)?;

            let mut reader = Self {
                fd,
                card_path,
                connector_name: conn_name,
                connector_id: conn_id,
                crtc_id,
                width,
                height,
                primary_plane_id,
                cursor_plane_id,
                hdr_eotf: HDR_EOTF_SDR,
                colorspace: 0,
                max_luminance_nits: 0,
                meta_counter: 0,
            };
            reader.refresh_hdr_metadata();
            if is_exact || monitor_name.is_empty() {
                return Ok(reader);
            }
            if fallback.is_none() {
                fallback = Some(reader);
            }
        }

        fallback.ok_or_else(|| {
            Error::new(
                ErrorKind::NotFound,
                format!("no active DRM/KMS output found (requested {monitor_name:?})"),
            )
        })
    }

    fn refresh_hdr_metadata(&mut self) {
        let Ok(props) = get_obj_props(
            self.fd.as_raw_fd(),
            self.connector_id,
            DRM_MODE_OBJECT_CONNECTOR,
        ) else {
            return;
        };
        let mut eotf = HDR_EOTF_SDR;
        let mut cs = 0u32;
        let mut max_lum = 0u16;
        for (name, val) in props {
            if name == "Colorspace" {
                cs = val as u32;
            } else if name == "HDR_OUTPUT_METADATA" && val != 0 {
                if let Ok(blob) = get_blob(self.fd.as_raw_fd(), val as u32) {
                    // struct hdr_output_metadata: u32 metadata_type (0 = Type 1),
                    // then struct hdr_metadata_infoframe: u8 eotf, u8 metadata_type, ...
                    if blob.len() >= 28 {
                        let meta_ty = u32::from_le_bytes([blob[0], blob[1], blob[2], blob[3]]);
                        if meta_ty == 0 {
                            eotf = blob[4];
                            // max_display_mastering_luminance is at offset 4 + 2 + 16 = 22
                            max_lum = u16::from_le_bytes([blob[22], blob[23]]);
                        }
                    }
                }
            }
        }
        self.hdr_eotf = eotf;
        self.colorspace = cs;
        self.max_luminance_nits = max_lum;
    }

    fn export_fb2(&self, fb_id: u32) -> Result<ExportedPlane> {
        let mut fb = DrmModeFbCmd2 {
            fb_id,
            ..Default::default()
        };
        drm_ioctl(self.fd.as_raw_fd(), DRM_IOCTL_MODE_GETFB2, &mut fb)?;
        if fb.handles[0] == 0 {
            return Err(Error::new(
                ErrorKind::PermissionDenied,
                "DRM_IOCTL_MODE_GETFB2 returned zero GEM handle (CAP_SYS_ADMIN required)",
            ));
        }

        let mut num_planes = 0u32;
        let mut fds = Vec::with_capacity(4);
        let mut seen_handles: [u32; 4] = [0; 4];
        let mut seen_count = 0usize;

        let res = (|| -> Result<()> {
            for i in 0..4 {
                let h = fb.handles[i];
                if h == 0 {
                    break;
                }
                num_planes += 1;
                fds.push(prime_handle_to_fd(self.fd.as_raw_fd(), h)?);
                if !seen_handles[..seen_count].contains(&h) {
                    seen_handles[seen_count] = h;
                    seen_count += 1;
                }
            }
            Ok(())
        })();

        // Always close every GEM handle returned by GETFB2 to avoid leaking VRAM references.
        for &h in &seen_handles[..seen_count] {
            gem_close(self.fd.as_raw_fd(), h);
        }
        // Also close any remaining handles if an error occurred mid-loop.
        for &h in &fb.handles {
            if h != 0 && !seen_handles[..seen_count].contains(&h) {
                gem_close(self.fd.as_raw_fd(), h);
            }
        }
        res?;

        Ok(ExportedPlane {
            fb_id: fb.fb_id,
            width: fb.width,
            height: fb.height,
            fourcc: fb.pixel_format,
            flags: fb.flags,
            num_planes,
            pitches: fb.pitches,
            offsets: fb.offsets,
            modifiers: fb.modifier,
            fds,
        })
    }

    /// Captures the live primary scanout plane (and active cursor plane, if any).
    pub fn capture_frame(&mut self) -> Result<KmsFrame> {
        self.meta_counter = self.meta_counter.wrapping_add(1);
        if self.meta_counter % 60 == 0 {
            self.refresh_hdr_metadata();
        }

        let mut plane = DrmModeGetPlane {
            plane_id: self.primary_plane_id,
            ..Default::default()
        };
        drm_ioctl(self.fd.as_raw_fd(), DRM_IOCTL_MODE_GETPLANE, &mut plane)?;
        if plane.fb_id == 0 {
            // Fallback to CRTC fb_id if plane temporarily reports 0.
            let mut crtc = DrmModeCrtc {
                crtc_id: self.crtc_id,
                ..Default::default()
            };
            drm_ioctl(self.fd.as_raw_fd(), DRM_IOCTL_MODE_GETCRTC, &mut crtc)?;
            if crtc.fb_id == 0 {
                return Err(Error::new(
                    ErrorKind::WouldBlock,
                    "primary plane has no active framebuffer",
                ));
            }
            plane.fb_id = crtc.fb_id;
        }
        let primary = self.export_fb2(plane.fb_id)?;

        let mut cursor = None;
        let mut cursor_x = 0i32;
        let mut cursor_y = 0i32;
        let mut cursor_w = 0u32;
        let mut cursor_h = 0u32;

        if let Some(cp_id) = self.cursor_plane_id {
            let mut cp = DrmModeGetPlane {
                plane_id: cp_id,
                ..Default::default()
            };
            if drm_ioctl(self.fd.as_raw_fd(), DRM_IOCTL_MODE_GETPLANE, &mut cp).is_ok()
                && cp.crtc_id == self.crtc_id
                && cp.fb_id != 0
            {
                if let Ok(props) = get_obj_props(self.fd.as_raw_fd(), cp_id, DRM_MODE_OBJECT_PLANE)
                {
                    for (name, val) in props {
                        match name.as_str() {
                            "CRTC_X" => cursor_x = val as i32,
                            "CRTC_Y" => cursor_y = val as i32,
                            "CRTC_W" => cursor_w = val as u32,
                            "CRTC_H" => cursor_h = val as u32,
                            _ => {}
                        }
                    }
                }
                if let Ok(exp) = self.export_fb2(cp.fb_id) {
                    if cursor_w == 0 {
                        cursor_w = exp.width;
                    }
                    if cursor_h == 0 {
                        cursor_h = exp.height;
                    }
                    cursor = Some(exp);
                }
            }
        }

        Ok(KmsFrame {
            primary,
            cursor,
            cursor_x,
            cursor_y,
            cursor_w,
            cursor_h,
            hdr_eotf: self.hdr_eotf,
            colorspace: self.colorspace,
            max_luminance_nits: self.max_luminance_nits,
        })
    }
}

struct CardResources {
    crtcs: Vec<u32>,
    connectors: Vec<u32>,
}

fn get_card_resources(fd: RawFd) -> Result<CardResources> {
    let mut res = DrmModeCardRes::default();
    drm_ioctl(fd, DRM_IOCTL_MODE_GETRESOURCES, &mut res)?;
    let mut fbs = vec![0u32; res.count_fbs as usize];
    let mut crtcs = vec![0u32; res.count_crtcs as usize];
    let mut connectors = vec![0u32; res.count_connectors as usize];
    let mut encoders = vec![0u32; res.count_encoders as usize];
    res.fb_id_ptr = fbs.as_mut_ptr() as u64;
    res.crtc_id_ptr = crtcs.as_mut_ptr() as u64;
    res.connector_id_ptr = connectors.as_mut_ptr() as u64;
    res.encoder_id_ptr = encoders.as_mut_ptr() as u64;
    drm_ioctl(fd, DRM_IOCTL_MODE_GETRESOURCES, &mut res)?;
    Ok(CardResources { crtcs, connectors })
}

fn find_planes(fd: RawFd, crtc_id: u32, crtc_idx: usize) -> Result<(u32, Option<u32>)> {
    let mut pres = DrmModeGetPlaneRes::default();
    drm_ioctl(fd, DRM_IOCTL_MODE_GETPLANERESOURCES, &mut pres)?;
    let mut plane_ids = vec![0u32; pres.count_planes as usize];
    pres.plane_id_ptr = plane_ids.as_mut_ptr() as u64;
    drm_ioctl(fd, DRM_IOCTL_MODE_GETPLANERESOURCES, &mut pres)?;

    let crtc_bit = 1u32 << crtc_idx;
    let mut primary_active = None;
    let mut primary_compat = None;
    let mut cursor_active = None;
    let mut cursor_compat = None;

    for pid in plane_ids {
        let mut p = DrmModeGetPlane {
            plane_id: pid,
            ..Default::default()
        };
        if drm_ioctl(fd, DRM_IOCTL_MODE_GETPLANE, &mut p).is_err() {
            continue;
        }
        if (p.possible_crtcs & crtc_bit) == 0 {
            continue;
        }
        let Ok(props) = get_obj_props(fd, pid, DRM_MODE_OBJECT_PLANE) else {
            continue;
        };
        let ptype = props
            .iter()
            .find(|(n, _)| n == "type")
            .map(|(_, v)| *v)
            .unwrap_or(0);
        if ptype == DRM_PLANE_TYPE_PRIMARY {
            if p.crtc_id == crtc_id {
                primary_active = Some(pid);
            } else if primary_compat.is_none() {
                primary_compat = Some(pid);
            }
        } else if ptype == DRM_PLANE_TYPE_CURSOR {
            if p.crtc_id == crtc_id {
                cursor_active = Some(pid);
            } else if cursor_compat.is_none() {
                cursor_compat = Some(pid);
            }
        }
    }

    let primary = primary_active.or(primary_compat).ok_or_else(|| {
        Error::new(
            ErrorKind::NotFound,
            format!("no primary DRM plane found for CRTC {crtc_id}"),
        )
    })?;
    Ok((primary, cursor_active.or(cursor_compat)))
}

// ---- SCM_RIGHTS wire protocol between `ivr-kms-fd` and `immersive-vr` ------

pub const MAX_WIRE_FDS: usize = 5; // up to 4 primary planes + 1 cursor plane

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct WirePlane {
    pub fb_id: u32,
    pub width: u32,
    pub height: u32,
    pub fourcc: u32,
    pub flags: u32,
    pub num_planes: u32,
    pub pitches: [u32; 4],
    pub offsets: [u32; 4],
    pub modifiers: [u64; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct WireFrameHeader {
    /// 0 = OK, >0 = POSIX errno, -1 = generic error
    pub status: i32,
    pub has_cursor: u32,
    pub cursor_x: i32,
    pub cursor_y: i32,
    pub cursor_w: u32,
    pub cursor_h: u32,
    pub hdr_eotf: u8,
    pub _pad0: u8,
    pub max_luminance_nits: u16,
    pub colorspace: u32,
    pub primary: WirePlane,
    pub cursor: WirePlane,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct WireInitHeader {
    pub status: i32,
    pub width: u32,
    pub height: u32,
    pub crtc_id: u32,
    pub card_path: [u8; 64],
    pub connector_name: [u8; 32],
}

impl Default for WireInitHeader {
    fn default() -> Self {
        unsafe { zeroed() }
    }
}

pub fn send_with_fds<T: Copy>(sock: RawFd, header: &T, fds: &[RawFd]) -> Result<()> {
    let mut iov = libc::iovec {
        iov_base: header as *const T as *mut libc::c_void,
        iov_len: size_of::<T>(),
    };
    let cmsg_space = unsafe { libc::CMSG_SPACE((MAX_WIRE_FDS * size_of::<RawFd>()) as u32) } as usize;
    let mut cmsg_buf = vec![0u8; cmsg_space];
    let mut msg: libc::msghdr = unsafe { zeroed() };
    msg.msg_iov = &mut iov;
    msg.msg_iovlen = 1;
    if !fds.is_empty() {
        msg.msg_control = cmsg_buf.as_mut_ptr() as *mut libc::c_void;
        msg.msg_controllen = unsafe { libc::CMSG_SPACE((fds.len() * size_of::<RawFd>()) as u32) } as _;
        unsafe {
            let cmsg = libc::CMSG_FIRSTHDR(&msg);
            (*cmsg).cmsg_level = libc::SOL_SOCKET;
            (*cmsg).cmsg_type = libc::SCM_RIGHTS;
            (*cmsg).cmsg_len = libc::CMSG_LEN((fds.len() * size_of::<RawFd>()) as u32) as _;
            std::ptr::copy_nonoverlapping(
                fds.as_ptr() as *const u8,
                libc::CMSG_DATA(cmsg),
                fds.len() * size_of::<RawFd>(),
            );
        }
    }
    loop {
        let rc = unsafe { libc::sendmsg(sock, &msg, libc::MSG_NOSIGNAL) };
        if rc >= 0 {
            if rc as usize != size_of::<T>() {
                return Err(Error::new(ErrorKind::WriteZero, "short sendmsg"));
            }
            return Ok(());
        }
        let err = Error::last_os_error();
        if err.raw_os_error() == Some(libc::EINTR) {
            continue;
        }
        return Err(err);
    }
}

pub fn recv_with_fds<T: Copy + Default>(sock: RawFd) -> Result<(T, Vec<OwnedFd>)> {
    let mut header = T::default();
    let mut iov = libc::iovec {
        iov_base: &mut header as *mut T as *mut libc::c_void,
        iov_len: size_of::<T>(),
    };
    let cmsg_space = unsafe { libc::CMSG_SPACE((MAX_WIRE_FDS * size_of::<RawFd>()) as u32) } as usize;
    let mut cmsg_buf = vec![0u8; cmsg_space];
    let mut msg: libc::msghdr = unsafe { zeroed() };
    msg.msg_iov = &mut iov;
    msg.msg_iovlen = 1;
    msg.msg_control = cmsg_buf.as_mut_ptr() as *mut libc::c_void;
    msg.msg_controllen = cmsg_buf.len() as _;

    let n = loop {
        let rc = unsafe { libc::recvmsg(sock, &mut msg, libc::MSG_CMSG_CLOEXEC) };
        if rc >= 0 {
            break rc as usize;
        }
        let err = Error::last_os_error();
        if err.raw_os_error() == Some(libc::EINTR) {
            continue;
        }
        return Err(err);
    };
    if n == 0 {
        return Err(Error::new(ErrorKind::UnexpectedEof, "KMS helper closed socket"));
    }
    if n != size_of::<T>() {
        return Err(Error::new(
            ErrorKind::InvalidData,
            format!("short KMS wire message ({n} != {})", size_of::<T>()),
        ));
    }

    let mut fds = Vec::new();
    unsafe {
        let mut cmsg = libc::CMSG_FIRSTHDR(&msg);
        while !cmsg.is_null() {
            if (*cmsg).cmsg_level == libc::SOL_SOCKET && (*cmsg).cmsg_type == libc::SCM_RIGHTS {
                let data_len = (*cmsg).cmsg_len as usize - libc::CMSG_LEN(0) as usize;
                let count = data_len / size_of::<RawFd>();
                let ptr = libc::CMSG_DATA(cmsg) as *const RawFd;
                for i in 0..count {
                    let fd = std::ptr::read_unaligned(ptr.add(i));
                    if fd >= 0 {
                        fds.push(OwnedFd::from_raw_fd(fd));
                    }
                }
            }
            cmsg = libc::CMSG_NXTHDR(&msg, cmsg);
        }
    }
    Ok((header, fds))
}

pub fn send_kms_frame(sock: RawFd, frame: &KmsFrame) -> Result<()> {
    let mut hdr = WireFrameHeader {
        status: 0,
        has_cursor: u32::from(frame.cursor.is_some()),
        cursor_x: frame.cursor_x,
        cursor_y: frame.cursor_y,
        cursor_w: frame.cursor_w,
        cursor_h: frame.cursor_h,
        hdr_eotf: frame.hdr_eotf,
        _pad0: 0,
        max_luminance_nits: frame.max_luminance_nits,
        colorspace: frame.colorspace,
        primary: WirePlane {
            fb_id: frame.primary.fb_id,
            width: frame.primary.width,
            height: frame.primary.height,
            fourcc: frame.primary.fourcc,
            flags: frame.primary.flags,
            num_planes: frame.primary.num_planes,
            pitches: frame.primary.pitches,
            offsets: frame.primary.offsets,
            modifiers: frame.primary.modifiers,
        },
        cursor: WirePlane::default(),
    };
    let mut fds: Vec<RawFd> = frame.primary.fds.iter().map(AsRawFd::as_raw_fd).collect();
    if let Some(c) = &frame.cursor {
        if !c.fds.is_empty() && fds.len() < MAX_WIRE_FDS {
            hdr.cursor = WirePlane {
                fb_id: c.fb_id,
                width: c.width,
                height: c.height,
                fourcc: c.fourcc,
                flags: c.flags,
                num_planes: 1,
                pitches: c.pitches,
                offsets: c.offsets,
                modifiers: c.modifiers,
            };
            fds.push(c.fds[0].as_raw_fd());
        } else {
            hdr.has_cursor = 0;
        }
    }
    send_with_fds(sock, &hdr, &fds)
}

pub fn recv_kms_frame(sock: RawFd) -> Result<KmsFrame> {
    let (hdr, mut fds) = recv_with_fds::<WireFrameHeader>(sock)?;
    if hdr.status != 0 {
        if hdr.status > 0 {
            return Err(Error::from_raw_os_error(hdr.status));
        }
        return Err(Error::other("KMS helper failed to capture frame"));
    }
    let n_primary = (hdr.primary.num_planes as usize).min(4);
    if fds.len() < n_primary {
        return Err(Error::new(
            ErrorKind::InvalidData,
            "KMS helper sent fewer primary DMA-BUF FDs than declared",
        ));
    }
    let rest = fds.split_off(n_primary);
    let primary = ExportedPlane {
        fb_id: hdr.primary.fb_id,
        width: hdr.primary.width,
        height: hdr.primary.height,
        fourcc: hdr.primary.fourcc,
        flags: hdr.primary.flags,
        num_planes: hdr.primary.num_planes,
        pitches: hdr.primary.pitches,
        offsets: hdr.primary.offsets,
        modifiers: hdr.primary.modifiers,
        fds,
    };
    let cursor = if hdr.has_cursor != 0 && !rest.is_empty() {
        Some(ExportedPlane {
            fb_id: hdr.cursor.fb_id,
            width: hdr.cursor.width,
            height: hdr.cursor.height,
            fourcc: hdr.cursor.fourcc,
            flags: hdr.cursor.flags,
            num_planes: 1,
            pitches: hdr.cursor.pitches,
            offsets: hdr.cursor.offsets,
            modifiers: hdr.cursor.modifiers,
            fds: rest,
        })
    } else {
        None
    };
    Ok(KmsFrame {
        primary,
        cursor,
        cursor_x: hdr.cursor_x,
        cursor_y: hdr.cursor_y,
        cursor_w: hdr.cursor_w,
        cursor_h: hdr.cursor_h,
        hdr_eotf: hdr.hdr_eotf,
        colorspace: hdr.colorspace,
        max_luminance_nits: hdr.max_luminance_nits,
    })
}

pub fn write_fixed_str<const N: usize>(dst: &mut [u8; N], src: &str) {
    let bytes = src.as_bytes();
    let len = bytes.len().min(N.saturating_sub(1));
    dst[..len].copy_from_slice(&bytes[..len]);
    dst[len] = 0;
}

pub fn read_fixed_str<const N: usize>(src: &[u8; N]) -> String {
    let end = src.iter().position(|&b| b == 0).unwrap_or(N);
    String::from_utf8_lossy(&src[..end]).into_owned()
}

pub fn socketpair_seqpacket() -> Result<(OwnedFd, OwnedFd)> {
    let mut sv = [-1i32; 2];
    let rc = unsafe {
        libc::socketpair(
            libc::AF_UNIX,
            libc::SOCK_SEQPACKET | libc::SOCK_CLOEXEC,
            0,
            sv.as_mut_ptr(),
        )
    };
    if rc != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(unsafe { (OwnedFd::from_raw_fd(sv[0]), OwnedFd::from_raw_fd(sv[1])) })
}
