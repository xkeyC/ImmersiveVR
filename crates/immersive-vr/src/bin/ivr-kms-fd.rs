//! Minimal DRM/KMS DMA-BUF FD helper binary for ImmersiveVR (`ivr-kms-fd`).
//!
//! Links ONLY `libc` (zero CUDA/TensorRT/EGL/ORT dependencies) so granting
//! `sudo setcap cap_sys_admin+ep ./target/release/ivr-kms-fd` works reliably
//! under Linux `AT_SECURE=1` (even inside `nix develop` / NixOS).
//!
//! Protocol over FD 3 (`AF_UNIX`, `SOCK_SEQPACKET`):
//! 1. On startup, opens the requested monitor's DRM CRTC/planes and sends one
//!    [`WireInitHeader`] reply.
//! 2. Reads 1-byte commands from FD 3:
//!    - `b'F'`: captures the current primary (+ optional cursor) framebuffer as
//!      DMA-BUF FD(s) and sends [`WireFrameHeader`] + `SCM_RIGHTS` FDs.
//!    - `b'Q'` or EOF: exits cleanly.

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("ivr-kms-fd is only supported on Linux");
    std::process::exit(1);
}

#[cfg(target_os = "linux")]
#[path = "../kms_drm.rs"]
mod kms_drm;

#[cfg(target_os = "linux")]
fn main() {
    use kms_drm::{
        send_kms_frame, send_with_fds, write_fixed_str, DrmKmsReader, WireFrameHeader,
        WireInitHeader,
    };

    // Die cleanly if the parent `immersive-vr` process exits.
    unsafe {
        let _ = libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM);
    }

    let monitor = std::env::args().nth(1).unwrap_or_default();
    let sock_fd: i32 = 3;

    let mut reader = match DrmKmsReader::open(&monitor) {
        Ok(r) => r,
        Err(err) => {
            let hdr = WireInitHeader {
                status: err.raw_os_error().unwrap_or(-1),
                ..Default::default()
            };
            let _ = send_with_fds(sock_fd, &hdr, &[]);
            eprintln!("ivr-kms-fd: failed to open DRM/KMS output ({monitor:?}): {err}");
            std::process::exit(1);
        }
    };

    // Probe one frame right away so missing CAP_SYS_ADMIN is reported cleanly on init.
    match reader.capture_frame() {
        Ok(_probe) => {
            let mut hdr = WireInitHeader {
                status: 0,
                width: reader.width,
                height: reader.height,
                crtc_id: reader.crtc_id,
                ..Default::default()
            };
            write_fixed_str(&mut hdr.card_path, &reader.card_path.to_string_lossy());
            write_fixed_str(&mut hdr.connector_name, &reader.connector_name);
            if send_with_fds(sock_fd, &hdr, &[]).is_err() {
                return;
            }
        }
        Err(err) => {
            let hdr = WireInitHeader {
                status: err.raw_os_error().unwrap_or(libc::EPERM),
                ..Default::default()
            };
            let _ = send_with_fds(sock_fd, &hdr, &[]);
            eprintln!("ivr-kms-fd: initial KMS framebuffer export failed: {err}");
            std::process::exit(2);
        }
    }

    let mut cmd = [0u8; 1];
    loop {
        let n = unsafe { libc::recv(sock_fd, cmd.as_mut_ptr() as *mut libc::c_void, 1, 0) };
        if n <= 0 {
            if n < 0 {
                let err = std::io::Error::last_os_error();
                if err.raw_os_error() == Some(libc::EINTR) {
                    continue;
                }
            }
            break;
        }
        match cmd[0] {
            b'F' => match reader.capture_frame() {
                Ok(frame) => {
                    if send_kms_frame(sock_fd, &frame).is_err() {
                        break;
                    }
                }
                Err(err) => {
                    let hdr = WireFrameHeader {
                        status: err.raw_os_error().unwrap_or(-1),
                        ..Default::default()
                    };
                    if send_with_fds(sock_fd, &hdr, &[]).is_err() {
                        break;
                    }
                }
            },
            b'Q' => break,
            _ => {}
        }
    }
}
