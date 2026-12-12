//! Linux desktop capture into GPU memory, adapted from `pico-connect-linux`.
//!
//! Supported capture paths (selected automatically, or overridden with
//! `IVR_CAPTURE=pipewire|screencopy|x11` or `IVR_PW_NODE=<id>`):
//! - Wayland `org.freedesktop.portal.ScreenCast` (`ashpd`) -> PipeWire
//!   (`gst-launch-1.0 pipewiresrc fd=3 path=<node> ... ! fdsink fd=1`),
//!   persisting the restore token so the compositor dialog only shows once and
//!   automatically applying `videocrop` when KDE grants a combined workspace stream.
//! - Wayland `wlr-screencopy` (`wf-recorder` -> `ffmpeg`) on niri when
//!   `wf-recorder` is installed (isolating `/tmp` with `bwrap` if disk-backed).
//! - X11 (`ffmpeg -f x11grab`) when running under X11 (`WAYLAND_DISPLAY` unset).

use super::{Capture, ImagePool, LatestFrame};
use crate::gpu::Gpu;
use anyhow::{anyhow, bail, Context as _, Result};
use ashpd::desktop::{
    screencast::{
        CursorMode, OpenPipeWireRemoteOptions, Screencast, SelectSourcesOptions, SourceType,
        StartCastOptions,
    },
    CreateSessionOptions, PersistMode, Session,
};
use std::{
    fs,
    io::{BufReader, Read},
    os::{
        fd::{AsRawFd, OwnedFd},
        unix::{fs::PermissionsExt, process::CommandExt},
    },
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
    time::{Duration, Instant},
};

#[derive(Debug, Clone)]
struct MonitorInfo {
    name: String,
    width: usize,
    height: usize,
    /// Physical origin (used by X11 x11grab).
    x: i32,
    y: i32,
    /// Logical compositor rectangle (used for ScreenCast portal matching / workspace crop).
    logical_x: i32,
    logical_y: i32,
    logical_w: i32,
    logical_h: i32,
    primary: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PipeWireCrop {
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
}

impl PipeWireCrop {
    fn is_empty(self) -> bool {
        self.left <= 0 && self.top <= 0 && self.right <= 0 && self.bottom <= 0
    }
}

struct PortalSession {
    node_id: u32,
    pw_fd: OwnedFd,
    crop: Option<PipeWireCrop>,
    /// Kept alive for the lifetime of the capture so PipeWire keeps streaming.
    _keepalive: Option<PortalKeepAlive>,
}

struct PortalKeepAlive {
    session: Option<Session<Screencast>>,
    proxy: Option<Screencast>,
    /// Multi-thread worker keeps zbus's D-Bus connection task polled while alive;
    /// dropped last after `session.close()` completes.
    rt: Option<tokio::runtime::Runtime>,
}

impl Drop for PortalKeepAlive {
    fn drop(&mut self) {
        if let (Some(rt), Some(session)) = (self.rt.as_ref(), self.session.take()) {
            let _ = rt.block_on(async {
                let _ = tokio::time::timeout(Duration::from_secs(2), session.close()).await;
            });
        }
        drop(self.proxy.take());
        drop(self.rt.take());
    }
}

/// Kills and reaps spawned child processes if an error occurs before handoff.
struct ChildGuard(Vec<Child>);

impl ChildGuard {
    fn into_inner(mut self) -> Vec<Child> {
        std::mem::take(&mut self.0)
    }
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        for mut child in self.0.drain(..) {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

/// Make a capture child die if the parent process exits unexpectedly.
fn die_with_parent(cmd: &mut Command) {
    // SAFETY: only async-signal-safe prctl runs between fork and exec.
    unsafe {
        cmd.pre_exec(|| {
            if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM) != 0 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }
}

fn command_in_path(name: &str) -> bool {
    std::env::var_os("PATH").is_some_and(|paths| {
        std::env::split_paths(&paths).any(|dir| {
            dir.join(name)
                .metadata()
                .is_ok_and(|m| m.is_file() && (m.permissions().mode() & 0o111) != 0)
        })
    })
}

fn is_pico_hmd_connector(name: &str) -> bool {
    let suffix = format!("-{name}");
    let Ok(entries) = fs::read_dir("/sys/class/drm") else {
        return false;
    };
    for ent in entries.flatten() {
        let fname = ent.file_name();
        let Some(s) = fname.to_str() else { continue };
        if !s.starts_with("card") || !s.ends_with(&suffix) {
            continue;
        }
        if let Ok(edid) = fs::read(ent.path().join("edid")) {
            if edid.len() >= 10 && edid[8] == 0x41 && edid[9] == 0x32 {
                return true;
            }
        }
    }
    false
}

fn detect_via_niri() -> Option<Vec<MonitorInfo>> {
    std::env::var_os("NIRI_SOCKET")?;
    let out = Command::new("niri")
        .args(["msg", "-j", "outputs"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let map: serde_json::Map<String, serde_json::Value> =
        serde_json::from_slice(&out.stdout).ok()?;
    let mut monitors = Vec::new();
    for (name, val) in map {
        if is_pico_hmd_connector(&name) {
            continue;
        }
        // Disabled outputs have `"logical": null` in niri JSON.
        let Some(logical) = val.get("logical").and_then(|v| v.as_object()) else {
            continue;
        };
        let lx = logical.get("x").and_then(|v| v.as_i64()).unwrap_or(0) as i32;
        let ly = logical.get("y").and_then(|v| v.as_i64()).unwrap_or(0) as i32;
        let lw = logical.get("width").and_then(|v| v.as_i64()).unwrap_or(1920) as i32;
        let lh = logical.get("height").and_then(|v| v.as_i64()).unwrap_or(1080) as i32;
        let scale = logical.get("scale").and_then(|v| v.as_f64()).unwrap_or(1.0);
        let rotated = matches!(
            logical.get("transform").and_then(|v| v.as_str()),
            Some("90" | "270" | "Flipped90" | "Flipped270")
        );
        let (pw, ph) = val
            .get("modes")
            .and_then(|m| m.as_array())
            .and_then(|modes| {
                let idx = val.get("current_mode").and_then(|v| v.as_u64())? as usize;
                let mode = modes.get(idx)?;
                let w = mode.get("width")?.as_u64()? as usize;
                let h = mode.get("height")?.as_u64()? as usize;
                Some(if rotated { (h, w) } else { (w, h) })
            })
            .unwrap_or((
                (lw as f64 * scale).round() as usize,
                (lh as f64 * scale).round() as usize,
            ));
        monitors.push(MonitorInfo {
            name,
            width: pw.max(2) & !1,
            height: ph.max(2) & !1,
            x: lx,
            y: ly,
            logical_x: lx,
            logical_y: ly,
            logical_w: lw.max(1),
            logical_h: lh.max(1),
            primary: lx == 0 && ly == 0,
        });
    }
    if monitors.is_empty() {
        return None;
    }
    monitors.sort_by_key(|m| (m.logical_x, m.logical_y));
    if !monitors.iter().any(|m| m.primary) {
        monitors[0].primary = true;
    }
    Some(monitors)
}

fn detect_via_kscreen() -> Option<Vec<MonitorInfo>> {
    let out = Command::new("kscreen-doctor").arg("-j").output().ok()?;
    if !out.status.success() {
        return None;
    }
    let root: serde_json::Value = serde_json::from_slice(&out.stdout).ok()?;
    let outputs = root.get("outputs")?.as_array()?;
    let mut monitors = Vec::new();
    let mut has_primary = false;
    for o in outputs {
        let connected = o.get("connected").and_then(|v| v.as_bool()).unwrap_or(false);
        let enabled = o.get("enabled").and_then(|v| v.as_bool()).unwrap_or(false);
        if !connected || !enabled {
            continue;
        }
        let Some(name) = o.get("name").and_then(|v| v.as_str()) else {
            continue;
        };
        if is_pico_hmd_connector(name) {
            continue;
        }
        let lx = o
            .get("pos")
            .and_then(|p| p.get("x"))
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0)
            .round() as i32;
        let ly = o
            .get("pos")
            .and_then(|p| p.get("y"))
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0)
            .round() as i32;
        let pw = o
            .get("size")
            .and_then(|s| s.get("width"))
            .and_then(|v| v.as_f64())
            .unwrap_or(1920.0)
            .round() as usize;
        let ph = o
            .get("size")
            .and_then(|s| s.get("height"))
            .and_then(|v| v.as_f64())
            .unwrap_or(1080.0)
            .round() as usize;
        let scale = o
            .get("scale")
            .and_then(|v| v.as_f64())
            .unwrap_or(1.0)
            .max(0.25);
        let priority = o.get("priority").and_then(|v| v.as_i64()).unwrap_or(99);
        let primary = priority == 1 && !has_primary;
        if primary {
            has_primary = true;
        }
        monitors.push(MonitorInfo {
            name: name.to_string(),
            width: pw.max(2) & !1,
            height: ph.max(2) & !1,
            x: lx,
            y: ly,
            logical_x: lx,
            logical_y: ly,
            logical_w: (pw as f64 / scale).round().max(1.0) as i32,
            logical_h: (ph as f64 / scale).round().max(1.0) as i32,
            primary,
        });
    }
    if monitors.is_empty() {
        return None;
    }
    monitors.sort_by_key(|m| (m.logical_x, m.logical_y));
    if !has_primary {
        monitors[0].primary = true;
    }
    Some(monitors)
}

fn detect_via_xrandr() -> Option<Vec<MonitorInfo>> {
    let out = Command::new("xrandr").arg("--current").output().ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let mut monitors = Vec::new();
    for line in text.lines() {
        if !line.contains(" connected") {
            continue;
        }
        let Some(name) = line.split_whitespace().next() else {
            continue;
        };
        let primary = line.contains(" primary ");
        let mut geom = None;
        for tok in line.split_whitespace() {
            if let Some((dim, off)) = tok.split_once('+') {
                if let (Some((ws, hs)), Some((xs, ys))) = (dim.split_once('x'), off.split_once('+'))
                {
                    if let (Ok(wv), Ok(hv), Ok(xv), Ok(yv)) = (
                        ws.parse::<usize>(),
                        hs.parse::<usize>(),
                        xs.parse::<i32>(),
                        ys.parse::<i32>(),
                    ) {
                        geom = Some((wv, hv, xv, yv));
                        break;
                    }
                }
            }
        }
        // Connected but disabled outputs have no active WxH+X+Y mode geometry.
        let Some((w, h, x, y)) = geom else {
            continue;
        };
        monitors.push(MonitorInfo {
            name: name.to_string(),
            width: w.max(2) & !1,
            height: h.max(2) & !1,
            x,
            y,
            logical_x: x,
            logical_y: y,
            logical_w: w as i32,
            logical_h: h as i32,
            primary,
        });
    }
    if monitors.is_empty() {
        return None;
    }
    monitors.sort_by_key(|m| (m.x, m.y));
    if !monitors.iter().any(|m| m.primary) {
        monitors[0].primary = true;
    }
    Some(monitors)
}

fn detect_via_drm() -> Option<Vec<MonitorInfo>> {
    let entries = fs::read_dir(Path::new("/sys/class/drm")).ok()?;
    let mut connectors: Vec<_> = entries
        .flatten()
        .filter_map(|e| {
            let name = e.file_name().to_string_lossy().to_string();
            (name.starts_with("card") && name.contains('-')).then_some((name, e.path()))
        })
        .collect();
    connectors.sort_by(|a, b| a.0.cmp(&b.0));
    let mut monitors = Vec::new();
    let mut ox = 0i32;
    for (name, path) in connectors {
        if fs::read_to_string(path.join("status"))
            .unwrap_or_default()
            .trim()
            != "connected"
        {
            continue;
        }
        let modes = fs::read_to_string(path.join("modes")).unwrap_or_default();
        let (w, h) = modes
            .lines()
            .next()
            .and_then(|line| {
                let line = line.trim().trim_end_matches('i').trim_end_matches('p');
                let (ws, hs) = line.split_once('x')?;
                Some((ws.parse::<usize>().ok()?, hs.parse::<usize>().ok()?))
            })
            .unwrap_or((1920, 1080));
        let idx = monitors.len();
        monitors.push(MonitorInfo {
            name,
            width: w.max(2) & !1,
            height: h.max(2) & !1,
            x: ox,
            y: 0,
            logical_x: ox,
            logical_y: 0,
            logical_w: w as i32,
            logical_h: h as i32,
            primary: idx == 0,
        });
        ox += w as i32;
    }
    (!monitors.is_empty()).then_some(monitors)
}

fn detect_monitors() -> Vec<MonitorInfo> {
    detect_via_niri()
        .or_else(detect_via_kscreen)
        .or_else(detect_via_xrandr)
        .or_else(detect_via_drm)
        .unwrap_or_else(|| {
            vec![MonitorInfo {
                name: "default".into(),
                width: 1920,
                height: 1080,
                x: 0,
                y: 0,
                logical_x: 0,
                logical_y: 0,
                logical_w: 1920,
                logical_h: 1080,
                primary: true,
            }]
        })
}

fn pick_monitor(monitors: &[MonitorInfo], index: usize) -> Result<MonitorInfo> {
    if index == 0 {
        return Ok(monitors
            .iter()
            .find(|m| m.primary)
            .or_else(|| monitors.first())
            .cloned()
            .expect("at least one monitor"));
    }
    monitors.get(index - 1).cloned().ok_or_else(|| {
        anyhow!(
            "monitor {index} not found ({} monitor(s) detected: {})",
            monitors.len(),
            monitors
                .iter()
                .enumerate()
                .map(|(i, m)| format!("{}:{} ({}x{})", i + 1, m.name, m.width, m.height))
                .collect::<Vec<_>>()
                .join(", ")
        )
    })
}

fn restore_token_path() -> Option<PathBuf> {
    let base = std::env::var_os("XDG_DATA_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local/share")))?;
    Some(base.join("immersive-vr").join("screencast_restore_token"))
}

fn load_restore_token() -> Option<String> {
    let text = fs::read_to_string(restore_token_path()?).ok()?;
    let trimmed = text.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_string())
}

fn save_restore_token(token: &str) {
    if token.is_empty() {
        return;
    }
    if let Some(path) = restore_token_path() {
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let _ = fs::write(path, token);
    }
}

fn remove_restore_token() {
    if let Some(path) = restore_token_path() {
        let _ = fs::remove_file(path);
    }
}

async fn request_portal_screencast(
    monitors: &[MonitorInfo],
    target: &MonitorInfo,
    saved_token: Option<&str>,
) -> Result<(Screencast, Session<Screencast>, u32, OwnedFd, Option<PipeWireCrop>)> {
    // Use a private D-Bus connection bound to this portal runtime rather than
    // `Screencast::new()` (which caches a global `zbus::Connection` whose I/O
    // task would die when this runtime shuts down).
    let conn = ashpd::zbus::Connection::session()
        .await
        .context("connecting to D-Bus session bus")?;
    let proxy = Screencast::with_connection(conn)
        .await
        .context("connecting to org.freedesktop.portal.ScreenCast")?;
    let session = proxy
        .create_session(CreateSessionOptions::default())
        .await
        .context("ScreenCast CreateSession")?;
    let select_opts = SelectSourcesOptions::default()
        .set_cursor_mode(CursorMode::EMBEDDED)
        .set_sources(SourceType::MONITOR)
        .set_multiple(monitors.len() > 1)
        .set_restore_token(saved_token)
        .set_persist_mode(PersistMode::ExplicitlyRevoked);
    if let Err(err) = proxy
        .select_sources(&session, select_opts)
        .await
        .context("ScreenCast SelectSources")
        .and_then(|req| req.response().context("ScreenCast SelectSources response"))
    {
        let _ = session.close().await;
        return Err(err);
    }
    let response = match proxy
        .start(&session, None, StartCastOptions::default())
        .await
        .context("ScreenCast Start (user cancelled or portal rejected)")
        .and_then(|req| req.response().context("ScreenCast Start response"))
    {
        Ok(resp) => resp,
        Err(err) => {
            let _ = session.close().await;
            return Err(err);
        }
    };
    if let Some(tok) = response.restore_token() {
        save_restore_token(tok);
    }
    let streams = response.streams();
    if streams.is_empty() {
        let _ = session.close().await;
        bail!("ScreenCast portal returned 0 monitor streams");
    }

    // Handle KDE Plasma combined workspace stream when multiple monitors are shared as one.
    let mut chosen_node = None;
    let mut chosen_crop = None;
    if streams.len() == 1 && monitors.len() > 1 {
        let s = &streams[0];
        if s.position().is_none() {
            if let Some((sw, sh)) = s.size() {
                let min_x = monitors.iter().map(|m| m.logical_x).min().unwrap_or(0);
                let min_y = monitors.iter().map(|m| m.logical_y).min().unwrap_or(0);
                let max_x = monitors
                    .iter()
                    .map(|m| m.logical_x + m.logical_w)
                    .max()
                    .unwrap_or(1);
                let max_y = monitors
                    .iter()
                    .map(|m| m.logical_y + m.logical_h)
                    .max()
                    .unwrap_or(1);
                let bbox_w = (max_x - min_x).max(1);
                let bbox_h = (max_y - min_y).max(1);
                if sw >= bbox_w - 8 && sh >= bbox_h - 8 {
                    let sx = sw as f64 / bbox_w as f64;
                    let sy = sh as f64 / bbox_h as f64;
                    if (sx - sy).abs() / sx.max(sy) < 0.15 {
                        let left = ((target.logical_x - min_x) as f64 * sx)
                            .round()
                            .clamp(0.0, sw as f64) as i32;
                        let top = ((target.logical_y - min_y) as f64 * sy)
                            .round()
                            .clamp(0.0, sh as f64) as i32;
                        let cw = (((target.logical_w as f64 * sx)
                            .round()
                            .clamp(2.0, (sw - left).max(2) as f64)
                            as i32)
                            & !1)
                            .max(2);
                        let ch = (((target.logical_h as f64 * sy)
                            .round()
                            .clamp(2.0, (sh - top).max(2) as f64)
                            as i32)
                            & !1)
                            .max(2);
                        let right = (sw - left - cw).max(0);
                        let bottom = (sh - top - ch).max(0);
                        chosen_node = Some(s.pipe_wire_node_id());
                        chosen_crop = Some(PipeWireCrop {
                            left,
                            top,
                            right,
                            bottom,
                        });
                        tracing::info!(
                            monitor = %target.name,
                            pw_node = s.pipe_wire_node_id(),
                            ?chosen_crop,
                            "portal granted combined workspace stream; cropping target monitor"
                        );
                    }
                }
            }
        }
    }

    let node_id = match chosen_node {
        Some(id) => id,
        None => {
            let mut by_pos: Vec<(i64, u32)> = streams
                .iter()
                .map(|s| {
                    let dist = match s.position() {
                        Some((px, py)) => {
                            (target.logical_x as i64 - px as i64).abs()
                                + (target.logical_y as i64 - py as i64).abs()
                        }
                        None => i64::MAX / 2,
                    };
                    (dist, s.pipe_wire_node_id())
                })
                .collect();
            by_pos.sort_by_key(|(d, _)| *d);
            by_pos[0].1
        }
    };

    let pw_fd = match proxy
        .open_pipe_wire_remote(&session, OpenPipeWireRemoteOptions::default())
        .await
        .context("ScreenCast OpenPipeWireRemote")
    {
        Ok(fd) => fd,
        Err(err) => {
            let _ = session.close().await;
            return Err(err);
        }
    };

    Ok((proxy, session, node_id, pw_fd, chosen_crop))
}

/// Opens a Wayland `org.freedesktop.portal.ScreenCast` session and maps the
/// requested monitor to its PipeWire node ID, exclusive remote FD, and optional
/// workspace `videocrop` rectangle. Retries once without a saved restore token
/// if the cached token was revoked or invalidated.
fn open_portal_screencast(monitors: &[MonitorInfo], target: &MonitorInfo) -> Result<PortalSession> {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .thread_name("screencast-portal")
        .enable_all()
        .build()
        .context("building ScreenCast portal runtime")?;
    let saved_token = load_restore_token();
    let res = rt.block_on(request_portal_screencast(
        monitors,
        target,
        saved_token.as_deref(),
    ));
    let (proxy, session, node_id, pw_fd, crop) = match res {
        Ok(ok) => ok,
        Err(err) if saved_token.is_some() => {
            tracing::warn!(
                %err,
                "saved ScreenCast restore token failed; clearing token and retrying interactively"
            );
            remove_restore_token();
            rt.block_on(request_portal_screencast(monitors, target, None))?
        }
        Err(err) => return Err(err),
    };

    Ok(PortalSession {
        node_id,
        pw_fd,
        crop,
        _keepalive: Some(PortalKeepAlive {
            session: Some(session),
            proxy: Some(proxy),
            rt: Some(rt),
        }),
    })
}

fn spawn_pipewire_gst(
    node_id: u32,
    pw_fd: Option<&OwnedFd>,
    crop: Option<PipeWireCrop>,
    width: usize,
    height: usize,
    fps: u32,
    use_dmabuf: bool,
) -> Result<Child> {
    let cap_fps = fps.max(1);
    let mut args: Vec<String> = vec!["-q".into(), "pipewiresrc".into()];
    if pw_fd.is_some() {
        args.push("fd=3".into());
    }
    args.extend([
        format!("path={node_id}"),
        "stream-properties=props,node.dont-fallback=(boolean)true,node.dont-reconnect=(boolean)true"
            .into(),
        "do-timestamp=true".into(),
    ]);
    if use_dmabuf {
        // Zero-copy DMA-BUF path with PipeWire explicit sync (Spa:Enum:Data:SyncObj):
        // KWin exports its GPU framebuffer directly without synchronous glReadPixels on
        // the compositor thread (which stalls 240 Hz HDR compositing and causes black
        // screen flashes on NVIDIA). EGL/GL detiles and downloads in gst-launch-1.0's
        // own process before handing BGRx to the pipe.
        args.extend([
            "!".into(),
            format!("video/x-raw(memory:DMABuf),max-framerate={cap_fps}/1"),
            "!".into(),
            "glupload".into(),
            "!".into(),
            "glcolorconvert".into(),
            "!".into(),
            "gldownload".into(),
            "!".into(),
        ]);
        if let Some(c) = crop.filter(|c| !c.is_empty()) {
            args.extend([
                "videocrop".into(),
                format!("left={}", c.left),
                format!("top={}", c.top),
                format!("right={}", c.right),
                format!("bottom={}", c.bottom),
                "!".into(),
            ]);
        }
        args.extend([
            "videoscale".into(),
            "!".into(),
            format!("video/x-raw,format=BGRA,width={width},height={height}"),
            "!".into(),
            // Place leaky queue AFTER gldownload so DMA-BUF handles & fences return to
            // KWin immediately instead of sitting queued behind pipe writes.
            "queue".into(),
            "max-size-buffers=2".into(),
            "max-size-bytes=0".into(),
            "max-size-time=0".into(),
            "leaky=downstream".into(),
            "!".into(),
            "fdsink".into(),
            "fd=1".into(),
            "sync=false".into(),
        ]);
    } else {
        // CPU MemFd fallback (used if DMA-BUF/EGL is unavailable or IVR_PW_DMABUF=0).
        args.extend([
            "always-copy=true".into(),
            "max-buffers=8".into(),
            "!".into(),
            format!("video/x-raw,max-framerate={cap_fps}/1"),
            "!".into(),
            // Disable byte/time caps: GStreamer's default max-size-bytes=10 MB is smaller
            // than a single 33.2 MB 4K frame, which caused permanent queue overruns.
            "queue".into(),
            "max-size-buffers=2".into(),
            "max-size-bytes=0".into(),
            "max-size-time=0".into(),
            "leaky=downstream".into(),
            "!".into(),
        ]);
        if let Some(c) = crop.filter(|c| !c.is_empty()) {
            args.extend([
                "videocrop".into(),
                format!("left={}", c.left),
                format!("top={}", c.top),
                format!("right={}", c.right),
                format!("bottom={}", c.bottom),
                "!".into(),
            ]);
        }
        args.extend([
            "videoconvert".into(),
            "n-threads=4".into(),
            "!".into(),
            "videoscale".into(),
            "!".into(),
            format!("video/x-raw,format=BGRx,width={width},height={height}"),
            "!".into(),
            "fdsink".into(),
            "fd=1".into(),
            "sync=false".into(),
        ]);
    }

    let mut cmd = Command::new("gst-launch-1.0");
    cmd.args(&args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    die_with_parent(&mut cmd);
    if let Some(fd) = pw_fd {
        let raw_fd = fd.as_raw_fd();
        // SAFETY: only async-signal-safe fcntl/dup2 syscalls run before exec.
        unsafe {
            cmd.pre_exec(move || {
                if raw_fd == 3 {
                    // dup2(3, 3) is a POSIX no-op and leaves FD_CLOEXEC set; clear it explicitly.
                    let flags = libc::fcntl(3, libc::F_GETFD);
                    if flags < 0 || libc::fcntl(3, libc::F_SETFD, flags & !libc::FD_CLOEXEC) < 0 {
                        return Err(std::io::Error::last_os_error());
                    }
                } else if libc::dup2(raw_fd, 3) < 0 {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
        }
    }
    cmd.spawn().context("spawning gst-launch-1.0 pipewiresrc")
}

fn screencopy_command() -> Command {
    let mut fs = std::mem::MaybeUninit::<libc::statfs>::uninit();
    // SAFETY: statfs initializes fs on success; pathname is NUL-terminated.
    let tmp_is_tmpfs = unsafe { libc::statfs(c"/tmp".as_ptr(), fs.as_mut_ptr()) } == 0
        && unsafe { fs.assume_init() }.f_type == libc::TMPFS_MAGIC;
    if !tmp_is_tmpfs && command_in_path("bwrap") {
        let mut cmd = Command::new("bwrap");
        cmd.args([
            "--die-with-parent",
            "--bind",
            "/",
            "/",
            "--dev-bind",
            "/dev",
            "/dev",
            "--tmpfs",
            "/tmp",
            "--",
            "wf-recorder",
        ]);
        cmd
    } else {
        Command::new("wf-recorder")
    }
}

fn spawn_screencopy(
    output: &str,
    width: usize,
    height: usize,
    fps: u32,
) -> Result<(Child, Child)> {
    let fps_str = fps.clamp(15, 240).to_string();
    let mut rec_cmd = screencopy_command();
    die_with_parent(&mut rec_cmd);
    let mut producer = rec_cmd
        .args([
            "-o",
            output,
            "--no-dmabuf",
            "-D",
            "-r",
            &fps_str,
            "-c",
            "rawvideo",
            "-x",
            "bgr0",
            "-m",
            "nut",
            "-f",
            "pipe:1",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .context("spawning wf-recorder")?;
    if let Some(stderr) = producer.stderr.take() {
        spawn_stderr_log(stderr, "wf-recorder");
    }
    let prod_stdout = match producer.stdout.take() {
        Some(stdout) => stdout,
        None => {
            let _ = producer.kill();
            let _ = producer.wait();
            bail!("wf-recorder stdout pipe missing");
        }
    };

    let mut ff_cmd = Command::new("ffmpeg");
    die_with_parent(&mut ff_cmd);
    let consumer = match ff_cmd
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-fflags",
            "+nobuffer",
            "-flags",
            "low_delay",
            "-f",
            "nut",
            "-analyzeduration",
            "0",
            "-probesize",
            "32",
            "-i",
            "pipe:0",
            "-vf",
            &format!("scale={width}:{height}"),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr0",
            "pipe:1",
        ])
        .stdin(Stdio::from(prod_stdout))
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .context("spawning ffmpeg raw BGRA reader")
    {
        Ok(c) => c,
        Err(err) => {
            let _ = producer.kill();
            let _ = producer.wait();
            return Err(err);
        }
    };
    Ok((consumer, producer))
}

fn spawn_x11grab(monitor: &MonitorInfo, fps: u32) -> Result<Child> {
    let display = std::env::var("DISPLAY").unwrap_or_else(|_| ":0".into());
    let input = format!("{display}+{},{}", monitor.x.max(0), monitor.y.max(0));
    let mut cmd = Command::new("ffmpeg");
    die_with_parent(&mut cmd);
    cmd.args([
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "x11grab",
        "-framerate",
        &fps.clamp(15, 240).to_string(),
        "-video_size",
        &format!("{}x{}", monitor.width, monitor.height),
        "-i",
        &input,
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr0",
        "pipe:1",
    ])
    .stdin(Stdio::null())
    .stdout(Stdio::piped())
    .stderr(Stdio::piped())
    .spawn()
    .context("spawning ffmpeg x11grab")
}

fn spawn_stderr_log(stderr: impl Read + Send + 'static, tag: &'static str) {
    let _ = std::thread::Builder::new()
        .name(format!("{tag}-stderr"))
        .spawn(move || {
            use std::io::BufRead;
            let reader = BufReader::new(stderr);
            for line in reader.lines().map_while(Result::ok) {
                let line = line.trim();
                if !line.is_empty() {
                    tracing::warn!(source = tag, "{line}");
                }
            }
        });
}

/// Starts capturing monitor `index` (0 = primary, 1.. = 1-based) on Linux.
pub(super) fn start(
    index: usize,
    fps: u32,
    latest: Arc<LatestFrame>,
    gpu: Arc<Gpu>,
) -> Result<Capture> {
    let monitors = detect_monitors();
    let monitor = pick_monitor(&monitors, index)?;
    let (width, height) = (monitor.width, monitor.height);
    let mode = std::env::var("IVR_CAPTURE")
        .unwrap_or_else(|_| "auto".into())
        .to_ascii_lowercase();
    let explicit_pw_node = std::env::var("IVR_PW_NODE")
        .or_else(|_| std::env::var("PICO_PW_NODE"))
        .ok()
        .and_then(|s| s.parse::<u32>().ok());

    // Sunshine-style zero-copy DRM/KMS capture (avoids KWin PipeWire screencast &
    // NVIDIA HDR black-screen flashes completely). Used explicitly with IVR_CAPTURE=kms
    // or automatically in `auto` mode whenever CAP_SYS_ADMIN / `ivr-kms-fd` is enabled.
    if mode == "kms" {
        return crate::capture_kms::start_kms(&monitor.name, fps, latest, gpu);
    }
    if mode == "auto" && explicit_pw_node.is_none() {
        match crate::capture_kms::start_kms(&monitor.name, fps, latest.clone(), gpu.clone()) {
            Ok(cap) => return Ok(cap),
            Err(err) => {
                tracing::info!(
                    reason = %err,
                    "DRM/KMS capture unavailable; falling back to desktop portal (to enable zero-flash KMS capture, grant CAP_SYS_ADMIN to ivr-kms-fd)"
                );
            }
        }
    }

    let mut child_guard = ChildGuard(Vec::new());
    let mut portal_keepalive: Option<PortalKeepAlive> = None;

    let use_pw_dmabuf = std::env::var("IVR_PW_DMABUF")
        .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
        .unwrap_or(true);

    let (backend_name, reader_child) = if let Some(node_id) = explicit_pw_node {
        let child = spawn_pipewire_gst(node_id, None, None, width, height, fps, use_pw_dmabuf)?;
        (
            if use_pw_dmabuf {
                "pipewire(node,dmabuf)"
            } else {
                "pipewire(node,memfd)"
            },
            child,
        )
    } else if mode == "screencopy"
        || (mode == "auto"
            && std::env::var_os("NIRI_SOCKET").is_some()
            && command_in_path("wf-recorder"))
    {
        let (consumer, producer) = spawn_screencopy(&monitor.name, width, height, fps)?;
        child_guard.0.push(producer);
        ("wlr-screencopy(wf-recorder)", consumer)
    } else if mode == "pipewire"
        || mode == "portal"
        || (mode == "auto" && std::env::var_os("WAYLAND_DISPLAY").is_some())
    {
        let portal = open_portal_screencast(&monitors, &monitor)?;
        let child = spawn_pipewire_gst(
            portal.node_id,
            Some(&portal.pw_fd),
            portal.crop,
            width,
            height,
            fps,
            use_pw_dmabuf,
        )?;
        // `pw_fd` has been dup2'd into the child; drop parent copy after spawn.
        portal_keepalive = portal._keepalive;
        (
            if use_pw_dmabuf {
                "wayland-portal(pipewire-dmabuf)"
            } else {
                "wayland-portal(pipewire-memfd)"
            },
            child,
        )
    } else if mode == "x11" || std::env::var_os("DISPLAY").is_some() {
        let child = spawn_x11grab(&monitor, fps)?;
        ("x11grab(ffmpeg)", child)
    } else {
        bail!("no Linux display session detected (WAYLAND_DISPLAY/DISPLAY unset); use --synthetic");
    };
    child_guard.0.insert(0, reader_child);

    tracing::info!(
        monitor = %monitor.name,
        width,
        height,
        fps,
        backend = backend_name,
        "capturing Linux desktop"
    );

    let stdout = child_guard.0[0]
        .stdout
        .take()
        .context("capture process has no stdout")?;
    // Enlarge the kernel pipe buffer from 64 KB to 1 MB so 33 MB 4K frames
    // stream out of GStreamer without stalling pipewiresrc.
    unsafe {
        let _ = libc::fcntl(stdout.as_raw_fd(), libc::F_SETPIPE_SZ, 1024 * 1024);
    }
    if let Some(stderr) = child_guard.0[0].stderr.take() {
        spawn_stderr_log(stderr, "linux-capture");
    }

    let pids: Vec<i32> = child_guard.0.iter().map(|c| c.id() as i32).collect();
    let kill_pids = Arc::new(Mutex::new(pids));
    let kill_on_stop = kill_pids.clone();

    let stop = Arc::new(AtomicBool::new(false));
    let stopping = stop.clone();
    let mut pool = ImagePool::new(&gpu)?;

    // Keep `child_guard` armed across `thread::Builder::spawn`: if spawning fails,
    // Drop kills and reaps every child automatically.
    let thread = std::thread::Builder::new()
        .name("linux-capture".into())
        .spawn(move || -> Result<()> {
            let mut children = child_guard.into_inner();
            let _portal = portal_keepalive;
            let result = (|| -> Result<()> {
                let frame_bytes = width * height * 4;
                let mut reader = BufReader::with_capacity(frame_bytes.min(4 * 1024 * 1024), stdout);
                let mut buf = vec![0u8; frame_bytes];
                let mut dropped = 0u64;
                let mut captured = 0u64;
                let mut report = Instant::now();
                while !stopping.load(Ordering::Acquire) {
                    if let Err(err) = reader.read_exact(&mut buf) {
                        if stopping.load(Ordering::Acquire) {
                            break;
                        }
                        tracing::warn!(%err, backend = backend_name, "Linux capture stream ended");
                        break;
                    }
                    let at = Instant::now();
                    let Some(slot) = pool.take(width, height)? else {
                        dropped += 1;
                        if dropped.is_power_of_two() {
                            tracing::warn!(dropped, "no free capture buffer: frame dropped");
                        }
                        continue;
                    };
                    let image = Arc::get_mut(&mut pool.images[slot]).expect("free means unshared");
                    image.upload(&pool.stream, &buf)?;
                    latest.store(pool.images[slot].clone(), at);
                    captured += 1;
                    if report.elapsed() >= Duration::from_secs(5) {
                        let rate = captured as f64 / report.elapsed().as_secs_f64();
                        tracing::info!(
                            fps = format!("{rate:.1}"),
                            backend = backend_name,
                            "desktop capture (last 5 s)"
                        );
                        captured = 0;
                        report = Instant::now();
                    }
                }
                Ok(())
            })();
            // Always clear PIDs under the lock BEFORE reaping children (even on early
            // error) so `on_stop` can never signal a recycled OS PID and no zombies leak.
            {
                let mut guard = kill_pids.lock().unwrap_or_else(|e| e.into_inner());
                guard.clear();
                for child in &mut children {
                    let _ = child.kill();
                }
            }
            for mut child in children {
                let _ = child.wait();
            }
            result
        })
        .context("spawning Linux capture thread")?;

    let on_stop: Box<dyn FnOnce() + Send> = Box::new(move || {
        if let Ok(mut pids) = kill_on_stop.lock() {
            for pid in pids.drain(..) {
                if pid > 0 {
                    // SAFETY: PID is still un-reaped while present in `kill_on_stop`.
                    unsafe { libc::kill(pid, libc::SIGTERM) };
                }
            }
        }
    });

    Ok(Capture {
        size: (width, height),
        stop,
        on_stop: Some(on_stop),
        thread: Some(thread),
    })
}
