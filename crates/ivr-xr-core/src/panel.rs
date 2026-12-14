//! In-VR floating UI panel rendered to an RGBA8 texture (`1280 x 1160`),
//! matching the ImmersiveVR web and PCVR panel aesthetic.
//!
//! Supports both PCVR mode (in-process pipeline) and Standalone APK mode
//! (codec selector, LAN server discovery list + in-VR IP keypad, passthrough, PC mute).

use crate::font::{blend_pixel, FontSet, TextAlign};
use crate::math::{rotate_y, to_xr_quat, to_xr_vec3};
use crate::settings::{
    Language, StreamCodec, XrSettings, MAX_BITRATE_MBPS, MIN_BITRATE_MBPS,
};
use glam::{Mat4, Quat, Vec3};
use openxr as xr;

pub const PANEL_WIDTH: u32 = 1280;
pub const PANEL_HEIGHT: u32 = 1280;
pub const PANEL_WORLD_W: f32 = 0.84;
pub const PANEL_WORLD_H: f32 = PANEL_WORLD_W * (PANEL_HEIGHT as f32 / PANEL_WIDTH as f32);

const BG: [u8; 4] = [18, 20, 26, 236];
const IDLE: [u8; 4] = [0x26, 0x2b, 0x35, 255];
const HOVER: [u8; 4] = [0x3a, 0x42, 0x52, 255];
const ACTIVE: [u8; 4] = [0x4c, 0x8d, 0xff, 255];
const TEXT: [u8; 4] = [0xe6, 0xe8, 0xec, 255];
const WHITE: [u8; 4] = [255, 255, 255, 255];
const DIM: [u8; 4] = [0x8a, 0x8f, 0x99, 255];
const DIMMER: [u8; 4] = [0x6f, 0x76, 0x82, 255];
const WARNING: [u8; 4] = [0xff, 0xb3, 0x5c, 255];

/// A discovered ImmersiveVR LAN server (used in APK mode).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiscoveredServer {
    pub name: String,
    pub url: String,
    pub is_local: bool,
}

/// Runtime capabilities that control which panel rows are shown.
#[derive(Debug, Clone, Copy, Default)]
pub struct PanelCapabilities {
    /// True in standalone APK streaming mode (shows codec, server bar, PC mute).
    pub is_remote_stream: bool,
    /// True when the OpenXR runtime supports passthrough / alpha-blend environment.
    pub supports_passthrough: bool,
    /// True when cylinder/quad compositor layers are supported.
    pub supports_layers: bool,
    /// True when the active client/runtime path supports 10-bit PQ HDR output
    /// (true for standalone Android OpenXR APK streaming; false for SDR PCVR / SteamVR).
    pub supports_hdr_output: bool,
}

/// Dynamic status strings displayed in the panel header.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PanelStatus {
    pub problem: Option<String>,
    pub summary: String,
    pub diagnostics: String,
    pub resolutions: Vec<usize>,
    pub connected_url: Option<String>,
    pub discovered: Vec<DiscoveredServer>,
    /// Headset's current display refresh rate (rounded Hz), shown on the Auto FPS button.
    pub hmd_refresh_hz: Option<u32>,
    /// True when the active video stream is 10-bit PQ HDR.
    pub hdr_active: bool,
    /// True when the PC desktop monitor is currently outputting HDR.
    pub source_hdr: bool,
}

/// Actions triggered by clicking UI controls.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PanelAction {
    SetResolution(usize),
    SetFps(u32),
    SetCodec(StreamCodec),
    SlideBitrate(u32), // 10..=300 Mbps
    ToggleHdr,
    SlideHdrMax(u32), // 0..=1000 nits
    SlideHdrMin(u32), // 0..=1000 nits
    Step { key: &'static str, dir: i32 },
    SlideBackground(u32), // 0..=100 percent
    TogglePassthrough,
    ToggleLayers,
    ToggleMutePc,
    ToggleLanguage,
    ToggleServerPage,
    ConnectServer(String),
    KeypadChar(char),
    KeypadBackspace,
    KeypadClear,
    KeypadConnect,
    Recenter,
    Hide,
    Exit,
}

#[derive(Debug, Clone, Copy)]
enum SliderKind {
    Bitrate,
    Background,
    HdrMax,
    HdrMin,
}

#[derive(Debug, Clone)]
struct ButtonRect {
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    id: String,
    action: PanelAction,
    slider: Option<(SliderKind, f32, f32)>,
}

#[derive(Debug, Clone, Copy)]
pub struct PanelHit {
    pub px: f32,
    pub py: f32,
    pub t: f32,
}

pub struct Panel {
    pub visible: bool,
    pub placed: bool,
    pub position: Vec3,
    pub yaw: f32,
    pub hover_id: Option<String>,
    pub show_server_page: bool,
    pub ip_input: String,
    pub dirty: bool,
    pub rgba: Vec<u8>,
    buttons: Vec<ButtonRect>,
    fonts: FontSet,
}

impl Panel {
    pub fn new(initial_ip: String) -> Self {
        Self {
            visible: true,
            placed: false,
            position: Vec3::new(0.0, -0.28, -0.90),
            yaw: 0.0,
            hover_id: None,
            show_server_page: false,
            ip_input: initial_ip,
            dirty: true,
            rgba: vec![0u8; (PANEL_WIDTH * PANEL_HEIGHT * 4) as usize],
            buttons: Vec::new(),
            fonts: FontSet::load_system(),
        }
    }

    pub fn place_in_front(&mut self, viewer_pos: Vec3, viewer_yaw: f32) {
        let forward = rotate_y(Vec3::new(0.0, 0.0, -0.90), viewer_yaw);
        self.position = Vec3::new(
            viewer_pos.x + forward.x,
            viewer_pos.y - 0.28,
            viewer_pos.z + forward.z,
        );
        self.yaw = viewer_yaw;
        self.placed = true;
    }

    pub fn model_matrix(&self) -> Mat4 {
        Mat4::from_translation(self.position)
            * Mat4::from_rotation_y(self.yaw)
            * Mat4::from_scale(Vec3::new(PANEL_WORLD_W * 0.5, PANEL_WORLD_H * 0.5, 1.0))
    }

    pub fn xr_pose(&self) -> xr::Posef {
        xr::Posef {
            orientation: to_xr_quat(Quat::from_rotation_y(self.yaw)),
            position: to_xr_vec3(self.position),
        }
    }

    pub fn hit_ray(&self, origin: Vec3, direction: Vec3) -> Option<PanelHit> {
        if !self.visible {
            return None;
        }
        let o = rotate_y(origin - self.position, -self.yaw);
        let d = rotate_y(direction, -self.yaw);
        if d.z.abs() < 1e-6 {
            return None;
        }
        let t = -o.z / d.z;
        if t <= 0.0 {
            return None;
        }
        let hit_local = o + d * t;
        let u = hit_local.x / PANEL_WORLD_W + 0.5;
        let v = 0.5 - hit_local.y / PANEL_WORLD_H;
        if !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&v) {
            return None;
        }
        Some(PanelHit {
            px: u * PANEL_WIDTH as f32,
            py: v * PANEL_HEIGHT as f32,
            t,
        })
    }

    pub fn hit_action(&self, hit: PanelHit) -> Option<(String, PanelAction)> {
        let b = self
            .buttons
            .iter()
            .find(|b| hit.px >= b.x && hit.px <= b.x + b.w && hit.py >= b.y && hit.py <= b.y + b.h)?;
        if let Some((kind, tx, tw)) = b.slider {
            let along = ((hit.px - tx) / tw).clamp(0.0, 1.0);
            let action = match kind {
                SliderKind::Bitrate => {
                    let steps = ((MAX_BITRATE_MBPS - MIN_BITRATE_MBPS) / 10) as f32;
                    let mbps = MIN_BITRATE_MBPS + (along * steps).round() as u32 * 10;
                    PanelAction::SlideBitrate(mbps.clamp(MIN_BITRATE_MBPS, MAX_BITRATE_MBPS))
                }
                SliderKind::Background => {
                    let pct = ((along * 20.0).round() * 5.0) as u32;
                    PanelAction::SlideBackground(pct.min(100))
                }
                SliderKind::HdrMax => {
                    let nits = ((along * 100.0).round() * 10.0) as u32;
                    PanelAction::SlideHdrMax(nits.min(1000))
                }
                SliderKind::HdrMin => {
                    let nits = ((along * 100.0).round() * 10.0) as u32;
                    PanelAction::SlideHdrMin(nits.min(1000))
                }
            };
            return Some((b.id.clone(), action));
        }
        Some((b.id.clone(), b.action.clone()))
    }

    /// Update hover highlight from controller rays; returns ray lengths.
    pub fn update_hover(&mut self, rays: &[(Vec3, Vec3)]) -> Vec<f32> {
        let mut hover: Option<String> = None;
        let mut lengths = Vec::with_capacity(rays.len());
        for &(origin, dir) in rays {
            if let Some(hit) = self.hit_ray(origin, dir) {
                lengths.push(hit.t);
                if hover.is_none() {
                    if let Some((id, _)) = self.hit_action(hit) {
                        hover = Some(id);
                    }
                }
            } else {
                lengths.push(2.5);
            }
        }
        if hover != self.hover_id {
            self.hover_id = hover;
            self.dirty = true;
        }
        lengths
    }

    /// Re-render the RGBA8 panel canvas when dirty.
    pub fn redraw(
        &mut self,
        settings: &XrSettings,
        caps: &PanelCapabilities,
        status: &PanelStatus,
    ) {
        self.dirty = false;
        self.buttons.clear();
        self.rgba.fill(0);

        let zh = settings.language == Language::Zh && self.fonts.has_cjk();
        let t = |cn: &'static str, en: &'static str| if zh { cn } else { en };

        fill_round_rect(
            &mut self.rgba,
            PANEL_WIDTH,
            PANEL_HEIGHT,
            0.0,
            0.0,
            PANEL_WIDTH as f32,
            PANEL_HEIGHT as f32,
            36.0,
            BG,
        );

        // Header
        self.fonts.draw_text(
            &mut self.rgba,
            PANEL_WIDTH,
            PANEL_HEIGHT,
            "ImmersiveVR",
            48.0,
            52.0,
            44.0,
            TEXT,
            TextAlign::Left,
        );

        // Language toggle in top-right corner
        self.draw_button(
            if zh { "EN" } else { "中文" },
            PANEL_WIDTH as f32 - 168.0,
            24.0,
            120.0,
            54.0,
            "lang",
            PanelAction::ToggleLanguage,
            false,
        );

        if caps.is_remote_stream {
            let srv_label = if self.show_server_page {
                t("返回设置", "Settings")
            } else {
                t("服务器连接", "Servers")
            };
            self.draw_button(
                srv_label,
                PANEL_WIDTH as f32 - 398.0,
                24.0,
                210.0,
                54.0,
                "server_page",
                PanelAction::ToggleServerPage,
                self.show_server_page,
            );
        }

        let status_line = status
            .problem
            .as_deref()
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| {
                if status.summary.is_empty() {
                    t("等待画面…", "Waiting for the picture…")
                } else {
                    status.summary.as_str()
                }
            });
        let status_color = if status.problem.is_some() {
            WARNING
        } else {
            DIM
        };
        self.fonts.draw_text(
            &mut self.rgba,
            PANEL_WIDTH,
            PANEL_HEIGHT,
            status_line,
            48.0,
            98.0,
            26.0,
            status_color,
            TextAlign::Left,
        );
        self.fonts.draw_text(
            &mut self.rgba,
            PANEL_WIDTH,
            PANEL_HEIGHT,
            &status.diagnostics,
            48.0,
            130.0,
            22.0,
            DIMMER,
            TextAlign::Left,
        );

        if caps.is_remote_stream && self.show_server_page {
            self.draw_server_page(zh, status);
        } else {
            self.draw_main_page(zh, settings, caps, status);
        }

        // Footer hint
        self.fonts.draw_text(
            &mut self.rgba,
            PANEL_WIDTH,
            PANEL_HEIGHT,
            t(
                "短按握持开关面板 · 长按握持拖动屏幕（摇杆调远近/宽度） · 隐藏时按扳机唤出",
                "Tap Grip toggles panel · Hold Grip drags screen (+ stick dist/size) · Trigger wakes",
            ),
            48.0,
            PANEL_HEIGHT as f32 - 34.0,
            23.0,
            DIM,
            TextAlign::Left,
        );
    }

    fn draw_main_page(
        &mut self,
        zh: bool,
        settings: &XrSettings,
        caps: &PanelCapabilities,
        status: &PanelStatus,
    ) {
        let t = |cn: &'static str, en: &'static str| if zh { cn } else { en };
        let mut y = 154.0f32;
        let row = 70.0f32;

        // Resolution row
        self.fonts.draw_text(
            &mut self.rgba,
            PANEL_WIDTH,
            PANEL_HEIGHT,
            t("画面分辨率", "Resolution"),
            48.0,
            y + 28.0,
            30.0,
            TEXT,
            TextAlign::Left,
        );
        let resolutions = if status.resolutions.is_empty() {
            &[1080usize, 1440, 2160][..]
        } else {
            &status.resolutions[..]
        };
        for (i, &h) in resolutions.iter().enumerate() {
            let label = format!("{h}p");
            let id = format!("res:{h}");
            self.draw_button(
                &label,
                380.0 + i as f32 * 185.0,
                y,
                165.0,
                56.0,
                &id,
                PanelAction::SetResolution(h),
                settings.resolution == h,
            );
        }
        // Layer / Mesh toggle on the right side of the resolution row when supported
        if caps.supports_layers {
            let mode_label = if settings.use_layers {
                t("合成层：开", "Layers: on")
            } else {
                t("合成层：关", "Layers: off")
            };
            self.draw_button(
                mode_label,
                965.0,
                y,
                265.0,
                56.0,
                "toggle_layers",
                PanelAction::ToggleLayers,
                settings.use_layers,
            );
        }
        y += row;

        // Capture FPS / Refresh rate switcher row (default = follow HMD refresh rate)
        self.fonts.draw_text(
            &mut self.rgba,
            PANEL_WIDTH,
            PANEL_HEIGHT,
            t("采集帧率", "Capture FPS"),
            48.0,
            y + 28.0,
            30.0,
            TEXT,
            TextAlign::Left,
        );
        let auto_label = match status.hmd_refresh_hz {
            Some(hz) => format!("{}({hz})", t("跟随", "Auto")),
            None => t("跟随头显", "Auto").to_string(),
        };
        self.draw_button(
            &auto_label,
            380.0,
            y,
            182.0,
            56.0,
            "fps:0",
            PanelAction::SetFps(0),
            settings.fps == 0,
        );
        for (i, &fps_opt) in [30u32, 60, 120, 144, 240].iter().enumerate() {
            let label = format!("{fps_opt}");
            let id = format!("fps:{fps_opt}");
            self.draw_button(
                &label,
                576.0 + i as f32 * 133.0,
                y,
                120.0,
                56.0,
                &id,
                PanelAction::SetFps(fps_opt),
                settings.fps == fps_opt,
            );
        }
        y += row;

        // Codec row (APK remote stream mode only)
        if caps.is_remote_stream {
            self.fonts.draw_text(
                &mut self.rgba,
                PANEL_WIDTH,
                PANEL_HEIGHT,
                t("视频编码", "Codec"),
                48.0,
                y + 28.0,
                30.0,
                TEXT,
                TextAlign::Left,
            );
            for (i, codec) in [StreamCodec::Hevc, StreamCodec::Av1].into_iter().enumerate() {
                let id = format!("codec:{}", codec.as_str());
                self.draw_button(
                    codec.label(),
                    380.0 + i as f32 * 185.0,
                    y,
                    165.0,
                    56.0,
                    &id,
                    PanelAction::SetCodec(codec),
                    settings.codec == codec,
                );
            }
            if caps.supports_passthrough {
                let pt_label = if settings.passthrough {
                    t("透视：开", "Passthrough: on")
                } else {
                    t("透视：关", "Passthrough: off")
                };
                self.draw_button(
                    pt_label,
                    965.0,
                    y,
                    265.0,
                    56.0,
                    "passthrough",
                    PanelAction::TogglePassthrough,
                    settings.passthrough,
                );
            }
            y += row;

            // Streaming bitrate slider (10..=300 Mbps, 10 Mbps steps, default 100 Mbps)
            self.fonts.draw_text(
                &mut self.rgba,
                PANEL_WIDTH,
                PANEL_HEIGHT,
                t("视频码率", "Bitrate"),
                48.0,
                y + 24.0,
                29.0,
                TEXT,
                TextAlign::Left,
            );
            let bitrate_norm = ((settings.bitrate_mbps as f32 - MIN_BITRATE_MBPS as f32)
                / (MAX_BITRATE_MBPS - MIN_BITRATE_MBPS) as f32)
                .clamp(0.0, 1.0);
            self.draw_slider(
                "slide:bitrate",
                SliderKind::Bitrate,
                380.0,
                y + 10.0,
                520.0,
                30.0,
                bitrate_norm,
            );
            self.fonts.draw_text(
                &mut self.rgba,
                PANEL_WIDTH,
                PANEL_HEIGHT,
                &format!("{} Mbps", settings.bitrate_mbps),
                1045.0,
                y + 24.0,
                29.0,
                WHITE,
                TextAlign::Center,
            );
            y += 58.0;
        } else if caps.supports_passthrough {
            self.fonts.draw_text(
                &mut self.rgba,
                PANEL_WIDTH,
                PANEL_HEIGHT,
                t("环境透视", "Passthrough"),
                48.0,
                y + 28.0,
                30.0,
                TEXT,
                TextAlign::Left,
            );
            let pt_label = if settings.passthrough {
                t("透视：开", "Passthrough: on")
            } else {
                t("透视：关", "Passthrough: off")
            };
            self.draw_button(
                pt_label,
                380.0,
                y,
                265.0,
                56.0,
                "passthrough",
                PanelAction::TogglePassthrough,
                settings.passthrough,
            );
            y += row;
        }

        // HDR toggle + PC HDR status row (only interactive when the client supports HDR output;
        // on SDR-only PCVR/SteamVR runtimes, show a clear status badge instead of inert sliders).
        if caps.supports_hdr_output {
            self.fonts.draw_text(
                &mut self.rgba,
                PANEL_WIDTH,
                PANEL_HEIGHT,
                t("HDR 模式", "HDR Mode"),
                48.0,
                y + 28.0,
                30.0,
                TEXT,
                TextAlign::Left,
            );
            let hdr_label = if settings.hdr {
                if status.hdr_active {
                    t("HDR：开（10-bit PQ）", "HDR: On (10-bit PQ)")
                } else if status.source_hdr {
                    t("HDR：开（自动）", "HDR: On (Auto)")
                } else {
                    t("HDR：自动（桌面SDR）", "HDR: Auto (PC SDR)")
                }
            } else {
                t("HDR：关（SDR映射）", "HDR: Off (SDR Map)")
            };
            self.draw_button(
                hdr_label,
                380.0,
                y,
                390.0,
                56.0,
                "toggle_hdr",
                PanelAction::ToggleHdr,
                settings.hdr,
            );
            let src_badge = if status.source_hdr {
                t("PC 处于 HDR 模式", "PC HDR Active")
            } else {
                t("PC 当前为 SDR", "PC SDR")
            };
            self.fonts.draw_text(
                &mut self.rgba,
                PANEL_WIDTH,
                PANEL_HEIGHT,
                src_badge,
                795.0,
                y + 28.0,
                26.0,
                if status.source_hdr { WHITE } else { DIM },
                TextAlign::Left,
            );
            y += 66.0;

            // HDR Max / Min Nits calibration sliders (0..1000) — only shown when HDR mode is enabled;
            // manual SDR mapping mode uses a fixed algorithm anchored to desktop SDR white.
            if settings.hdr {
                self.fonts.draw_text(
                    &mut self.rgba,
                    PANEL_WIDTH,
                    PANEL_HEIGHT,
                    t("HDR 最高亮度", "HDR Max Nits"),
                    48.0,
                    y + 24.0,
                    29.0,
                    TEXT,
                    TextAlign::Left,
                );
                self.draw_slider(
                    "slide:hdr_max",
                    SliderKind::HdrMax,
                    380.0,
                    y + 10.0,
                    520.0,
                    30.0,
                    settings.hdr_max_nits / 1000.0,
                );
                self.fonts.draw_text(
                    &mut self.rgba,
                    PANEL_WIDTH,
                    PANEL_HEIGHT,
                    &format!("{:.0} nit", settings.hdr_max_nits),
                    1025.0,
                    y + 24.0,
                    29.0,
                    WHITE,
                    TextAlign::Center,
                );
                y += 58.0;

                self.fonts.draw_text(
                    &mut self.rgba,
                    PANEL_WIDTH,
                    PANEL_HEIGHT,
                    t("HDR 最低亮度", "HDR Min Nits"),
                    48.0,
                    y + 24.0,
                    29.0,
                    TEXT,
                    TextAlign::Left,
                );
                self.draw_slider(
                    "slide:hdr_min",
                    SliderKind::HdrMin,
                    380.0,
                    y + 10.0,
                    520.0,
                    30.0,
                    settings.hdr_min_nits / 1000.0,
                );
                self.fonts.draw_text(
                    &mut self.rgba,
                    PANEL_WIDTH,
                    PANEL_HEIGHT,
                    &format!("{:.0} nit", settings.hdr_min_nits),
                    1025.0,
                    y + 24.0,
                    29.0,
                    WHITE,
                    TextAlign::Center,
                );
                y += 62.0;
            }
        } else if status.source_hdr {
            self.fonts.draw_text(
                &mut self.rgba,
                PANEL_WIDTH,
                PANEL_HEIGHT,
                t("HDR 映射", "HDR Tone Map"),
                48.0,
                y + 24.0,
                29.0,
                TEXT,
                TextAlign::Left,
            );
            self.fonts.draw_text(
                &mut self.rgba,
                PANEL_WIDTH,
                PANEL_HEIGHT,
                t(
                    "PC HDR -> SDR 映射（当前 PCVR 运行时不支持 HDR 输出）",
                    "PC HDR -> SDR map (PCVR runtime is SDR-only)",
                ),
                380.0,
                y + 24.0,
                25.0,
                DIM,
                TextAlign::Left,
            );
            y += 58.0;
        }

        // Steppers
        let steppers: &[(&'static str, &str, String)] = &[
            (
                "divergence",
                t("立体强度", "3D strength"),
                format!("{:.1} %", settings.divergence),
            ),
            (
                "convergence",
                t("会聚（出屏 ↔ 入屏）", "Convergence"),
                format!("{:.2}", settings.convergence),
            ),
            (
                "distance",
                t("屏幕距离", "Distance"),
                format!("{:.2} m", settings.distance),
            ),
            (
                "width",
                t("屏幕宽度", "Width"),
                format!("{:.1} m", settings.width),
            ),
            (
                "curvature",
                t("曲率", "Curvature"),
                if settings.curvature < 0.01 {
                    t("平面", "Flat").to_string()
                } else {
                    format!("{:.1}", settings.curvature)
                },
            ),
            (
                "height",
                t("高度", "Height"),
                format!(
                    "{}{:.1} m",
                    if settings.height >= 0.0 { "+" } else { "" },
                    settings.height
                ),
            ),
            (
                "sharpness",
                t("锐度", "Sharpness"),
                format!("{:.1}", settings.sharpness),
            ),
        ];

        for (key, label, value) in steppers {
            self.fonts.draw_text(
                &mut self.rgba,
                PANEL_WIDTH,
                PANEL_HEIGHT,
                label,
                48.0,
                y + 25.0,
                30.0,
                TEXT,
                TextAlign::Left,
            );
            self.draw_button(
                "−",
                380.0,
                y,
                110.0,
                52.0,
                &format!("step:{key}:-"),
                PanelAction::Step { key, dir: -1 },
                false,
            );
            self.fonts.draw_text(
                &mut self.rgba,
                PANEL_WIDTH,
                PANEL_HEIGHT,
                value,
                640.0,
                y + 25.0,
                30.0,
                WHITE,
                TextAlign::Center,
            );
            self.draw_button(
                "+",
                790.0,
                y,
                110.0,
                52.0,
                &format!("step:{key}:+"),
                PanelAction::Step { key, dir: 1 },
                false,
            );
            y += 60.0;
        }

        // Passthrough background slider when passthrough is active
        if caps.supports_passthrough && settings.passthrough {
            self.fonts.draw_text(
                &mut self.rgba,
                PANEL_WIDTH,
                PANEL_HEIGHT,
                t("背景透明度", "Background"),
                48.0,
                y + 24.0,
                29.0,
                TEXT,
                TextAlign::Left,
            );
            self.draw_slider(
                "slide:bg",
                SliderKind::Background,
                380.0,
                y + 10.0,
                520.0,
                30.0,
                settings.background,
            );
            self.fonts.draw_text(
                &mut self.rgba,
                PANEL_WIDTH,
                PANEL_HEIGHT,
                &format!("{} %", (settings.background * 100.0).round() as i32),
                1025.0,
                y + 24.0,
                29.0,
                WHITE,
                TextAlign::Center,
            );
            y += 62.0;
        }

        // Bottom action bar
        let action_y = y.max(PANEL_HEIGHT as f32 - 140.0).min(PANEL_HEIGHT as f32 - 134.0);
        self.draw_button(
            t("重新居中", "Recenter"),
            48.0,
            action_y,
            220.0,
            68.0,
            "recenter",
            PanelAction::Recenter,
            false,
        );
        self.draw_button(
            t("隐藏面板", "Hide panel"),
            288.0,
            action_y,
            220.0,
            68.0,
            "hide",
            PanelAction::Hide,
            false,
        );
        self.draw_button(
            t("退出 VR", "Exit VR"),
            528.0,
            action_y,
            220.0,
            68.0,
            "exit",
            PanelAction::Exit,
            false,
        );
        if caps.is_remote_stream {
            let mute_label = if settings.mute_pc {
                t("电脑静音：开", "PC mute: on")
            } else {
                t("电脑静音：关", "PC mute: off")
            };
            self.draw_button(
                mute_label,
                768.0,
                action_y,
                270.0,
                68.0,
                "mutepc",
                PanelAction::ToggleMutePc,
                settings.mute_pc,
            );
        }
    }

    fn draw_server_page(&mut self, zh: bool, status: &PanelStatus) {
        let t = |cn: &'static str, en: &'static str| if zh { cn } else { en };
        let mut y = 164.0f32;

        self.fonts.draw_text(
            &mut self.rgba,
            PANEL_WIDTH,
            PANEL_HEIGHT,
            t("局域网自动发现的服务器（点击连接）", "Discovered LAN Servers (click to connect)"),
            48.0,
            y + 20.0,
            28.0,
            TEXT,
            TextAlign::Left,
        );
        y += 50.0;

        // Always offer USB adb reverse shortcut first
        let usb_url = "ws://127.0.0.1:13256/ws".to_string();
        let usb_active = status.connected_url.as_deref() == Some(usb_url.as_str());
        self.draw_button(
            t("USB 有线连接 (adb reverse 127.0.0.1:13256)", "USB Cable (adb reverse 127.0.0.1:13256)"),
            48.0,
            y,
            1184.0,
            60.0,
            "srv:usb",
            PanelAction::ConnectServer(usb_url),
            usb_active,
        );
        y += 72.0;

        // Show up to 2 LAN discovered servers so the 3x4 9-key keypad has generous space
        if status.discovered.is_empty() {
            self.fonts.draw_text(
                &mut self.rgba,
                PANEL_WIDTH,
                PANEL_HEIGHT,
                t(
                    "正在扫描局域网… 请确认 PC 上已启动 immersive-vr",
                    "Scanning LAN… make sure immersive-vr is running on your PC",
                ),
                48.0,
                y + 24.0,
                26.0,
                DIM,
                TextAlign::Left,
            );
            y += 60.0;
        } else {
            for (idx, srv) in status.discovered.iter().take(2).enumerate() {
                let active = status.connected_url.as_deref() == Some(srv.url.as_str());
                let label = format!("{}  ({})", srv.name, srv.url);
                self.draw_button(
                    &label,
                    48.0,
                    y,
                    1184.0,
                    58.0,
                    &format!("srv:{idx}"),
                    PanelAction::ConnectServer(srv.url.clone()),
                    active,
                );
                y += 68.0;
            }
        }

        // Manual IP:Port entry with comfortable 3x4 9-key keypad
        y = y.max(418.0);
        self.fonts.draw_text(
            &mut self.rgba,
            PANEL_WIDTH,
            PANEL_HEIGHT,
            t("手动输入 PC 地址（IP 或 IP:端口）", "Manual PC Address (IP or IP:Port)"),
            48.0,
            y + 18.0,
            28.0,
            TEXT,
            TextAlign::Left,
        );
        y += 44.0;

        // Input box
        fill_round_rect(
            &mut self.rgba,
            PANEL_WIDTH,
            PANEL_HEIGHT,
            48.0,
            y,
            1184.0,
            68.0,
            14.0,
            [30, 35, 45, 255],
        );
        let display_ip = if self.ip_input.is_empty() {
            "192.168.1.10:13256"
        } else {
            self.ip_input.as_str()
        };
        let ip_color = if self.ip_input.is_empty() { DIM } else { WHITE };
        self.fonts.draw_text(
            &mut self.rgba,
            PANEL_WIDTH,
            PANEL_HEIGHT,
            display_ip,
            72.0,
            y + 34.0,
            36.0,
            ip_color,
            TextAlign::Left,
        );
        y += 88.0;

        // 3x4 9-key phone/numpad grid (large easy-to-hit VR buttons) + right-side action column
        let key_w = 240.0;
        let key_h = 96.0;
        let gap_x = 22.0;
        let gap_y = 18.0;
        let grid_x = 110.0;
        let numpad: &[[(char, &str); 3]] = &[
            [('1', "1"), ('2', "2"), ('3', "3")],
            [('4', "4"), ('5', "5"), ('6', "6")],
            [('7', "7"), ('8', "8"), ('9', "9")],
            [('.', "."), ('0', "0"), (':', ":")],
        ];
        for (ri, row) in numpad.iter().enumerate() {
            for (ci, &(ch, label)) in row.iter().enumerate() {
                let bx = grid_x + ci as f32 * (key_w + gap_x);
                let by = y + ri as f32 * (key_h + gap_y);
                self.draw_button(
                    label,
                    bx,
                    by,
                    key_w,
                    key_h,
                    &format!("kp:{ch}"),
                    PanelAction::KeypadChar(ch),
                    false,
                );
            }
        }

        // Right-side action column beside the 9-key grid
        let act_x = grid_x + 3.0 * (key_w + gap_x) + 18.0;
        let act_w = 260.0;
        self.draw_button(
            t("退格", "Delete"),
            act_x,
            y,
            act_w,
            key_h,
            "kp:bs",
            PanelAction::KeypadBackspace,
            false,
        );
        self.draw_button(
            t("清空", "Clear"),
            act_x,
            y + (key_h + gap_y),
            act_w,
            key_h,
            "kp:clear",
            PanelAction::KeypadClear,
            false,
        );
        self.draw_button(
            t("连接", "Connect"),
            act_x,
            y + 2.0 * (key_h + gap_y),
            act_w,
            key_h * 2.0 + gap_y,
            "kp:connect",
            PanelAction::KeypadConnect,
            true,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_button(
        &mut self,
        label: &str,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        id: &str,
        action: PanelAction,
        active: bool,
    ) {
        let hovered = self.hover_id.as_deref() == Some(id);
        let fill = if active {
            ACTIVE
        } else if hovered {
            HOVER
        } else {
            IDLE
        };
        fill_round_rect(
            &mut self.rgba,
            PANEL_WIDTH,
            PANEL_HEIGHT,
            x,
            y,
            w,
            h,
            14.0,
            fill,
        );
        self.fonts.draw_text(
            &mut self.rgba,
            PANEL_WIDTH,
            PANEL_HEIGHT,
            label,
            x + w * 0.5,
            y + h * 0.5,
            30.0,
            WHITE,
            TextAlign::Center,
        );
        self.buttons.push(ButtonRect {
            x,
            y,
            w,
            h,
            id: id.to_string(),
            action,
            slider: None,
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_slider(
        &mut self,
        id: &str,
        kind: SliderKind,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        value: f32,
    ) {
        let hovered = self.hover_id.as_deref() == Some(id);
        let track_color = if hovered { HOVER } else { IDLE };
        let r = h * 0.5;
        fill_round_rect(
            &mut self.rgba,
            PANEL_WIDTH,
            PANEL_HEIGHT,
            x,
            y,
            w,
            h,
            r,
            track_color,
        );
        let fill_w = (w * value.clamp(0.0, 1.0)).max(h);
        fill_round_rect(
            &mut self.rgba,
            PANEL_WIDTH,
            PANEL_HEIGHT,
            x,
            y,
            fill_w,
            h,
            r,
            ACTIVE,
        );
        let knob_x = x + (w * value.clamp(0.0, 1.0)).clamp(r, w - r);
        fill_circle(
            &mut self.rgba,
            PANEL_WIDTH,
            PANEL_HEIGHT,
            knob_x,
            y + r,
            h * 0.6,
            WHITE,
        );
        let action = match kind {
            SliderKind::Bitrate => {
                let mbps = MIN_BITRATE_MBPS
                    + (value * ((MAX_BITRATE_MBPS - MIN_BITRATE_MBPS) / 10) as f32).round() as u32
                        * 10;
                PanelAction::SlideBitrate(mbps.clamp(MIN_BITRATE_MBPS, MAX_BITRATE_MBPS))
            }
            SliderKind::Background => PanelAction::SlideBackground((value * 100.0).round() as u32),
            SliderKind::HdrMax => PanelAction::SlideHdrMax((value * 1000.0).round() as u32),
            SliderKind::HdrMin => PanelAction::SlideHdrMin((value * 1000.0).round() as u32),
        };
        self.buttons.push(ButtonRect {
            x: x - 36.0,
            y: y - 14.0,
            w: w + 72.0,
            h: h + 28.0,
            id: id.to_string(),
            action,
            slider: Some((kind, x, w)),
        });
    }
}

/// Apply a `PanelAction` to `XrSettings` (returns `true` if settings changed).
pub fn apply_settings_action(settings: &mut XrSettings, action: &PanelAction) -> bool {
    let snap = |v: f32, step: f32, min: f32, max: f32| -> f32 {
        ((v / step).round() * step).clamp(min, max)
    };
    match *action {
        PanelAction::SetResolution(res) => {
            if settings.resolution != res {
                settings.resolution = res;
                return true;
            }
        }
        PanelAction::SetFps(fps) => {
            if settings.fps != fps {
                settings.fps = fps;
                return true;
            }
        }
        PanelAction::SetCodec(codec) => {
            if settings.codec != codec {
                settings.codec = codec;
                return true;
            }
        }
        PanelAction::SlideBitrate(mbps) => {
            let v = mbps.clamp(MIN_BITRATE_MBPS, MAX_BITRATE_MBPS);
            if settings.bitrate_mbps != v {
                settings.bitrate_mbps = v;
                return true;
            }
        }
        PanelAction::ToggleHdr => {
            settings.hdr = !settings.hdr;
            return true;
        }
        PanelAction::SlideHdrMax(nits) => {
            let v = (nits as f32).clamp(0.0, 1000.0);
            if (settings.hdr_max_nits - v).abs() > 0.5 {
                settings.hdr_max_nits = v;
                return true;
            }
        }
        PanelAction::SlideHdrMin(nits) => {
            let v = (nits as f32).clamp(0.0, 1000.0);
            if (settings.hdr_min_nits - v).abs() > 0.5 {
                settings.hdr_min_nits = v;
                return true;
            }
        }
        PanelAction::Step { key, dir } => {
            let d = dir as f32;
            match key {
                "divergence" => settings.divergence = snap(settings.divergence + d * 0.1, 0.1, 0.0, 10.0),
                "convergence" => settings.convergence = snap(settings.convergence + d * 0.05, 0.05, 0.0, 1.0),
                "distance" => settings.distance = snap(settings.distance + d * 0.25, 0.25, 0.75, 8.0),
                "width" => settings.width = snap(settings.width + d * 0.2, 0.2, 0.6, 8.0),
                "curvature" => settings.curvature = snap(settings.curvature + d * 0.1, 0.1, 0.0, 1.0),
                "height" => settings.height = snap(settings.height + d * 0.1, 0.1, -1.5, 1.5),
                "sharpness" => settings.sharpness = snap(settings.sharpness + d * 0.1, 0.1, 0.0, 1.0),
                _ => return false,
            }
            return true;
        }
        PanelAction::SlideBackground(pct) => {
            let v = (pct as f32 / 100.0).clamp(0.0, 1.0);
            if (settings.background - v).abs() > 1e-4 {
                settings.background = v;
                return true;
            }
        }
        PanelAction::TogglePassthrough => {
            settings.passthrough = !settings.passthrough;
            return true;
        }
        PanelAction::ToggleLayers => {
            settings.use_layers = !settings.use_layers;
            return true;
        }
        PanelAction::ToggleMutePc => {
            settings.mute_pc = !settings.mute_pc;
            return true;
        }
        PanelAction::ToggleLanguage => {
            settings.language = match settings.language {
                Language::Zh => Language::En,
                Language::En => Language::Zh,
            };
            return true;
        }
        _ => {}
    }
    false
}

/// Normalize a manually entered IP / host / URL into a WebSocket URL (`wss://.../ws` or `ws://.../ws`).
pub fn normalize_server_url(raw: &str) -> Option<String> {
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }
    if s.starts_with("ws://") || s.starts_with("wss://") {
        return Some(if s.ends_with("/ws") {
            s.to_string()
        } else {
            format!("{}/ws", s.trim_end_matches('/'))
        });
    }
    let with_port = if s.contains(':') {
        s.to_string()
    } else {
        format!("{s}:13256")
    };
    let scheme = if with_port.starts_with("127.0.0.1") || with_port.starts_with("localhost") {
        "ws"
    } else {
        "wss"
    };
    Some(format!("{scheme}://{with_port}/ws"))
}

#[allow(clippy::too_many_arguments)]
fn fill_round_rect(
    rgba: &mut [u8],
    cw: u32,
    ch: u32,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    r: f32,
    color: [u8; 4],
) {
    let r = r.min(w * 0.5).min(h * 0.5);
    let x0 = x.floor().max(0.0) as u32;
    let y0 = y.floor().max(0.0) as u32;
    let x1 = (x + w).ceil().min(cw as f32) as u32;
    let y1 = (y + h).ceil().min(ch as f32) as u32;
    let base_a = color[3] as f32 / 255.0;
    let opaque = color[3] == 255;

    // Fast interior bounds where distance to rounded corners is strictly negative (cov = 1.0).
    let inner_x0 = (x + r).ceil().max(x0 as f32) as u32;
    let inner_x1 = (x + w - r).floor().min(x1 as f32) as u32;
    let inner_y0 = (y + r).ceil().max(y0 as f32) as u32;
    let inner_y1 = (y + h - r).floor().min(y1 as f32) as u32;

    for py in y0..y1 {
        let fy = py as f32 + 0.5;
        let in_mid_y = py >= inner_y0 && py < inner_y1;
        if in_mid_y && inner_x0 < inner_x1 {
            // Fast scanline fill for the flat body of the rectangle (no sqrt per pixel!).
            let row_start = (py * cw) as usize;
            if opaque {
                for px in x0..x1 {
                    let idx = (row_start + px as usize) * 4;
                    if idx + 3 < rgba.len() {
                        rgba[idx..idx + 4].copy_from_slice(&color);
                    }
                }
            } else {
                for px in x0..x1 {
                    blend_pixel(rgba, cw, px, py, color[0], color[1], color[2], base_a);
                }
            }
            continue;
        }
        let dy = (y + r - fy).max(fy - (y + h - r)).max(0.0);
        for px in x0..x1 {
            if px >= inner_x0 && px < inner_x1 {
                if opaque {
                    let idx = ((py * cw + px) * 4) as usize;
                    if idx + 3 < rgba.len() {
                        rgba[idx..idx + 4].copy_from_slice(&color);
                    }
                } else {
                    blend_pixel(rgba, cw, px, py, color[0], color[1], color[2], base_a);
                }
                continue;
            }
            let fx = px as f32 + 0.5;
            let dx = (x + r - fx).max(fx - (x + w - r)).max(0.0);
            let dist = (dx * dx + dy * dy).sqrt() - r;
            let cov = (0.5 - dist).clamp(0.0, 1.0);
            if cov > 0.002 {
                blend_pixel(rgba, cw, px, py, color[0], color[1], color[2], cov * base_a);
            }
        }
    }
}

fn fill_circle(rgba: &mut [u8], cw: u32, ch: u32, cx: f32, cy: f32, r: f32, color: [u8; 4]) {
    let x0 = (cx - r - 1.0).floor().max(0.0) as u32;
    let y0 = (cy - r - 1.0).floor().max(0.0) as u32;
    let x1 = (cx + r + 1.0).ceil().min(cw as f32) as u32;
    let y1 = (cy + r + 1.0).ceil().min(ch as f32) as u32;
    let base_a = color[3] as f32 / 255.0;
    for py in y0..y1 {
        let dy = py as f32 + 0.5 - cy;
        for px in x0..x1 {
            let dx = px as f32 + 0.5 - cx;
            let dist = (dx * dx + dy * dy).sqrt() - r;
            let cov = (0.5 - dist).clamp(0.0, 1.0);
            if cov > 0.002 {
                blend_pixel(rgba, cw, px, py, color[0], color[1], color[2], cov * base_a);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn panel_redraw_and_hit_test() {
        let mut panel = Panel::new("192.168.1.20".into());
        let settings = XrSettings::default();
        let caps = PanelCapabilities {
            is_remote_stream: true,
            supports_passthrough: true,
            supports_layers: true,
            supports_hdr_output: true,
        };
        let status = PanelStatus::default();
        panel.redraw(&settings, &caps, &status);
        assert!(!panel.buttons.is_empty());
        // Check a non-zero pixel was written in the panel background
        assert!(panel.rgba.iter().any(|&b| b != 0));
        // Ray straight along -Z from origin hits panel centered at (0, -0.28, -0.90)
        let dir = (panel.position - Vec3::ZERO).normalize();
        let hit = panel.hit_ray(Vec3::ZERO, dir).expect("ray should hit panel");
        assert!((hit.px - PANEL_WIDTH as f32 * 0.5).abs() < 2.0);
        assert!((hit.py - PANEL_HEIGHT as f32 * 0.5).abs() < 2.0);
    }

    #[test]
    fn normalize_urls() {
        assert_eq!(
            normalize_server_url("192.168.1.5"),
            Some("wss://192.168.1.5:13256/ws".into())
        );
        assert_eq!(
            normalize_server_url("127.0.0.1:13256"),
            Some("ws://127.0.0.1:13256/ws".into())
        );
        assert_eq!(
            normalize_server_url("ws://10.0.0.2:9000"),
            Some("ws://10.0.0.2:9000/ws".into())
        );
    }
}
