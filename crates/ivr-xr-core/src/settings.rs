//! Persistent user settings shared by the PCVR and standalone Android OpenXR clients.

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// Supported video codecs (used by the streaming APK client).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum StreamCodec {
    Hevc,
    Av1,
}

impl StreamCodec {
    pub fn label(self) -> &'static str {
        match self {
            StreamCodec::Hevc => "H.265",
            StreamCodec::Av1 => "AV1",
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            StreamCodec::Hevc => "hevc",
            StreamCodec::Av1 => "av1",
        }
    }
}

/// UI language.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Language {
    Zh,
    En,
}

impl Default for Language {
    fn default() -> Self {
        let lang = std::env::var("LC_ALL")
            .or_else(|_| std::env::var("LANG"))
            .unwrap_or_default()
            .to_ascii_lowercase();
        if lang.starts_with("zh") {
            Self::Zh
        } else {
            Self::Zh
        }
    }
}

/// Selectable capture frame rates in the VR panel (`0` = follow HMD refresh rate).
pub const FPS_OPTIONS: [u32; 6] = [0, 30, 60, 120, 144, 240];
/// Selectable streaming video bitrate bounds in Mbit/s.
pub const MIN_BITRATE_MBPS: u32 = 10;
pub const MAX_BITRATE_MBPS: u32 = 300;
pub const DEFAULT_BITRATE_MBPS: u32 = 100;

/// All user-adjustable VR & 3D settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct XrSettings {
    /// Total left-right stereo shift in % of screen width (0.0 .. 10.0).
    pub divergence: f32,
    /// 0.0 = in front of screen .. 0.5 = balanced .. 1.0 = behind screen.
    pub convergence: f32,
    /// Eye image height in pixels (1080, 1440, 2160).
    pub resolution: usize,
    /// Requested capture frame rate (0 = Auto / follow HMD current refresh rate; or 30/60/120/144/240).
    pub fps: u32,
    /// Video codec (only used in streaming / APK mode).
    pub codec: StreamCodec,
    /// Target streaming video bitrate in Mbit/s (10..=300, default 100; APK mode).
    pub bitrate_mbps: u32,
    /// Allow HDR capture & 10-bit PQ streaming when PC monitor is in HDR; off = SDR tone-mapping.
    pub hdr: bool,
    /// Manual HDR peak luminance calibration (0 ..= 1000 nits).
    pub hdr_max_nits: f32,
    /// Manual HDR black floor calibration (0 ..= 1000 nits).
    pub hdr_min_nits: f32,
    /// Screen center distance from viewer in meters.
    pub distance: f32,
    /// Screen width in meters (height follows source aspect ratio).
    pub width: f32,
    /// 0.0 = flat .. 1.0 = cylinder centered on viewer.
    pub curvature: f32,
    /// Screen center offset above eye level in meters.
    pub height: f32,
    /// 0.0 = smooth .. 1.0 = sharp (negative mip LOD bias + CAS in projection mode).
    pub sharpness: f32,
    /// Enable headset passthrough when the runtime supports it.
    pub passthrough: bool,
    /// Passthrough room visibility: 1.0 = full room, 0.0 = opaque black backdrop.
    pub background: f32,
    /// Mute the PC speakers while streaming (APK mode).
    pub mute_pc: bool,
    /// Prefer OpenXR cylinder/quad composition layers when supported by the runtime.
    pub use_layers: bool,
    /// Last connected server URL (APK mode, e.g. `wss://192.168.1.10:13256/ws`).
    pub server_url: String,
    /// UI language.
    pub language: Language,
}

impl Default for XrSettings {
    fn default() -> Self {
        Self {
            divergence: 2.0,
            convergence: 0.5,
            resolution: 1440,
            fps: 0,
            codec: StreamCodec::Hevc,
            bitrate_mbps: DEFAULT_BITRATE_MBPS,
            hdr: true,
            hdr_max_nits: 400.0,
            hdr_min_nits: 0.0,
            distance: 2.5,
            width: 2.4,
            curvature: 0.3,
            height: 0.0,
            sharpness: 0.5,
            passthrough: false,
            background: 1.0,
            mute_pc: true,
            use_layers: true,
            server_url: String::new(),
            language: Language::default(),
        }
    }
}

impl XrSettings {
    pub fn clamp_all(&mut self) {
        self.divergence = self.divergence.clamp(0.0, 10.0);
        self.convergence = self.convergence.clamp(0.0, 1.0);
        self.distance = self.distance.clamp(0.75, 8.0);
        self.width = self.width.clamp(0.6, 8.0);
        self.curvature = self.curvature.clamp(0.0, 1.0);
        self.height = self.height.clamp(-1.5, 1.5);
        self.sharpness = self.sharpness.clamp(0.0, 1.0);
        self.background = self.background.clamp(0.0, 1.0);
        if !FPS_OPTIONS.contains(&self.fps) {
            self.fps = 0;
        }
        self.bitrate_mbps = self.bitrate_mbps.clamp(MIN_BITRATE_MBPS, MAX_BITRATE_MBPS);
        self.hdr_max_nits = if self.hdr_max_nits.is_finite() {
            self.hdr_max_nits.clamp(0.0, 1000.0)
        } else {
            400.0
        };
        self.hdr_min_nits = if self.hdr_min_nits.is_finite() {
            self.hdr_min_nits.clamp(0.0, 1000.0)
        } else {
            0.0
        };
        if ![1080, 1440, 2160].contains(&self.resolution) {
            self.resolution = *[1080usize, 1440, 2160]
                .iter()
                .min_by_key(|h| h.abs_diff(self.resolution))
                .unwrap_or(&1440);
        }
    }

    /// Resolve the actual capture/stream FPS (`fps == 0` follows the headset's current refresh rate).
    pub fn effective_fps(&self, hmd_hz: Option<f32>) -> u32 {
        if self.fps > 0 {
            self.fps.clamp(15, 240)
        } else {
            hmd_hz
                .filter(|h| h.is_finite() && *h >= 24.0)
                .map(|h| h.round() as u32)
                .unwrap_or(60)
                .clamp(30, 240)
        }
    }

    pub fn load(path: &Path) -> Self {
        match std::fs::read_to_string(path) {
            Ok(text) => match serde_json::from_str::<Self>(&text) {
                Ok(mut s) => {
                    s.clamp_all();
                    tracing::info!(path = %path.display(), "loaded persistent XR settings");
                    s
                }
                Err(err) => {
                    tracing::warn!(%err, path = %path.display(), "invalid settings file; using defaults");
                    Self::default()
                }
            },
            Err(_) => {
                tracing::info!(path = %path.display(), "no saved XR settings yet; using defaults");
                Self::default()
            }
        }
    }

    pub fn save(&self, path: &Path) {
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let Ok(json) = serde_json::to_string_pretty(self) else {
            return;
        };
        let tmp = path.with_extension("json.tmp");
        if let Err(err) = std::fs::write(&tmp, &json) {
            tracing::warn!(%err, path = %tmp.display(), "failed to write temp settings");
            return;
        }
        if let Err(err) = std::fs::rename(&tmp, path) {
            // Fallback to direct write if cross-filesystem rename fails
            if let Err(err2) = std::fs::write(path, &json) {
                tracing::warn!(%err, %err2, path = %path.display(), "failed to persist settings");
            }
            let _ = std::fs::remove_file(&tmp);
        }
    }

    /// Default persistent settings path on desktop OSes.
    pub fn default_desktop_path(filename: &str) -> PathBuf {
        #[cfg(windows)]
        {
            if let Ok(appdata) = std::env::var("APPDATA") {
                return PathBuf::from(appdata).join("ImmersiveVR").join(filename);
            }
        }
        #[cfg(target_os = "linux")]
        {
            if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME") {
                return PathBuf::from(xdg).join("immersive-vr").join(filename);
            }
            if let Ok(home) = std::env::var("HOME") {
                return PathBuf::from(home)
                    .join(".config")
                    .join("immersive-vr")
                    .join(filename);
            }
        }
        PathBuf::from(filename)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_persist_roundtrip_all_fields() {
        let dir = std::env::temp_dir().join(format!(
            "ivr_settings_test_{}",
            std::process::id()
        ));
        let path = dir.join("xr_settings.json");
        let mut s = XrSettings::default();
        s.divergence = 3.5;
        s.convergence = 0.35;
        s.resolution = 2160;
        s.fps = 120;
        s.codec = StreamCodec::Av1;
        s.bitrate_mbps = 220;
        s.hdr = false;
        s.hdr_max_nits = 720.0;
        s.hdr_min_nits = 30.0;
        s.mute_pc = false;
        s.passthrough = true;
        s.background = 0.65;
        s.server_url = "wss://192.168.6.151:13256/ws".into();
        s.save(&path);

        let loaded = XrSettings::load(&path);
        assert_eq!(loaded, s);
        assert_eq!(loaded.effective_fps(Some(90.0)), 120);

        let mut auto = loaded.clone();
        auto.fps = 0;
        assert_eq!(auto.effective_fps(Some(90.0)), 90);
        assert_eq!(auto.effective_fps(None), 60);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
