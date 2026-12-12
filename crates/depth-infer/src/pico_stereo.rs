//! Exact Pico Spatial Video Player metric depth conversion and physical stereo
//! disparity parameters (matching `libmono2stereo_module.so` `NormalizeDepth` +
//! `calc_metric_depth_lite` and `mono2stereo_sv_module.cpt`):
//!
//! - `min_depth = 1.5 m`, `max_depth = 20.0 m`, `median_depth = 3.0 m`
//! - `out_screen_ratio = 0.10`, `fov_x_deg = 57.0°`, `base_ipd_m = 0.064 m`
//!   (yielding Pico's exact `shift_ratio = 0.0196` at `strength = 1.0`, i.e.
//!   default `divergence = 2.0`).
//!
//! Pipeline per frame:
//! 1. **Pico `NormalizeDepth`**: Z-score normalize raw relative inverse depth
//!    using temporally smoothed `(mean, std)`:
//!    `z_norm = clamp(((raw - mean) / std + 1.26) * 0.3003247 + 0.075, 0.0, 1.0)`
//! 2. **Pico `calc_metric_depth_lite`**: Convert to physical metric depth in
//!    meters `z_raw = min_depth / clamp(z_norm, min_depth / max_depth, 1.05)`,
//!    estimate smoothed foreground floor (`dmin`) and screen plane
//!    (`depth_center` at `out_screen_ratio` nearest percentile), compress
//!    foreground into `[min_depth .. median_depth]` via `scale_fg`, and clamp
//!    background to `max_depth`.
//! 3. **Physical inverse-depth disparity**: Emit normalized physical `1 / z_m`
//!    in `[0.0 (max_depth) .. 1.0 (min_depth)]`, so horizontal stereo shift is
//!    strictly proportional to physical parallax `fx * IPD * (1/z - 1/z_screen)`.

use crate::{Error, Result};

/// Exact constants from Pico `Mono2StereoHandle::NormalizeDepth`.
const PICO_ZSCORE_BIAS: f32 = 1.26;
const PICO_ZSCORE_SCALE: f32 = 0.3003247;
const PICO_ZNORM_FLOOR: f32 = 0.075; // 1.5 / 20.0
const PICO_ZNORM_CEIL: f32 = 1.05;

#[derive(Debug, Clone, Copy)]
pub struct PicoMetricConfig {
    /// Closest physical metric depth in meters (Pico default: 1.5 m).
    pub min_depth: f32,
    /// Farthest physical metric depth in meters (Pico default: 20.0 m).
    pub max_depth: f32,
    /// Zero-parallax virtual screen plane distance in meters (Pico default: 3.0 m).
    pub median_depth: f32,
    /// Fraction of closest pixels allowed to pop out in front of the screen
    /// plane at default convergence = 0.5 (Pico default: 0.10).
    pub out_screen_ratio: f32,
    /// Virtual camera horizontal FOV in degrees (Pico default: 57.0 deg).
    pub fov_x_deg: f32,
    /// Stereo baseline / IPD in meters at 1.0x Pico strength (Pico default: 0.064 m).
    pub base_ipd_m: f32,
    /// EMA weight for global `(mean, std, dmin, depth_center)` stability.
    pub range_smoothing: f32,
    /// Gentle per-pixel EMA weight for static FP16 jitter suppression.
    pub pixel_smoothing: f32,
    /// Motion thresholds in normalized `[0..1]` inverse-depth units.
    pub motion_low: f32,
    pub motion_high: f32,
}

impl Default for PicoMetricConfig {
    fn default() -> Self {
        Self {
            min_depth: 1.5,
            max_depth: 20.0,
            median_depth: 3.0,
            out_screen_ratio: 0.10,
            fov_x_deg: 57.0,
            base_ipd_m: 0.064,
            range_smoothing: 0.08,
            pixel_smoothing: 0.88,
            motion_low: 0.006,
            motion_high: 0.025,
        }
    }
}

impl PicoMetricConfig {
    /// Normalized inverse-depth position of `median_depth` in `[1/max .. 1/min]`.
    pub fn screen_plane_norm(self) -> f32 {
        let inv_min = 1.0 / self.max_depth;
        let inv_max = 1.0 / self.min_depth;
        let inv_med = 1.0 / self.median_depth;
        ((inv_med - inv_min) / (inv_max - inv_min)).clamp(0.05, 0.95)
    }

    /// Physical per-eye half-disparity span in pixels across `[max_depth .. min_depth]`.
    ///
    /// Maps UI `divergence = 2.0` to **exact 1.0x Pico Spatial Video Player**
    /// (`IPD = 64 mm`, `FOV_X = 57°`, foreground pop-out `shift_ratio = 0.0196`).
    pub fn half_disp_px(self, divergence: f32, width: usize) -> f32 {
        let strength = (divergence.max(0.0)) * 0.5;
        let fx_norm = 0.5 / (self.fov_x_deg.to_radians() * 0.5).tan();
        let inv_span = (1.0 / self.min_depth) - (1.0 / self.max_depth);
        0.5 * fx_norm * (self.base_ipd_m * strength) * inv_span * width as f32
    }
}

/// Per-frame geometry metadata produced alongside the normalized inverse-metric depth map.
#[derive(Debug, Clone, Copy)]
pub struct PicoDepthStats {
    /// Automatic zero-parallax plane in `[0.0 .. 1.0]` corresponding to
    /// `median_depth` (`out_screen_ratio` = 10% pop-out, 90% recess).
    pub screen_plane: f32,
}

impl PicoDepthStats {
    /// Combines the automatic `screen_plane` with the user's `convergence`
    /// slider (`0.0` = all in front, `0.5` = Pico auto screen plane,
    /// `1.0` = all behind).
    pub fn zero_plane(self, convergence: f32) -> f32 {
        let c = convergence.clamp(0.0, 1.0);
        let sp = self.screen_plane.clamp(0.05, 0.95);
        if c <= 0.5 {
            (c * 2.0) * sp
        } else {
            sp + ((c - 0.5) * 2.0) * (1.0 - sp)
        }
    }
}

#[derive(Debug, Clone)]
pub struct PicoDepthConverter {
    config: PicoMetricConfig,
    /// Smoothed `(mean, std)` of raw depth (`NormalizeDepth`).
    zscore_stats: Option<(f32, f32)>,
    /// Smoothed `(dmin, depth_center)` in meters (`calc_metric_depth_lite`).
    metric_stats: Option<(f32, f32)>,
    /// Smoothed normalized metric inverse depth per pixel, in `[0..1]`.
    smoothed: Vec<f32>,
    /// Scratch buffer for `z_raw` quantile selection.
    scratch: Vec<f32>,
}

impl PicoDepthConverter {
    pub fn new(config: PicoMetricConfig) -> Result<Self> {
        if !(config.min_depth.is_finite()
            && config.median_depth.is_finite()
            && config.max_depth.is_finite()
            && config.min_depth > 0.0
            && config.min_depth < config.median_depth
            && config.median_depth < config.max_depth)
        {
            return Err(Error::Invalid(format!(
                "metric depths must satisfy 0 < min ({}) < median ({}) < max ({})",
                config.min_depth, config.median_depth, config.max_depth
            )));
        }
        if !config.out_screen_ratio.is_finite()
            || !(0.0..=0.5).contains(&config.out_screen_ratio)
        {
            return Err(Error::Invalid(format!(
                "out_screen_ratio must be in [0, 0.5], got {}",
                config.out_screen_ratio
            )));
        }
        if !config.fov_x_deg.is_finite() || !(10.0..=150.0).contains(&config.fov_x_deg) {
            return Err(Error::Invalid(format!(
                "fov_x_deg must be in [10, 150], got {}",
                config.fov_x_deg
            )));
        }
        if !config.base_ipd_m.is_finite() || !(0.005..=0.25).contains(&config.base_ipd_m) {
            return Err(Error::Invalid(format!(
                "base_ipd_m must be in [0.005, 0.25], got {}",
                config.base_ipd_m
            )));
        }
        if !config.range_smoothing.is_finite()
            || !config.pixel_smoothing.is_finite()
            || !(config.range_smoothing > 0.0 && config.range_smoothing <= 1.0)
            || !(config.pixel_smoothing > 0.0 && config.pixel_smoothing <= 1.0)
        {
            return Err(Error::Invalid("smoothing weights must be in (0, 1]".into()));
        }
        if !config.motion_low.is_finite()
            || !config.motion_high.is_finite()
            || !(0.0..config.motion_high).contains(&config.motion_low)
        {
            return Err(Error::Invalid(format!(
                "motion thresholds must satisfy 0 <= low < high, got {} and {}",
                config.motion_low, config.motion_high
            )));
        }
        Ok(Self {
            config,
            zscore_stats: None,
            metric_stats: None,
            smoothed: Vec::new(),
            scratch: Vec::new(),
        })
    }

    /// Resets all temporal state (call on scene cuts).
    pub fn reset(&mut self) {
        self.zscore_stats = None;
        self.metric_stats = None;
        self.smoothed.clear();
    }

    /// Converts raw relative inverse depth (`larger = nearer`) into normalized
    /// physical inverse-metric depth `out` in `[0.0 (max_depth) .. 1.0 (min_depth)]`,
    /// returning the screen plane position.
    pub fn convert(&mut self, raw_depth: &[f32], out: &mut [f32]) -> Result<PicoDepthStats> {
        if raw_depth.len() != out.len() {
            return Err(Error::Invalid(format!(
                "depth has {} values, output {}",
                raw_depth.len(),
                out.len()
            )));
        }
        let screen_plane = self.config.screen_plane_norm();
        let Some((raw_mean, raw_std)) = Self::raw_mean_std(raw_depth) else {
            out.fill(screen_plane);
            return Ok(PicoDepthStats { screen_plane });
        };

        let (mean, std) = match self.zscore_stats {
            None => (raw_mean, raw_std),
            Some((sm, ss)) => {
                let a = self.config.range_smoothing;
                (sm + a * (raw_mean - sm), ss + a * (raw_std - ss))
            }
        };
        let std = std.max(1e-5);
        self.zscore_stats = Some((mean, std));

        let min_d = self.config.min_depth;
        let max_d = self.config.max_depth;
        let med_d = self.config.median_depth;
        let d_floor = (min_d / max_d).max(PICO_ZNORM_FLOOR);
        let inv_std = 1.0 / std;

        // Helper: exact Pico NormalizeDepth -> z_raw in meters.
        let to_z_raw = |raw: f32| -> f32 {
            if !raw.is_finite() {
                return max_d;
            }
            let z_norm = (((raw - mean) * inv_std + PICO_ZSCORE_BIAS) * PICO_ZSCORE_SCALE
                + PICO_ZNORM_FLOOR)
                .clamp(0.0, 1.0);
            let d_clamped = z_norm.clamp(d_floor, PICO_ZNORM_CEIL);
            min_d / d_clamped
        };

        // Estimate robust (dmin = p1, depth_center = p(out_screen_ratio)) in meters.
        let (raw_dmin, raw_center) = self.metric_quantiles(raw_depth, &to_z_raw);
        let (dmin, depth_center) = match self.metric_stats {
            None => (raw_dmin, raw_center),
            Some((smin, sc)) => {
                let a = self.config.range_smoothing;
                (smin + a * (raw_dmin - smin), sc + a * (raw_center - sc))
            }
        };
        self.metric_stats = Some((dmin, depth_center));

        // Exact Pico calc_metric_depth_lite foreground compression:
        // keeps closest pixels >= min_depth while anchoring out_screen_ratio at median_depth.
        let target_fg = med_d - min_d;
        let delta = depth_center - dmin;
        let scale_fg = if delta > target_fg && delta > 1e-6 {
            target_fg / delta
        } else {
            1.0
        };

        let inv_min = 1.0 / max_d;
        let inv_max = 1.0 / min_d;
        let inv_span = (inv_max - inv_min).max(f32::EPSILON);
        let to_inv_z_01 = |raw: f32| -> f32 {
            let z_raw = to_z_raw(raw);
            let z_m = (med_d + (z_raw - depth_center) * scale_fg).clamp(min_d, max_d);
            ((1.0 / z_m - inv_min) / inv_span).clamp(0.0, 1.0)
        };

        if self.smoothed.len() != raw_depth.len() {
            self.smoothed.clear();
            self.smoothed.extend(raw_depth.iter().map(|&v| to_inv_z_01(v)));
        } else {
            let a = self.config.pixel_smoothing;
            let m_low = self.config.motion_low;
            let m_span = (self.config.motion_high - m_low).max(f32::EPSILON);
            for (smoothed, &raw) in self.smoothed.iter_mut().zip(raw_depth) {
                let target = to_inv_z_01(raw);
                if !smoothed.is_finite() {
                    *smoothed = target;
                } else {
                    let delta = target - *smoothed;
                    let motion = ((delta.abs() - m_low) / m_span).clamp(0.0, 1.0);
                    *smoothed = (*smoothed + (a + (1.0 - a) * motion) * delta).clamp(0.0, 1.0);
                }
            }
        }
        out.copy_from_slice(&self.smoothed);
        Ok(PicoDepthStats { screen_plane })
    }

    /// Computes `(mean, std)` of finite samples (subsampled stride-4 matching Pico's `NormalizeDepth`).
    fn raw_mean_std(depth: &[f32]) -> Option<(f32, f32)> {
        let stride = (depth.len() / 65_536).max(4).min(depth.len().max(1));
        let mut sum = 0.0_f64;
        let mut count = 0usize;
        for &v in depth.iter().step_by(stride) {
            if v.is_finite() {
                sum += v as f64;
                count += 1;
            }
        }
        if count == 0 {
            return None;
        }
        let mean = sum / count as f64;
        let mut var = 0.0_f64;
        for &v in depth.iter().step_by(stride) {
            if v.is_finite() {
                let d = v as f64 - mean;
                var += d * d;
            }
        }
        let std = (var / count as f64).sqrt();
        if std < 1e-5 {
            return None;
        }
        Some((mean as f32, std as f32))
    }

    fn metric_quantiles(&mut self, depth: &[f32], to_z_raw: &impl Fn(f32) -> f32) -> (f32, f32) {
        let stride = (depth.len() / 65_536).max(2).min(depth.len().max(1));
        self.scratch.clear();
        self.scratch.extend(
            depth
                .iter()
                .step_by(stride)
                .copied()
                .filter(|v| v.is_finite())
                .map(to_z_raw),
        );
        let n = self.scratch.len();
        if n == 0 {
            return (self.config.min_depth, self.config.median_depth);
        }
        let rank = |p: f32| ((p * (n - 1) as f32).round() as usize).min(n - 1);
        let r_min = rank(0.01);
        let r_center = rank(self.config.out_screen_ratio).max(r_min);
        let (_, &mut dmin, tail) = self.scratch.select_nth_unstable_by(r_min, f32::total_cmp);
        let depth_center = if r_center > r_min {
            *tail
                .select_nth_unstable_by(r_center - r_min - 1, f32::total_cmp)
                .1
        } else {
            dmin
        };
        (dmin, depth_center.max(dmin))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_pico_shift_ratio_and_screen_plane() {
        let cfg = PicoMetricConfig::default();
        // Screen plane at 3.0 m inside [1.5 m .. 20.0 m]: (1/3 - 1/20) / (1/1.5 - 1/20) = 0.45946
        let sp = cfg.screen_plane_norm();
        assert!((sp - 0.45946).abs() < 1e-4, "screen_plane={sp}");
        // At default divergence=2.0 (1.0x Pico), foreground pop-out (1.5m vs 3.0m) matches
        // Pico's exact shift_ratio = 0.0196 (1.96% of frame width).
        let w = 3840usize;
        let half_px = cfg.half_disp_px(2.0, w);
        let popout_ratio = (2.0 * half_px * (1.0 - sp)) / w as f32;
        assert!(
            (popout_ratio - 0.01964).abs() < 2e-4,
            "popout_ratio={popout_ratio}"
        );
    }

    #[test]
    fn maps_ramp_with_metric_median_and_out_screen_plane() {
        let mut conv = PicoDepthConverter::new(PicoMetricConfig {
            range_smoothing: 1.0,
            pixel_smoothing: 1.0,
            ..Default::default()
        })
        .unwrap();
        let depth: Vec<f32> = (0..10_000).map(|i| -40.0 + i as f32 * 0.012).collect();
        let mut out = vec![0.0; depth.len()];
        let stats = conv.convert(&depth, &mut out).unwrap();
        assert!((stats.screen_plane - 0.45946).abs() < 1e-3);
        // Monotonically non-decreasing (larger raw -> closer -> larger normalized 1/z).
        assert!(out.windows(2).all(|w| w[1] >= w[0] - 1e-6));
        // Closest 10% sit above screen_plane; far end sits well below.
        assert!(out[out.len() - 1] > stats.screen_plane);
        assert!(out[0] < stats.screen_plane);
        // Convergence mapping: 0 -> 0, 0.5 -> screen_plane, 1.0 -> 1.0.
        assert!((stats.zero_plane(0.0) - 0.0).abs() < 1e-6);
        assert!((stats.zero_plane(0.5) - stats.screen_plane).abs() < 1e-6);
        assert!((stats.zero_plane(1.0) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn reset_clears_temporal_memory() {
        let mut conv = PicoDepthConverter::new(PicoMetricConfig::default()).unwrap();
        let near_scene: Vec<f32> = (0..1000).map(|i| 10.0 + i as f32 * 0.1).collect();
        let far_scene: Vec<f32> = (0..1000).map(|i| -50.0 + i as f32 * 0.05).collect();
        let mut a = vec![0.0; 1000];
        let mut b = vec![0.0; 1000];
        conv.convert(&near_scene, &mut a).unwrap();
        conv.reset();
        let stats = conv.convert(&far_scene, &mut b).unwrap();
        assert!((stats.screen_plane - 0.45946).abs() < 1e-3);
        assert!(b[999] > stats.screen_plane);
        assert!(b[0] < stats.screen_plane);
    }
}
