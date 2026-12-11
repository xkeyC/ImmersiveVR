//! Pico-style metric depth conversion and screen-plane convergence.
//!
//! Adapted from Pico Spatial Video Player's `calc_metric_depth_lite`
//! (`min_depth = 1.5 m`, `max_depth = 20.0 m`, `median_depth = 3.0 m`,
//! `out_screen_ratio = 0.10`):
//!
//! 1. Estimates robust `(far, near)` percentiles (`p2`, `p98`) and the scene
//!    median (`p50`) of raw inverse depth, smoothing the global scale over time
//!    so the scene never pumps or breathes.
//! 2. Anchors the scene median to `median_depth` inside the physical metric
//!    range `[min_depth .. max_depth]` via a monotonic inverse-depth curve,
//!    giving rich foreground/midground volume without straining the eyes on
//!    distant backgrounds.
//! 3. Computes the automatic zero-parallax screen plane at the closest
//!    `out_screen_ratio` percentile (10% gentle pop-out, 90% comfortable recess
//!    behind the virtual screen), smoothly modulated by the user's convergence
//!    slider.

use crate::{Error, Result};

#[derive(Debug, Clone, Copy)]
pub struct PicoMetricConfig {
    /// Closest physical metric depth in meters (Pico default: 1.5 m).
    pub min_depth: f32,
    /// Farthest physical metric depth in meters (Pico default: 20.0 m).
    pub max_depth: f32,
    /// Target median scene depth in meters (Pico default: 3.0 m).
    pub median_depth: f32,
    /// Fraction of closest pixels allowed to pop out in front of the screen
    /// plane at default convergence = 0.5 (Pico default: 0.10).
    pub out_screen_ratio: f32,
    /// Low/high percentiles for robust raw inverse-depth normalization.
    pub low_percentile: f32,
    pub high_percentile: f32,
    /// EMA weight for global scale and screen plane (lower = steadier).
    pub range_smoothing: f32,
    /// Gentle per-pixel EMA weight for small depth jitter (Pico's ConvGRU is
    /// already temporally coherent, so this is much lighter than DA-V2's 0.15).
    pub pixel_smoothing: f32,
    /// Motion thresholds in normalized [0..1] inverse-depth units.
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
            low_percentile: 0.02,
            high_percentile: 0.98,
            range_smoothing: 0.05,
            pixel_smoothing: 0.65,
            motion_low: 0.015,
            motion_high: 0.07,
        }
    }
}

/// Per-frame geometry metadata produced alongside the normalized inverse-metric depth map.
#[derive(Debug, Clone, Copy)]
pub struct PicoDepthStats {
    /// Automatic zero-parallax plane in `[0.0 .. 1.0]` corresponding to
    /// `out_screen_ratio` (closest 10% pop out in front of the screen).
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
    /// Smoothed `(far, median, near)` raw inverse depth.
    stats: Option<(f32, f32, f32)>,
    /// Smoothed automatic screen plane in `[0..1]`.
    screen_plane: Option<f32>,
    /// Smoothed normalized metric inverse depth per pixel, in `[0..1]`.
    smoothed: Vec<f32>,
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
        if !config.low_percentile.is_finite()
            || !config.high_percentile.is_finite()
            || !(0.0..1.0).contains(&config.low_percentile)
            || config.low_percentile >= config.high_percentile
            || config.high_percentile > 1.0
        {
            return Err(Error::Invalid("invalid percentile bounds".into()));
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
            stats: None,
            screen_plane: None,
            smoothed: Vec::new(),
            scratch: Vec::new(),
        })
    }

    /// Resets all temporal state (call on scene cuts).
    pub fn reset(&mut self) {
        self.stats = None;
        self.screen_plane = None;
        self.smoothed.clear();
    }

    /// Converts raw relative inverse depth (`larger = nearer`) into normalized
    /// metric inverse depth `out` in `[0.0 (max_depth) .. 1.0 (min_depth)]`,
    /// returning the smoothed automatic screen plane.
    pub fn convert(&mut self, raw_depth: &[f32], out: &mut [f32]) -> Result<PicoDepthStats> {
        if raw_depth.len() != out.len() {
            return Err(Error::Invalid(format!(
                "depth has {} values, output {}",
                raw_depth.len(),
                out.len()
            )));
        }
        let Some((low, med, high, screen_raw)) = self.frame_quantiles(raw_depth) else {
            out.fill(0.5);
            return Ok(PicoDepthStats { screen_plane: 0.5 });
        };

        let (low, med, high) = match self.stats {
            None => (low, med, high),
            Some((sl, sm, sh)) => {
                let a = self.config.range_smoothing;
                (sl + a * (low - sl), sm + a * (med - sm), sh + a * (high - sh))
            }
        };
        self.stats = Some((low, med, high));

        let span = (high - low).max(f32::EPSILON);
        // Target normalized inverse-depth position of `median_depth` in
        // `[1/max_depth .. 1/min_depth]`.
        let inv_min = 1.0 / self.config.max_depth;
        let inv_max = 1.0 / self.config.min_depth;
        let inv_med = 1.0 / self.config.median_depth;
        let target_med = ((inv_med - inv_min) / (inv_max - inv_min)).clamp(0.15, 0.85);
        let u_med_raw = (med - low) / span;
        let u_med = if u_med_raw.is_finite() {
            u_med_raw.clamp(0.10, 0.90)
        } else {
            0.5
        };
        // Smooth monotonic curve anchoring the scene median to `median_depth`.
        let gamma = (target_med.ln() / u_med.ln()).clamp(0.60, 1.65);

        let shape = |raw: f32| -> f32 {
            if !raw.is_finite() {
                return 0.0;
            }
            let ratio = (raw - low) / span;
            if !ratio.is_finite() {
                return if raw >= high { 1.0 } else { 0.0 };
            }
            let u = ratio.clamp(0.0, 1.0);
            if u <= 0.0 {
                0.0
            } else if u >= 1.0 {
                1.0
            } else {
                let y = u.powf(gamma);
                if y.is_finite() { y.clamp(0.0, 1.0) } else { u }
            }
        };

        let raw_screen = shape(screen_raw);
        let screen_plane = match self.screen_plane {
            Some(prev) if prev.is_finite() => {
                prev + self.config.range_smoothing * (raw_screen - prev)
            }
            _ => raw_screen,
        };
        self.screen_plane = Some(screen_plane);

        if self.smoothed.len() != raw_depth.len() {
            self.smoothed.clear();
            self.smoothed.extend(raw_depth.iter().map(|&v| shape(v)));
        } else {
            let a = self.config.pixel_smoothing;
            let m_low = self.config.motion_low;
            let m_span = (self.config.motion_high - m_low).max(f32::EPSILON);
            for (smoothed, &raw) in self.smoothed.iter_mut().zip(raw_depth) {
                let target = shape(raw);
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

    fn frame_quantiles(&mut self, depth: &[f32]) -> Option<(f32, f32, f32, f32)> {
        let stride = (depth.len() / 100_000).max(1);
        self.scratch.clear();
        self.scratch.extend(
            depth
                .iter()
                .step_by(stride)
                .copied()
                .filter(|v| v.is_finite()),
        );
        let n = self.scratch.len();
        if n == 0 {
            return None;
        }
        let rank = |p: f32| ((p * (n - 1) as f32).round() as usize).min(n - 1);
        let r_low = rank(self.config.low_percentile);
        let r_med = rank(0.50).max(r_low);
        let r_screen = rank((1.0 - self.config.out_screen_ratio).clamp(0.5, 0.99)).max(r_med);
        let r_high = rank(self.config.high_percentile).max(r_screen);

        // Progressive ascending-rank selection so each partition only touches the remaining tail.
        let (_, &mut low, tail) = self.scratch.select_nth_unstable_by(r_low, f32::total_cmp);
        let (med, tail) = if r_med > r_low {
            let (_, &mut v, rest) = tail.select_nth_unstable_by(r_med - r_low - 1, f32::total_cmp);
            (v, rest)
        } else {
            (low, tail)
        };
        let (screen, tail) = if r_screen > r_med {
            let (_, &mut v, rest) =
                tail.select_nth_unstable_by(r_screen - r_med - 1, f32::total_cmp);
            (v, rest)
        } else {
            (med, tail)
        };
        let high = if r_high > r_screen {
            *tail
                .select_nth_unstable_by(r_high - r_screen - 1, f32::total_cmp)
                .1
        } else {
            screen
        };
        let floor = f32::EPSILON * low.abs().max(1.0);
        Some((low, med, high.max(low + floor), screen))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_ramp_with_metric_median_and_out_screen_plane() {
        let mut conv = PicoDepthConverter::new(PicoMetricConfig {
            range_smoothing: 1.0,
            pixel_smoothing: 1.0,
            ..Default::default()
        })
        .unwrap();
        let depth: Vec<f32> = (0..10_000).map(|i| i as f32 / 9999.0).collect();
        let mut out = vec![0.0; depth.len()];
        let stats = conv.convert(&depth, &mut out).unwrap();
        // Closest 10% (high end of inverse depth) sit above screen_plane.
        assert!(
            stats.screen_plane > 0.75 && stats.screen_plane < 0.96,
            "screen_plane={}",
            stats.screen_plane
        );
        assert_eq!(out[0], 0.0);
        assert_eq!(out[out.len() - 1], 1.0);
        // Monotonically non-decreasing.
        assert!(out.windows(2).all(|w| w[1] >= w[0] - 1e-6));
        // Convergence mapping: 0 -> 0, 0.5 -> screen_plane, 1.0 -> 1.0.
        assert!((stats.zero_plane(0.0) - 0.0).abs() < 1e-6);
        assert!((stats.zero_plane(0.5) - stats.screen_plane).abs() < 1e-6);
        assert!((stats.zero_plane(1.0) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn reset_clears_temporal_memory() {
        let mut conv = PicoDepthConverter::new(PicoMetricConfig::default()).unwrap();
        let near_scene: Vec<f32> = (0..1000).map(|i| 10.0 + i as f32 * 0.01).collect();
        let far_scene: Vec<f32> = (0..1000).map(|i| 1.0 + i as f32 * 0.001).collect();
        let mut a = vec![0.0; 1000];
        let mut b = vec![0.0; 1000];
        conv.convert(&near_scene, &mut a).unwrap();
        conv.reset();
        let stats = conv.convert(&far_scene, &mut b).unwrap();
        assert!(stats.screen_plane > 0.7 && stats.screen_plane < 0.96);
        assert!((b[0] - 0.0).abs() < 1e-5);
        assert!((b[999] - 1.0).abs() < 1e-5);
    }
}
