//! Virtual curved/flat screen geometry for both OpenXR composition layers
//! (cylinder / quad) and projection-layer 3D mesh rendering.

use crate::math::{rotate_y, to_xr_quat, to_xr_vec3};
use crate::settings::XrSettings;
use glam::{Mat4, Quat, Vec3};
use openxr as xr;

/// Below this curvature the screen is treated as flat.
pub const FLAT_CURVATURE: f32 = 0.01;
/// Horizontal subdivisions for the curved projection screen strip.
pub const SCREEN_COLUMNS: usize = 96;

/// Interleaved vertex for the screen and panel meshes (position + UV).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct TexturedVertex {
    pub pos: [f32; 3],
    pub uv: [f32; 2],
}

/// World anchor where the screen hangs (captured from the viewer on start/recenter).
#[derive(Debug, Clone, Copy)]
pub struct ScreenAnchor {
    pub position: Vec3,
    pub yaw: f32,
    pub set: bool,
}

impl Default for ScreenAnchor {
    fn default() -> Self {
        Self {
            position: Vec3::ZERO,
            yaw: 0.0,
            set: false,
        }
    }
}

impl ScreenAnchor {
    pub fn model_matrix(&self) -> Mat4 {
        Mat4::from_translation(self.position) * Mat4::from_rotation_y(self.yaw)
    }
}

/// Cylinder compositor layer parameters (`XR_KHR_composition_layer_cylinder`).
#[derive(Debug, Clone, Copy)]
pub struct CylinderPlacement {
    pub pose: xr::Posef,
    pub radius: f32,
    pub central_angle: f32,
    pub aspect_ratio: f32,
}

/// Quad compositor layer parameters (`XrCompositionLayerQuad`).
#[derive(Debug, Clone, Copy)]
pub struct QuadPlacement {
    pub pose: xr::Posef,
    pub size: xr::Extent2Df,
}

/// Compute cylinder layer placement in reference-space coordinates.
///
/// Matches `screen.js`: cylinder center is behind the screen along +Z by
/// `(radius - distance)` in anchor space, so the front arc passes through
/// `(0, height, -distance)` facing the viewer.
pub fn cylinder_placement(
    anchor: &ScreenAnchor,
    settings: &XrSettings,
    aspect: f32,
) -> CylinderPlacement {
    let curvature = settings.curvature.max(FLAT_CURVATURE * 2.0);
    let radius = settings.distance / curvature;
    let central_angle = (settings.width / radius).clamp(0.05, std::f32::consts::TAU - 0.05);
    let local_center = Vec3::new(0.0, settings.height, radius - settings.distance);
    let world_center = anchor.position + rotate_y(local_center, anchor.yaw);
    CylinderPlacement {
        pose: xr::Posef {
            orientation: to_xr_quat(Quat::from_rotation_y(anchor.yaw)),
            position: to_xr_vec3(world_center),
        },
        radius,
        central_angle,
        aspect_ratio: aspect.max(0.1),
    }
}

/// Compute flat quad layer placement in reference-space coordinates.
pub fn quad_placement(
    anchor: &ScreenAnchor,
    settings: &XrSettings,
    aspect: f32,
) -> QuadPlacement {
    let local_center = Vec3::new(0.0, settings.height, -settings.distance);
    let world_center = anchor.position + rotate_y(local_center, anchor.yaw);
    let aspect = aspect.max(0.1);
    QuadPlacement {
        pose: xr::Posef {
            orientation: to_xr_quat(Quat::from_rotation_y(anchor.yaw)),
            position: to_xr_vec3(world_center),
        },
        size: xr::Extent2Df {
            width: settings.width,
            height: settings.width / aspect,
        },
    }
}

/// Build the curved/flat screen triangle-strip vertices in anchor local space.
///
/// The picture faces the viewer (in -Z direction in OpenXR space); UV `(0, 0)`
/// is top-left and `(1, 1)` is bottom-right.
pub fn build_screen_vertices(settings: &XrSettings, aspect: f32) -> Vec<TexturedVertex> {
    let aspect = aspect.max(0.1);
    let half_h = settings.width / aspect / 2.0;
    let mut verts = Vec::with_capacity((SCREEN_COLUMNS + 1) * 2);
    for i in 0..=SCREEN_COLUMNS {
        let u = i as f32 / SCREEN_COLUMNS as f32;
        let (x, z) = if settings.curvature < FLAT_CURVATURE {
            ((u - 0.5) * settings.width, -settings.distance)
        } else {
            let radius = settings.distance / settings.curvature;
            let angle = (u - 0.5) * settings.width / radius;
            let x = radius * angle.sin();
            let z = radius - settings.distance - radius * angle.cos();
            (x, z)
        };
        verts.push(TexturedVertex {
            pos: [x, settings.height + half_h, z],
            uv: [u, 0.0],
        });
        verts.push(TexturedVertex {
            pos: [x, settings.height - half_h, z],
            uv: [u, 1.0],
        });
    }
    verts
}

/// Key identifying when the screen mesh needs to be rebuilt.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScreenMeshKey {
    pub distance: f32,
    pub width: f32,
    pub curvature: f32,
    pub height: f32,
    pub aspect: f32,
}

impl ScreenMeshKey {
    pub fn from_settings(s: &XrSettings, aspect: f32) -> Self {
        Self {
            distance: s.distance,
            width: s.width,
            curvature: s.curvature,
            height: s.height,
            aspect,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn curved_screen_center_is_at_distance() {
        let settings = XrSettings {
            distance: 2.5,
            width: 2.4,
            curvature: 0.4,
            height: 0.2,
            ..Default::default()
        };
        let verts = build_screen_vertices(&settings, 16.0 / 9.0);
        assert_eq!(verts.len(), (SCREEN_COLUMNS + 1) * 2);
        let mid = SCREEN_COLUMNS / 2 * 2;
        let top_mid = verts[mid];
        assert!(top_mid.pos[0].abs() < 1e-4);
        assert!((top_mid.pos[2] + 2.5).abs() < 1e-4);
    }

    #[test]
    fn cylinder_front_matches_screen_center() {
        let anchor = ScreenAnchor::default();
        let settings = XrSettings::default();
        let cyl = cylinder_placement(&anchor, &settings, 16.0 / 9.0);
        // Front of cylinder is at center.z - radius = (radius - distance) - radius = -distance
        let front_z = cyl.pose.position.z - cyl.radius;
        assert!((front_z + settings.distance).abs() < 1e-4);
    }
}
