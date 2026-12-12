//! 3D math utilities for OpenXR + Vulkan rendering.
//!
//! OpenXR world coordinates are right-handed (+X right, +Y up, -Z forward).
//! Vulkan clip space has +Y pointing down and depth Z in [0, 1].

use glam::{Mat4, Quat, Vec3};
use openxr as xr;

pub fn xr_vec3(v: xr::Vector3f) -> Vec3 {
    Vec3::new(v.x, v.y, v.z)
}

pub fn xr_quat(q: xr::Quaternionf) -> Quat {
    Quat::from_xyzw(q.x, q.y, q.z, q.w).normalize()
}

pub fn to_xr_vec3(v: Vec3) -> xr::Vector3f {
    xr::Vector3f {
        x: v.x,
        y: v.y,
        z: v.z,
    }
}

pub fn to_xr_quat(q: Quat) -> xr::Quaternionf {
    let q = q.normalize();
    xr::Quaternionf {
        x: q.x,
        y: q.y,
        z: q.z,
        w: q.w,
    }
}

/// Asymmetric OpenXR frustum projection matrix for Vulkan clip space
/// (Y flipped so +Y up in view space maps to -Y top in Vulkan NDC, Z in [0, 1]).
pub fn projection_vulkan(fov: xr::Fovf, near: f32, far: f32) -> Mat4 {
    let tan_l = fov.angle_left.tan();
    let tan_r = fov.angle_right.tan();
    let tan_u = fov.angle_up.tan();
    let tan_d = fov.angle_down.tan();

    let tan_w = tan_r - tan_l;
    let tan_h = tan_u - tan_d;

    let mut m = Mat4::ZERO;
    // Column-major (`m.col_mut` / `x_axis..w_axis`):
    // x_clip = (2 / tan_w) * x + ((tan_r + tan_l) / tan_w) * z
    // y_clip = (-2 / tan_h) * y + (-(tan_u + tan_d) / tan_h) * z
    // z_clip = (-far / (far - near)) * z + (-far * near / (far - near))
    // w_clip = -z
    m.x_axis.x = 2.0 / tan_w;
    m.y_axis.y = -2.0 / tan_h;
    m.z_axis.x = (tan_r + tan_l) / tan_w;
    m.z_axis.y = -(tan_u + tan_d) / tan_h;
    m.z_axis.z = -far / (far - near);
    m.z_axis.w = -1.0;
    m.w_axis.z = -(far * near) / (far - near);
    m
}

/// View matrix (world -> eye camera) from an OpenXR eye pose.
pub fn view_from_pose(pose: xr::Posef) -> Mat4 {
    let rot = xr_quat(pose.orientation);
    let pos = xr_vec3(pose.position);
    Mat4::from_rotation_translation(rot, pos).inverse()
}

/// Horizontal yaw angle (radians around +Y, 0 = looking along -Z) of a pose.
pub fn yaw_of(orientation: xr::Quaternionf) -> f32 {
    let forward = xr_quat(orientation) * Vec3::NEG_Z;
    // Standard right-handed rotation around +Y maps (0, 0, -1) to (-sin(yaw), 0, -cos(yaw)).
    (-forward.x).atan2(-forward.z)
}

/// Rotate a vector around +Y by `yaw` radians.
pub fn rotate_y(v: Vec3, yaw: f32) -> Vec3 {
    Quat::from_rotation_y(yaw) * v
}

/// Ray (origin, unit direction) from an OpenXR controller aim pose.
pub fn ray_from_pose(pose: xr::Posef) -> (Vec3, Vec3) {
    let origin = xr_vec3(pose.position);
    let dir = (xr_quat(pose.orientation) * Vec3::NEG_Z).normalize();
    (origin, dir)
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec4;

    #[test]
    fn vulkan_projection_maps_frustum_corners() {
        let fov = xr::Fovf {
            angle_left: -0.7,
            angle_right: 0.8,
            angle_up: 0.6,
            angle_down: -0.5,
        };
        let near = 0.05;
        let far = 100.0;
        let proj = projection_vulkan(fov, near, far);

        let project = |p: Vec3| -> Vec3 {
            let c = proj * Vec4::new(p.x, p.y, p.z, 1.0);
            Vec3::new(c.x / c.w, c.y / c.w, c.z / c.w)
        };

        // Top-right on near plane -> (+1, -1, 0) in Vulkan NDC.
        let tr_near = project(Vec3::new(
            fov.angle_right.tan() * near,
            fov.angle_up.tan() * near,
            -near,
        ));
        assert!((tr_near.x - 1.0).abs() < 1e-4, "{tr_near:?}");
        assert!((tr_near.y + 1.0).abs() < 1e-4, "{tr_near:?}");
        assert!(tr_near.z.abs() < 1e-4, "{tr_near:?}");

        // Bottom-left on far plane -> (-1, +1, 1) in Vulkan NDC.
        let bl_far = project(Vec3::new(
            fov.angle_left.tan() * far,
            fov.angle_down.tan() * far,
            -far,
        ));
        assert!((bl_far.x + 1.0).abs() < 1e-4, "{bl_far:?}");
        assert!((bl_far.y - 1.0).abs() < 1e-4, "{bl_far:?}");
        assert!((bl_far.z - 1.0).abs() < 1e-4, "{bl_far:?}");
    }

    #[test]
    fn yaw_roundtrip() {
        for deg in [-150.0f32, -90.0, -30.0, 0.0, 45.0, 120.0] {
            let yaw = deg.to_radians();
            let q = to_xr_quat(Quat::from_rotation_y(yaw));
            let recovered = yaw_of(q);
            assert!(
                (recovered - yaw).abs() < 1e-4,
                "deg={deg} yaw={yaw} recovered={recovered}"
            );
        }
    }
}
