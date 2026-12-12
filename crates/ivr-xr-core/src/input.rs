//! OpenXR controller input: aim rays, trigger select, short-grip panel toggle,
//! long-grip screen drag + thumbstick distance/width adjustment, and quick recenter
//! across Quest, PICO, Index, Vive, and Simple controllers.

use crate::math::ray_from_pose;
use anyhow::Result;
use glam::Vec3;
use openxr as xr;
use std::time::Instant;

/// Hold duration (seconds) past which holding Grip becomes a screen drag
/// instead of a short-click panel toggle.
pub const GRIP_DRAG_THRESHOLD_SECS: f32 = 0.24;

#[derive(Debug, Clone, Copy)]
pub struct PointerRay {
    pub hand: usize,
    pub origin: Vec3,
    pub direction: Vec3,
    pub trigger_pressed: bool,
    pub trigger_held: bool,
    pub grip_held: bool,
    pub grip_dragging: bool,
    pub grip_released: bool,
    pub thumbstick: [f32; 2],
}

#[derive(Debug, Default)]
pub struct InputFrame {
    pub rays: Vec<PointerRay>,
    pub toggle_panel: bool,
    pub recenter: bool,
}

pub struct XrInput {
    pub action_set: xr::ActionSet,
    hand_paths: [xr::Path; 2],
    aim_pose: xr::Action<xr::Posef>,
    aim_spaces: [xr::Space; 2],
    trigger: xr::Action<f32>,
    grip: xr::Action<f32>,
    thumbstick: xr::Action<xr::Vector2f>,
    recenter_btn: xr::Action<bool>,
    prev_trigger: [bool; 2],
    prev_grip: [bool; 2],
    grip_down_at: [Option<Instant>; 2],
    grip_was_drag: [bool; 2],
    prev_recenter: bool,
}

impl XrInput {
    pub fn new(
        instance: &xr::Instance,
        session: &xr::Session<xr::Vulkan>,
        has_pico_profile: bool,
        has_hand_interaction: bool,
    ) -> Result<Self> {
        let action_set = instance.create_action_set("immersive_vr", "ImmersiveVR", 0)?;
        let left = instance.string_to_path("/user/hand/left")?;
        let right = instance.string_to_path("/user/hand/right")?;
        let hand_paths = [left, right];

        let aim_pose = action_set.create_action::<xr::Posef>("aim_pose", "Aim Pose", &hand_paths)?;
        let trigger = action_set.create_action::<f32>("trigger", "Trigger", &hand_paths)?;
        let grip = action_set.create_action::<f32>("grip", "Grip", &hand_paths)?;
        let thumbstick =
            action_set.create_action::<xr::Vector2f>("thumbstick", "Thumbstick", &hand_paths)?;
        let recenter_btn = action_set.create_action::<bool>("recenter", "Recenter", &[])?;

        // Suggest bindings for each controller profile (ignore unsupported ones cleanly).
        suggest(
            instance,
            "/interaction_profiles/oculus/touch_controller",
            &[
                (&aim_pose, "/user/hand/left/input/aim/pose"),
                (&aim_pose, "/user/hand/right/input/aim/pose"),
            ],
            &[
                (&trigger, "/user/hand/left/input/trigger/value"),
                (&trigger, "/user/hand/right/input/trigger/value"),
                (&grip, "/user/hand/left/input/squeeze/value"),
                (&grip, "/user/hand/right/input/squeeze/value"),
            ],
            &[
                (&thumbstick, "/user/hand/left/input/thumbstick"),
                (&thumbstick, "/user/hand/right/input/thumbstick"),
            ],
            &[
                (&recenter_btn, "/user/hand/right/input/b/click"),
                (&recenter_btn, "/user/hand/left/input/y/click"),
            ],
        );

        if has_pico_profile {
            suggest(
                instance,
                "/interaction_profiles/bytedance/pico4_controller",
                &[
                    (&aim_pose, "/user/hand/left/input/aim/pose"),
                    (&aim_pose, "/user/hand/right/input/aim/pose"),
                ],
                &[
                    (&trigger, "/user/hand/left/input/trigger/value"),
                    (&trigger, "/user/hand/right/input/trigger/value"),
                    (&grip, "/user/hand/left/input/squeeze/value"),
                    (&grip, "/user/hand/right/input/squeeze/value"),
                ],
                &[
                    (&thumbstick, "/user/hand/left/input/thumbstick"),
                    (&thumbstick, "/user/hand/right/input/thumbstick"),
                ],
                &[
                    (&recenter_btn, "/user/hand/right/input/b/click"),
                    (&recenter_btn, "/user/hand/left/input/y/click"),
                ],
            );
        }

        suggest(
            instance,
            "/interaction_profiles/valve/index_controller",
            &[
                (&aim_pose, "/user/hand/left/input/aim/pose"),
                (&aim_pose, "/user/hand/right/input/aim/pose"),
            ],
            &[
                (&trigger, "/user/hand/left/input/trigger/value"),
                (&trigger, "/user/hand/right/input/trigger/value"),
                (&grip, "/user/hand/left/input/squeeze/value"),
                (&grip, "/user/hand/right/input/squeeze/value"),
            ],
            &[
                (&thumbstick, "/user/hand/left/input/thumbstick"),
                (&thumbstick, "/user/hand/right/input/thumbstick"),
            ],
            &[
                (&recenter_btn, "/user/hand/right/input/b/click"),
                (&recenter_btn, "/user/hand/left/input/b/click"),
            ],
        );

        suggest(
            instance,
            "/interaction_profiles/htc/vive_controller",
            &[
                (&aim_pose, "/user/hand/left/input/aim/pose"),
                (&aim_pose, "/user/hand/right/input/aim/pose"),
            ],
            &[
                (&trigger, "/user/hand/left/input/trigger/value"),
                (&trigger, "/user/hand/right/input/trigger/value"),
            ],
            &[
                (&thumbstick, "/user/hand/left/input/trackpad"),
                (&thumbstick, "/user/hand/right/input/trackpad"),
            ],
            &[
                (&recenter_btn, "/user/hand/left/input/menu/click"),
                (&recenter_btn, "/user/hand/right/input/menu/click"),
            ],
        );

        if has_hand_interaction {
            suggest(
                instance,
                "/interaction_profiles/ext/hand_interaction_ext",
                &[
                    (&aim_pose, "/user/hand/left/input/aim/pose"),
                    (&aim_pose, "/user/hand/right/input/aim/pose"),
                ],
                &[
                    (&trigger, "/user/hand/left/input/pinch_ext/value"),
                    (&trigger, "/user/hand/right/input/pinch_ext/value"),
                    (&grip, "/user/hand/left/input/grasp_ext/value"),
                    (&grip, "/user/hand/right/input/grasp_ext/value"),
                ],
                &[],
                &[],
            );
        }

        suggest(
            instance,
            "/interaction_profiles/khr/simple_controller",
            &[
                (&aim_pose, "/user/hand/left/input/aim/pose"),
                (&aim_pose, "/user/hand/right/input/aim/pose"),
            ],
            &[],
            &[],
            &[
                (&recenter_btn, "/user/hand/left/input/menu/click"),
                (&recenter_btn, "/user/hand/right/input/menu/click"),
            ],
        );

        session.attach_action_sets(&[&action_set])?;

        let left_space = aim_pose.create_space(session, left, xr::Posef::IDENTITY)?;
        let right_space = aim_pose.create_space(session, right, xr::Posef::IDENTITY)?;

        Ok(Self {
            action_set,
            hand_paths,
            aim_pose,
            aim_spaces: [left_space, right_space],
            trigger,
            grip,
            thumbstick,
            recenter_btn,
            prev_trigger: [false; 2],
            prev_grip: [false; 2],
            grip_down_at: [None; 2],
            grip_was_drag: [false; 2],
            prev_recenter: false,
        })
    }

    pub fn sync_and_poll(
        &mut self,
        session: &xr::Session<xr::Vulkan>,
        base_space: &xr::Space,
        predicted_time: xr::Time,
    ) -> InputFrame {
        let mut out = InputFrame::default();
        if session
            .sync_actions(&[xr::ActiveActionSet::new(&self.action_set)])
            .is_err()
        {
            return out;
        }

        if let Ok(state) = self.recenter_btn.state(session, xr::Path::NULL) {
            let now = state.is_active && state.current_state;
            if now && !self.prev_recenter {
                out.recenter = true;
            }
            self.prev_recenter = now;
        }

        for i in 0..2 {
            let sub = self.hand_paths[i];
            let trig_val = self
                .trigger
                .state(session, sub)
                .map(|s| if s.is_active { s.current_state } else { 0.0 })
                .unwrap_or(0.0);
            let grip_val = self
                .grip
                .state(session, sub)
                .map(|s| if s.is_active { s.current_state } else { 0.0 })
                .unwrap_or(0.0);
            let stick = self
                .thumbstick
                .state(session, sub)
                .map(|s| {
                    if s.is_active {
                        [s.current_state.x, s.current_state.y]
                    } else {
                        [0.0, 0.0]
                    }
                })
                .unwrap_or([0.0, 0.0]);

            // Hysteresis prevents double-firing near the threshold.
            let trig_now = if self.prev_trigger[i] {
                trig_val > 0.45
            } else {
                trig_val > 0.65
            };
            let grip_now = if self.prev_grip[i] {
                grip_val > 0.45
            } else {
                grip_val > 0.65
            };

            let trig_pressed = trig_now && !self.prev_trigger[i];
            let grip_pressed = grip_now && !self.prev_grip[i];
            let grip_released = !grip_now && self.prev_grip[i];
            self.prev_trigger[i] = trig_now;
            self.prev_grip[i] = grip_now;

            if grip_pressed {
                self.grip_down_at[i] = Some(Instant::now());
                self.grip_was_drag[i] = false;
            }
            let grip_dragging = if grip_now {
                let held_secs = self.grip_down_at[i]
                    .map(|t| t.elapsed().as_secs_f32())
                    .unwrap_or(0.0);
                if held_secs >= GRIP_DRAG_THRESHOLD_SECS {
                    self.grip_was_drag[i] = true;
                    true
                } else {
                    false
                }
            } else {
                false
            };
            if grip_released {
                if !self.grip_was_drag[i] {
                    out.toggle_panel = true;
                }
                self.grip_down_at[i] = None;
                self.grip_was_drag[i] = false;
            }

            let pose_active = self.aim_pose.is_active(session, sub).unwrap_or(false);
            if !pose_active {
                continue;
            }
            if let Ok(loc) = self.aim_spaces[i].locate(base_space, predicted_time) {
                let valid = loc.location_flags.contains(
                    xr::SpaceLocationFlags::POSITION_VALID
                        | xr::SpaceLocationFlags::ORIENTATION_VALID,
                );
                if valid {
                    let (origin, direction) = ray_from_pose(loc.pose);
                    out.rays.push(PointerRay {
                        hand: i,
                        origin,
                        direction,
                        trigger_pressed: trig_pressed,
                        trigger_held: trig_now,
                        grip_held: grip_now,
                        grip_dragging,
                        grip_released,
                        thumbstick: stick,
                    });
                }
            }
        }
        out
    }
}

fn suggest(
    instance: &xr::Instance,
    profile_str: &str,
    poses: &[(&xr::Action<xr::Posef>, &str)],
    floats: &[(&xr::Action<f32>, &str)],
    vec2s: &[(&xr::Action<xr::Vector2f>, &str)],
    bools: &[(&xr::Action<bool>, &str)],
) {
    let Ok(profile) = instance.string_to_path(profile_str) else {
        return;
    };
    let mut bindings = Vec::new();
    for (act, path) in poses {
        if let Ok(p) = instance.string_to_path(path) {
            bindings.push(xr::Binding::new(*act, p));
        }
    }
    for (act, path) in floats {
        if let Ok(p) = instance.string_to_path(path) {
            bindings.push(xr::Binding::new(*act, p));
        }
    }
    for (act, path) in vec2s {
        if let Ok(p) = instance.string_to_path(path) {
            bindings.push(xr::Binding::new(*act, p));
        }
    }
    for (act, path) in bools {
        if let Ok(p) = instance.string_to_path(path) {
            bindings.push(xr::Binding::new(*act, p));
        }
    }
    if let Err(err) = instance.suggest_interaction_profile_bindings(profile, &bindings) {
        tracing::debug!(profile = profile_str, %err, "interaction profile not accepted");
    }
}
