"""Opt-in finite-value checks; fail without modifying simulator data."""
import torch


def require_finite(label, value):
    invalid = ~torch.isfinite(value)
    if invalid.any().item():
        indices = invalid.nonzero().detach().cpu().tolist()
        raise RuntimeError(
            f"[finite-check] {label}: non-finite entries={len(indices)}, "
            f"first tensor indices={indices[:12]}, shape={tuple(value.shape)}"
        )


def check_reward_state(env, phase):
    for name, _, _ in env.ref_hands:
        data = env.scene[name].data
        require_finite(f"{phase}/{name}/joint_pos", data.joint_pos)
        require_finite(f"{phase}/{name}/joint_vel", data.joint_vel)
    for name in ("prev_arm_qvel", "prev_finger_qvel", "prev_object_lin_vel",
                 "prev_object_ang_vel", "ref_qpos"):
        require_finite(f"{phase}/{name}", getattr(env, name))

