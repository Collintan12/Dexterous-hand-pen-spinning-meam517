"""Numerical diagnostics shared by planning, model fitting and CPU checks."""

import math
import numpy as np


def shift_keyframes(points, executed, steps_per_knot):
    """Resample the remaining piecewise-linear plan; hold its final target."""
    fraction = executed / steps_per_knot
    return np.concatenate(((1 - fraction) * points[..., :-1, :] + fraction * points[..., 1:, :],
                           points[..., -1:, :]), axis=-2)


def transition_error(predicted, actual):
    """States use pen=[position, quaternion(wxyz), linear vel, angular vel]."""
    pp, ap = np.asarray(predicted["pen"]), np.asarray(actual["pen"])
    pq, aq = pp[3:7], ap[3:7]
    cosine = abs(float(np.dot(pq, aq))) / max(float(np.linalg.norm(pq) * np.linalg.norm(aq)), 1e-12)
    return {
        "position_m": float(np.linalg.norm(pp[:3] - ap[:3])),
        "orientation_rad": 2 * math.acos(np.clip(cosine, 0, 1)),
        "linear_velocity_m_s": float(np.linalg.norm(pp[7:10] - ap[7:10])),
        "angular_velocity_rad_s": float(np.linalg.norm(pp[10:13] - ap[10:13])),
        "joint_rmse_rad": float(np.sqrt(np.mean((np.asarray(predicted["q"]) - actual["q"]) ** 2))),
    }


def continuous_metrics(net_angles, dt, requested_s, target_rps, window_s=2.0):
    """Every sliding window must make progress; a burst followed by rest fails."""
    angles = np.asarray(net_angles, dtype=float)
    window = round(window_s / dt)
    duration = max(0, len(angles) - 1) * dt
    rates = (angles[window:] - angles[:-window]) / (2 * math.pi * window * dt) if len(angles) > window else np.array([])
    increments = np.diff(angles)
    return {
        "evaluation_window_s": window * dt,
        "min_window_rps": float(rates.min()) if len(rates) else None,
        "mean_rps": float((angles[-1] - angles[0]) / (2 * math.pi * duration)) if duration else 0.0,
        "reverse_turns": float(-np.minimum(increments, 0).sum() / (2 * math.pi)),
        "completed_duration": duration >= requested_s - dt / 2,
        # Provisional, explicit acceptance threshold; not a theoretical guarantee.
        "min_required_window_rps": 0.5 * target_rps,
        "sustained_rotation": bool(len(rates) and rates.min() >= 0.5 * target_rps),
    }


def set_pen_physics(env, mass_scales, friction_scales):
    """Apply scales once to a nominal env, scaling inertia with mass at fixed geometry.

    Only the pen's material is changed, as in PenSpinEnv randomization. Hand
    material and contact combine rules remain those of the original asset.
    """
    import torch

    view = env.pen.root_physx_view
    masses = view.get_masses().clone()
    inertias = view.get_inertias().clone()
    ids = torch.arange(env.num_envs, dtype=torch.int32, device=masses.device)
    scales = torch.as_tensor(mass_scales, dtype=masses.dtype, device=masses.device)
    masses *= scales.reshape(-1, *([1] * (masses.ndim - 1)))
    inertias *= scales.reshape(-1, *([1] * (inertias.ndim - 1)))
    view.set_masses(masses, ids)
    view.set_inertias(inertias, ids)
    materials = view.get_material_properties().clone()
    friction = torch.as_tensor(friction_scales, dtype=materials.dtype, device=materials.device)
    materials[..., :2] *= friction.reshape(-1, *([1] * (materials.ndim - 1)))
    view.set_material_properties(materials, ids)
