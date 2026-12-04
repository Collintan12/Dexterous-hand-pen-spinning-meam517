"""Rotation costs and constraint-aware ranking for sampled MPC rollouts."""

import math

import torch


def execution_reverse_excess(signed_deltas, exec_steps, tolerance_rad):
    """Sum reverse increments beyond a per-control-step tolerance (radians).

    Time is the first dimension; remaining dimensions are candidate batches.
    The caller signs heading increments in the requested rotation direction.
    Later forward progress cannot cancel this cost, and later reversals are
    left to the original full-horizon objective.
    """
    return (-signed_deltas[:exec_steps] - tolerance_rad).clamp(min=0).sum(dim=0)


def path_tilt_excess(peak_abs_axis_z, reference_rad):
    """Angular excess at the worst predicted tilt, even if the pen ends flat.

    This soft cost leaves the existing 45 degree acceptance threshold intact.
    The input is the maximum absolute world-Z component of the pen's unit axis
    over the rollout, rather than just its terminal state.
    """
    return (peak_abs_axis_z.clamp(max=1).asin() - reference_rad).clamp(min=0)


def survival_order(scores, safe_prefix_steps):
    """Prefer the longest consecutive valid prefix, then the original score.

    Lexicographic ordering avoids choosing a trajectory's post-failure spins
    over a candidate that keeps the pen controllable for longer. Equal valid
    horizons retain score ordering; this is not a runtime safety guarantee.
    """
    by_score = scores.argsort(descending=True, stable=True)
    return by_score[safe_prefix_steps[by_score].argsort(descending=True, stable=True)]


def contact_rotation_increment(signed_delta, finger_force, threshold_n=0.01):
    """Credit a sampled increment when any finger carries measurable load.

    Forces are per-finger sums of force magnitudes, not vectors. A single
    loaded finger permits rolling; this does not assert opposing pinch or
    uninterrupted contact within the sampled control interval.
    """
    loaded = (finger_force > threshold_n).any(dim=-1)
    return signed_delta.where(loaded, 0), loaded


def grip_force_excess(finger_force, target_n):
    """Sum over fingers of contact force above ``target_n`` (N), per sample.

    A firm two-finger squeeze locks the pen in place; this soft cost favours
    light, rolling support without rewarding contact loss.
    """
    return (finger_force - target_n).clamp(min=0).sum(dim=-1)


def finger_pair_frame(tip_xy, finger_force, threshold_n=0.05):
    """Planar angle of the line between the two most loaded fingertips.

    Returns (angle, pair) where pair = 5 * i + j for fingers i < j, or -1 when
    fewer than two fingers carry ``threshold_n``.
    """
    top = finger_force.topk(2, dim=-1)
    valid = top.values[..., 1] > threshold_n
    i = top.indices.min(dim=-1).values
    j = top.indices.max(dim=-1).values
    vec = tip_xy.gather(-2, j[..., None, None].expand(*j.shape, 1, 2)).squeeze(-2) \
        - tip_xy.gather(-2, i[..., None, None].expand(*i.shape, 1, 2)).squeeze(-2)
    angle = torch.atan2(vec[..., 1], vec[..., 0])
    pair = torch.where(valid, 5 * i + j, torch.full_like(i, -1))
    return angle, pair


def relative_rotation_increment(signed_delta, sign, angle, pair, previous_angle, previous_pair):
    """Remove the part of a pen heading increment that the holding pair carried.

    When the same two fingers hold the pen across a sample, rotating the
    fingertip line with the pen is a pinch-and-twist, not spinning; only the
    pen's rotation relative to that line is credited. Pair changes and
    single-finger support keep the raw increment.
    """
    same = (pair >= 0) & (pair == previous_pair)
    carried = torch.remainder(angle - previous_angle + math.pi, 2 * math.pi) - math.pi
    return signed_delta - sign * carried.where(same, torch.zeros_like(carried))
