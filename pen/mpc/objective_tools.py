"""Rotation costs and constraint-aware ranking for sampled MPC rollouts."""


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
