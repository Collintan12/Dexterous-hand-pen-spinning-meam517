"""FingerPass slot geometry: which side of the pen each finger is on, and which finger gap holds the pen.

Pen-spinning notation: fingers 1..4 = index, middle, ring, pinky; slot k means the pen crosses the hand
between finger k and k+1 ("12", "23", "34"). A finger's side is +1 when it is above the pen (palm-up
world z), -1 when below, 0 when it does not overlap the shaft.
"""
import math

import torch

MIN_PASS_TURN = math.radians(120)  # a pass turns the pen about half a revolution around the shared finger
SAMPLES = 7  # points per phalanx segment


def finger_sides(nodes, pen_pos, pen_axis, half_length, reach=0.03, cap_margin=0.005):
    """nodes: [n, 4, K, 3] joint centres knuckle..fingertip; returns sides [n, 4] in {-1, 0, +1}, distance, signed clearance."""
    t = torch.linspace(0, 1, SAMPLES, device=nodes.device)
    points = nodes[:, :, :-1, None] + t[:, None] * (nodes[:, :, 1:, None] - nodes[:, :, :-1, None])
    points = points.flatten(2, 3)                                   # [n, 4, P, 3]
    offset = points - pen_pos[:, None, None]
    along = (offset * pen_axis[:, None, None]).sum(-1)
    radial = offset - along[..., None] * pen_axis[:, None, None]
    dist = radial.norm(dim=-1)
    usable = along.abs() < half_length - cap_margin
    dist = torch.where(usable, dist, torch.full_like(dist, 1e3))
    best = dist.argmin(-1)
    nearest = dist.gather(-1, best[..., None]).squeeze(-1)
    z = radial[..., 2].gather(-1, best[..., None]).squeeze(-1)
    overlap = nearest < reach
    sides = torch.where(overlap, torch.sign(z), torch.zeros_like(z))
    # Clearance stays signed for fingers beyond `reach` (as long as they face the shaft), so a finger
    # parked far on the wrong side is still drawn back toward its side of the next slot.
    facing = nearest < 1e2
    return sides, nearest, torch.where(facing, z, torch.zeros_like(z))


def slot_from_sides(sides):
    """Slot 1..3 when exactly one side change sits between adjacent overlapping fingers.

    0: every overlapping finger is on the same side (pen lies on or under the hand, no slot).
    -1: transitional weave (two or more changes) or the change is next to a non-overlapping finger.
    """
    n = sides.shape[0]
    change = (sides[:, :-1] * sides[:, 1:]) < 0                     # adjacent fingers on opposite sides
    gap_skipped = torch.zeros(n, dtype=torch.bool, device=sides.device)
    # A zero between opposite-signed fingers hides where the crossing is.
    for i in range(4):
        for j in range(i + 2, 4):
            between_zero = (sides[:, i + 1:j] == 0).all(-1)
            gap_skipped |= between_zero & (sides[:, i] * sides[:, j] < 0)
    count = change.sum(-1)
    first = change.float().argmax(-1) + 1
    slot = torch.where(count == 1, first, torch.full_like(first, -1))
    slot = torch.where((count == 0) & ~gap_skipped, torch.zeros_like(slot), slot)
    slot = torch.where(gap_skipped, torch.full_like(slot, -1), slot)
    return slot


def desired_sides(sides, current_slot, target_slot):
    """Finger sides of `target_slot` reached by turning the pen about the finger both slots share.

    The shared (pivot) finger stays on its side of the pen; every other finger of its group joins it and
    the remaining fingers end up opposite. sides: [4] measured now; slots are 1..3.
    """
    pivot = max(current_slot, target_slot)                 # 1-based finger shared by the two slots
    keep = float(sides[pivot - 1]) or 1.0
    group_a = keep if pivot <= target_slot else -keep      # fingers 1..target_slot
    return torch.tensor([group_a if f < target_slot else -group_a for f in range(4)], dtype=torch.float32)


def side_match(clearance, desired, scale=0.012):
    """Mean over fingers of signed clearance toward the desired side, saturating at `scale` metres."""
    return (clearance * desired / scale).clamp(-1, 1).mean(-1)


class SlotTracker:
    """Actor-side FingerPass sequence 12 -> 23 -> 34 -> 23 -> 12 -> ... from measured slots."""

    CYCLE = (2, 3, 2, 1)

    def __init__(self, confirm_steps=6, min_turn=MIN_PASS_TURN, carry=False):
        self.confirm_steps = confirm_steps
        self.min_turn = min_turn
        # carry: every pass is a half turn; what the pen turned beyond (or short of) 180 degrees is
        # carried into the next pass, so the heading does not drift from round to round.
        self.carry = carry
        self.turned = 0.0           # signed pen rotation since the last confirmed slot
        self.current = 1            # the start grasp is the 12 clamp with the ring already under the pen
        self.step = 0
        self.target = self.CYCLE[0]
        self.desired = None
        self.stable = 0
        self.passes = []

    @property
    def direction(self):
        """+1 on the outbound passes (12 -> 23 -> 34), -1 on the way back: the return is the outbound reversed."""
        return 1.0 if self.target > self.current else -1.0

    def update(self, sides, slot, time_s, signed_delta=0.0):
        """sides: [4] tensor, slot: int. Returns True when a pass has just been confirmed.

        Fingers hopping over a pen that has not turned is not a pass: the target slot only counts
        once the pen has rotated `min_turn` since the previous slot.
        """
        if self.desired is None:
            self.desired = desired_sides(sides, self.current, self.target)
        self.turned += signed_delta
        self.stable = self.stable + 1 if slot == self.target and self.turned >= self.min_turn else 0
        if self.stable < self.confirm_steps:
            return False
        self.passes.append(dict(time_s=time_s, slot=self.target, turned_deg=math.degrees(self.turned)))
        before = self.direction
        self.current = self.target
        self.step += 1
        self.target = self.CYCLE[self.step % len(self.CYCLE)]
        self.turned = (self.turned - math.pi) * before * self.direction if self.carry else 0.0
        self.desired = desired_sides(sides, self.current, self.target)
        self.stable = 0
        return True
