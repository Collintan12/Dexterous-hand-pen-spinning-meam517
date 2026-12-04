"""Observed drive -> overlapping receiver -> donor release, without a fixed gait.

All ten digit pairs are allowed. Contact directions are a normal-force proxy;
this module does not claim force closure or infer contact points from an image.
"""
import math
import torch

PAIRS = ((0, 1), (0, 2), (0, 3), (0, 4), (1, 2),
         (1, 3), (1, 4), (2, 3), (2, 4), (3, 4))
FLEXION_JOINTS = ((0, 2, 4), (5, 7, 8), (9, 11, 12),
                  (13, 15, 16), (18, 20, 21))


def release_proposals(start, mean, owner, pending, lo, hi):
    """Six finger-target candidates, only after observed receiver readiness.

    Only the outgoing digit's flexion targets change. Other fingers either
    retain their current command or follow the warm plan. The caller inserts
    these into its existing candidate budget; none are directly executed.
    """
    if owner < 0 or pending < 0:
        return mean.new_empty((0, *mean.shape))
    outgoing = set(PAIRS[owner]) - set(PAIRS[pending])
    if len(outgoing) != 1 or len(set(PAIRS[owner]) & set(PAIRS[pending])) != 1:
        return mean.new_empty((0, *mean.shape))
    joints = list(FLEXION_JOINTS[outgoing.pop()])
    result = []
    for base in (start.expand_as(mean), mean):
        for opening in (.1, .2, .35):
            proposal = base.clone()
            # A first 0.2s keyframe opens by the stated target increment;
            # later knots maintain the opening instead of snapping closed.
            proposal[:, joints] = torch.minimum(proposal[:, joints], start[joints] - opening)
            result.append(proposal.clamp(lo, hi))
    return torch.stack(result)


def pair_evidence(forces, normals, axis):
    """Two loaded digits with opposing components perpendicular to the pen.

    The .01 N threshold is unchanged. Directions must oppose by cosine >.25;
    axial end pushes and same-side support do not qualify as a pinch proxy.
    """
    ids = torch.tensor(PAIRS, device=forces.device)
    radial = normals - (normals * axis[:, None]).sum(-1, keepdim=True) * axis[:, None]
    size = radial.norm(dim=-1)
    unit = radial / size[..., None].clamp_min(1e-8)
    opposition = -(unit[:, ids[:, 0]] * unit[:, ids[:, 1]]).sum(-1)
    load = torch.minimum(size[:, ids[:, 0]], size[:, ids[:, 1]])
    loaded = (forces[:, ids] > .01).all(-1) & (load > .01)
    quality = ((opposition - .25) / .75).clamp(0, 1) * (load / .04).clamp(0, 1)
    return loaded & (opposition > .25), torch.where(loaded, quality, 0)


def pinch_rotation_increment(signed_delta, pinching_pairs):
    """A loaded digit alone cannot earn pinched-drive rotation credit."""
    return torch.where(pinching_pairs.any(-1), signed_delta, 0)


class DriveHandover:
    """State survives actual execution and is cloned into every MPC rollout.

    A new pair must overlap the old pair, sharing exactly one digit, for two
    consecutive observations. Only then can unloading the outgoing digit for
    two observations complete a transfer. No reward for idle contact swapping.
    """
    FIELDS = ('owner', 'pending', 'drive', 'release_ticks', 'gap_ticks', 'pair_ticks', 'overlap_ticks')

    def __init__(self, count, device, min_drive_rad=math.radians(15)):
        self.min_drive_rad = min_drive_rad
        self.ids = torch.tensor(PAIRS, device=device)
        self.owner = torch.full((count,), -1, dtype=torch.long, device=device)
        self.pending = self.owner.clone()
        self.drive = torch.zeros(count, device=device)
        self.release_ticks = torch.zeros_like(self.owner)
        self.gap_ticks = torch.zeros_like(self.owner)
        self.pair_ticks = torch.zeros(count, len(PAIRS), dtype=torch.long, device=device)
        self.overlap_ticks = torch.zeros_like(self.pair_ticks)
        self.rows = torch.arange(count, device=device)

    def export(self):
        return {'handover_' + k: getattr(self, k).cpu().numpy().copy() for k in self.FIELDS}

    def restore(self, saved):
        for key in self.FIELDS:
            field = getattr(self, key)
            value = torch.as_tensor(saved['handover_' + key], device=field.device, dtype=field.dtype)
            field.copy_(value.expand_as(field))
        return self

    def advance(self, forces, normals, axis, signed_delta):
        pinch, quality = pair_evidence(forces, normals, axis)
        self.pair_ticks = torch.where(pinch, self.pair_ticks + 1, 0)
        owner_before = self.owner.clone()
        acquired_candidates = (self.pair_ticks >= 2) & (self.owner[:, None] < 0)
        acquire = acquired_candidates.any(-1)
        choice = torch.where(acquired_candidates, quality, -1).argmax(-1)
        self.owner = torch.where(acquire, choice, self.owner)
        has_owner = self.owner >= 0
        owner_pair = self.ids[self.owner.clamp_min(0)]
        owner_pinch = has_owner & pinch[self.rows, self.owner.clamp_min(0)]
        drive_increment = torch.where(owner_pinch, signed_delta, 0)
        self.drive += drive_increment

        # Old and prospective new pair must coexist before donor unloading.
        shared = (owner_pair[:, :, None, None] == self.ids[None, None]).any(1).sum(-1)
        eligible = pinch & owner_pinch[:, None] & (shared == 1)
        self.overlap_ticks = torch.where(eligible, self.overlap_ticks + 1, 0)
        ready = (self.overlap_ticks >= 2) & (self.drive[:, None] >= self.min_drive_rad)
        propose = ready.any(-1) & (self.pending < 0)
        new_pair = torch.where(ready, quality, -1).argmax(-1)
        self.pending = torch.where(propose, new_pair, self.pending)
        pending_pinch = (self.pending >= 0) & pinch[self.rows, self.pending.clamp_min(0)]
        self.pending = torch.where(pending_pinch, self.pending, -1)
        receiver_pair = self.ids[self.pending.clamp_min(0)]
        outgoing = (owner_pair[:, :, None] != receiver_pair[:, None]).all(-1)
        donor = owner_pair.gather(1, outgoing.long().argmax(-1)[:, None]).squeeze(1)
        donor_load = forces[self.rows, donor]
        released = pending_pinch & (donor_load <= .005)
        self.release_ticks = torch.where(released, self.release_ticks + 1, 0)
        completed = (self.release_ticks >= 2) & pending_pinch
        # A completion is already qualified by signed, supported drive before
        # reception; acquisition and pair-label changes alone never count.
        self.owner = torch.where(completed, self.pending, self.owner)
        self.drive = torch.where(completed, 0, self.drive)
        self.pending = torch.where(completed, -1, self.pending)
        self.release_ticks = torch.where(completed, 0, self.release_ticks)
        self.overlap_ticks = torch.where(completed[:, None], 0, self.overlap_ticks)
        premature = (owner_before >= 0) & ~owner_pinch & ~pending_pinch
        lingering = pending_pinch & (donor_load > .01) & ~completed
        self.gap_ticks = torch.where(premature, self.gap_ticks + 1, 0)
        lost_sequence = self.gap_ticks >= 9  # 150 ms of sampled unsupported ownership
        # Recovery is explicitly a failed sequence, never a successful handoff.
        # Forget stale ownership so later reacquisition remains possible.
        self.owner = torch.where(lost_sequence, -1, self.owner)
        self.drive = torch.where(lost_sequence, 0, self.drive)
        self.pair_ticks = torch.where(lost_sequence[:, None], 0, self.pair_ticks)
        self.overlap_ticks = torch.where(lost_sequence[:, None], 0, self.overlap_ticks)
        self.gap_ticks = torch.where(lost_sequence, 0, self.gap_ticks)
        return dict(pinch=pinch, quality=quality, owner=self.owner.clone(), pending=self.pending.clone(),
                    acquired=acquire, completed=completed, drive_increment=drive_increment,
                    premature=premature, lingering=lingering, donor=donor,
                    lost_sequence=lost_sequence,
                    acquisition_quality=torch.where(owner_before < 0, quality.amax(-1), 0))
