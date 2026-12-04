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


INDEX_MIDDLE = PAIRS.index((1, 2))
THUMB_MIDDLE = PAIRS.index((0, 2))
THUMB_RING = PAIRS.index((0, 3))
MIDDLE_RING = PAIRS.index((2, 3))


def thumb_return_proposals(start, samples, lo, hi, receiver_ready):
    """Explore thumb opposition with a supported middle finger, then donor opening."""
    plans = samples.clone()
    count = len(plans)
    # Use the existing temporally correlated samples for the rest of the hand.
    # Half keep the middle finger's command, the others can follow the pen.
    plans[:count // 2, :, 9:13] = start[9:13]
    if receiver_ready:
        for digit_joint in FLEXION_JOINTS[1]:
            plans[:, :, digit_joint] = torch.minimum(
                plans[:, :, digit_joint], start[digit_joint] - 0.22)
    else:
        plans[:count // 2, :, 5:9] = start[5:9]
        plans[:, :, :5] = start[:5] + 2.5 * (plans[:, :, :5] - start[:5])
    return plans.clamp(lo, hi)


def thumb_return_feature(transfer, previous_owner, forces, thumb_offset, axis, delta, half_length, clearing=False, driving=False):
    """Score reception, then release and supported forward drive in a candidate."""
    supported = transfer['pinch'][:, THUMB_MIDDLE]
    if driving:
        free = supported & (forces[:, 1] <= .03)
        forward = torch.where(free, delta, 0)
        return 90 * forward - 35 * (-delta).clamp_min(0) + .7 * free - 2 * ~supported
    receiving = (transfer['owner'] == INDEX_MIDDLE) & (transfer['pending'] == THUMB_MIDDLE)
    completed = transfer['completed'] & (previous_owner == INDEX_MIDDLE) & (transfer['owner'] == THUMB_MIDDLE)
    # Reacquiring a pair after losing the pen cannot earn the completion bonus.
    if clearing:
        released = (transfer['owner'] == THUMB_MIDDLE) & supported & (forces[:, 1] <= .005)
        return (45 * completed + 2.5 * released + 75 * delta * released
                - torch.where(receiving, forces[:, 1].clamp(max=1.), 0)
                - 3 * ~supported - 2 * (forces[:, 2] <= .01))
    axial = (thumb_offset * axis).sum(-1).clamp(-half_length, half_length)
    gap = (thumb_offset - axial[:, None] * axis).norm(dim=-1)
    held = transfer['pinch'][:, INDEX_MIDDLE]
    return (torch.where(held, (1 - gap / .06).clamp(0, 1), 0) * .5
            + .8 * (held & supported) + 2 * receiving
            + 18 * completed + 18 * delta * supported
            - 1.5 * (forces[:, 2] < .01)
            - 1.5 * (~supported & (forces[:, 1] <= .005)))


def return_motion_basis(env, sign, bridge=2, include_reach=False, clear_helpers=False, carry_toward=None, receiver_pivot=False,
                        donor=None):
    """Local joint motions at loaded skin contacts on the live actor.

    The outward component unloads a departing finger or preloads a receiver.
    The tangential components rotate about the chosen support or pen center.
    Include the outgoing digit's contact geometry when it lies beyond the support.
    The optional reach and lift components bring the thumb and shaft together
    and carry the pinch away from assisting fingers.
    """
    robot = env.robot
    last_digit = max(2, bridge, donor if donor is not None else 0)
    body_ids = env.tip_frames.clone() if clear_helpers else env.tip_frames[:last_digit + 1].clone()
    points = robot.data.body_pos_w[0, body_ids].clone()
    loads = [0.] * len(body_ids)
    for finger, sensor in env.contact_sensors:
        if finger < 0 or finger >= len(loads):
            continue
        forces, positions, _, _, counts, starts = sensor.contact_physx_view.get_contact_data(dt=env.cfg.sim.dt)
        start, count = int(starts.flatten()[0]), int(counts.flatten()[0])
        if not count:
            continue
        block = slice(start, start + count)
        weights = forces.flatten()[block].abs()
        load = float(weights.sum())
        if load > loads[finger]:
            loads[finger] = load
            points[finger] = (positions.reshape(-1, 3)[block] * weights[:, None]).sum(0) / load
            body_ids[finger] = robot.body_names.index(sensor.cfg.prim_path.rsplit('/', 1)[-1])
    jac = robot.root_physx_view.get_jacobians()[0, body_ids - 1].index_select(-1, env.jmap)
    arm = points - robot.data.body_com_pos_w[0, body_ids]
    jac = jac[:, :3] + torch.linalg.cross(jac[:, 3:].transpose(1, 2), arm[:, None]).transpose(1, 2)
    _, _, axis = env._pen_state()
    offset = points - env.pen.data.root_pos_w[0]
    outward = torch.nn.functional.normalize(offset - (offset * axis).sum(-1, keepdim=True) * axis, dim=-1)
    tangent = sign * torch.linalg.cross(points.new_tensor([0., 0., 1.]).expand_as(points), points - points[bridge])
    # The supporting digit can also travel around the pen center.
    center_tangent = sign * torch.linalg.cross(points.new_tensor([0., 0., 1.]).expand_as(points), offset)
    vectors = torch.stack((outward * .008, tangent * .35, center_tangent * .35), dim=-1)
    if include_reach:
        # Meet on the side opposite the index. Both current supports may carry
        # the shaft toward the thumb while the thumb covers the remaining gap.
        nearest = (offset[0] @ axis[0]).clamp(-.055, .055) * axis[0]
        error = nearest - .006 * outward[bridge] - offset[0]
        approach = error.expand_as(points).clone()
        approach[1:] *= -.48
        approach[1:, 2].clamp_(min=0)
        vectors = torch.cat((vectors, approach[..., None]), dim=-1)
    if clear_helpers:
        # Carry the shaft away from the strongest assisting finger as it
        # unloads. Both pinching digits move together during this translation.
        support = 2 + max(range(3), key=lambda i: loads[i + 2])
        lift = (.014 * -outward[support]).clone()
        lift[2] = lift[2].clamp_min(.006)
        vectors = torch.cat((vectors, lift.expand_as(points)[..., None]), dim=-1)
    if receiver_pivot:
        # After a verified reception the middle finger can become the new pivot.
        middle_tangent = sign * torch.linalg.cross(points.new_tensor([0., 0., 1.]).expand_as(points), points - points[2])
        horizontal = axis[0].clone()
        horizontal[2] = 0.
        horizontal = torch.nn.functional.normalize(horizontal, dim=0)
        flatten_rotation = torch.linalg.cross(axis[0], horizontal)
        flatten = torch.linalg.cross(flatten_rotation.expand_as(offset), offset)
        vectors = torch.cat((vectors, .35 * middle_tangent[..., None], .40 * flatten[..., None]), dim=-1)
    if carry_toward is not None:
        # Let every loaded skin point follow the same small translation.
        pos, _, _ = env._pen_state()
        displacement = carry_toward - pos[0]
        displacement = displacement * (.01 / displacement.norm().clamp_min(.01))
        vectors = torch.cat((vectors, displacement.expand_as(points)[..., None]), dim=-1)
    damping = torch.eye(3, device=env.device) * .008 ** 2
    dq = jac.transpose(1, 2) @ torch.linalg.solve(jac @ jac.transpose(1, 2) + damping, vectors)
    return dq.clamp(-.45, .45).cpu().numpy()


def thumb_drive_proposals(start, q, mean, basis, lo, hi):
    """Roll or pivot, with several rates of unloading after receiver confirmation."""
    plans = []
    for tangent in (1, 2):
        for speed in (.5, 1.5, 3.):
            for clearing in (.6, 1.6):
                plan = mean.clone()
                # Use measured index position to remove its old servo preload.
                index = q[5:9] + clearing * basis[1, 5:9, 0]
                plan[:, 5:9] = index
                for finger, joints in ((0, slice(0, 5)), (2, slice(9, 13))):
                    motion = speed * basis[finger, joints, tangent]
                    preload = -.25 * basis[finger, joints, 0]
                    ramp = torch.arange(1, len(plan) + 1, device=plan.device)[:, None]
                    plan[:, joints] = start[joints] + preload + (ramp * motion).clamp(-.65, .65)
                plans.append(plan.clamp(lo, hi))
    return torch.stack(plans)


def thumb_middle_opposed(vectors, axis):
    """The thumb/middle slice of pair_evidence, without evaluating unrelated pairs."""
    radial = vectors - (vectors * axis[:, None]).sum(-1, keepdim=True) * axis[:, None]
    thumb, middle = radial.unbind(1)
    sizes = radial.norm(dim=-1)
    return (sizes > .01).all(-1) & ((thumb * middle).sum(-1) < -.25 * sizes.prod(-1))


THUMB_INDEX = PAIRS.index((0, 1))


def thumb_preparation_plans(samples, start, approach, lo, hi):
    """Keep the sampled supporting fingers' stroke and vary only the thumb reach."""
    plans = samples.clone()
    ramp = torch.arange(1, samples.shape[1] + 1, device=start.device)
    # The first knot spans 0.2 s. Spread three approach amplitudes among the
    # supporting strokes already proposed by the sampler.
    scale = start.new_tensor([.45, 1., 1.65])[torch.arange(len(samples), device=start.device) % 3]
    plans[:, :, :5] = (start[:5] + scale[:, None, None] * ramp[None, :, None] * approach[:5]).clamp(lo[:5], hi[:5])
    return plans


def thumb_shaft_distance(offset, axis, half_length):
    """Thumb fingertip frame to the closest point on the capsule's center segment."""
    along = (offset * axis).sum(-1).clamp(-half_length, half_length)
    return (offset - along[:, None] * axis).norm(dim=-1)


def thumb_preparation_score(gain, signed_advance, touching, opposing, supported, max_advance):
    """Credit approaching or touching the shaft during a supported, forward-moving execution prefix."""
    progress = signed_advance.clamp(0, max_advance)
    useful = supported & (progress > 0) & ((gain > 0) | touching)
    coupled = 300 * gain.clamp(0, .02) + 18 * progress + 3 * touching + 6 * opposing
    return torch.where(useful, coupled, 0) - 8 * ~supported


def thumb_index_plans(start, measured, mean, basis, receiving, lo, hi, independent=True):
    """Search coordinated reaches from the jam and tangential thumb/index strokes."""
    plans = []
    ramp = torch.arange(1, len(mean) + 1, device=mean.device)[:, None]
    for scale in (.35, .85, 1.6):
        for pivot in (1, 2):
            for follow in (0., .65, 1.25):
                plan = mean.clone()
                for digit, joints in enumerate((slice(0, 5), slice(5, 9), slice(9, 13))):
                    if receiving:
                        if digit == 2:
                            clearance = 2 * follow * ramp if independent else follow
                            plan[:, joints] = measured[joints] + clearance * basis[digit, joints, 0]
                        else:
                            motion = scale * basis[digit, joints, pivot]
                            plan[:, joints] = start[joints] - .15 * basis[digit, joints, 0] + ramp * motion
                    else:
                        motion = basis[digit, joints, 3] * (scale if digit == 0 else follow)
                        plan[:, joints] = start[joints] + ramp * motion
                        if pivot == 2:
                            plan[:, joints] += .25 * ramp * basis[digit, joints, 2]
                if receiving and independent:
                    for digit, joints in ((0, slice(0, 5)), (1, slice(5, 9))):
                        plan[:, joints] += follow * ramp * basis[digit, joints, 4]
                    for digit, joints in ((3, slice(13, 17)), (4, slice(17, 22))):
                        plan[:, joints] = measured[joints] + 2 * follow * ramp * basis[digit, joints, 0]
                plans.append(plan.clamp(lo, hi))
    candidates = torch.stack(plans)
    if not independent:
        return candidates
    # Include an unobstructed path before the thumb arrives. Otherwise the
    # transported shaft can land on the proximal ring segment and wedge there.
    clear_lane = candidates.clone()
    for joint in (13, 18):
        clear_lane[:, :, joint] = torch.maximum(lo[joint], start[joint] - .65 * ramp[:, 0])
    return torch.cat((candidates, clear_lane))


def thumb_index_feature(transfer, forces, offset, axis, delta, half_length, receiving=False, independent=True):
    """Reward bringing the shaft within reach, then turning under the named pinch."""
    projection = (offset * axis).sum(-1).clamp(-half_length, half_length)
    gap = (offset - projection[:, None] * axis).norm(dim=-1)
    index_loaded = forces[:, 1] > .01
    pinch = transfer['pinch'][:, THUMB_INDEX]
    if receiving and independent:
        other_load = forces[:, 2:].amax(-1)
        pair_only = pinch & (other_load <= .01)
        return (torch.where(pair_only, 185 * delta, 0) + 30 * torch.where(pinch, delta, 0)
                + 4 * pair_only - 3 * ~pinch - 1.5 * torch.log1p(other_load / .02)
                - 40 * (-delta).clamp_min(0))
    approach = torch.where(index_loaded, -95 * gap, -8.)
    if independent:
        approach -= 1.25 * torch.log1p(forces[:, 3:].amax(-1) / .02)
    return (approach
            + 2 * pinch + 105 * torch.where(pinch, delta, 0)
            - 25 * (-delta).clamp_min(0))

def middle_yield_plans(start, measured, mean, basis, lo, hi):
    """Slide the middle contact along the turning shaft and let it move radially out."""
    ramp = torch.arange(1, len(mean) + 1, device=mean.device)[:, None]
    plans = []
    middle = slice(9, 13)
    for tangential in (0., .65, 1.35):
        for clearance in (.15, .55, 1.2):
            for roll in (None, .55, 1.3):
                plan = mean.clone()
                # Start at the measured pose to unload actuator preload.
                follow = tangential * basis[2, middle, 2] + clearance * basis[2, middle, 0]
                plan[:, middle] = measured[middle] + (ramp * follow).clamp(-.50, .50)
                if roll is not None:
                    for digit, joints in ((0, slice(0, 5)), (1, slice(5, 9))):
                        motion = roll * basis[digit, joints, 2]
                        plan[:, joints] = start[joints] + (ramp * motion).clamp(-.70, .70)
                plans.append(plan.clamp(lo, hi))
    return torch.stack(plans)


def carry_pinch_plans(start, measured, mean, basis, lo, hi):
    """Transport the loaded pair toward its first grasp while rolling the shaft."""
    ramp = torch.arange(1, len(mean) + 1, device=start.device)[:, None]
    plans = []
    for carry in (.4, 1., 1.8):
        for roll in (.35, 1., 2.):
            for preload in (0., .22):
                plan = mean.clone()
                for digit, joints in enumerate((slice(0, 5), slice(5, 9), slice(9, 13))):
                    transport = carry * basis[digit, joints, -1]
                    tangent = roll * basis[digit, joints, 2]
                    outward = basis[digit, joints, 0]
                    radial = .55 if digit == 2 else -preload
                    motion = (transport + tangent + radial * outward).clamp(-.32, .32)
                    # Keep a portion of the actuator deflection that holds the pair.
                    anchor = measured[joints] if digit == 2 else torch.lerp(measured[joints], start[joints], .55)
                    plan[:, joints] = anchor + ramp * motion
                plans.append(plan.clamp(lo, hi))
    return torch.stack(plans)


def receiver_stroke_plans(start, measured, mean, basis, receiver, lo, hi, level=False, donor=None):
    """Turn the already opposed next pair while its former donor gradually unloads."""
    digits = PAIRS[receiver]
    if receiver == THUMB_RING or (receiver == THUMB_MIDDLE and donor == 3):
        # The four-finger basis centers column 1 on the shared skin contact:
        # ring on entry, thumb on the following handoff to the middle finger.
        # Column 2 lets that shared contact travel with the pen during the turn.
        pivot, flatten = 1, 4
        if receiver == THUMB_RING and donor != 2:
            raise ValueError("The middle/ring to thumb/ring stroke requires the outgoing middle finger")
    elif receiver in (INDEX_MIDDLE, THUMB_MIDDLE):
        pivot, flatten = 4, 5
        donor = 0 if receiver == INDEX_MIDDLE else 1
    else:
        raise ValueError("Unsupported receiver for a guided stroke")
    slices = (slice(0, 5), slice(5, 9), slice(9, 13), slice(13, 17))
    ramp = torch.arange(1, len(mean) + 1, device=start.device)[:, None]
    plans = []
    for tangent in (2, pivot):
        for speed in (.65, 1.5, 2.7):
            for release in (.20, .65, 1.3):
                plan = mean.clone()
                for digit in digits:
                    js = slices[digit]
                    anchor = torch.lerp(measured[js], start[js], .60)
                    motion = speed * basis[digit, js, tangent]
                    plan[:, js] = anchor - .12 * basis[digit, js, 0] + ramp * motion
                js = slices[donor]
                # Follow for part of the roll while moving off the shaft.
                motion = release * basis[donor, js, 0] + .35 * speed * basis[donor, js, tangent]
                plan[:, js] = measured[js] + ramp * motion
                plans.append(plan.clamp(lo, hi))
    if level:
        # A tilted shaft puts one finger above the other's reachable workspace.
        # Offer a coordinated leveling stroke while both contact points turn.
        for original in plans.copy():
            plan = original.clone()
            for digit in digits:
                js = slices[digit]
                plan[:, js] += ramp * basis[digit, js, flatten]
            plans.append(plan.clamp(lo, hi))
    return torch.stack(plans)


def bounded_receiver_steps(points, start, limit=.24):
    """Apply the same per-0.2 s joint slew limit to all candidate families."""
    previous = start.expand(len(points), -1)
    result = []
    for target in points.unbind(1):
        previous = previous + (target - previous).clamp(-limit, limit)
        result.append(previous)
    return torch.stack(result, dim=1)


class SupportedRoll:
    """Carry a supported pivot across planning blocks until another pinch takes over."""
    def __init__(self, count, device, dt=1 / 60):
        self.dt = dt
        self.members = torch.zeros(len(PAIRS), 5, device=device, dtype=torch.bool)
        for i, (left, right) in enumerate(PAIRS):
            self.members[i, left] = self.members[i, right] = True
        self.anchor = torch.zeros(count, 5, device=device, dtype=torch.bool)
        self.age = torch.zeros(count, device=device, dtype=torch.long)
        self.travel = torch.zeros(count, device=device)

    def export(self):
        return {"roll_" + key: getattr(self, key).cpu().numpy().copy() for key in ("anchor", "age", "travel")}

    def restore(self, state):
        for key in ("anchor", "age", "travel"):
            field = getattr(self, key)
            field.copy_(torch.as_tensor(state["roll_" + key], device=field.device).expand_as(field))
        return self

    def advance(self, pinch, previous, contact_throughout, delta, axis_z, max_step):
        # Require both contacts throughout the step before rearming the pivot.
        continuous_pairs = (contact_throughout[:, None] | ~self.members).all(-1)
        carried_pairs = pinch & previous & continuous_pairs
        carried = carried_pairs.any(-1)
        pair_digits = (carried_pairs[:, :, None] & self.members).any(1)
        self.anchor = torch.where(carried[:, None], pair_digits, self.anchor & contact_throughout)
        self.age = torch.where(carried, 0, self.age + 1)
        self.travel = torch.where(carried, 0., self.travel + delta.abs())
        rolling = (~carried & self.anchor.any(-1) & (self.age * self.dt <= .25)
                   & (self.travel <= math.radians(75)) & (delta.abs() <= 1.4 * max_step)
                   & (axis_z.abs() <= math.sin(math.radians(36))))
        return carried, rolling


def middle_yield_score(pinch, forces, delta, previous_pinch, max_step, supported=None, receiver=None):
    """Reward modest supported advances; distinguish a passing touch from a wedge."""
    carried = (pinch & previous_pinch).any(-1) if supported is None else supported
    forward = delta.clamp(0, max_step)
    middle_load = (forces[:, 2] - .4).clamp_min(0)
    if receiver is not None:
        # During a moving overlap the middle finger is an intended receiver.
        # Reapply the lower force allowance whenever that overlap stops moving.
        moving = pinch[:, receiver] & previous_pinch[:, receiver] & (delta > .15 * max_step)
        middle_load = torch.where(moving, (forces[:, 2] - 1.5).clamp_min(0), middle_load)
    squeezing = middle_load + .3 * (forces[:, 1] - 3).clamp_min(0)
    return (140 * forward * carried - 125 * (-delta).clamp_min(0)
            - 180 * (delta - 1.75 * max_step).clamp_min(0)
            - 2.0 * torch.where(pinch[:, THUMB_INDEX], squeezing, 0)
            - 2.5 * ~carried - 2 * (forces.amax(-1) <= .01))


def next_stroke_plans(start, history, heading, knots, lo, hi):
    """Seed the next turn with joint motions actually executed on the first turn."""
    # History samples are actual commands at 0.1 s boundaries. Each new knot
    # covers 0.2 s, and every seed is evaluated in the current physical state.
    window = 2 * knots
    paths = []
    for i in range(len(history) - window):
        angle, q = history[i]
        advance = history[i + window][0] - angle
        if advance <= math.radians(20):
            continue
        distance = abs(math.remainder(heading - angle, math.tau))
        paths.append((distance, i))
    proposals = []
    for _, i in sorted(paths)[:6]:
        reference = torch.stack([history[i + 2 * (k + 1)][1] for k in range(knots)])
        relative = start + reference - history[i][1]
        for blend in (.2, .55):
            proposals.append(torch.lerp(relative, reference, blend).clamp(lo, hi))
    return torch.stack(proposals) if proposals else start.new_empty((0, knots, len(start)))
