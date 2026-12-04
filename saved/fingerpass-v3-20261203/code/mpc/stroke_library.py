"""Use contact-supported strokes from previous physical runs as optional MPC proposals."""
import argparse
from pathlib import Path

import numpy as np
import torch

from handover_tools import PAIRS


def collect_strokes(root, output, sign=1):
    # Request spacing is 0.1 s. Two requests form one planner knot.
    rows = []
    seen = set()
    for path in sorted(Path(root).rglob("trajectory.npz")):
        if not (path.parent / "request-0000.npz").is_file():
            continue
        with np.load(path) as log:
            if not {"finger_force", "q", "pen_axis", "fps"} <= set(log.files):
                continue
            if not np.isclose(float(log["fps"]), 60) or log["q"].shape[1] != 22:
                continue
            force = log["finger_force"]
            axis = log["pen_axis"]
            angle = sign * np.degrees(np.unwrap(np.arctan2(axis[:, 1], axis[:, 0])))
        for block in range((len(axis) - 1) // 6 - 8 + 1):
            frame = block * 6
            # Select the first 0.4 seconds of each archived movement. Include
            # only intervals with consistent contact and modest frame speed.
            good = slice(frame, frame + 25)
            delta = np.diff(angle[good])
            if (delta.sum() < 8 or delta.min() < -2 or delta.max() > 10
                    or not (force[good].max(1) > .01).all()
                    or np.abs(axis[good, 2]).max() > .7):
                continue
            names = [path.parent / f"request-{block+j:04d}.npz" for j in (0, 2, 4, 6, 8)]
            if not all(p.is_file() for p in names):
                continue
            with np.load(names[0]) as initial:
                q = initial["q"]
                pos = initial["pen"][:3]
                initial_command = initial["targets"]
            commands = []
            for p in names[1:]:
                with np.load(p) as future:
                    commands.append(future["targets"])
            # If latter half no longer has smooth positive joint-driven motion,
            # hold the last good command instead of importing a later flick.
            tail = slice(frame + 24, frame + 49)
            later = np.diff(angle[tail])
            if (not (force[tail].max(1) > .01).all() or later.min() < -2
                    or later.max() > 10 or later.sum() < 0):
                commands[2:] = [commands[1], commands[1]]
            offsets = np.asarray(commands) - initial_command
            # Two controllers can branch from one pose and discover different
            # valid strokes. Eliminate only duplicate states with duplicate moves.
            key = np.round(np.r_[q, pos, axis[frame], offsets.ravel()], 4).tobytes()
            if key in seen:
                continue
            seen.add(key)
            rows.append((q, pos, axis[frame], force[frame] > .01,
                         offsets,
                         str(path.parent.relative_to(root)), block))
    if not rows:
        raise ValueError(f"No qualifying physical strokes under {root}")
    q, pos, axis, loaded, offsets, source, block = map(np.asarray, zip(*rows))
    np.savez_compressed(output, q=q, pos=pos, axis=axis, loaded=loaded,
                        offsets=offsets, sign=sign, source=source, block=block)
    return len(q)


class StrokeLibrary:
    def __init__(self, path, device, sign):
        with np.load(path) as data:
            archive_sign = int(data["sign"])
            if sign not in (-1, 1) or archive_sign != sign:
                raise ValueError(f"Stroke archive direction {archive_sign} differs from planner direction {sign}")
            for name in ("q", "pos", "axis", "loaded", "offsets"):
                setattr(self, name, torch.as_tensor(data[name], device=device))
            self.source = data["source"]

    @classmethod
    def load(cls, path, device, sign):
        return cls(path, device, sign)

    def plans(self, state, start, mean, lo, hi):
        """Transfer retrieved strokes to current commands and bound each joint increment."""
        pen = torch.as_tensor(state["pen"], device=start.device)
        q = torch.as_tensor(state["q"], device=start.device)
        w, x, y, z = pen[3:7]
        axis = torch.stack((1 - 2*(y*y + z*z), 2*(w*z + x*y), 2*(x*z - w*y)))
        # The two ends are geometrically equivalent, including across half turns.
        distance = (1 - (self.axis @ axis).abs()).clamp_min(0) * 3
        distance += ((self.pos - pen[:3]) / .025).square().mean(-1)
        distance += ((self.q - q) / .45).square().mean(-1)
        ticks = np.asarray(state.get("handover_pair_ticks", np.zeros((1, len(PAIRS))))).ravel()
        active = np.zeros(5, bool)
        for i in np.flatnonzero(ticks > 0):
            active[list(PAIRS[i])] = True
        if active.any():
            # A thumb-index pair gets preference for past strokes that started
            # with both those fingers loaded, while allowing an extra support.
            observed = torch.as_tensor(active, device=start.device)
            distance += (self.loaded != observed).float().sum(-1) * .25
        # A single sequence contributes overlapping examples. Keep its closest
        # match, then expose the planner to movements from nearby distinct runs.
        ranked = distance.argsort().tolist()
        chosen = ranked[:min(4, len(ranked))]
        sources = {self.source[i] for i in chosen}
        for i in ranked[len(chosen):]:
            if self.source[i] not in sources:
                chosen.append(i)
                sources.add(self.source[i])
                if len(chosen) == 8:
                    break
        ids = chosen + [i for i in ranked if i not in chosen][:8 - len(chosen)]
        offsets = self.offsets[ids]
        if len(mean) > offsets.shape[1]:
            last = offsets[:, -1:, :].expand(-1, len(mean) - offsets.shape[1], -1)
            offsets = torch.cat((offsets, last), dim=1)
        offsets = offsets[:, :len(mean)]
        # Each variant both limits the step and releases some fingertip servo
        # preload. Distances and poses come from data; the pen is never actuated.
        scales = (.60, 1.)
        results = []
        for scale in scales:
            desired = start + scale * offsets
            desired[:, :, :9] += .35 * (q[:9] - start[:9])
            previous = start.expand(len(ids), -1)
            knots = []
            for target in desired.unbind(1):
                previous = (previous + (target - previous).clamp(-.20, .20)).clamp(lo, hi)
                knots.append(previous)
            results.append(torch.stack(knots, 1))
        return torch.cat(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sign", type=int, choices=(-1, 1), default=1)
    args = parser.parse_args()
    print(f"Collected {collect_strokes(args.runs, args.output, args.sign)} strokes")
