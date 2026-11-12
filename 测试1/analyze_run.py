"""Read-only diagnostics for a completed baseline; writes derived analysis.json."""
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pen/sim"))
from spec import FINGERS, HAND_USD, JOINTS

run = Path(sys.argv[1]).resolve()
z = np.load(run / "trajectory.npz")
report = json.loads((run / "report.json").read_text())
dt = 1 / float(z["fps"])
t = np.arange(len(z["q"])) * dt
heading = np.unwrap(np.arctan2(z["pen_axis"][:, 1], z["pen_axis"][:, 0]))
turns = report["sign"] * (heading - heading[0]) / (2 * np.pi)
tilt = np.degrees(np.arcsin(np.clip(np.abs(z["pen_axis"][:, 2]), 0, 1)))
contacts = z["finger_force"] > 0.01
window = round(2 / dt)
rates = (turns[window:] - turns[:-window]) / (window * dt)
bad = np.flatnonzero(rates < report["min_required_window_rps"])

limits = {}
for name, body in re.findall(r'over "(right_[^"]+)"\s*\{([^}]+)\}', HAND_USD.read_text()):
    lower = re.search(r'float physics:lowerLimit = ([-\d.eE+]+)', body)
    upper = re.search(r'float physics:upperLimit = ([-\d.eE+]+)', body)
    if lower and upper:
        limits[name] = np.radians([float(lower[1]), float(upper[1])])
assert all(j in limits for j in JOINTS)
lim = np.array([limits[j] for j in JOINTS])
margin = np.minimum(z["q"] - lim[:, 0], lim[:, 1] - z["q"])
violation = np.maximum(-margin, 0)

def first_time(mask):
    ids = np.flatnonzero(mask)
    return float(t[ids[0]]) if len(ids) else None

def snapshot(k):
    j = int(margin[k].argmin())
    return dict(time_s=float(t[k]), net_turns=float(turns[k]), tilt_deg=float(tilt[k]),
                pen_position_m=z["pen_pos"][k].tolist(),
                contact_fingers=[f for f, on in zip(FINGERS, contacts[k]) if on],
                forces_N=z["finger_force"][k].tolist(),
                closest_limit_joint=JOINTS[j], closest_limit_margin_rad=float(margin[k, j]))

errors = json.loads((run / "prediction_errors.json").read_text())
error_blocks = []
for second in range(int(np.ceil(t[-1]))):
    subset = [e for e in errors if second <= e["request"] * 0.1 < second + 1]
    if subset:
        error_blocks.append(dict(start_s=second, end_s=second + 1,
            mean={k: float(np.mean([e[k] for e in subset])) for k in subset[0] if k != "request"}))

peak_step, peak_joint = np.unravel_index(int(violation.argmax()), violation.shape)
data = dict(
    frames=len(t), duration_s=float(t[-1]),
    recomputed_net_turns=float(turns[-1]),
    first_failing_window_s=[float(bad[0] * dt), float((bad[0] + window) * dt)] if len(bad) else None,
    first_failing_window_rps=float(rates[bad[0]]) if len(bad) else None,
    min_window_s=[float(rates.argmin() * dt), float((rates.argmin() + window) * dt)] if len(rates) else None,
    min_window_rps=float(rates.min()) if len(rates) else None,
    first_tilt_ge_45_s=first_time(tilt >= 45),
    max_tilt_time_s=float(t[tilt.argmax()]),
    first_penetration_gt_2mm_s=first_time(z["physx_penetration"] > 0.002),
    first_joint_violation_gt_005rad_s=first_time(violation.max(axis=1) > 0.05),
    max_joint_violation=dict(time_s=float(t[peak_step]), joint=JOINTS[peak_joint], radians=float(violation.max())),
    first_no_finger_contact_s=first_time(~contacts.any(axis=1)),
    no_finger_contact_frames=int((~contacts.any(axis=1)).sum()),
    contact_fraction={f: float(contacts[:, i].mean()) for i, f in enumerate(FINGERS)},
    snapshots=[snapshot(k) for k in sorted(set(list(range(0, len(t), 30)) + [len(t) - 1]))],
    prediction_error_by_second=error_blocks,
)
(run / "analysis.json").write_text(json.dumps(data, indent=2) + "\n")
print(json.dumps(data, indent=2))
