"""Search a FingerPass start grasp: pen woven over index/ring and under the middle finger, thumb out.

Standard FingerPass (pen-spinning notation 1=index, 2=middle, 3=ring, 4=pinky) starts with the pen's
midpoint clamped between index and middle. Palm-up here, so "under the middle finger" means the pen
touches the middle finger's dorsal side while resting on the palmar side of its neighbours.

usage (from pen/): $ISAAC_PY sim/find_gap_grasp.py --out ../runs/gap-grasp --envs 512 [--probe]
"""
import argparse
import json
import math
import sys
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--out", type=Path, required=True)
p.add_argument("--envs", type=int, default=512)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--probe", action="store_true", help="Only print link positions for a reference posture")
p.add_argument("--pure12", action="store_true",
               help="True 12 slot: only index (below) and middle (above) touch; ring and pinky stay above the pen")
p.add_argument("--hold-s", type=float, default=1.5)
from isaaclab.app import AppLauncher
AppLauncher.add_app_launcher_args(p)
a = p.parse_args()
a.headless = True
app = AppLauncher(a).app
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pen_env import PenSpinCfg, PenSpinEnv
from spec import JOINTS, PEN, SIM_DT

torch.manual_seed(a.seed)
cfg = PenSpinCfg()
cfg.scene.num_envs = a.envs
cfg.sim.device = a.device
cfg.mass_range = (1.0, 1.0)
cfg.friction_range = (1.0, 1.0)
env = PenSpinEnv(cfg)
dev, n = env.device, env.num_envs
ids = torch.arange(n, device=dev)
J = {name.replace("right_", ""): i for i, name in enumerate(JOINTS)}
names = env.robot.body_names
a.out.mkdir(parents=True, exist_ok=True)


def body(name):
    return env.robot.data.body_pos_w[:, names.index(f"right_{name}")] - env.scene.env_origins


def step(k):
    for _ in range(k):
        env.scene.write_data_to_sim()
        env.sim.step(render=False)
        env.scene.update(dt=SIM_DT)


def posture(base, lift, curl, ring_drop, pinky_drop):
    """Index and ring level at `base` flexion (below the pen); middle raised by `lift` (above it)."""
    q = torch.zeros(n, 22, device=dev)
    for finger, fe in (("index", base), ("middle", base + lift), ("ring", base - ring_drop), ("pinky", base - pinky_drop)):
        q[:, J[f"{finger}_MCP_FE"]] = fe
        q[:, J[f"{finger}_PIP"]] = curl
        q[:, J[f"{finger}_DIP"]] = 0.5 * curl
    # Thumb stays extended and away from the pen for the whole trick.
    q[:, J["thumb_CMC_FE"]] = 0.0
    q[:, J["thumb_MCP_FE"]] = 0.0
    return q.clamp(env.q_lo, env.q_hi)


far = torch.tensor([0.0, 0.4, 0.3], device=dev).expand(n, 3)
flat = torch.tensor([math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)], device=dev).expand(n, 4)  # pen axis along world y

if a.probe:
    q = posture(torch.full((n,), 0.3, device=dev), torch.full((n,), 0.5, device=dev),
                torch.full((n,), 0.2, device=dev), torch.zeros(n, device=dev), torch.full((n,), 0.3, device=dev))
    env._write_state(ids, q, q, far, flat)
    step(4)
    out = {"bodies": names}
    for name in names:
        if any(f in name for f in ("index", "middle", "ring", "pinky", "thumb", "hand")):
            out[name] = [round(v, 4) for v in (env.robot.data.body_pos_w[0, names.index(name)] - env.scene.env_origins[0]).tolist()]
    _, _, axis = env._pen_state()
    out["pen_axis_for_flat_quat"] = axis[0].tolist()
    out["q_lo"], out["q_hi"] = env.q_lo.tolist(), env.q_hi.tolist()
    (a.out / "probe.json").write_text(json.dumps(out, indent=1))
    print("[probe] written", flush=True)
    app.close()
    raise SystemExit(0)

u = torch.rand(n, 8, device=dev)
base = 0.15 + 0.55 * u[:, 0]
lift = 0.25 + 0.55 * u[:, 1]
curl = 0.05 + 0.55 * u[:, 2]
ring_drop = 0.10 * u[:, 3]
pinky_drop = 0.2 + 0.3 * u[:, 4]
along = 0.25 + 0.6 * u[:, 5]          # contact location along index PP->DP span
height = 0.004 + 0.016 * u[:, 6]      # pen centre above the index/ring link line
squeeze = 0.05 + 0.30 * u[:, 7]       # index pushes up and middle pushes down by this target offset
offset = -0.012 + 0.020 * torch.rand(n, device=dev)   # pen midpoint relative to the index finger, + toward the middle
if a.pure12:
    ring_drop = -(lift + 0.10 + 0.35 * u[:, 3])
    pinky_drop = -(lift + 0.10 + 0.35 * u[:, 4])
q = posture(base, lift, curl, ring_drop, pinky_drop)
env._write_state(ids, q, q, far, flat)
step(4)
index_line = body("index_MP") + along[:, None] * (body("index_DP") - body("index_MP"))
ring_line = body("ring_MP") + along[:, None] * (body("ring_DP") - body("ring_MP"))
middle_line = body("middle_MP") + along[:, None] * (body("middle_DP") - body("middle_MP"))
centre = 0.5 * (index_line + ring_line)
centre[:, 1] = middle_line[:, 1]      # pen midpoint sits at the middle finger: half the pen on each side
centre[:, 2] += height
direction = index_line - ring_line
yaw = torch.atan2(direction[:, 1], direction[:, 0])
quat = torch.stack([torch.cos(yaw / 2), torch.zeros_like(yaw), torch.zeros_like(yaw), torch.sin(yaw / 2)], -1)
target = q.clone()
target[:, J["index_MCP_FE"]] += squeeze
target[:, J["ring_MCP_FE"]] += 0.5 * squeeze
target[:, J["middle_MCP_FE"]] -= squeeze
if a.pure12:
    centre = index_line.clone()
    centre[:, 1] += offset
    centre[:, 2] += height
    direction = middle_line - index_line
    yaw = torch.atan2(direction[:, 1], direction[:, 0])
    quat = torch.stack([torch.cos(yaw / 2), torch.zeros_like(yaw), torch.zeros_like(yaw), torch.sin(yaw / 2)], -1)
    target = q.clone()
    target[:, J["index_MCP_FE"]] += squeeze
    target[:, J["middle_MCP_FE"]] -= squeeze
target = target.clamp(env.q_lo, env.q_hi)
env._write_state(ids, q, target, centre, quat)
peak = torch.zeros(n, device=dev)
late_peak = torch.zeros(n, device=dev)
total = int(a.hold_s / SIM_DT)
for k in range(total):
    step(1)
    depth = env.physx_penetration()
    peak = torch.maximum(peak, depth)
    if k == total - 120:
        earlier = env._pen_state()[0].clone()
    if k >= total - 120:
        late_peak = torch.maximum(late_peak, depth)
late_move = (env._pen_state()[0] - earlier).norm(dim=-1)  # pen-centre travel over the last 0.5 s
pos, pen_quat, axis = env._pen_state()
per, palm = env._finger_forces()
speed = env.pen.data.root_lin_vel_w.norm(dim=-1)
spin = env.pen.data.root_ang_vel_w.norm(dim=-1)
tilt = torch.rad2deg(torch.asin(axis[:, 2].abs().clamp(max=1)))
drift = (pos - centre).norm(dim=-1)
checks = {
    "held": (drift < 0.012) & (pos[:, 2] > centre[:, 2] - 0.010),
    "still": late_move < 0.001,
    "index": per[:, 1] > 0.02,
    "middle": per[:, 2] > 0.02,
    "no_thumb": per[:, 0] < 0.01,
    "no_palm": palm < 0.01,
    "penetration": late_peak < 0.0015,
    "level": tilt < 25,
}
if a.pure12:
    checks["no_ring"] = per[:, 3] < 0.01
    checks["no_pinky"] = per[:, 4] < 0.01
np.savez(a.out / "metrics.npz", speed=speed.cpu().numpy(), spin=spin.cpu().numpy(), peak=peak.cpu().numpy(),
         late_peak=late_peak.cpu().numpy(), drift=drift.cpu().numpy(), tilt=tilt.cpu().numpy(), force=per.cpu().numpy(),
         params=torch.stack([base, lift, curl, ring_drop, pinky_drop, along, height, squeeze], 1).cpu().numpy(),
         late_move=late_move.cpu().numpy())
valid = torch.stack(list(checks.values())).all(0)
print("[gap-grasp]", {k: round(v.float().mean().item(), 3) for k, v in checks.items()}, "valid", int(valid.sum()), flush=True)
# Prefer a light, centred clamp that needs no ring/pinky help.
cost = (per[:, 1] - 0.6).abs() + (per[:, 2] - 0.6).abs() + per[:, 3] + per[:, 4] + 50 * drift + 0.02 * tilt
if a.pure12:
    # Prefer the pen midpoint as close to the index/middle gap as the two-finger balance allows.
    cost = (per[:, 1] - 0.6).abs() + (per[:, 2] - 0.6).abs() + 50 * drift + 0.02 * tilt - 100 * (pos[:, 1] - index_line[:, 1])
cost = torch.where(valid, cost, torch.full_like(cost, 1e9))
order = cost.argsort()[:10]
results = []
for i in order.tolist():
    results.append(dict(valid=bool(valid[i]), cost=float(cost[i]), q=env._q()[i].tolist(), targets=target[i].tolist(),
                        pen_pos=pos[i].tolist(), pen_quat=pen_quat[i].tolist(), finger_force=per[i].tolist(),
                        tilt_deg=float(tilt[i]), penetration_m=float(peak[i]),
                        params=dict(base=float(base[i]), lift=float(lift[i]), curl=float(curl[i]),
                                    along=float(along[i]), height=float(height[i]), squeeze=float(squeeze[i]),
                                    midpoint_from_index_mm=float((pos[i, 1] - index_line[i, 1]) * 1000))))
(a.out / "candidates.json").write_text(json.dumps(dict(
    checks={k: float(v.float().mean()) for k, v in checks.items()}, valid=int(valid.sum()), top=results), indent=1))
print("[gap-grasp] best", json.dumps(results[0])[:600], flush=True)
app.close()
