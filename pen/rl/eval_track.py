"""Run a trained tracking policy from phase 0 and judge it with the FingerPass definition checker.

usage (from pen/): $ISAAC_PY rl/eval_track.py --reference REF.npz --checkpoint model.pt --out DIR --envs 16 --seconds 30 [--record-video]
Writes DIR/envNN/{trajectory.npz,report.json} (checker format) and DIR/summary.json.
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--reference", type=Path, required=True)
p.add_argument("--checkpoint", type=Path)
p.add_argument("--out", type=Path, required=True)
p.add_argument("--envs", type=int, default=16)
p.add_argument("--seconds", type=float, default=30.0)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--record-video", action="store_true")
p.add_argument("--pass-turn-deg", type=float, default=150.0)
p.add_argument("--randomize", type=float, default=0.05, help="mass/friction range half-width")
from isaaclab.app import AppLauncher
AppLauncher.add_app_launcher_args(p)
a = p.parse_args()
a.headless = True
if a.record_video:
    a.enable_cameras = True
    a.envs = 1
HERE = Path(__file__).resolve().parent
os.environ.setdefault("PEN_GRASP", str(HERE.parent / "sim/grasp_slot12.json"))
os.environ["FP_REFERENCE"] = str(a.reference.resolve())
app = AppLauncher(a).app

import numpy as np
import torch
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from rsl_rl.runners import OnPolicyRunner

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "mpc"))
sys.path.insert(0, str(HERE.parent / "sim"))
from track_env import HALF_SHAFT, TrackCfg, TrackEnv
from fingerpass_tools import SlotTracker, finger_sides, slot_from_sides
from fingerpass_check import check
from spec import CONTROL_DT

torch.manual_seed(a.seed)
cfg = TrackCfg()
cfg.reference = str(a.reference.resolve())
cfg.scene.num_envs = a.envs
cfg.sim.device = a.device
cfg.seed = a.seed
cfg.start_at_zero = True
cfg.state_noise = 0.0
cfg.episode_length_s = 1e6
cfg.max_pos_error = 1e3
cfg.max_axis_error_deg = 1e3
cfg.max_along_error = 1e3
cfg.mass_range = (1 - a.randomize, 1 + a.randomize)
cfg.friction_range = (1 - a.randomize, 1 + a.randomize)
cfg.record_video = a.record_video
env = TrackEnv(cfg)
wrapped = RslRlVecEnvWrapper(env, clip_actions=1.0)
policy = None
if a.checkpoint:
    sys.argv = sys.argv[:1]
    import importlib.util
    spec_ = importlib.util.spec_from_file_location("agent_cfg_src", HERE / "agent_cfg.py")
    mod = importlib.util.module_from_spec(spec_); spec_.loader.exec_module(mod)
    runner = OnPolicyRunner(wrapped, mod.agent_cfg(1, a.seed, a.device).to_dict(), log_dir=None, device=a.device)
    runner.load(str(a.checkpoint))
    policy = runner.get_inference_policy(device=env.device)
names = env.robot.body_names
node_ids = torch.tensor([names.index(f"right_{f}_{part}") for f in ("index", "middle", "ring", "pinky")
                         for part in ("PP", "MP", "DP", "fingertip")], device=env.device)
obs = wrapped.get_observations()
# The very first start after creating the scene is unreliable (the pen can slip before the first contacts
# are reported); training always starts from later resets, so warm the simulation up and reset once more.
with torch.inference_mode():
    for _ in range(3):
        wrapped.step(torch.zeros(a.envs, 22, device=env.device))
    obs = wrapped.reset()
    obs = obs[0] if isinstance(obs, tuple) else obs
video = None
if a.record_video:
    from isaac_video import IsaacVideoRecorder
    a.out.mkdir(parents=True, exist_ok=True)
    video = IsaacVideoRecorder(env, a.out, a.seed, CONTROL_DT, env.centre.cpu().numpy())
log = {k: [] for k in ("pen_pos", "pen_axis", "finger_nodes", "finger_force", "physx_penetration", "q")}


def record():
    pos, _, axis = env._pen_state()
    per, _ = env._finger_forces()
    nodes = env.robot.data.body_pos_w[:, node_ids].unflatten(1, (4, 4)) - env.scene.env_origins[:, None, None]
    for k, v in (("pen_pos", pos), ("pen_axis", axis), ("finger_nodes", nodes), ("finger_force", per),
                 ("physx_penetration", env.physx_penetration()), ("q", env._q())):
        log[k].append(v.cpu().numpy().copy())
    if video is not None:
        video.capture()


record()
steps = int(a.seconds / CONTROL_DT)
with torch.inference_mode():
    for _ in range(steps):
        action = policy(obs) if policy is not None else torch.zeros(a.envs, 22, device=env.device)
        obs, _, _, _ = wrapped.step(action)
        record()
log = {k: np.stack(v) for k, v in log.items()}
a.out.mkdir(parents=True, exist_ok=True)
centre = env.centre.cpu().numpy()
summary = []
for e in range(a.envs):
    pos, axis = log["pen_pos"][:, e], log["pen_axis"][:, e]
    lost = (pos[:, 2] < centre[2] - 0.05) | (np.linalg.norm(pos[:, :2] - centre[:2], axis=1) > 0.10)
    end = int(np.argmax(lost)) if lost.any() else len(pos)
    tracker = SlotTracker(min_turn=math.radians(a.pass_turn_deg), carry=a.pass_turn_deg > 120)
    heading = np.arctan2(axis[:, 1], axis[:, 0])
    sides, _, _ = finger_sides(torch.tensor(log["finger_nodes"][:end, e]), torch.tensor(pos[:end]), torch.tensor(axis[:end]), HALF_SHAFT)
    slots = slot_from_sides(sides)
    for i in range(end):
        delta = 0.0 if i == 0 else (heading[i] - heading[i - 1] + math.pi) % (2 * math.pi) - math.pi
        tracker.update(sides[i], int(slots[i]), i * CONTROL_DT, tracker.direction * delta)
    d = a.out / f"env{e:02d}"
    d.mkdir(exist_ok=True)
    np.savez(d / "trajectory.npz", fps=60, **{k: v[:end, e] for k, v in log.items()})
    (d / "report.json").write_text(json.dumps(dict(sign=1, pass_turn_deg=a.pass_turn_deg, dropped=bool(lost.any()), drop_time_s=end * CONTROL_DT if lost.any() else None,
                                                   penetration_m=float(log["physx_penetration"][:end, e].max()),
                                                   fingerpass_passes=tracker.passes)))
    c = check(d)
    summary.append(dict(env=e, dropped=bool(lost.any()), survived_s=round(end * CONTROL_DT, 2), passes=len(tracker.passes),
                        rounds=c["completed_rounds"], clean_rounds=c["clean_rounds"], penetration_mm=c["penetration_mm"],
                        fails=sorted({f for r in c["passes"] for f in r["fails"]})))
    print("[eval]", json.dumps(summary[-1]), flush=True)
out = dict(seconds=a.seconds, envs=a.envs, checkpoint=str(a.checkpoint), reference=str(a.reference),
           mean_rounds=float(np.mean([s["rounds"] for s in summary])), min_rounds=min(s["rounds"] for s in summary),
           max_rounds=max(s["rounds"] for s in summary), drop_fraction=float(np.mean([s["dropped"] for s in summary])), per_env=summary)
if video is not None:
    out["video"] = video.close()
(a.out / "summary.json").write_text(json.dumps(out, indent=1))
print("[eval] rounds mean/min/max", out["mean_rounds"], out["min_rounds"], out["max_rounds"], "dropped", out["drop_fraction"], flush=True)
os._exit(0)
