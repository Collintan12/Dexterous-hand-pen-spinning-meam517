"""Cut one FingerPass round out of a stitched MPC run and store it as an RL tracking reference.

usage: $ISAAC_PY pen/rl/build_reference.py RUN OUT.npz --first-pass K [--lead 0.3]
The round is passes K+1..K+4 of RUN (K passes are skipped as lead-in); it starts `lead` seconds
after pass K is confirmed (or at 0 when K == 0) and ends the same offset after pass K+4.
"""
import argparse
import json
from pathlib import Path

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("run", type=Path)
p.add_argument("out", type=Path)
p.add_argument("--first-pass", type=int, default=0)
p.add_argument("--lead", type=float, default=0.0)
p.add_argument("--passes", type=int, default=4)
a = p.parse_args()

report = json.loads((a.run / "report.json").read_text())
passes = report["fingerpass_passes"]
traj = np.load(a.run / "trajectory.npz")
fps = 60
t0 = (report.get("tracker_reset_time_s", 0.0) + a.lead if report.get("tracker_reset_time_s", 0.0) > 0 else 0.0) if a.first_pass == 0 else passes[a.first_pass - 1]["time_s"] + a.lead
t1 = passes[a.first_pass + a.passes - 1]["time_s"] + a.lead
s0, s1 = 6 * int(round(t0 * 10)), 6 * int(round(t1 * 10))  # block boundaries
s1 = min(s1, 6 * ((len(traj["q"]) - 1) // 6))
blocks = range(s0 // 6, s1 // 6 + 1)
req = [np.load(a.run / f"request-{b:04d}.npz") for b in blocks if (a.run / f"request-{b:04d}.npz").exists()]
if len(req) < len(blocks):  # the last boundary may have no request: reuse the final targets
    req += [req[-1]] * (len(blocks) - len(req))
knots = np.stack([r["targets"] for r in req])
steps = np.arange(s1 - s0 + 1)
targets = np.stack([np.interp(steps / 6, np.arange(len(knots)), knots[:, j]) for j in range(22)], 1).astype(np.float32)
sl = slice(s0, s1 + 1)
q = traj["q"][sl].astype(np.float32)
qd = np.gradient(q, 1 / fps, axis=0).astype(np.float32)
out = dict(q=q, qd=qd, targets=targets, pen_pos=traj["pen_pos"][sl], pen_quat=traj["pen_quat"][sl], pen_axis=traj["pen_axis"][sl],
           pen_linvel=traj["pen_linvel"][sl], pen_angvel=traj["pen_angvel"][sl], ref_centre=req[0]["ref"],
           pass_steps=np.array([int(round(pp["time_s"] * fps)) - s0 for pp in passes[a.first_pass:a.first_pass + a.passes]]),
           source=str(a.run), first_step=s0)
np.savez(a.out, **out)
jump_q = np.abs(q[-1] - q[0]).max()
jump_pos = np.linalg.norm(out["pen_pos"][-1] - out["pen_pos"][0]) * 1000
jump_axis = np.degrees(np.arccos(np.clip((out["pen_axis"][-1] * out["pen_axis"][0]).sum(), -1, 1)))
print(f"[reference] steps {len(q)} ({len(q) / fps:.2f} s) from step {s0}; loop jump: joints {jump_q:.3f} rad, pen {jump_pos:.1f} mm, axis {jump_axis:.1f} deg; "
      f"pass steps {out['pass_steps'].tolist()}")
