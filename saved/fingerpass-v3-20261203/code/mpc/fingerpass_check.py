"""Check a recorded run against the FingerPass definition (see DEFINITION below).

usage: $ISAAC_PY pen/mpc/fingerpass_check.py RUN_DIR [RUN_DIR ...] [--json]
Reads RUN/trajectory.npz and RUN/report.json; prints one verdict per pass and per run.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fingerpass_tools import finger_sides, slot_from_sides  # noqa: E402

DEFINITION = """FingerPass (pen-spinning notation, 1=index 2=middle 3=ring 4=pinky; thumb not involved)
 D1 order     the pen visits the finger gaps 12 -> 23 -> 34 -> 23 -> 12 (one round), nothing skipped
 D2 half turn each pass turns the pen about half a revolution (120..270 deg) around the finger the two
              gaps share; outbound passes turn one way, return passes turn back the other way
 D3 flat      the pen stays roughly in the plane across the fingers (tilt <= 45 deg), it never stands up
 D4 pivot     the pen stays on the shared finger while it turns (shaft within 25 mm of it, i.e. at most ~1 cm of air) and that
              finger sits near the pen's middle (within 55 mm of the midpoint)
              the pen is carried, not thrown: at most 0.15 s per pass without any finger touching it
 D5 no thumb  the thumb does not touch the pen
 D6 fluent    a pass takes <= 2.5 s, with <= 1.0 s of standing still and <= 45 deg of turning back
 D7 clean     no drop, penetration <= 1.5 mm
 D8 closed    after a round the pen is back at its start heading (within 30 deg)"""

LIMITS = dict(turn_min=float(__import__('os').environ.get('FP_TURN_MIN', 120.0)), turn_max=float(__import__('os').environ.get('FP_TURN_MAX', 270.0)), tilt=45.0, pivot_gap=0.025, pivot_along=0.055, thumb_frames=2,
              duration=2.5, idle=1.0, free=0.15, reverse=45.0, penetration=0.0015, closed=30.0)
CYCLE = (2, 3, 2, 1)
HALF_SHAFT = 0.0865  # overwritten from spec when available
try:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sim"))
    from spec import PEN
    HALF_SHAFT = PEN["length"] / 2 - PEN["radius"]
except Exception:  # pragma: no cover
    pass


def check(run):
    run = Path(run)
    report = json.loads((run / "report.json").read_text())
    d = np.load(run / "trajectory.npz")
    fps = float(d["fps"]) if "fps" in d.files else 60.0
    axis, pos = d["pen_axis"], d["pen_pos"]
    n = len(axis)
    heading = np.unwrap(np.arctan2(axis[:, 1], axis[:, 0]))
    heading = np.degrees(heading - heading[0]) * report.get("sign", 1)
    tilt = np.degrees(np.arcsin(np.clip(np.abs(axis[:, 2]), 0, 1)))
    nodes = torch.tensor(d["finger_nodes"], dtype=torch.float32)
    sides, nearest, _ = finger_sides(nodes, torch.tensor(pos, dtype=torch.float32), torch.tensor(axis, dtype=torch.float32), HALF_SHAFT)
    slots = slot_from_sides(sides).numpy()
    nearest = nearest.numpy()
    # Along-pen coordinate of the point of each finger closest to the shaft.
    seg = nodes.numpy()
    along = np.zeros((n, 4))
    for f in range(4):
        pts = np.concatenate([seg[:, f, i, None] + np.linspace(0, 1, 7)[None, :, None] * (seg[:, f, i + 1, None] - seg[:, f, i, None])
                              for i in range(3)], 1)
        off = pts - pos[:, None]
        a = (off * axis[:, None]).sum(-1)
        r = np.linalg.norm(off - a[..., None] * axis[:, None], axis=-1)
        r = np.where(np.abs(a) < HALF_SHAFT, r, 1e3)
        along[:, f] = np.take_along_axis(a, r.argmin(1)[:, None], 1)[:, 0]
    thumb = d["finger_force"][:, 0] > 0.05
    force = d["finger_force"][:, 1:]
    free = force.max(1) < 0.05  # no finger touches the pen: it is in free flight
    rate = np.abs(np.gradient(heading)) * fps
    passes = report.get("fingerpass_passes", [])
    rows, current = [], 1
    start = min(n - 1, int(round(report.get("tracker_reset_time_s", 0.0) * fps)))
    first = start
    for k, p in enumerate(passes):
        end = min(n - 1, int(round(p["time_s"] * fps)))
        expected = CYCLE[k % 4]
        direction = 1.0 if expected > current else -1.0
        pivot = max(current, expected) - 1
        s = slice(start, end + 1)
        h = heading[s] * direction
        turn = h[-1] - h[0]
        reverse = float(np.max(np.maximum.accumulate(h) - h))
        gap = nearest[s, pivot]
        gap = gap[gap < 1e2]
        row = dict(n=k + 1, frm=f"{current}{current + 1}", to=f"{expected}{expected + 1}", t_end=round(p["time_s"], 2),
                   duration_s=round((end - start) / fps, 2), turn_deg=round(float(turn), 0), reverse_deg=round(reverse, 0),
                   max_tilt_deg=round(float(tilt[s].max()), 0), pivot_gap_mm=round(float(gap.max()) * 1000 if len(gap) else 999, 1),
                   pivot_off_mm=round(float(np.abs(along[s, pivot]).max()) * 1000, 0),
                   idle_s=round(float((rate[s] < 30).sum() / fps), 2), thumb_frames=int(thumb[s].sum()),
                   free_s=round(float(free[s].sum() / fps), 2), peak_force_n=round(float(force[s].max()), 1),
                   peak_rate_dps=round(float(rate[s].max()), 0))
        fails = []
        if p["slot"] != expected: fails.append("D1")
        if not LIMITS["turn_min"] <= turn <= LIMITS["turn_max"]: fails.append("D2")
        if row["max_tilt_deg"] > LIMITS["tilt"]: fails.append("D3")
        if row["pivot_gap_mm"] > LIMITS["pivot_gap"] * 1000 or row["pivot_off_mm"] > LIMITS["pivot_along"] * 1000: fails.append("D4")
        if row["free_s"] > LIMITS["free"]: fails.append("D4")
        if row["thumb_frames"] > LIMITS["thumb_frames"]: fails.append("D5")
        if row["duration_s"] > LIMITS["duration"] or row["idle_s"] > LIMITS["idle"] or reverse > LIMITS["reverse"]: fails.append("D6")
        row["fails"] = fails
        rows.append(row)
        start, current = end, expected
    rounds = []
    for r in range(len(passes) // 4):
        end = min(n - 1, int(round(passes[4 * r + 3]["time_s"] * fps)))
        begin = first if r == 0 else min(n - 1, int(round(passes[4 * r - 1]["time_s"] * fps)))
        closure = abs(heading[end] - heading[begin])
        chunk = rows[4 * r:4 * r + 4]
        fails = sorted({f for row in chunk for f in row["fails"]} | ({"D8"} if closure > LIMITS["closed"] else set()))
        rounds.append(dict(round=r + 1, t_end=chunk[-1]["t_end"], closure_deg=round(float(closure), 0), fails=fails))
    overall = []
    if report.get("dropped"): overall.append("D7-drop")
    if report.get("penetration_m", 0) > LIMITS["penetration"]: overall.append("D7-penetration")
    clean_rounds = 0
    for r in rounds:
        if r["fails"]: break
        clean_rounds += 1
    return dict(run=str(run), duration_s=round(n / fps, 2), dropped=bool(report.get("dropped")),
                penetration_mm=round(report.get("penetration_m", 0) * 1000, 2), passes=rows, rounds=rounds,
                overall_fails=overall, completed_rounds=len(passes) // 4, clean_rounds=clean_rounds,
                slot_timeline="".join("x" if s < 0 else str(s) for s in slots[::6]))


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if "--definition" in sys.argv:
        print(DEFINITION)
    for run in args:
        out = check(run)
        if "--json" in sys.argv:
            print(json.dumps(out))
            continue
        print(f"== {out['run']}  {out['duration_s']} s  dropped={out['dropped']}  penetration={out['penetration_mm']} mm  {out['overall_fails']}")
        for r in out["passes"]:
            print("  pass {n} {frm}->{to} @{t_end:5.2f}s dur {duration_s:4.2f}s turn {turn_deg:5.0f} back {reverse_deg:3.0f} tilt {max_tilt_deg:3.0f} "
                  "pivot gap {pivot_gap_mm:5.1f}mm off {pivot_off_mm:3.0f}mm idle {idle_s:4.2f}s free {free_s:4.2f}s Fmax {peak_force_n:4.1f}N thumb {thumb_frames}  {verdict}".format(
                      verdict="OK" if not r["fails"] else "FAIL " + ",".join(r["fails"]), **r))
        for r in out["rounds"]:
            print(f"  round {r['round']} ends {r['t_end']} s, heading closure {r['closure_deg']} deg: {'OK' if not r['fails'] else 'FAIL ' + ','.join(r['fails'])}")
        print(f"  completed rounds {out['completed_rounds']}, clean rounds {out['clean_rounds']}; slots/0.1s {out['slot_timeline']}")
