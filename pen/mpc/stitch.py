"""Stitch FingerPass rounds pass by pass with the iCEM planner.

Each attempt replays the accepted joint commands in live physics (state checked block by block, no resets),
then searches the next pass with a new planner seed. A candidate that completes the pass is checked against
the FingerPass definition (fingerpass_check.py); the cleanest and fastest one is accepted and becomes the
prefix of the next search.

usage (from the repository root, after `source env.sh`):
    $ISAAC_PY pen/mpc/stitch.py START_RUN START_PASSES TARGET_PASSES
START_RUN is `none` (start from the grasp) or a finished run directory whose first START_PASSES passes are kept.

environment: OUT_DIR (default runs/stitch), TAG, SEED_BASE, SEARCH_S, MIN_ROUNDS, MAX_ROUNDS, PARALLEL (keep 1:
two planners on one GPU are ~3x slower each), START_BLOCKS, EXTRA (extra planner options), FP_TURN_MIN/MAX.
"""
import json
import math
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(os.environ.get("OUT_DIR", ROOT / "runs/stitch")).resolve()
HERE.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "pen/mpc"))
from fingerpass_check import check  # noqa: E402
BASE = ["--fast-runtime", "--thumb-noise-scale", "0", "--pen-speed-weight", "20", "--path-drift-weight", "200",
        "--population", "1024", "--generations", "3", "--fingerpass-weight", "60", "--posture-weight", "20",
        "--centre-x-weight", "1000", "--pen-sag-weight", "2000", "--no-record-video",
        *os.environ.get("EXTRA", "").split()]
SEARCH_S = float(os.environ.get("SEARCH_S", 4.0))
PARALLEL = int(os.environ.get("PARALLEL", 1))
MAX_ROUNDS = int(os.environ.get("MAX_ROUNDS", 8))
MIN_ROUNDS = int(os.environ.get("MIN_ROUNDS", 1))   # >1: keep sampling seeds and keep the fastest pass
TAG = os.environ.get("TAG", "")


def report(run):
    path = Path(run) / "report.json"
    return json.loads(path.read_text()) if path.exists() else None


def main(start_run, start_passes, target_passes):
    env = dict(os.environ, PEN_GRASP=str(ROOT / "pen/sim/grasp_slot12.json"))
    prefix = None if start_run == "none" else Path(start_run).resolve()
    done = [] if prefix is None else report(prefix)["fingerpass_passes"][:start_passes]
    log = [dict(run=str(prefix), passes=done)]
    print("START", prefix, [(round(p["time_s"], 2), p["slot"]) for p in done], flush=True)
    seed = int(os.environ.get("SEED_BASE", 300))
    while len(done) < target_passes:
        # Replay the 0.1 s blocks requested strictly before the confirmation; the search continues from there.
        blocks = math.ceil(done[-1]["time_s"] * 10) if done else int(os.environ.get("START_BLOCKS", 0))
        best = None
        for round_index in range(MAX_ROUNDS):
            jobs = []
            for _ in range(int((HERE / 'parallel.txt').read_text()) if (HERE / 'parallel.txt').exists() else PARALLEL):
                seed += 1
                out = HERE / f"{TAG}seg{len(done) + 1}-seed{seed}"
                cmd = ["./run.sh", "continuous", str(out), "0", *BASE, "--seed", str(seed),
                       "--seconds", f"{blocks / 10 + SEARCH_S:.1f}"]
                if blocks:
                    cmd += ["--thumb-return-prefix", str(prefix), str(blocks)]
                stream = open(str(out) + ".log", "w")
                jobs.append((out, seed, subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)))
            for out, used, job in jobs:
                job.wait()
                # Never leave a simulation process behind, whatever way the run ended.
                subprocess.run(f"pkill -9 -f -- '--out {out} '", shell=True)
                r = report(out)
                got = None if r is None else r["fingerpass_passes"]
                ok = got is not None and len(got) > len(done)
                # A drop after the confirmed pass does not matter: only the commands up to the pass are kept.
                row = check(out)["passes"][len(done)] if ok else None
                cost = None if row is None else 10 * len(row["fails"]) + row["duration_s"]
                print(json.dumps(dict(segment=len(done) + 1, seed=used, blocks=blocks, ok=ok, cost=cost, check=row)), flush=True)
                if ok and (best is None or cost < best[2]):
                    best = (out, got, cost)
            # Stop sampling once a pass that meets the FingerPass definition exists (after MIN_ROUNDS).
            if best is not None and round_index + 1 >= MIN_ROUNDS and best[2] < 10:
                break
        if best is None:
            print("no seed completed the next pass", flush=True)
            return
        prefix, done = best[0], best[1][:len(done) + 1]
        log.append(dict(run=str(prefix), passes=done, rounds=round_index + 1))
        (HERE / f"{TAG}stitch_log.json").write_text(json.dumps(log, indent=1))
        print("ACCEPTED", "CLEAN" if best[2] < 10 else "DIRTY", json.dumps(done[-1]), str(prefix), flush=True)
    print("FULL", json.dumps(done), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
