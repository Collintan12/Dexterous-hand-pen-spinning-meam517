"""Benchmark planner latency on recorded states; not a control-success experiment.

Runs sequential GPU jobs and records utilization, power, memory, and timings.
Uses the current Python interpreter (Isaac environment). No physics is disabled.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

p = argparse.ArgumentParser()
p.add_argument("--source-run", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
p.add_argument("--population", type=int, default=128)
p.add_argument("--requests", type=int, default=5)
p.add_argument("--fast-runtime", action="store_true")
p.add_argument("--verify-fast-queries", action="store_true")
a = p.parse_args()
a.out = a.out.resolve()
if a.out.exists() and any(a.out.iterdir()):
    p.error("Output directory must be empty")
a.out.mkdir(parents=True, exist_ok=True)
# Fixed representative states spanning the baseline, same ordering for all jobs.
source_ids = [0, 20, 40, 60, 80]
for i in range(a.requests):
    shutil.copy2(a.source_run / f"request-{source_ids[i % len(source_ids)]:04d}.npz",
                 a.out / f"request-{i:04d}.npz")
script = Path(__file__).with_name("mpc_pen.py")
cmd = [sys.executable, str(script), "--role", "planner", "--out", str(a.out),
       "--seed", "3", "--continuous", "--seconds", "10", "--sampler", "icem",
       "--knots", "4", "--population", str(a.population), "--generations", "3",
       "--noise-beta", "2", "--elite-reuse", "0.3", "--warm-start", "shift",
       "--continuous-objective", "uncapped", "--target-rps", "1", "--sign", "1",
       "--poll-interval", "0.001", "--profile-planner", "--benchmark-requests", str(a.requests)]
if a.fast_runtime:
    cmd.append("--fast-runtime")
if a.verify_fast_queries:
    cmd.append("--verify-fast-queries")
manifest = dict(command=cmd, source_run=str(a.source_run.resolve()),
                source_requests=[source_ids[i % len(source_ids)] for i in range(a.requests)],
                source_sha256=hashlib.sha256(script.read_bytes()).hexdigest(),
                note="Prerecorded state workload with warm-start carried across states; not a closed-loop rollout.")
manifest["source_hashes"] = {}
for path in [script, Path(__file__), script.with_name("sampling.py"), script.with_name("model_tools.py"),
             script.parents[1] / "sim/pen_env.py", script.parents[1] / "sim/contact_reduction.py"]:
    if path.exists():
        manifest["source_hashes"][str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
(a.out / "benchmark_manifest.json").write_text(json.dumps(manifest, indent=2))
env = dict(os.environ, OMP_NUM_THREADS="3", CUDA_VISIBLE_DEVICES="0", OMNI_KIT_ACCEPT_EULA="YES")
query = ["nvidia-smi", "--query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,power.draw,temperature.gpu,clocks.sm",
         "--format=csv,noheader,nounits", "-lms", "500"]
started = time.time()
with (a.out / "planner.log").open("w") as log, (a.out / "gpu.csv").open("w") as gpu:
    monitor = subprocess.Popen(query, stdout=gpu, stderr=subprocess.STDOUT)
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
    try:
        while not (a.out / "benchmark_report.json").exists():
            if proc.poll() is not None:
                raise RuntimeError(f"Planner exited {proc.returncode}; see {a.out / 'planner.log'}")
            if time.time() - started > 900:
                raise TimeoutError("Benchmark exceeded 15 minute watchdog")
            time.sleep(0.5)
        print((a.out / "benchmark_report.json").read_text(), flush=True)
    finally:
        # Kit can hang on shutdown; completed report is the success marker.
        for child in [proc, monitor]:
            if child.poll() is None:
                child.terminate()
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
