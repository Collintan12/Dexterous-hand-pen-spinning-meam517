"""Closed-loop non-RL planning: separate planning and continuously simulated actor.

The actor pauses simulation while awaiting a plan, then executes six real control
steps. Only the planning copies reset. Recorded actor frames have no state writes,
no learned checkpoint, no object forces and no artificial animation.
"""

import argparse, json, math, os, sys, time
from pathlib import Path
from model_tools import continuous_metrics, set_pen_physics, shift_keyframes, transition_error

p = argparse.ArgumentParser()
p.add_argument("--role", choices=["actor", "planner"], required=True)
p.add_argument("--out", type=Path, required=True)
p.add_argument("--seed", type=int, default=3)
p.add_argument("--population", type=int, default=128)
p.add_argument("--generations", type=int, default=3)
p.add_argument("--sampler", choices=["cem", "icem"], default="cem")
p.add_argument("--knots", type=int, default=2, help="Keyframes, each covering 0.2 s")
p.add_argument("--noise-beta", type=float, default=2.0, help="iCEM temporal noise power exponent (0=white)")
p.add_argument("--elite-reuse", type=float, default=0.3, help="Fraction of previous iCEM elites to re-evaluate")
p.add_argument("--seconds", type=float, default=12)
p.add_argument("--sign", type=int, default=1)
p.add_argument("--continuous", action="store_true", help="Rotate for --seconds, without the two-turn stop")
p.add_argument("--target-rps", type=float, default=1.0, help="Continuous-mode reference speed in turns/s")
p.add_argument("--continuous-objective", choices=["uncapped", "speed"], default="speed")
p.add_argument("--warm-start", choices=["auto", "reuse", "shift"], default="auto",
               help="auto: reuse for baseline CEM, shift for iCEM; shift resamples the remaining plan")
p.add_argument("--actor-mass-scale", type=float, default=1.0)
p.add_argument("--actor-friction-scale", type=float, default=1.0)
p.add_argument("--model-mass-scale", type=float, default=1.0)
p.add_argument("--model-friction-scale", type=float, default=1.0)
p.add_argument("--profile-planner", action="store_true", help="Record host-side stage timings and synchronized total latency")
p.add_argument("--benchmark-requests", type=int, default=0, help="Planner-only: exit after this many prerecorded requests")
p.add_argument("--poll-interval", type=float, default=0.1, help="File IPC poll period in seconds")
p.add_argument("--fast-runtime", action="store_true", help="Query raw contacts and skip unused sensor bookkeeping; physics unchanged")
p.add_argument("--record-video", action=argparse.BooleanOptionalAction, default=False,
               help="Record live actor RGB with Isaac Sim cameras (enabled by run.sh)")
p.add_argument("--verify-fast-queries", action="store_true", help="Compare optimized contacts with reference on every query (slow)")
# Kit can consume --help on import; task help must work without booting Isaac.
if "--help" in sys.argv or "-h" in sys.argv:
    p.print_help()
    raise SystemExit(0)
from isaaclab.app import AppLauncher
AppLauncher.add_app_launcher_args(p)
a = p.parse_args()


def report_uncaught_error(exc_type, exc_value, traceback):
    # Kit may remain alive after a Python exception. Let the launcher detect failure.
    try:
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / f"{a.role}_failed.json").write_text(json.dumps({
            "role": a.role, "error": f"{exc_type.__name__}: {exc_value}",
        }))
    finally:
        sys.__excepthook__(exc_type, exc_value, traceback)


sys.excepthook = report_uncaught_error
for name in ("seconds", "target_rps", "actor_mass_scale", "actor_friction_scale", "model_mass_scale", "model_friction_scale"):
    if not math.isfinite(getattr(a, name)) or getattr(a, name) <= 0:
        p.error(f"--{name.replace('_', '-')} must be finite and positive")
if a.sign not in (-1, 1) or a.population < 8 or a.generations < 1:
    p.error("sign must be +/-1, population >= 8, generations >= 1")
if a.knots < 2 or not math.isfinite(a.noise_beta) or not 0 <= a.noise_beta <= 4:
    p.error("knots must be >= 2 and noise-beta must be in [0, 4]")
if not 0 <= a.elite_reuse <= 1:
    p.error("elite-reuse must be in [0, 1]")
if a.benchmark_requests < 0 or not math.isfinite(a.poll_interval) or a.poll_interval <= 0:
    p.error("benchmark-requests must be nonnegative and poll-interval positive")
if a.continuous and a.seconds < 2:
    p.error("continuous evaluation requires at least 2 seconds")
a.headless = True
if a.role == "actor" and a.record_video:
    import shutil
    if shutil.which("ffmpeg") is None:
        p.error("--record-video requires ffmpeg on PATH")
    import numpy as np
    if int(np.__version__.split(".")[0]) >= 2:
        p.error("Isaac Sim 5.1 cameras require NumPy 1.x; install pen/requirements-isaac.txt into .venv/isaac")
    a.enable_cameras = True
app = AppLauncher(a).app
import numpy as np
import torch
from sampling import sample_icem

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "sim"))
from pen_env import PenSpinCfg, PenSpinEnv
from spec import CONTROL_DT, SIM_DT, DECIMATION

torch.set_num_threads(3)
torch.manual_seed(a.seed)
cfg = PenSpinCfg()
cfg.scene.num_envs = 1 if a.role == "actor" else a.population
cfg.sim.device = a.device
cfg.mass_range = (1.0, 1.0)
cfg.friction_range = (1.0, 1.0)
cfg.fast_contact_queries = a.fast_runtime
cfg.verify_contact_queries = a.verify_fast_queries
cfg.record_video = a.role == "actor" and a.record_video
env = PenSpinEnv(cfg)
mass_scale = a.actor_mass_scale if a.role == "actor" else a.model_mass_scale
friction_scale = a.actor_friction_scale if a.role == "actor" else a.model_friction_scale
if mass_scale != 1.0 or friction_scale != 1.0:
    set_pen_physics(env, [mass_scale] * env.num_envs, [friction_scale] * env.num_envs)
dev = env.device
n = env.num_envs
a.out.mkdir(parents=True, exist_ok=True)
lo, hi = env.q_lo, env.q_hi
K = 12
EXEC = 6
SHIFT_WARM = a.warm_start == "shift" or (a.warm_start == "auto" and a.sampler == "icem")
stage_times = {}


def timed(name, fn, *args, **kwargs):
    if not a.profile_planner or a.role != "planner":
        return fn(*args, **kwargs)
    start = time.perf_counter()
    result = fn(*args, **kwargs)
    stage_times[name] = stage_times.get(name, 0.0) + time.perf_counter() - start
    return result


def update_scene(dt):
    if a.fast_runtime:
        # Only these asset states are consumed by MPC. Raw contact queries read
        # the current PhysX buffers, bypassing unused per-sensor timestamps,
        # pose histories, and contact-point averaging. No physics is skipped.
        env.robot.update(dt)
        env.pen.update(dt)
    else:
        env.scene.update(dt=dt)


def step(target):
    env.robot.set_joint_position_target(env._to_isaac(target))
    for _ in range(DECIMATION):
        timed("write_data_s", env.scene.write_data_to_sim)
        timed("physics_step_s", env.sim.step, render=False)
        timed("scene_update_s", update_scene, SIM_DT)


def state():
    pen = env.pen.data.root_state_w[0].clone()
    pen[:3] -= env.scene.env_origins[0]
    return dict(q=env._q()[0].cpu().numpy(), qd=env._qd()[0].cpu().numpy(), pen=pen.cpu().numpy())


def restore(s):
    q = torch.tensor(s["q"], device=dev).expand(n, -1)
    qd = torch.tensor(s["qd"], device=dev).expand(n, -1)
    env.robot.write_joint_state_to_sim(env._to_isaac(q), env._to_isaac(qd))
    pen = torch.tensor(s["pen"], device=dev).expand(n, -1).clone()
    pen[:, :3] += env.scene.env_origins
    env.pen.write_root_state_to_sim(pen)
    update_scene(0.0)


def heading():
    pos, quat, axis = env._pen_state()
    return torch.atan2(axis[:, 1], axis[:, 0]), pos, axis


def atomic_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data))
    temp.replace(path)


started = time.time()
atomic_json(a.out / f"{a.role}_config.json", {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()})
if a.role == "planner":
    i = 0
    warm = None
    previous_elites = None
    planner_timings = []
    while not (a.out / "finished.json").exists():
        request = a.out / f"request-{i:04d}.npz"
        if not request.exists():
            time.sleep(a.poll_interval)
            continue
        torch.cuda.synchronize()
        plan_started = time.perf_counter()
        stage_times.clear()
        s = dict(np.load(request))
        start = torch.tensor(s["targets"], device=dev)
        ref = torch.tensor(s["ref"], device=dev)
        net = float(s["net"])
        remaining = math.inf if a.continuous else max(0, 4 * math.pi - net)
        mean = start.expand(a.knots, -1).clone() if warm is None else warm.clone()
        std = torch.full_like(mean, 0.3)
        std[:, [1, 3, 6, 10, 14, 17, 19]] *= 0.5
        best = None
        retained = previous_elites
        for gen in range(a.generations):
            if a.sampler == "icem":
                points = sample_icem(mean, std, lo, hi, n, a.noise_beta, retained, a.elite_reuse)
            else:
                noise = torch.randn(n, a.knots, 22, device=dev)
                noise = 0.65 * noise + 0.35 * noise[:, :1]
                points = (mean + noise * std).clamp(lo, hi)
            points[0] = mean if a.sampler == "icem" and gen == a.generations - 1 else start
            if best is not None:
                points[1] = best[1]
            timed("restore_s", restore, s)
            prev, _, _ = heading()
            total = torch.zeros(n, device=dev)
            speed_error = torch.zeros(n, device=dev)
            bad = torch.zeros(n, dtype=torch.bool, device=dev)
            pen_max = torch.zeros(n, device=dev)
            for knot in range(a.knots):
                begin = start.expand(n, -1) if knot == 0 else points[:, knot - 1]
                for k in range(K):
                    step(begin + (points[:, knot] - begin) * (k + 1) / K)
                    h, pos, axis = heading()
                    delta = a.sign * (torch.remainder(h - prev + math.pi, 2 * math.pi) - math.pi)
                    total += delta
                    speed_error += (delta / CONTROL_DT - a.target_rps * 2 * math.pi).square() / (a.knots * K)
                    prev = h
                    if knot == 0 and k == EXEC - 1:
                        predicted_pen = env.pen.data.root_state_w.clone()
                        predicted_pen[:, :3] -= env.scene.env_origins
                        predicted_q = env._q().clone()
                        predicted_qd = env._qd().clone()
                    bad |= (
                        (pos[:, 2] < ref[2] - 0.035)
                        | ((pos[:, :2] - ref[:2]).norm(dim=-1) > 0.07)
                        | (axis[:, 2].abs() > 0.7)
                    )
                    if k % 6 == 5:
                        pen_max = torch.maximum(pen_max, timed("penetration_s", env.physx_penetration))
            per, _ = timed("finger_forces_s", env._finger_forces)
            support = (per > 0.01).sum(-1)
            speed = env.pen.data.root_lin_vel_w.norm(dim=-1)
            spin = env.pen.data.root_ang_vel_w.norm(dim=-1)
            violation = torch.maximum((lo - env._q()).amax(-1), (env._q() - hi).amax(-1)).clamp(min=0)
            bad |= (pen_max > 0.002) | (violation > 0.05)
            score = (
                total.clamp(max=remaining) * 20
                + support * 0.15
                - speed * 5
                - spin * (0.4 if remaining < 0.05 else 0.04)
            )
            score -= (
                abs(axis[:, 2]) * 2 + pen_max * 500 + ((pos[:, :2] - ref[:2]).norm(dim=-1) - 0.035).clamp(min=0) * 30
            )
            if a.continuous and a.continuous_objective == "speed":
                # Replace the rotation reward with velocity tracking. Keeping
                # both would bias the optimum above the requested speed.
                score -= total * 20
                score -= 0.5 * speed_error
            score = torch.where(bad, score - 1000, score)
            order = score.argsort(descending=True)
            winner = int(order[0])
            if best is None or float(score[winner]) > best[0]:
                best = (float(score[winner]), points[winner].clone(), {
                    "q": predicted_q[winner].cpu().tolist(),
                    "qd": predicted_qd[winner].cpu().tolist(),
                    "pen": predicted_pen[winner].cpu().tolist(),
                })
            elite = points[order[: max(8, n // 8)]]
            if a.sampler == "icem":
                retained = elite.clone()
            mean = 0.25 * mean + 0.75 * elite.mean(0)
            std = (0.25 * std + 0.75 * elite.std(0)).clamp(min=0.04)
        warm = best[1]
        response_data = dict(
            points=warm.cpu().tolist(), score=best[0], predicted_after_exec=best[2],
            prediction_steps=EXEC,
            sampler=a.sampler, horizon_s=a.knots * K * CONTROL_DT,
        )
        if a.sampler == "icem":
            previous_elites = retained
        if SHIFT_WARM:
            warm = torch.as_tensor(shift_keyframes(warm.cpu().numpy(), EXEC, K), device=dev)
            if previous_elites is not None:
                previous_elites = torch.as_tensor(shift_keyframes(previous_elites.cpu().numpy(), EXEC, K), device=dev)
        torch.cuda.synchronize()
        plan_compute_s = time.perf_counter() - plan_started
        timing = dict(request=i, plan_compute_s=plan_compute_s, **stage_times)
        planner_timings.append(timing)
        with (a.out / "planner_timing.jsonl").open("a") as stream:
            stream.write(json.dumps(timing) + "\n")
        response_data["plan_compute_s"] = plan_compute_s
        atomic_json(a.out / f"response-{i:04d}.json", response_data)
        if i % 10 == 0:
            print(
                json.dumps(
                    dict(request=i, actor_turns=net / (2 * math.pi), score=best[0], wall_s=time.time() - started)
                ),
                flush=True,
            )
        i += 1
        if a.benchmark_requests and i >= a.benchmark_requests:
            atomic_json(a.out / "benchmark_report.json", dict(requests=planner_timings, population=n,
                mean_plan_compute_s=float(np.mean([t["plan_compute_s"] for t in planner_timings])),
                deadline_s=EXEC * CONTROL_DT))
            break
else:
    valid, *_ = env.settle(
        torch.arange(n, device=dev),
        env.grasp_q.expand(n, -1),
        env.grasp_pen_pos.expand(n, -1),
        env.grasp_pen_quat.expand(n, -1),
    )
    assert bool(valid[0]), "Actor initial grasp is invalid"
    targets = env.grasp_q.clone()
    ref = state()["pen"][:3].copy()
    video = None
    if cfg.record_video:
        from isaac_video import IsaacVideoRecorder
        video = IsaacVideoRecorder(env, a.out, a.seed, CONTROL_DT, ref)
    prev, _, _ = heading()
    net = 0.0
    hold = 0
    dropped = False
    keys = ("q", "pen_pos", "pen_quat", "pen_axis", "pen_linvel", "pen_angvel", "finger_force", "physx_penetration")
    log = {k: [] for k in keys}
    peak = 0.0
    violation = 0.0
    max_tilt = 0.0
    net_angles = []
    prediction_errors = []
    transitions = []
    waits = []
    cycles = []

    def record():
        global prev, net, hold, dropped, peak, violation, max_tilt
        h, pos, axis = heading()
        net += a.sign * float(torch.remainder(h[0] - prev[0] + math.pi, 2 * math.pi) - math.pi)
        prev = h.clone()
        net_angles.append(net)
        per, _ = env._finger_forces()
        pen = env.physx_penetration()
        peak = max(peak, float(pen[0]))
        violation = max(
            violation, float(torch.maximum((lo - env._q()[0]).max(), (env._q()[0] - hi).max()).clamp(min=0))
        )
        tilt = math.degrees(math.asin(min(1.0, abs(float(axis[0, 2])))))
        max_tilt = max(max_tilt, tilt)
        dropped |= bool(pos[0, 2] < ref[2] - 0.06 or (pos[0, :2] - torch.tensor(ref[:2], device=dev)).norm() > 0.15)
        still = bool(
            env.pen.data.root_lin_vel_w[0].norm() < 0.05
            and env.pen.data.root_ang_vel_w[0].norm() < 1
            and (per[0] > 0.01).any()
        )
        hold = hold + 1 if net >= 4 * math.pi and still else 0
        vals = (
            env._q(),
            pos,
            env.pen.data.root_quat_w,
            axis,
            env.pen.data.root_lin_vel_w,
            env.pen.data.root_ang_vel_w,
            per,
            pen,
        )
        for k, v in zip(keys, vals):
            log[k].append(v[0].detach().cpu().numpy().copy())
        if video is not None:
            video.capture()

    record()
    max_steps = math.ceil(a.seconds / CONTROL_DT)
    executed_steps = 0
    for i in range(math.ceil(max_steps / EXEC)):
        cycle_started = time.perf_counter()
        request = a.out / f"request-{i:04d}.npz"
        temp = request.with_suffix(".tmp.npz")
        np.savez(temp, **state(), targets=targets.cpu().numpy(), ref=ref, net=net)
        temp.replace(request)
        response = a.out / f"response-{i:04d}.json"
        wait = time.time()
        while not response.exists():
            if time.time() - wait > 180:
                raise TimeoutError("Planner response timed out")
            time.sleep(a.poll_interval)
        waits.append(time.time() - wait)
        plan = json.loads(response.read_text())
        point = torch.tensor(plan["points"][0], device=dev)
        begin = targets.clone()
        start_state = state()
        block_steps = 0
        for k in range(min(EXEC, max_steps - executed_steps)):
            targets = begin + (point - begin) * (k + 1) / K
            step(targets[None])
            record()
            executed_steps += 1
            block_steps += 1
            if dropped:
                break
        if block_steps == EXEC:
            actual = state()
            error = transition_error(plan["predicted_after_exec"], actual)
            prediction_errors.append(dict(request=i, **error))
            transitions.append(dict(
                request=i, start={k: v.tolist() for k, v in start_state.items()},
                targets=begin.cpu().tolist(), point=point.cpu().tolist(),
                actual={k: v.tolist() for k, v in actual.items()},
            ))
        cycles.append(time.perf_counter() - cycle_started)
        if i % 10 == 0:
            print(
                json.dumps(dict(step=i, turns=net / (2 * math.pi), penetration=peak, sim_s=(len(log["q"]) - 1) / 60)),
                flush=True,
            )
        if dropped or (not a.continuous and hold >= 60):
            break
    np.savez_compressed(a.out / "trajectory.npz", **{k: np.stack(v) for k, v in log.items()}, fps=60)
    report = dict(
        simulator="Isaac Lab / PhysX",
        robot="Sharpa Wave",
        controller="non-RL closed-loop sampled finger-keyframe planner",
        sampler=a.sampler,
        horizon_s=a.knots * K * CONTROL_DT,
        effective_warm_start="shift" if SHIFT_WARM else "reuse",
        learned_checkpoint=None,
        state_resets_during_replay=0,
        object_actuation=False,
        seed=a.seed,
        sign=a.sign,
        net_turns=net / (2 * math.pi),
        dropped=dropped,
        penetration_m=peak,
        joint_violation_rad=violation,
        max_tilt_deg=max_tilt,
        mode="continuous" if a.continuous else "two_turn_hold",
        target_turns=None if a.continuous else 2,
        hold_s=hold / 60,
        passed=net >= 4 * math.pi
        and hold >= 60
        and not dropped
        and peak <= 0.002
        and violation <= 0.05
        and max_tilt < 45,
        frames=len(log["q"]),
        duration_s=(len(log["q"]) - 1) / 60,
        wall_s=time.time() - started,
        physics="Original Sharpa USD and PhysX; pen scales recorded in model_parameters; no learned policy; planning waits omitted from simulation time and video.",
    )
    report["model_parameters"] = dict(
        actor_mass_scale=a.actor_mass_scale, actor_friction_scale=a.actor_friction_scale,
        model_mass_scale=a.model_mass_scale, model_friction_scale=a.model_friction_scale,
    )
    if a.continuous:
        metrics = continuous_metrics(net_angles, CONTROL_DT, a.seconds, a.target_rps)
        report.update(metrics, requested_duration_s=a.seconds, target_rps=a.target_rps,
                      continuous_objective=a.continuous_objective)
        report["passed"] = (metrics["completed_duration"] and metrics["sustained_rotation"]
                            and not dropped and peak <= 0.002 and violation <= 0.05 and max_tilt < 45)
    report["prediction_error_mean"] = {
        k: float(np.mean([e[k] for e in prediction_errors]))
        for k in prediction_errors[0] if k != "request"
    } if prediction_errors else {}
    report["mean_plan_wait_s"] = float(np.mean(waits)) if waits else None
    report["timing"] = dict(deadline_s=EXEC * CONTROL_DT,
        wait_p50_s=float(np.percentile(waits, 50)), wait_p95_s=float(np.percentile(waits, 95)),
        wait_max_s=float(max(waits)), wait_deadline_misses=sum(w > EXEC * CONTROL_DT for w in waits),
        cycle_mean_s=float(np.mean(cycles)), cycle_p95_s=float(np.percentile(cycles, 95)),
        cycle_max_s=float(max(cycles)), cycle_deadline_misses=sum(c > EXEC * CONTROL_DT for c in cycles),
        cycles=cycles, waits=waits, realtime_execution=False,
        note="Actor still pauses for planning; deadline misses reject realtime suitability, passing alone does not prove it.")
    atomic_json(a.out / "prediction_errors.json", prediction_errors)
    atomic_json(a.out / "transitions.json", dict(control_dt=CONTROL_DT, exec_steps=EXEC, knot_steps=K, transitions=transitions))
    # Finalize MP4 files before the launcher sees finished.json and stops processes.
    report["video"] = video.close() if video is not None else None
    atomic_json(a.out / "report.json", report)
    atomic_json(a.out / "finished.json", report)
    print(json.dumps(report), flush=True)
app.close()
