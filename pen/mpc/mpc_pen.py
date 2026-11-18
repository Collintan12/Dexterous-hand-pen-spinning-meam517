"""Closed-loop non-RL planning: separate planning and continuously simulated actor.

The actor pauses simulation while awaiting a plan, then executes six real control
steps. Only the planning copies reset. Recorded actor frames have no state writes,
no learned checkpoint, no object forces and no artificial animation.
"""

import argparse, json, math, os, sys, time
from pathlib import Path
from model_tools import continuous_metrics, set_pen_physics, shift_keyframes, transition_error
from objective_tools import contact_rotation_increment, execution_reverse_excess, path_tilt_excess, survival_order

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
p.add_argument("--exec-reverse-weight", type=float, default=0.0,
               help="Extra score cost per radian of near-term reverse motion; 0 reproduces the baseline")
p.add_argument("--exec-reverse-tolerance-deg", type=float, default=0.5,
               help="Allowed reverse heading increment per control step, in degrees (not a hard constraint)")
p.add_argument("--exec-progress-weight", type=float, default=0.0,
               help="Extra near-term net-rotation reward in continuous uncapped mode (0 preserves original timing)")
p.add_argument("--path-tilt-weight", type=float, default=0.0,
               help="Soft score cost per radian of peak rollout tilt above --path-tilt-reference-deg")
p.add_argument("--path-tilt-reference-deg", type=float, default=30.0,
               help="Reference for peak-tilt soft cost; original safety and acceptance limits remain unchanged")
p.add_argument("--path-drift-weight", type=float, default=0.0,
               help="Soft score cost per meter of peak XY drift beyond the original 35 mm soft radius")
p.add_argument("--feasibility-first", action="store_true",
               help="Rank by valid prediction duration, exclude post-failure rotation reward, stop if execution prefix fails")
p.add_argument("--contact-rotation", action="store_true",
               help="Credit rotation only at control samples with a loaded finger; continuous uncapped mode only")
p.add_argument("--handover-weight", type=float, default=0.0,
               help="Opt-in supported drive, overlapping reception and donor-release score; 0 preserves baseline")
p.add_argument("--handover-min-drive-deg", type=float, default=15.0,
               help="Signed rotation under the owner pinch required before a rewarded handover")
p.add_argument("--handover-release-proposals", action="store_true",
               help="After observed reception only, include six donor-opening candidates in the existing budget")
p.add_argument("--pinch-rotation", action="store_true",
               help="Credit base and recent rotation only with an opposing normal-force pair; requires handover mode")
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
for name in ("exec_reverse_weight", "exec_reverse_tolerance_deg", "exec_progress_weight", "path_tilt_weight", "path_drift_weight", "handover_weight"):
    if not math.isfinite(getattr(a, name)) or getattr(a, name) < 0:
        p.error(f"--{name.replace('_', '-')} must be finite and nonnegative")
if not math.isfinite(a.path_tilt_reference_deg) or not 0 <= a.path_tilt_reference_deg < 90:
    p.error("--path-tilt-reference-deg must be finite and in [0, 90)")
if a.exec_progress_weight > 0 and (not a.continuous or a.continuous_objective != "uncapped"):
    p.error("--exec-progress-weight requires continuous uncapped mode")
if a.contact_rotation and (not a.continuous or a.continuous_objective != "uncapped"):
    p.error("--contact-rotation requires continuous uncapped mode")
if not math.isfinite(a.handover_min_drive_deg) or a.handover_min_drive_deg <= 0:
    p.error("--handover-min-drive-deg must be finite and positive")
if a.handover_weight > 0 and (not a.continuous or a.continuous_objective != "uncapped"):
    p.error("--handover-weight requires continuous uncapped mode")
if a.handover_release_proposals and a.handover_weight <= 0:
    p.error("--handover-release-proposals requires positive --handover-weight")
if a.pinch_rotation and a.handover_weight <= 0:
    p.error("--pinch-rotation requires positive --handover-weight")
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
from handover_tools import DriveHandover, PAIRS, release_proposals, pinch_rotation_increment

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
physics_depths = []
physics_forces = []
physics_pen_states = []
physics_normal_vectors = []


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
    deepest = torch.zeros(n, device=dev)
    env.robot.set_joint_position_target(env._to_isaac(target))
    for _ in range(DECIMATION):
        timed("write_data_s", env.scene.write_data_to_sim)
        timed("physics_step_s", env.sim.step, render=False)
        timed("scene_update_s", update_scene, SIM_DT)
        depth = timed("penetration_s", env.physx_penetration)
        deepest = torch.maximum(deepest, depth)
        if a.role == "actor":
            physics_depths.append(float(depth[0]))
            per, _ = env._finger_forces()
            physics_forces.append(per[0].cpu().numpy().copy())
            physics_pen_states.append(env.pen.data.root_state_w[0].cpu().numpy().copy())
            if a.handover_weight > 0:
                physics_normal_vectors.append(env.finger_normal_vectors()[0].cpu().numpy().copy())
    return deepest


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
        generation_diagnostics = []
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
            release_count = 0
            if a.handover_release_proposals:
                proposals = release_proposals(start, mean, int(s['handover_owner'][0]),
                                              int(s['handover_pending'][0]), lo, hi)
                release_count = min(len(proposals), n - 2)
                points[2:2 + release_count] = proposals[:release_count]
            timed("restore_s", restore, s)
            prev, _, _ = heading()
            total = torch.zeros(n, device=dev)
            contact_total = torch.zeros(n, device=dev)
            no_contact_steps = torch.zeros(n, dtype=torch.long, device=dev)
            speed_error = torch.zeros(n, device=dev)
            bad = torch.zeros(n, dtype=torch.bool, device=dev)
            pen_max = torch.zeros(n, device=dev)
            peak_axis_z = torch.zeros(n, device=dev)
            peak_drift = torch.zeros(n, device=dev)
            exec_peak_axis_z = torch.zeros(n, device=dev)
            exec_bad = torch.zeros(n, dtype=torch.bool, device=dev)
            alive = torch.ones(n, dtype=torch.bool, device=dev)
            safe_prefix_steps = torch.zeros(n, dtype=torch.long, device=dev)
            safe_rotation = torch.zeros(n, device=dev)
            safe_execution_rotation = torch.zeros(n, device=dev)
            heading_deltas = []
            credited_deltas = []
            handover = DriveHandover(n, dev, math.radians(a.handover_min_drive_deg)).restore(s) if a.handover_weight > 0 else None
            handover_score = torch.zeros(n, device=dev)
            handover_drive = torch.zeros(n, device=dev)
            handover_events = torch.zeros(n, dtype=torch.long, device=dev)
            handover_gaps = torch.zeros_like(handover_events)
            no_pinch_steps = torch.zeros_like(handover_events)
            for knot in range(a.knots):
                begin = start.expand(n, -1) if knot == 0 else points[:, knot - 1]
                for k in range(K):
                    pen_max = torch.maximum(pen_max, step(begin + (points[:, knot] - begin) * (k + 1) / K))
                    h, pos, axis = heading()
                    peak_axis_z = torch.maximum(peak_axis_z, axis[:, 2].abs())
                    drift = (pos[:, :2] - ref[:2]).norm(dim=-1)
                    peak_drift = torch.maximum(peak_drift, drift)
                    delta = a.sign * (torch.remainder(h - prev + math.pi, 2 * math.pi) - math.pi)
                    total += delta
                    heading_deltas.append(delta)
                    credited = delta
                    if a.contact_rotation or handover is not None:
                        path_force, _ = env._finger_forces()
                    if a.contact_rotation:
                        credited, loaded = contact_rotation_increment(delta, path_force)
                        no_contact_steps += (~loaded).long()
                    if a.pinch_rotation:
                        transfer = handover.advance(path_force, env.finger_normal_vectors(), axis, delta)
                        credited = pinch_rotation_increment(delta, transfer['pinch'])
                    contact_total += credited
                    credited_deltas.append(credited)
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
                    step_violation = torch.maximum(
                        (lo - env._q()).amax(-1), (env._q() - hi).amax(-1))
                    step_bad = bad | (pen_max > 0.002) | (step_violation > 0.05)
                    alive &= ~step_bad
                    if handover is not None:
                        if not a.pinch_rotation:
                            transfer = handover.advance(path_force, env.finger_normal_vectors(), axis, delta)
                        no_pinch_steps += (~transfer['pinch'].any(-1)).long()
                        # A complete ordered event has bounded credit. Static
                        # squeezing after acquisition earns no ongoing bonus.
                        feature = (transfer["drive_increment"] + .25 * transfer["completed"]
                                   - CONTROL_DT * (transfer["premature"] + .25 * transfer["lingering"])
                                   - .25 * transfer["lost_sequence"]
                                   + .2 * CONTROL_DT * transfer["acquisition_quality"])
                        valid = alive if a.feasibility_first else ~step_bad
                        near = 2 if knot == 0 and k < EXEC else 1
                        handover_score += torch.where(valid, feature, 0) * near
                        handover_drive += torch.where(valid, transfer["drive_increment"], 0)
                        handover_events += (valid & transfer["completed"]).long()
                        handover_gaps += (valid & transfer["premature"]).long()
                    safe_prefix_steps += alive.long()
                    safe_rotation += torch.where(alive, credited, 0)
                    if knot == 0 and k < EXEC:
                        safe_execution_rotation += torch.where(alive, credited, 0)
                        exec_peak_axis_z = torch.maximum(exec_peak_axis_z, axis[:, 2].abs())
                        exec_bad |= step_bad
            per, _ = timed("finger_forces_s", env._finger_forces)
            support = (per > 0.01).sum(-1)
            speed = env.pen.data.root_lin_vel_w.norm(dim=-1)
            spin = env.pen.data.root_ang_vel_w.norm(dim=-1)
            violation = torch.maximum((lo - env._q()).amax(-1), (env._q() - hi).amax(-1)).clamp(min=0)
            bad |= (pen_max > 0.002) | (violation > 0.05)
            rotation_reward = contact_total if a.contact_rotation or a.pinch_rotation else total
            score = (
                rotation_reward.clamp(max=remaining) * 20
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
                score -= rotation_reward * 20
                score -= 0.5 * speed_error
            signed_deltas = torch.stack(heading_deltas)
            credited_signed_deltas = torch.stack(credited_deltas)
            reverse_excess = execution_reverse_excess(
                signed_deltas, EXEC, math.radians(a.exec_reverse_tolerance_deg))
            score -= a.exec_reverse_weight * reverse_excess
            tilt_excess = path_tilt_excess(peak_axis_z, math.radians(a.path_tilt_reference_deg))
            score -= a.path_tilt_weight * tilt_excess
            score -= a.path_drift_weight * (peak_drift - 0.035).clamp(min=0)
            recent_progress = safe_execution_rotation if a.feasibility_first else credited_signed_deltas[:EXEC].sum(0)
            score += a.exec_progress_weight * recent_progress
            score += a.handover_weight * handover_score
            if a.feasibility_first and (not a.continuous or a.continuous_objective == "uncapped"):
                score += (safe_rotation.clamp(max=remaining) - rotation_reward.clamp(max=remaining)) * 20
            score = torch.where(bad, score - 1000, score)
            order = survival_order(score, safe_prefix_steps) if a.feasibility_first else score.argsort(descending=True)
            winner = int(order[0])
            priority = int(safe_prefix_steps[winner]) if a.feasibility_first else 0
            valid_recent = signed_deltas[:EXEC].sum(0)[safe_prefix_steps == a.knots * K]
            generation_diagnostics.append(dict(
                generation=gen, feasible_horizon_count=int((~bad).sum()),
                release_proposal_count=release_count,
                winner_release_proposal=2 <= winner < 2 + release_count,
                feasible_execution_count=int((~exec_bad).sum()),
                winner_horizon_bad=bool(bad[winner]), winner_execution_bad=bool(exec_bad[winner]),
                longest_safe_prefix_steps=int(safe_prefix_steps.max()),
                winner_safe_prefix_steps=int(safe_prefix_steps[winner]),
                max_valid_execution_net_rad=float(valid_recent.max()) if valid_recent.numel() else None,
            ))
            if best is None or (priority, float(score[winner])) > (best[5], best[0]):
                best = (float(score[winner]), points[winner].clone(), {
                    "q": predicted_q[winner].cpu().tolist(),
                    "qd": predicted_qd[winner].cpu().tolist(),
                    "pen": predicted_pen[winner].cpu().tolist(),
                }, {
                    "net_rad": float(signed_deltas[:EXEC, winner].sum()),
                    "reverse_rad": float((-signed_deltas[:EXEC, winner]).clamp(min=0).sum()),
                    "reverse_excess_rad": float(reverse_excess[winner]),
                    "reverse_cost": float(a.exec_reverse_weight * reverse_excess[winner]),
                    "signed_deltas_rad": signed_deltas[:EXEC, winner].cpu().tolist(),
                }, {
                    "horizon_bad": bool(bad[winner]),
                    "execution_bad": bool(exec_bad[winner]),
                    "peak_tilt_deg": math.degrees(float(peak_axis_z[winner].clamp(max=1).asin())),
                    "execution_peak_tilt_deg": math.degrees(float(exec_peak_axis_z[winner].clamp(max=1).asin())),
                    "peak_xy_drift_mm": float(peak_drift[winner] * 1000),
                    "peak_penetration_mm": float(pen_max[winner] * 1000),
                    "horizon_net_rad": float(total[winner]),
                    "path_tilt_cost": float(a.path_tilt_weight * tilt_excess[winner]),
                    "path_drift_cost": float(a.path_drift_weight * (peak_drift[winner] - 0.035).clamp(min=0)),
                    "safe_prefix_steps": int(safe_prefix_steps[winner]),
                    "safe_prefix_s": float(safe_prefix_steps[winner]) * CONTROL_DT,
                    "safe_rotation_rad": float(safe_rotation[winner]),
                    "execution_progress_reward": float(a.exec_progress_weight * recent_progress[winner]),
                    "credited_rotation_rad": float(contact_total[winner]),
                    "no_loaded_finger_control_steps": int(no_contact_steps[winner]) if a.contact_rotation else None,
                    "handover_score": float(a.handover_weight * handover_score[winner]),
                    "owner_pinch_drive_rad": float(handover_drive[winner]),
                    "qualified_handover_events": int(handover_events[winner]),
                    "premature_release_control_steps": int(handover_gaps[winner]),
                    "selected_release_proposal": 2 <= winner < 2 + release_count,
                    "no_pinching_pair_control_steps": int(no_pinch_steps[winner]) if handover is not None else None,
                }, priority)
            elite = points[order[: max(8, n // 8)]]
            if a.sampler == "icem":
                retained = elite.clone()
            mean = 0.25 * mean + 0.75 * elite.mean(0)
            std = (0.25 * std + 0.75 * elite.std(0)).clamp(min=0.04)
        warm = best[1]
        response_data = dict(
            points=warm.cpu().tolist(), score=best[0], predicted_after_exec=best[2],
            prediction_steps=EXEC,
            execution_rotation=best[3],
            predicted_safety=best[4], generations=generation_diagnostics,
            exec_reverse_weight=a.exec_reverse_weight,
            exec_reverse_tolerance_deg=a.exec_reverse_tolerance_deg,
            exec_progress_weight=a.exec_progress_weight,
            path_tilt_weight=a.path_tilt_weight,
            path_tilt_reference_deg=a.path_tilt_reference_deg,
            path_drift_weight=a.path_drift_weight,
            feasibility_first=a.feasibility_first,
            contact_rotation=a.contact_rotation,
            handover_weight=a.handover_weight,
            handover_min_drive_deg=a.handover_min_drive_deg,
            handover_release_proposals=a.handover_release_proposals,
            pinch_rotation=a.pinch_rotation,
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
    termination_reason = "requested_duration"
    actor_handover = DriveHandover(1, dev, math.radians(a.handover_min_drive_deg)) if a.handover_weight > 0 else None
    handover_log = []

    def record():
        global prev, net, hold, dropped, peak, violation, max_tilt
        h, pos, axis = heading()
        signed_delta = a.sign * (torch.remainder(h - prev + math.pi, 2 * math.pi) - math.pi)
        net += float(signed_delta[0])
        prev = h.clone()
        net_angles.append(net)
        per, _ = env._finger_forces()
        if actor_handover is not None and log['q']:
            transfer = actor_handover.advance(per, env.finger_normal_vectors(), axis, signed_delta)
            handover_log.append({k: (v[0].cpu().tolist() if v.ndim > 1 else v[0].item())
                                 for k, v in transfer.items()})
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
        transfer_state = actor_handover.export() if actor_handover is not None else {}
        np.savez(temp, **state(), targets=targets.cpu().numpy(), ref=ref, net=net, **transfer_state)
        temp.replace(request)
        response = a.out / f"response-{i:04d}.json"
        wait = time.time()
        while not response.exists():
            if time.time() - wait > 180:
                raise TimeoutError("Planner response timed out")
            time.sleep(a.poll_interval)
        waits.append(time.time() - wait)
        plan = json.loads(response.read_text())
        if a.feasibility_first and plan["predicted_safety"]["safe_prefix_steps"] < EXEC:
            termination_reason = "no_valid_execution_prefix"
            cycles.append(time.perf_counter() - cycle_started)
            print(json.dumps(dict(request=i, termination_reason=termination_reason,
                                  predicted_safety=plan["predicted_safety"])), flush=True)
            break
        point = torch.tensor(plan["points"][0], device=dev)
        begin = targets.clone()
        start_state = state()
        block_steps = 0
        for k in range(min(EXEC, max_steps - executed_steps)):
            targets = begin + (point - begin) * (k + 1) / K
            peak = max(peak, float(step(targets[None])[0]))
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
            termination_reason = "dropped" if dropped else "target_hold_completed"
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
        exec_reverse_weight=a.exec_reverse_weight,
        exec_reverse_tolerance_deg=a.exec_reverse_tolerance_deg,
        exec_progress_weight=a.exec_progress_weight,
        path_tilt_weight=a.path_tilt_weight,
        path_tilt_reference_deg=a.path_tilt_reference_deg,
        path_drift_weight=a.path_drift_weight,
        feasibility_first=a.feasibility_first,
        contact_rotation=a.contact_rotation,
        handover_weight=a.handover_weight,
        handover_min_drive_deg=a.handover_min_drive_deg,
        handover_release_proposals=a.handover_release_proposals,
        pinch_rotation=a.pinch_rotation,
        termination_reason=termination_reason,
        net_turns=net / (2 * math.pi),
        dropped=dropped,
        penetration_m=peak,
        penetration_sampling="every physics step",
        physics_hz=1 / SIM_DT,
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
    np.savez_compressed(a.out / "physics_steps.npz",
                        time_s=(np.arange(len(physics_depths)) + 1) * SIM_DT,
                        penetration_m=np.asarray(physics_depths),
                        finger_force_N=np.asarray(physics_forces).reshape(-1, 5),
                        pen_state=np.asarray(physics_pen_states).reshape(-1, 13))
    if actor_handover is not None:
        np.savez_compressed(a.out / "contact_directions.npz",
                            finger_normal_force_N=np.asarray(physics_normal_vectors).reshape(-1, 5, 3))
        atomic_json(a.out / "handovers.json", dict(pairs=PAIRS, control_hz=60,
                    min_drive_deg=a.handover_min_drive_deg, observations=handover_log,
                    completed_events=sum(row['completed'] for row in handover_log),
                    lost_sequences=sum(row['lost_sequence'] for row in handover_log),
                    note="Ordered sampled normal-force proxy, not force closure or measured frictional power."))
    atomic_json(a.out / "transitions.json", dict(control_dt=CONTROL_DT, exec_steps=EXEC, knot_steps=K, transitions=transitions))
    # Finalize MP4 files before the launcher sees finished.json and stops processes.
    report["video"] = video.close() if video is not None else None
    atomic_json(a.out / "report.json", report)
    atomic_json(a.out / "finished.json", report)
    print(json.dumps(report), flush=True)
app.close()
