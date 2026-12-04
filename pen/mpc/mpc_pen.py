"""Closed-loop non-RL planning: separate planning and continuously simulated actor.

The actor pauses simulation while awaiting a plan, then executes six real control
steps. Only the planning copies reset. Recorded actor frames have no state writes,
no learned checkpoint, no object forces and no artificial animation.
"""

import argparse, json, math, os, sys, time
from pathlib import Path
from verified_prefix import VerifiedPrefix
from model_tools import continuous_metrics, set_pen_physics, shift_keyframes, transition_error
from objective_tools import contact_rotation_increment, finger_pair_frame, grip_force_excess, relative_rotation_increment, execution_reverse_excess, path_tilt_excess, survival_order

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
p.add_argument("--continuous-objective", choices=["uncapped", "speed", "steady"], default="speed",
               help="steady: per-step rotation credit saturates at --target-rps, so bursts cannot repay stalls")
p.add_argument("--speed-weight", type=float, default=0.5,
               help="Weight of the squared angular-speed error in the speed objective")
p.add_argument("--exec-reverse-weight", type=float, default=0.0,
               help="Extra score cost per radian of near-term reverse motion; 0 reproduces the baseline")
p.add_argument("--exec-reverse-tolerance-deg", type=float, default=0.5,
               help="Allowed reverse heading increment per control step, in degrees (not a hard constraint)")
p.add_argument("--exec-progress-weight", type=float, default=0.0,
               help="Extra near-term net-rotation reward in continuous uncapped mode (0 preserves original timing)")
p.add_argument("--pivot-weight", type=float, default=0.0,
               help="FingerPass: cost per metre (rollout mean) of the shared finger leaving the shaft (>16 mm) or the pen midpoint (>40 mm)")
p.add_argument("--pass-turn-deg", type=float, default=120.0,
               help="FingerPass: pen rotation needed before a pass counts; above 120 the tracker also carries the offset from a half turn into the next pass")
p.add_argument("--tracker-reset-block", type=int, default=-1,
               help="FingerPass: restart the slot tracker (slot 12, no passes) at this 0.1 s block; use after a lead-in prefix that ends in slot 12")
p.add_argument("--pulse-fraction", type=float, default=0.0,
               help="FingerPass: share of each generation replaced by sparse pulses (1-3 joints of the fingers of the current "
                    "and next slot, Gaussian in time or a held step) added to the current mean plan")
p.add_argument("--pulse-amplitude", type=float, default=0.6, help="Largest pulse size in rad")
p.add_argument("--fp-desired-scale", nargs=2, type=float, metavar=("BLOCK", "SCALE"),
               help="FingerPass: from this 0.1 s block until the next confirmed pass, multiply the desired finger sides "
                    "by SCALE (-1 mirrors them, 0 drops the side guidance)")
p.add_argument("--receiver-weight", type=float, default=0.0,
               help="FingerPass: cost per rad^2 (plan mean) of the receiving finger's flexion targets away from the start "
                    "posture of the index finger, so the finger that must take the pen next stands ready beside the shared finger")
p.add_argument("--receiver-return-only", action="store_true", help="Apply --receiver-weight on the return passes only")
p.add_argument("--turn-cap-deg", type=float, default=0.0,
               help="FingerPass: no rotation credit past this many degrees per pass, and the excess is charged (0: off)")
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
p.add_argument("--grip-force-weight", type=float, default=0.0,
               help="Score cost per N of finger contact force above --grip-force-target-n, averaged over the rollout; 0 preserves baseline")
p.add_argument("--grip-force-target-n", type=float, default=2.0,
               help="Per-finger contact force allowed without grip cost")
p.add_argument("--relative-rotation", action="store_true",
               help="Credit pen rotation relative to the two most loaded fingertips (twisting a pinch earns nothing)")
p.add_argument("--thumb-noise-scale", type=float, nargs="+", default=[1.0],
               help="Scale sampled thumb-joint deviations from the plan mean: one value, or five for "
                    "CMC_FE CMC_AA MCP_FE MCP_AA IP (0 holds that joint's plan fixed)")
p.add_argument("--pen-speed-weight", type=float, default=0.0,
               help="Cost per m/s of peak predicted pen linear speed above --pen-speed-reference (anti-fling)")
p.add_argument("--pen-speed-reference", type=float, default=0.15, help="Pen speed allowed without cost, m/s")
p.add_argument("--pen-sag-weight", type=float, default=0.0,
               help="Cost per meter of peak predicted pen drop below the start height beyond 15 mm (early drop warning)")
p.add_argument("--centre-x-weight", type=float, default=0.0,
               help="Cost per metre of mean pen-centre offset along the fingers (world x) from the start position")
p.add_argument("--rotation-weight", type=float, default=20.0, help="Score per radian of credited pen rotation (baseline 20)")
p.add_argument("--posture-weight", type=float, default=0.0,
               help="Cost per rad^2 (mean over keyframes) of PIP/DIP/abduction targets leaving the start grasp; "
                    "MCP flexion stays free so fingers move up and down nearly straight")
p.add_argument("--open-loop-targets", type=Path, metavar="NPY",
               help="Actor executes this [steps, 22] joint-target sequence at 60 Hz without planning")
p.add_argument("--fingerpass-weight", type=float, default=0.0,
               help="FingerPass slot sequence 12-23-34-23-12: weight of finger-side match and target-slot occupancy")
p.add_argument("--handover-min-drive-deg", type=float, default=15.0,
               help="Signed rotation under the owner pinch required before a rewarded handover")
p.add_argument("--handover-release-proposals", action="store_true",
               help="After observed reception only, include six donor-opening candidates in the existing budget")
p.add_argument("--thumb-return", action="store_true",
               help="After supported index/middle drive, seek thumb/middle reception and index release")
p.add_argument("--thumb-index-at-stall", action="store_true",
               help="At a stalled index/middle hold after one turn, bring the thumb to the index and drive")
p.add_argument("--anticipate-thumb", action="store_true",
               help="Offer thumb approaches during late first-turn index/middle drive, before the stall trigger")
p.add_argument("--thumb-index-allow-support", action="store_true",
               help="Allow other fingers to help the pinching thumb and index during the stroke")
p.add_argument("--middle-yield", action="store_true",
               help="After thumb/index reception, unload the middle finger and score smooth supported progress")
p.add_argument("--drive-receiver", action="store_true",
               help="Drive a confirmed next pair while gradually unloading its donor, with joint slew limits")
p.add_argument("--ring-receiver", action="store_true",
               help="Drive the thumb/ring receiver and its following thumb/middle handoff using the measured donor")
p.add_argument("--middle-yield-roll", action="store_true",
               help="Permit a bounded pivot on a continuously loaded finger between consecutive pinches")
p.add_argument("--middle-yield-recenter", action="store_true",
               help="Also carry the pinched pen toward the workspace of the first grasp while turning")
p.add_argument("--stroke-library", type=Path, metavar="NPZ",
               help="With --middle-yield, propose bounded finger strokes from measured contact-supported examples")
p.add_argument("--thumb-index-stroke-deg", type=float, default=35.,
               help="After this supported thumb/index stroke, resume the normal rotation planner (0 keeps the pair)")
p.add_argument("--thumb-return-prefix", nargs=2, metavar=("RUN_OR_NPZ", "BLOCKS"),
               help="Replay matching 0.1 s blocks from a run directory or packed prefix before replanning")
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
for name in ("exec_reverse_weight", "exec_reverse_tolerance_deg", "exec_progress_weight", "path_tilt_weight", "path_drift_weight", "handover_weight",
             "grip_force_weight", "grip_force_target_n"):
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
if a.thumb_return and a.thumb_index_at_stall:
    p.error("Select a single receiving finger pair")
if not math.isfinite(a.thumb_index_stroke_deg) or a.thumb_index_stroke_deg < 0:
    p.error("--thumb-index-stroke-deg must be finite and nonnegative")
if a.thumb_index_allow_support and not a.thumb_index_at_stall:
    p.error("--thumb-index-allow-support requires --thumb-index-at-stall")
if a.anticipate_thumb and not (a.thumb_index_at_stall and a.thumb_index_allow_support):
    p.error("--anticipate-thumb requires --thumb-index-at-stall and --thumb-index-allow-support")
if a.drive_receiver and not a.middle_yield:
    p.error("--drive-receiver requires --middle-yield")
if a.ring_receiver and not a.drive_receiver:
    p.error("--ring-receiver requires --drive-receiver")
if a.middle_yield_roll and not a.middle_yield:
    p.error("--middle-yield-roll requires --middle-yield")
if a.middle_yield_recenter and not a.middle_yield:
    p.error("--middle-yield-recenter requires --middle-yield")
if a.stroke_library is not None and not a.middle_yield:
    p.error("--stroke-library requires --middle-yield")
if a.middle_yield and not (a.thumb_index_at_stall and a.thumb_index_allow_support):
    p.error("--middle-yield requires --thumb-index-at-stall and --thumb-index-allow-support")
independent_index = not a.thumb_index_allow_support
thumb_mode = a.thumb_return or a.thumb_index_at_stall
if a.thumb_return_prefix and not (thumb_mode or a.fingerpass_weight > 0):
    p.error("--thumb-return-prefix requires a thumb handover mode or --fingerpass-weight")
if a.thumb_return_prefix:
    try:
        prefix_blocks = int(a.thumb_return_prefix[1])
    except ValueError:
        p.error("Prefix block count must be an integer")
    if prefix_blocks < 1:
        p.error("Prefix block count must be positive")
if thumb_mode and (a.handover_weight <= 0 or not a.feasibility_first):
    p.error("--thumb-return requires positive --handover-weight and --feasibility-first")
if a.pinch_rotation and a.handover_weight <= 0:
    p.error("--pinch-rotation requires positive --handover-weight")
a.headless = True
if a.role == "actor" and a.record_video:
    import shutil
    if shutil.which("ffmpeg") is None:
        p.error("--record-video requires ffmpeg on PATH")
    import numpy as np
    if int(np.__version__.split(".")[0]) >= 2:
        p.error("Isaac Sim 5.1 cameras require NumPy 1.x; install requirements.txt into the Isaac Lab environment")
    a.enable_cameras = True
app = AppLauncher(a).app
import numpy as np
import torch
from sampling import sample_icem
from handover_tools import (
    DriveHandover, INDEX_MIDDLE, MIDDLE_RING, PAIRS, THUMB_MIDDLE, THUMB_RING, pinch_rotation_increment,
    release_proposals, return_motion_basis, thumb_drive_proposals, thumb_middle_opposed,
    SupportedRoll, bounded_receiver_steps, receiver_stroke_plans, carry_pinch_plans,
    middle_yield_plans, middle_yield_score, thumb_return_feature, thumb_return_proposals,
    THUMB_INDEX, thumb_index_plans, thumb_index_feature, next_stroke_plans,
    thumb_preparation_plans, thumb_preparation_score, thumb_shaft_distance,
)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "sim"))
from pen_env import PenSpinCfg, PenSpinEnv
from spec import CONTROL_DT, SIM_DT, DECIMATION, PEN
from fingerpass_tools import MIN_PASS_TURN, SlotTracker, desired_sides, finger_sides, side_match, slot_from_sides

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
# Index..pinky joint centres (PP, MP, DP origins and fingertip) for FingerPass slot geometry.
node_ids = torch.tensor([env.robot.body_names.index(f"right_{f}_{part}") for f in ("index", "middle", "ring", "pinky")
                         for part in ("PP", "MP", "DP", "fingertip")], device=dev)
HALF_SHAFT = PEN["length"] / 2 - PEN["radius"]
# Index..pinky abduction, PIP and DIP (canonical joint order); MCP flexion and the thumb are excluded.
POSTURE_JOINTS = [6, 7, 8, 10, 11, 12, 14, 15, 16, 19, 20, 21]
FINGER_JOINTS = [[5, 6, 7], [9, 10, 11], [13, 14, 15], [18, 19, 20]]  # MCP flexion, abduction, PIP of index..pinky


def finger_nodes():
    return env.robot.data.body_pos_w[:, node_ids].unflatten(1, (4, 4)) - env.scene.env_origins[:, None, None]


if len(a.thumb_noise_scale) not in (1, 5) or any(not math.isfinite(v) or v < 0 for v in a.thumb_noise_scale):
    p.error("--thumb-noise-scale takes one or five finite nonnegative values")
thumb_scale = None if a.thumb_noise_scale == [1.0] else torch.tensor(
    a.thumb_noise_scale * (5 if len(a.thumb_noise_scale) == 1 else 1), device=dev)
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


def step(target, receiver_samples=None, roll_contacts=None):
    deepest = torch.zeros(n, device=dev)
    env.robot.set_joint_position_target(env._to_isaac(target))
    for _ in range(DECIMATION):
        timed("write_data_s", env.scene.write_data_to_sim)
        timed("physics_step_s", env.sim.step, render=False)
        timed("scene_update_s", update_scene, SIM_DT)
        depth = timed("penetration_s", env.physx_penetration)
        deepest = torch.maximum(deepest, depth)
        if roll_contacts is not None:
            force, _ = env._finger_forces()
            roll_contacts.logical_and_(force > .01)
        if receiver_samples is not None:
            # In the block about to execute, resolve loss of receiver support
            # between two 60 Hz observations, including during donor unloading.
            _, _, axis = env._pen_state()
            vectors = env.finger_normal_vectors()[:, (0, 2)]
            receiver_samples.append(thumb_middle_opposed(vectors, axis))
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
    seeking_thumb = False
    index_stage = False
    resume_stroke = False
    first_turn = []
    first_turn_finished = False
    recent_headings = []
    owner = -1
    replay_prefix = VerifiedPrefix(a.thumb_return_prefix[0], prefix_blocks) if a.thumb_return_prefix else None
    stroke_library = None
    if a.stroke_library is not None:
        from stroke_library import StrokeLibrary
        stroke_library = StrokeLibrary.load(a.stroke_library, dev, a.sign)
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
        # FingerPass return passes turn the pen the other way: the return is the outbound reversed.
        plan_sign = a.sign * (float(s["fp_dir"]) if "fp_dir" in s else 1.0)
        remaining = math.inf if a.continuous else max(0, 4 * math.pi - net)
        mean = start.expand(a.knots, -1).clone() if warm is None else warm.clone()
        std = torch.full_like(mean, 0.3)
        std[:, [1, 3, 6, 10, 14, 17, 19]] *= 0.5
        best = None
        generation_diagnostics = []
        preparing_thumb = False
        early_thumb_reception = False
        if a.thumb_return:
            owner = int(s['handover_owner'][0])
            if owner == INDEX_MIDDLE and float(s['handover_drive'][0]) >= math.radians(36):
                seeking_thumb = True
            if owner == THUMB_MIDDLE and float(s['handover_drive'][0]) >= math.radians(60):
                seeking_thumb = False
        if a.thumb_index_at_stall:
            first_turn_finished |= net >= math.tau
            if not first_turn_finished:
                first_turn.append((net, start))
            recent_headings = (recent_headings + [net])[-6:]
            owner = int(s['handover_owner'][0])
            if a.anticipate_thumb and not (index_stage or resume_stroke):
                target_exec_angle = EXEC * CONTROL_DT * a.target_rps * math.tau
                if net >= math.tau - target_exec_angle:
                    pending = int(s['handover_pending'][0])
                    pair_ticks = s['handover_pair_ticks'][0]
                    early_thumb_reception = (
                        owner == INDEX_MIDDLE and pending == THUMB_INDEX and pair_ticks[THUMB_INDEX] >= 2
                        or owner == THUMB_INDEX and bool(s.get("index_thumb_handoff", False)))
                    if early_thumb_reception:
                        index_stage = True
                    else:
                        preparing_thumb = (owner == INDEX_MIDDLE and pending < 0 and pair_ticks[INDEX_MIDDLE] >= 2
                                           and len(recent_headings) >= 2 and net > recent_headings[-2])
            if (len(recent_headings) == 6 and net > 2 * math.pi and owner == INDEX_MIDDLE
                    and max(recent_headings) - min(recent_headings) < math.radians(1)):
                index_stage = True
                resume_stroke = False
                preparing_thumb = False
            drive = float(s['index_only_drive_rad']) if independent_index else float(s['handover_drive'][0])
            if (index_stage and owner == THUMB_INDEX and a.thumb_index_stroke_deg > 0
                    and drive >= math.radians(a.thumb_index_stroke_deg)):
                index_stage = False
                resume_stroke = True
        if replay_prefix is not None and i < prefix_blocks:
            # Execute the accepted actions on the live actor. Never copy an
            # archived pose into it or attach a divergent recorded prefix.
            response = replay_prefix.response(i, s)
            response.setdefault("archived_plan_compute_s", response.get("plan_compute_s"))
            response.update(replayed_prefix=True, plan_compute_s=0.0)
            response.setdefault("thumb_return_active", False)
            atomic_json(a.out / f"response-{i:04d}.json", response)
            warm = torch.tensor(response['points'], device=dev)
            if SHIFT_WARM:
                warm = torch.as_tensor(shift_keyframes(warm.cpu().numpy(), EXEC, K), device=dev)
            # A recorded prefix can come from a planner with a different horizon.
            if len(warm) < a.knots:
                warm = torch.cat((warm, warm[-1:].expand(a.knots - len(warm), -1)))
            warm = warm[:a.knots]
            i += 1
            continue
        clearing = seeking_thumb and (owner == THUMB_MIDDLE or
                                      (owner == INDEX_MIDDLE and int(s['handover_pending'][0]) == THUMB_MIDDLE))
        driving_with_thumb = clearing and owner == THUMB_MIDDLE
        index_receiving = index_stage and int(s['handover_pair_ticks'][0, THUMB_INDEX]) >= 2
        continuation = next_stroke_plans(start, first_turn, net, a.knots, lo, hi) if resume_stroke else None
        yielding = a.middle_yield and (index_receiving or resume_stroke)
        roll_mode = yielding and a.middle_yield_roll
        yield_plans = None
        if yielding and owner == THUMB_INDEX:
            yield_plans = middle_yield_plans(start, torch.as_tensor(s["q"], device=dev), mean,
                                             torch.as_tensor(s["index_motion_basis"], device=dev), lo, hi)
        archive_plans = stroke_library.plans(s, start, mean, lo, hi) if yielding and stroke_library is not None else None
        carry_plans = None
        if yield_plans is not None and a.middle_yield_recenter:
            carry_plans = carry_pinch_plans(start, torch.as_tensor(s["q"], device=dev), mean,
                                            torch.as_tensor(s["index_motion_basis"], device=dev), lo, hi)
        receiver = None
        receiver_plans = None
        donor = None
        if a.drive_receiver and yielding:
            ticks = s["handover_pair_ticks"][0]
            pending = int(s["handover_pending"][0])
            last_source = int(s.get("completed_from_pair", -1))
            previous_pair = THUMB_INDEX
            basis_key = "index_motion_basis"
            if owner == THUMB_INDEX and drive >= math.radians(a.thumb_index_stroke_deg):
                if pending in (INDEX_MIDDLE, THUMB_MIDDLE) and ticks[pending] >= 2:
                    receiver = pending
            elif a.ring_receiver and owner == THUMB_MIDDLE and last_source == THUMB_RING:
                # During the overlap retain the ordinary handover search. Drive
                # around the thumb once the actor confirms the ring has unloaded.
                if pending < 0 and ticks[owner] >= 2:
                    previous_pair, receiver, basis_key = last_source, owner, "thumb_pivot_basis"
            elif (resume_stroke and owner in (INDEX_MIDDLE, THUMB_MIDDLE) and ticks[owner] >= 2
                  and (not a.ring_receiver or last_source == THUMB_INDEX)):
                receiver = owner
            elif a.ring_receiver and ticks[THUMB_RING] >= 2 and (
                    (owner == MIDDLE_RING and pending == THUMB_RING) or
                    (owner == THUMB_RING and last_source == MIDDLE_RING and pending < 0)):
                previous_pair, receiver, basis_key = MIDDLE_RING, THUMB_RING, "ring_motion_basis"
            if receiver is not None:
                donor, = set(PAIRS[previous_pair]) - set(PAIRS[receiver])
                w, x, y, z = s["pen"][3:7]
                axis_z = 2 * (x * z - w * y)
                receiver_plans = receiver_stroke_plans(start, torch.as_tensor(s["q"], device=dev), mean,
                                                       torch.as_tensor(s[basis_key], device=dev),
                                                       receiver, lo, hi, donor=donor,
                                                       level=abs(axis_z) > .45)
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
            if seeking_thumb:
                offset = 2 + release_count
                count = min(32, n - offset)
                selected = slice(offset, offset + count)
                points[selected] = thumb_return_proposals(start, points[selected], lo, hi,
                    int(s['handover_pending'][0]) == THUMB_MIDDLE and owner == INDEX_MIDDLE)
                if clearing and 'thumb_geometry_basis' in s:
                    basis = torch.as_tensor(s['thumb_geometry_basis'], device=dev)
                    measured = torch.as_tensor(s['q'], device=dev)
                    guided = thumb_drive_proposals(start, measured, mean, basis, lo, hi)
                    count = min(len(guided), n - offset)
                    points[offset:offset + count] = guided[:count]
            if index_stage:
                guided = thumb_index_plans(start, torch.as_tensor(s["q"], device=dev), mean,
                            torch.as_tensor(s["index_motion_basis"], device=dev), index_receiving, lo, hi, independent_index)
                count = min(n - 2, len(guided))
                points[-count:] = guided[:count]
            if resume_stroke and len(continuation):
                count = min(n - 2 - release_count, len(continuation))
                if count:
                    points[-count:] = continuation[:count]
            prep_count = 0
            if preparing_thumb:
                prep_count = min(n // 8, n - 2 - release_count)
                if prep_count:
                    approach = torch.as_tensor(s["index_motion_basis"][0, :, 3], device=dev)
                    points[-prep_count:] = thumb_preparation_plans(points[-prep_count:], start, approach, lo, hi)
            offset = 2 + release_count
            receiver_count = 0 if receiver_plans is None else min(n - offset, len(receiver_plans))
            for proposals in (receiver_plans, yield_plans, archive_plans, carry_plans):
                if proposals is not None:
                    count = min(n - offset, len(proposals))
                    points[offset:offset + count] = proposals[:count]
                    offset += count
            if a.pulse_fraction > 0 and a.fingerpass_weight > 0:
                pl_m = min(int(a.pulse_fraction * n), n - offset)
                pl_fp_t, pl_fp_d = int(s["fp_target"]), float(s["fp_dir"])
                pl_involved = sorted({pl_fp_t - 1, pl_fp_t} | ({pl_fp_t - 2} if pl_fp_d > 0 else {pl_fp_t + 1}))  # 0-based fingers
                pl_pool = torch.tensor([j for f in pl_involved for j in FINGER_JOINTS[f]], device=dev)
                pl_count = torch.randint(1, 4, (pl_m,), device=dev)
                pl_knot_t = torch.arange(a.knots, device=dev, dtype=torch.float32)
                pl_pulse = torch.zeros(pl_m, a.knots, 22, device=dev)
                for k in range(3):
                    pl_joint = pl_pool[torch.randint(0, len(pl_pool), (pl_m,), device=dev)]
                    pl_amp = (torch.rand(pl_m, device=dev) * 0.75 + 0.25) * a.pulse_amplitude * torch.sign(torch.rand(pl_m, device=dev) - 0.5)
                    pl_amp = torch.where(pl_count > k, pl_amp, torch.zeros_like(pl_amp))
                    pl_centre = torch.rand(pl_m, device=dev) * (a.knots - 1)
                    pl_width = torch.rand(pl_m, device=dev) + 0.5
                    pl_bump = torch.exp(-0.5 * ((pl_knot_t[None] - pl_centre[:, None]) / pl_width[:, None]) ** 2)
                    pl_step = (pl_knot_t[None] >= pl_centre[:, None].floor()).float()
                    pl_shape = torch.where((torch.rand(pl_m, device=dev) < 0.5)[:, None], pl_bump, pl_step)
                    pl_pulse[torch.arange(pl_m, device=dev), :, pl_joint] += pl_amp[:, None] * pl_shape
                points[n - pl_m:] = (mean[None] + pl_pulse).clamp(lo, hi)
            if a.drive_receiver and yielding:
                points = bounded_receiver_steps(points, start)
            if thumb_scale is not None:
                points[1:, :, :5] = (mean[:, :5] + (points[1:, :, :5] - mean[:, :5]) * thumb_scale).clamp(lo[:5], hi[:5])
            timed("restore_s", restore, s)
            prev, initial_pos, initial_axis = heading()
            if preparing_thumb:
                half_shaft = PEN["length"] / 2 - PEN["radius"]
                thumb_offset = env.robot.data.body_pos_w[:, env.tip_frames[0]] - env.pen.data.root_pos_w
                initial_thumb_gap = thumb_shaft_distance(thumb_offset, initial_axis, half_shaft)
                prep_supported = torch.ones(n, device=dev, dtype=torch.bool)
                confirmed_receiver = torch.zeros_like(prep_supported)
            initial_distance = (initial_pos - ref).norm(dim=-1) if a.middle_yield_recenter else None
            total = torch.zeros(n, device=dev)
            contact_total = torch.zeros(n, device=dev)
            no_contact_steps = torch.zeros(n, dtype=torch.long, device=dev)
            grip_excess = torch.zeros(n, device=dev)
            if a.relative_rotation:
                force0, _ = env._finger_forces()
                pair_angle, pair_id = finger_pair_frame(env.robot.data.body_pos_w[:, env.tip_frames, :2], force0)
            speed_error = torch.zeros(n, device=dev)
            steady_total = torch.zeros(n, device=dev)
            if a.fingerpass_weight > 0:
                fp_desired = torch.as_tensor(s["fp_desired"], device=dev)
                fp_target = int(s["fp_target"])
                fp_turned = float(s["fp_turned"])
                fp_match = torch.zeros(n, device=dev)
                fp_in_target = torch.zeros(n, device=dev)
                fp_pivot = fp_target - 1 if float(s["fp_dir"]) > 0 else fp_target
                fp_pivot_cost = torch.zeros(n, device=dev)
            bad = torch.zeros(n, dtype=torch.bool, device=dev)
            pen_max = torch.zeros(n, device=dev)
            peak_axis_z = torch.zeros(n, device=dev)
            peak_drift = torch.zeros(n, device=dev)
            peak_speed = torch.zeros(n, device=dev)
            peak_sag = torch.zeros(n, device=dev)
            mean_x_offset = torch.zeros(n, device=dev)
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
            thumb_score = torch.zeros(n, device=dev) if seeking_thumb or index_stage else None
            handover_events = torch.zeros(n, dtype=torch.long, device=dev)
            handover_gaps = torch.zeros_like(handover_events)
            no_pinch_steps = torch.zeros_like(handover_events)
            if yielding:
                previous_pinch = handover.pair_ticks > 0
                smooth_score = torch.zeros(n, device=dev)
            if roll_mode:
                roll_tracker = SupportedRoll(n, dev, CONTROL_DT).restore(s)
            receiver_samples = [] if clearing else None
            for knot in range(a.knots):
                begin = start.expand(n, -1) if knot == 0 else points[:, knot - 1]
                for k in range(K):
                    executing = knot == 0 and k < EXEC
                    roll_contacts = torch.ones(n, 5, device=dev, dtype=torch.bool) if roll_mode else None
                    pen_max = torch.maximum(pen_max, step(begin + (points[:, knot] - begin) * (k + 1) / K,
                                                          receiver_samples if executing else None, roll_contacts))
                    h, pos, axis = heading()
                    peak_axis_z = torch.maximum(peak_axis_z, axis[:, 2].abs())
                    drift = (pos[:, :2] - ref[:2]).norm(dim=-1)
                    peak_drift = torch.maximum(peak_drift, drift)
                    peak_speed = torch.maximum(peak_speed, env.pen.data.root_lin_vel_w.norm(dim=-1))
                    peak_sag = torch.maximum(peak_sag, ref[2] - pos[:, 2])
                    mean_x_offset += (pos[:, 0] - ref[0]).abs() / (a.knots * K)
                    delta = plan_sign * (torch.remainder(h - prev + math.pi, 2 * math.pi) - math.pi)
                    total += delta
                    heading_deltas.append(delta)
                    credited = delta
                    if a.contact_rotation or handover is not None or a.grip_force_weight > 0 or a.relative_rotation:
                        path_force, _ = env._finger_forces()
                    if a.grip_force_weight > 0:
                        grip_excess += grip_force_excess(path_force, a.grip_force_target_n) * (2 if executing else 1)
                    if a.contact_rotation:
                        credited, loaded = contact_rotation_increment(delta, path_force)
                        no_contact_steps += (~loaded).long()
                    if seeking_thumb:
                        previous_owner = handover.owner
                    if a.pinch_rotation or roll_mode:
                        transfer = handover.advance(path_force, env.finger_normal_vectors(), axis, delta)
                        credited = pinch_rotation_increment(delta, transfer['pinch'])
                    if roll_mode:
                        carried, pivot = roll_tracker.advance(transfer["pinch"], previous_pinch, roll_contacts, delta,
                                                             axis[:, 2], a.target_rps * math.tau * CONTROL_DT)
                        supported = carried | pivot
                        credited = torch.where(supported, delta, delta.clamp_max(0))
                    if a.relative_rotation:
                        angle_now, pair_now = finger_pair_frame(env.robot.data.body_pos_w[:, env.tip_frames, :2], path_force)
                        credited = relative_rotation_increment(credited, a.sign, angle_now, pair_now, pair_angle, pair_id)
                        pair_angle, pair_id = angle_now, pair_now
                    drive_delta = credited if a.relative_rotation else delta
                    if a.fingerpass_weight > 0:
                        fp_nodes = finger_nodes()
                        fp_sides, fp_near, fp_clear = finger_sides(fp_nodes, pos, axis, HALF_SHAFT)
                        if a.pivot_weight > 0:
                            pivot_off = ((fp_nodes[:, fp_pivot, 1:3].mean(1) - pos) * axis).sum(-1).abs()
                            fp_pivot_cost += ((fp_near[:, fp_pivot].clamp(max=0.06) - 0.016).clamp(min=0)
                                              + (pivot_off - 0.04).clamp(min=0)) / (a.knots * K)
                        # Sides only matter once the pen has turned toward the next slot; the base
                        # rotation reward drives the turn itself.
                        fp_progress = ((fp_turned + total) / math.radians(a.pass_turn_deg)).clamp(0, 1)
                        fp_match += (0.3 + 0.7 * fp_progress) * side_match(fp_clear, fp_desired) / (a.knots * K)
                        if knot == a.knots - 1:
                            fp_in_target += ((slot_from_sides(fp_sides) == fp_target) & (fp_progress >= 1)).float() / K
                    contact_total += credited
                    credited_deltas.append(credited)
                    steady_total += credited.clamp(max=a.target_rps * math.tau * CONTROL_DT)
                    speed_error += (drive_delta / CONTROL_DT - a.target_rps * 2 * math.pi).square() / (a.knots * K)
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
                        if not (a.pinch_rotation or roll_mode):
                            transfer = handover.advance(path_force, env.finger_normal_vectors(), axis, delta)
                        no_pinch_steps += (~transfer['pinch'].any(-1)).long()
                        # A complete ordered event has bounded credit. Static
                        # squeezing after acquisition earns no ongoing bonus.
                        feature = (transfer["drive_increment"] + .25 * transfer["completed"]
                                   - CONTROL_DT * (transfer["premature"] + .25 * transfer["lingering"])
                                   - .25 * transfer["lost_sequence"]
                                   + .2 * CONTROL_DT * transfer["acquisition_quality"])
                        valid = alive if a.feasibility_first else ~step_bad
                        if preparing_thumb and executing:
                            overlap = handover.pending == THUMB_INDEX
                            confirmed_receiver |= overlap
                            pinch = transfer["pinch"]
                            prep_supported &= valid & (pinch[:, INDEX_MIDDLE] | (confirmed_receiver & pinch[:, THUMB_INDEX]))
                            if k == EXEC - 1:
                                thumb_offset = env.robot.data.body_pos_w[:, env.tip_frames[0]] - env.pen.data.root_pos_w
                                thumb_gain = initial_thumb_gap - thumb_shaft_distance(thumb_offset, axis, half_shaft)
                                prep_score = thumb_preparation_score(thumb_gain, total, path_force[:, 0] > .01,
                                    confirmed_receiver & pinch[:, THUMB_INDEX], prep_supported, target_exec_angle)
                        if roll_mode:
                            feature = torch.where(supported, feature, feature.clamp_max(0))
                        near = 2 if knot == 0 and k < EXEC else 1
                        handover_score += torch.where(valid, feature, 0) * near
                        if seeking_thumb:
                            offset = env.robot.data.body_pos_w[:, env.tip_frames[0]] - env.pen.data.root_pos_w
                            feature = thumb_return_feature(transfer, previous_owner, path_force, offset, axis,
                                                           delta, PEN["length"] / 2 - PEN["radius"],
                                                           clearing, driving_with_thumb)
                            if driving_with_thumb and executing:
                                near = 5
                            thumb_score += torch.where(valid, feature, 0) * near
                        if yielding:
                            feature = middle_yield_score(transfer["pinch"], path_force, drive_delta, previous_pinch,
                                                         a.target_rps * math.tau * CONTROL_DT,
                                                         supported if roll_mode else None,
                                                         None if receiver == THUMB_RING else receiver)
                            if receiver is not None:
                                receiving = transfer["pinch"][:, receiver] & previous_pinch[:, receiver]
                                if roll_mode:
                                    receiving &= carried
                                advance = drive_delta.clamp(0, a.target_rps * math.tau * CONTROL_DT)
                                feature += 100 * advance * receiving - 1.6 * ~receiving
                                feature -= .55 * path_force[:, donor].clamp(max=4.) * receiving
                            if a.middle_yield_recenter and owner == THUMB_INDEX:
                                # Prefer carrying an opposed pinch out of the reach limit.
                                gain = initial_distance - (pos - ref).norm(dim=-1)
                                feature += 300 * gain.clamp(-.02, .02) * transfer["pinch"][:, THUMB_INDEX]
                            smooth_score += torch.where(valid, feature, 0) * (3 if executing else 1)
                            previous_pinch = transfer["pinch"]
                        if index_stage and not yielding:
                            offset = env.robot.data.body_pos_w[:, env.tip_frames[0]] - env.pen.data.root_pos_w
                            feature = thumb_index_feature(transfer, path_force, offset, axis, delta,
                                                          PEN["length"] / 2 - PEN["radius"], index_receiving, independent_index)
                            thumb_score += torch.where(valid, feature, 0) * (4 if executing else 1)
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
            rotation_reward = contact_total if a.contact_rotation or a.pinch_rotation or a.relative_rotation else total
            score = (
                rotation_reward.clamp(max=remaining) * a.rotation_weight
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
                score -= rotation_reward * a.rotation_weight
                score -= a.speed_weight * speed_error
            if a.continuous and a.continuous_objective == "steady":
                score += (steady_total - rotation_reward) * a.rotation_weight
            signed_deltas = torch.stack(heading_deltas)
            credited_signed_deltas = torch.stack(credited_deltas)
            reverse_excess = execution_reverse_excess(
                signed_deltas, EXEC, math.radians(a.exec_reverse_tolerance_deg))
            score -= a.exec_reverse_weight * reverse_excess
            tilt_excess = path_tilt_excess(peak_axis_z, math.radians(a.path_tilt_reference_deg))
            score -= a.path_tilt_weight * tilt_excess
            score -= a.path_drift_weight * (peak_drift - 0.035).clamp(min=0)
            if a.fingerpass_weight > 0:
                score += a.fingerpass_weight * (fp_match + 3 * fp_in_target)
                score -= a.pivot_weight * fp_pivot_cost
                if a.receiver_weight > 0 and (float(s["fp_dir"]) < 0 or not a.receiver_return_only):
                    fp_receiver = FINGER_JOINTS[fp_target if float(s["fp_dir"]) > 0 else fp_target - 1]
                    fp_ready = [fp_receiver[0], fp_receiver[2]]  # MCP flexion and PIP
                    # Ready = the index finger's start posture; the start grasp parks ring and pinky folded away, which is not ready.
                    score -= a.receiver_weight * (points[:, :, fp_ready] - env.grasp_targets[[5, 7]]).square().mean((1, 2))
                if a.turn_cap_deg > 0:
                    cap = math.radians(a.turn_cap_deg) - fp_turned
                    score -= a.rotation_weight * ((rotation_reward - max(cap, 0.0)).clamp(min=0) + (total - cap).clamp(min=0))
            if a.posture_weight > 0:
                score -= a.posture_weight * (points[:, :, POSTURE_JOINTS] - env.grasp_targets[POSTURE_JOINTS]).square().mean((1, 2))
            score -= a.centre_x_weight * mean_x_offset
            score -= a.pen_speed_weight * (peak_speed - a.pen_speed_reference).clamp(min=0)
            score -= a.pen_sag_weight * (peak_sag - 0.015).clamp(min=0)
            # Mean per-step squeeze above the target; executed steps count double.
            score -= a.grip_force_weight * grip_excess / (a.knots * K + EXEC)
            recent_progress = safe_execution_rotation if a.feasibility_first else credited_signed_deltas[:EXEC].sum(0)
            score += a.exec_progress_weight * recent_progress
            score += a.handover_weight * handover_score
            if preparing_thumb:
                score += prep_score
            if seeking_thumb or index_stage:
                score += 6 * thumb_score
            if yielding:
                score += 6 * smooth_score
            if clearing:
                receiver_gaps = (~torch.stack(receiver_samples)).sum(0)
                score -= 60 * (receiver_gaps > 0) + 8 * receiver_gaps
            if a.feasibility_first and (not a.continuous or a.continuous_objective == "uncapped"):
                score += (safe_rotation.clamp(max=remaining) - rotation_reward.clamp(max=remaining)) * a.rotation_weight
            score = torch.where(bad, score - 1000, score)
            order = survival_order(score, safe_prefix_steps) if a.feasibility_first else score.argsort(descending=True)
            winner = int(order[0])
            priority = int(safe_prefix_steps[winner]) if a.feasibility_first else 0
            valid_recent = signed_deltas[:EXEC].sum(0)[safe_prefix_steps == a.knots * K]
            generation_diagnostics.append(dict(
                generation=gen, feasible_horizon_count=int((~bad).sum()),
                release_proposal_count=release_count,
                receiver_proposal_count=receiver_count,
                winner_receiver_proposal=2 + release_count <= winner < 2 + release_count + receiver_count,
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
                    "thumb_receiver_gaps_in_execution": int(receiver_gaps[winner]) if clearing else None,
                    "handover_score": float(a.handover_weight * handover_score[winner]),
                    "owner_pinch_drive_rad": float(handover_drive[winner]),
                    "qualified_handover_events": int(handover_events[winner]),
                    "premature_release_control_steps": int(handover_gaps[winner]),
                    "selected_release_proposal": 2 <= winner < 2 + release_count,
                    "thumb_preparation": dict(proposal_count=prep_count, selected_proposal=winner >= n - prep_count,
                        shaft_distance_gain_mm=float(thumb_gain[winner] * 1000), supported=bool(prep_supported[winner]),
                        score=float(prep_score[winner])) if preparing_thumb else None,
                    "selected_receiver_proposal": 2 + release_count <= winner < 2 + release_count + receiver_count,
                    "no_pinching_pair_control_steps": int(no_pinch_steps[winner]) if handover is not None else None,
                }, priority)
            elite = points[order[: max(8, n // 8)]]
            if a.sampler == "icem":
                retained = elite.clone()
            mean = 0.25 * mean + 0.75 * elite.mean(0)
            std = (0.25 * std + 0.75 * elite.std(0)).clamp(min=0.04)
        warm = best[1]
        response_data = dict(
            thumb_return_active=seeking_thumb, thumb_index_active=index_stage, next_stroke_active=resume_stroke,
            preparing_thumb=bool(preparing_thumb), early_thumb_reception=bool(early_thumb_reception),
            middle_yield_active=yielding, drive_receiver_pair=receiver, drive_receiver_donor=donor,
            points=warm.cpu().tolist(), score=best[0], predicted_after_exec=best[2],
            prediction_steps=EXEC,
            execution_rotation=best[3],
            predicted_safety=best[4], generations=generation_diagnostics,
            exec_reverse_weight=a.exec_reverse_weight,
            exec_reverse_tolerance_deg=a.exec_reverse_tolerance_deg,
            exec_progress_weight=a.exec_progress_weight,
            grip_force_weight=a.grip_force_weight, grip_force_target_n=a.grip_force_target_n, relative_rotation=a.relative_rotation, pen_speed_weight=a.pen_speed_weight, pen_sag_weight=a.pen_sag_weight, fingerpass_weight=a.fingerpass_weight, centre_x_weight=a.centre_x_weight, posture_weight=a.posture_weight, rotation_weight=a.rotation_weight,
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
        env.grasp_targets.expand(n, -1),
    )
    assert bool(valid[0]), "Actor initial grasp is invalid"
    targets = env.grasp_targets.clone()
    ref = state()["pen"][:3].copy()
    video = None
    if cfg.record_video:
        from isaac_video import IsaacVideoRecorder
        video = IsaacVideoRecorder(env, a.out, a.seed, CONTROL_DT, ref)
    prev, _, _ = heading()
    net = 0.0
    hold = 0
    dropped = False
    new_tracker = lambda: SlotTracker(min_turn=math.radians(a.pass_turn_deg), carry=a.pass_turn_deg > 120)
    slot_tracker = new_tracker() if a.fingerpass_weight > 0 else None
    keys = ("q", "pen_pos", "pen_quat", "pen_axis", "pen_linvel", "pen_angvel", "finger_force", "physx_penetration", "tip_pos", "finger_nodes")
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
    actor_roll = SupportedRoll(1, dev, CONTROL_DT) if a.middle_yield_roll else None
    handover_log = []
    index_stroke_active = False
    previous_index_only = False
    index_only_drive = 0.0
    index_thumb_handoff = False
    completed_from_pair = -1

    def record():
        global prev, net, hold, dropped, peak, violation, max_tilt
        global previous_index_only, index_only_drive, index_thumb_handoff, completed_from_pair
        h, pos, axis = heading()
        signed_delta = a.sign * (torch.remainder(h - prev + math.pi, 2 * math.pi) - math.pi)
        net += float(signed_delta[0])
        prev = h.clone()
        net_angles.append(net)
        per, _ = env._finger_forces()
        if actor_handover is not None and log['q']:
            previous_pair = actor_handover.pair_ticks > 0 if actor_roll is not None else None
            if a.anticipate_thumb or a.ring_receiver:
                previous_owner = actor_handover.owner
            transfer = actor_handover.advance(per, env.finger_normal_vectors(), axis, signed_delta)
            if a.ring_receiver:
                if bool(transfer["completed"][0]):
                    completed_from_pair = int(previous_owner[0])
                elif bool((transfer["lost_sequence"] | transfer["acquired"])[0]):
                    completed_from_pair = -1
            if a.anticipate_thumb and bool(transfer["completed"][0]):
                index_thumb_handoff |= int(previous_owner[0]) == INDEX_MIDDLE and int(transfer["owner"][0]) == THUMB_INDEX
            if actor_roll is not None:
                contact = np.all(np.asarray(physics_forces[-DECIMATION:]) > .01, axis=0)
                actor_roll.advance(transfer["pinch"], previous_pair, torch.as_tensor(contact, device=dev)[None],
                                   signed_delta, axis[:, 2], a.target_rps * math.tau * CONTROL_DT)
            if index_stroke_active:
                index_only = bool(transfer['pinch'][0, THUMB_INDEX]) and bool((per[0, 2:] <= .01).all())
                if previous_index_only and index_only:
                    index_only_drive += float(signed_delta[0])
                previous_index_only = index_only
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
            env.robot.data.body_pos_w[:, env.tip_frames],
            finger_nodes(),
        )
        if slot_tracker is not None:
            sides_now, _, _ = finger_sides(vals[-1], pos, axis, HALF_SHAFT)
            if slot_tracker.update(sides_now[0].cpu(), int(slot_from_sides(sides_now)[0]), len(log["q"]) / 60,
                                   slot_tracker.direction * float(signed_delta[0])):
                print(json.dumps(dict(fingerpass=slot_tracker.passes[-1], next_target=slot_tracker.target)), flush=True)
        for k, v in zip(keys, vals):
            log[k].append(v[0].detach().cpu().numpy().copy())
        if video is not None:
            video.capture()

    record()
    max_steps = math.ceil(a.seconds / CONTROL_DT)
    executed_steps = 0
    open_loop = None if a.open_loop_targets is None else torch.tensor(np.load(a.open_loop_targets), device=dev)
    open_start = prefix_blocks if a.thumb_return_prefix else 0   # replayed blocks run first, state-checked
    for i in range(math.ceil(max_steps / EXEC)):
        if open_loop is not None and i >= open_start:
            for j in range(min(len(open_loop), max_steps - executed_steps)):
                targets = open_loop[j]
                peak = max(peak, float(step(targets[None])[0]))
                record()
                executed_steps += 1
                if dropped:
                    termination_reason = "dropped"
                    break
            break
        cycle_started = time.perf_counter()
        request = a.out / f"request-{i:04d}.npz"
        temp = request.with_suffix(".tmp.npz")
        transfer_state = actor_handover.export() if actor_handover is not None else {}
        if actor_roll is not None:
            transfer_state.update(actor_roll.export())
        if a.thumb_return and (int(actor_handover.pending[0]) == THUMB_MIDDLE
                               or int(actor_handover.owner[0]) == THUMB_MIDDLE):
            transfer_state['thumb_geometry_basis'] = return_motion_basis(env, a.sign)
        if a.thumb_index_at_stall:
            transfer_state['index_only_drive_rad'] = index_only_drive
        if a.thumb_index_at_stall and (not a.thumb_return_prefix or i >= prefix_blocks):
            if a.anticipate_thumb:
                transfer_state["index_thumb_handoff"] = index_thumb_handoff
            transfer_state['index_motion_basis'] = return_motion_basis(env, a.sign, bridge=1, include_reach=True,
                                                                      clear_helpers=independent_index,
                                                                      carry_toward=torch.as_tensor(ref, device=dev) if a.middle_yield_recenter else None,
                                                                      receiver_pivot=a.drive_receiver)
            if a.ring_receiver:
                holder = int(actor_handover.owner[0])
                transfer_state['completed_from_pair'] = completed_from_pair
                if holder in (MIDDLE_RING, THUMB_RING):
                    transfer_state['ring_motion_basis'] = return_motion_basis(env, a.sign, bridge=3, receiver_pivot=True)
                if holder == THUMB_MIDDLE and completed_from_pair == THUMB_RING:
                    transfer_state['thumb_pivot_basis'] = return_motion_basis(env, a.sign, bridge=0,
                                                                             receiver_pivot=True, donor=3)
        if slot_tracker is not None and i == a.tracker_reset_block:
            slot_tracker = new_tracker()
            slot_tracker.desired = desired_sides(finger_sides(finger_nodes(), *heading()[1:], HALF_SHAFT)[0][0].cpu(), 1, 2)
        if slot_tracker is not None:
            fp_scale = 1.0
            if a.fp_desired_scale and i >= int(a.fp_desired_scale[0]):
                if i == int(a.fp_desired_scale[0]):
                    fp_scale_passes = len(slot_tracker.passes)
                if len(slot_tracker.passes) == fp_scale_passes:
                    fp_scale = a.fp_desired_scale[1]
            transfer_state.update(fp_desired=slot_tracker.desired.numpy() * fp_scale, fp_target=slot_tracker.target,
                                  fp_turned=slot_tracker.turned, fp_dir=slot_tracker.direction)
        np.savez(temp, **state(), targets=targets.cpu().numpy(), ref=ref, net=net, **transfer_state)
        temp.replace(request)
        index_thumb_handoff = False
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
        index_stroke_active = plan.get('thumb_index_active', False)
        if not index_stroke_active:
            previous_index_only = False
            index_only_drive = 0.0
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
        grip_force_weight=a.grip_force_weight, grip_force_target_n=a.grip_force_target_n, relative_rotation=a.relative_rotation, pen_speed_weight=a.pen_speed_weight, pen_sag_weight=a.pen_sag_weight, fingerpass_weight=a.fingerpass_weight, centre_x_weight=a.centre_x_weight, posture_weight=a.posture_weight, rotation_weight=a.rotation_weight,
        path_tilt_weight=a.path_tilt_weight,
        path_tilt_reference_deg=a.path_tilt_reference_deg,
        path_drift_weight=a.path_drift_weight,
        feasibility_first=a.feasibility_first,
        contact_rotation=a.contact_rotation,
        handover_weight=a.handover_weight,
        handover_min_drive_deg=a.handover_min_drive_deg,
        handover_release_proposals=a.handover_release_proposals,
        pinch_rotation=a.pinch_rotation,
        thumb_return=a.thumb_return, thumb_index_at_stall=a.thumb_index_at_stall,
        anticipate_thumb=a.anticipate_thumb,
        thumb_index_stroke_deg=a.thumb_index_stroke_deg, thumb_index_allow_support=a.thumb_index_allow_support,
        drive_receiver=a.drive_receiver, ring_receiver=a.ring_receiver, middle_yield=a.middle_yield, middle_yield_roll=a.middle_yield_roll, middle_yield_recenter=a.middle_yield_recenter, stroke_library=str(a.stroke_library) if a.stroke_library else None,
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
    if slot_tracker is not None:
        report["fingerpass_passes"] = slot_tracker.passes
        report["tracker_reset_time_s"] = max(a.tracker_reset_block, 0) / 10
        report["pass_turn_deg"] = a.pass_turn_deg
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
    waits, cycles = waits or [0.0], cycles or [0.0]
    report["mean_plan_wait_s"] = float(np.mean(waits))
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
