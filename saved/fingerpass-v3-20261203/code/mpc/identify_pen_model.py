"""Fit pen mass/friction scales to recorded 0.1 s transitions using PhysX.

Run with ISAAC_PY after env.sh pen. Does not edit the actor or model defaults.
The final chronological 20% of selected transitions are held out for validation.
These are effective simulation parameters, not measurements of a real pen.
"""

import argparse
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
from model_tools import set_pen_physics, transition_error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--mass-grid", nargs="+", type=float, default=[0.85, 1.0, 1.15])
    parser.add_argument("--friction-grid", nargs="+", type=float, default=[0.8, 1.0, 1.2])
    parser.add_argument("--max-transitions", type=int, default=40)
    parser.add_argument("--output", type=Path, required=True)
    if "--help" in sys.argv or "-h" in sys.argv:
        parser.print_help()
        return
    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if any(not math.isfinite(v) or v <= 0 for v in args.mass_grid + args.friction_grid):
        parser.error("Mass and friction scales must be finite and positive")
    if args.max_transitions < 10:
        parser.error("At least 10 transitions are required")
    if args.output.exists():
        parser.error("Choose a new output file; existing calibration is not overwritten")
    data = json.loads((args.run / "transitions.json").read_text())
    rows = data["transitions"]
    if len(rows) < 10:
        parser.error("The run must contain at least 10 complete transitions")
    selected = np.linspace(0, len(rows) - 1, min(len(rows), args.max_transitions), dtype=int)
    candidates = sorted(set(itertools.product(args.mass_grid, args.friction_grid)) | {(1.0, 1.0)})
    args.headless = True
    app = AppLauncher(args).app
    try:
        import torch
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sim"))
        from pen_env import PenSpinCfg, PenSpinEnv
        from spec import CONTROL_DT, SIM_DT, DECIMATION
        if not math.isclose(data["control_dt"], CONTROL_DT):
            raise ValueError("Recorded control period does not match this environment")
        cfg = PenSpinCfg()
        cfg.scene.num_envs = len(candidates)
        cfg.sim.device = args.device
        cfg.mass_range = (1.0, 1.0)
        cfg.friction_range = (1.0, 1.0)
        env = PenSpinEnv(cfg)
        set_pen_physics(env, [c[0] for c in candidates], [c[1] for c in candidates])
        n, device = env.num_envs, env.device
        losses = []
        # Normalize different units; fitting does not change task success criteria.
        scales = dict(position_m=0.002, orientation_rad=0.1, linear_velocity_m_s=0.1,
                      angular_velocity_rad_s=1.0, joint_rmse_rad=0.05)
        for count, idx in enumerate(selected):
            row = rows[idx]
            state = row["start"]
            q = torch.tensor(state["q"], device=device).expand(n, -1)
            qd = torch.tensor(state["qd"], device=device).expand(n, -1)
            pen = torch.tensor(state["pen"], device=device).expand(n, -1).clone()
            pen[:, :3] += env.scene.env_origins
            env.robot.write_joint_state_to_sim(env._to_isaac(q), env._to_isaac(qd))
            env.pen.write_root_state_to_sim(pen)
            env.scene.update(dt=0.0)
            start = torch.tensor(row["targets"], device=device)
            point = torch.tensor(row["point"], device=device)
            for step in range(data["exec_steps"]):
                target = start + (point - start) * (step + 1) / data["knot_steps"]
                env.robot.set_joint_position_target(env._to_isaac(target.expand(n, -1)))
                for _ in range(DECIMATION):
                    env.scene.write_data_to_sim()
                    env.sim.step(render=False)
                    env.scene.update(dt=SIM_DT)
            pred_pen = env.pen.data.root_state_w.clone()
            pred_pen[:, :3] -= env.scene.env_origins
            pred_pen, pred_q = pred_pen.cpu().numpy(), env._q().cpu().numpy()
            batch = [transition_error(dict(pen=pred_pen[j], q=pred_q[j]), row["actual"]) for j in range(n)]
            losses.append([sum((e[k] / scales[k]) ** 2 for k in scales) for e in batch])
            if count % 10 == 0:
                print(f"Replayed {count + 1}/{len(selected)} transitions", flush=True)
        losses = np.asarray(losses)
        split = int(len(selected) * 0.8)
        train = losses[:split].mean(axis=0)
        validation = losses[split:].mean(axis=0)
        if not np.isfinite(losses).all():
            raise ValueError("Nonfinite model predictions; calibration rejected")
        best = int(train.argmin())
        nominal = candidates.index((1.0, 1.0))
        improves = best != nominal and validation[best] < validation[nominal]
        report = dict(
            source_run=str(args.run.resolve()),
            fit_transition_indices=selected[:split].tolist(),
            validation_transition_indices=selected[split:].tolist(),
            error_normalizers=scales,
            candidates=[dict(mass_scale=c[0], friction_scale=c[1], train_loss=float(train[j]),
                             validation_loss=float(validation[j])) for j, c in enumerate(candidates)],
            best_training_candidate=best,
            improves_validation_over_nominal=bool(improves),
            suggested_model_parameters=dict(model_mass_scale=candidates[best][0],
                                            model_friction_scale=candidates[best][1]) if improves else None,
            notes=["Chronological holdout from one run; validate on other seeds before adopting.",
                   "Prediction reset omits solver contact history; fitting can absorb this discrepancy.",
                   "Only pen mass/inertia and pen material are fitted; actor physics is never changed.",
                   "Better prediction error does not by itself prove sustained spinning."],
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2), flush=True)
    finally:
        app.close()


if __name__ == "__main__":
    main()
