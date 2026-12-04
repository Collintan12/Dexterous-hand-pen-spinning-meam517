# FingerPass v3 (saved 2026-12-03)

Sharpa Wave hand, Isaac Lab / PhysX, thumb not involved. One round = slots 12 -> 23 -> 34 -> 23 -> 12.
v3 = a faster reference round (4.15 s instead of 5.9 s) whose four passes and round closure all meet the
definition, and a looping RL tracking policy trained on it.

## What is here
- `mpc_chain_r4-seg8-seed2815/` — accepted MPC command chain. 0–11.6 s lead-in, 11.6–17.52 s the v2 round,
  17.52–21.67 s the v3 round: passes at 18.85 / 19.68 / 20.65 / 21.67 s (1.33 / 0.83 / 0.97 / 1.02 s, turns
  181 / 144 / 159 / 181 deg, heading closure 15 deg, free flight <= 0.12 s, peak finger force 7–12 N).
- `rl/ref_v3_round2_L0.3.npz` — that round as the RL tracking reference (253 steps at 60 Hz).
- `rl/model_v3a_1199.pt` — tracking policy, 1200 PPO iterations, 4096 environments.
- `rl/model_v3b_polished_1798.pt` — the same policy after 600 more iterations with penalties on finger force
  above 6 N, penetration and free flight. This is the policy to use.
- `rl/eval_120s_32envs_summary_and_4envs/` (summary.json for all 32, trajectories for 4) — mass and friction randomised +-5 %, 120 s each: 32 of 32 without a drop, 27–28 rounds
  each (4.2 s per round); 3633 of 3636 passes and 892 of 893 rounds meet every per-pass / per-round rule.
  Pass durations 1.13 / 1.06 / 0.88 / 1.13 s. Finger force median 7.1 N, max 20.9 N. Penetration median 1.6 mm,
  max 2.3 mm (above the 1.5 mm limit of rule D7).
- `rl/rl_v3_loop_25s.mp4` — closed-loop video of the polished policy (v3b), 6 rounds in 25 s; `rl/rl_v3c_robust_loop_25s.mp4` — the same for the robust policy (v3c).
- `pens/` — tests with other pen lengths, radii and masses, and the per-pen fine-tuned policies (see pens/README.md).
- `definition_check.txt` — the definition D1–D8 and per-pass verdicts (MPC chain and RL env00; checked with
  FP_TURN_MIN=120 because the tracker carries each pass's offset from 180 deg into the next pass).
- `code/` — snapshot of pen/mpc, pen/rl, pen/sim, launch scripts, the hardware watchdog, and `tracked_changes.patch`.

## What changed from v2
- Planner: one process with `--population 1024` (two concurrent planners are ~3x slower each).
- `--receiver-weight 100 --receiver-return-only`: on the return passes the finger that takes the pen next is kept
  in the index finger's ready posture (the v2 return pass stalled because the index finger was curled into the palm).
- Search config (EXTRA for stitch2.py):
  `--path-tilt-weight 30 --path-tilt-reference-deg 35 --turn-cap-deg 195 --pass-turn-deg 150 --tracker-reset-block 116
   --pivot-weight 2000 --pulse-fraction 0.4 --population 1024 --receiver-weight 100 --receiver-return-only`

## Known shortfalls
- Penetration slightly above the 1.5 mm limit; peak finger force up to ~21 N.
- One reference round, one pen. Passes are fast squeeze-and-swing motions (peak ~1000 deg/s).

## Robust policy (v3c) — use this one
- `rl/model_v3c_robust_2497.pt` — `model_v3b_polished_1798.pt` fine-tuned for 700 iterations with mass and friction
  randomised +-30 % (`--resume ... --randomize 0.3 --set force_weight=0.01 free_weight=0.1 penetration_weight=400`).
- Why: v3b dropped the pen in the first 0.6–1.4 s in 4 of 32 environments at +-15 % and 7 of 32 at +-30 % mass/friction,
  and once after 207 s in the 300 s run at +-5 % (v2 had no drops in the same tests).
- v3c, 32 environments x 120 s (`rl/eval_v3c_120s_32envs_rand*/summary.json`):
  +-15 %: no drop, 27–28 rounds each; +-30 %: no drop, 27–28 rounds each;
  +-5 %: 31 of 32 without a drop, one dropped at 1.7 s (start of the first pass).
  99.7 % of passes and ~99 % of rounds meet every per-pass / per-round rule; finger force median 6.7 N, max 19–22 N;
  penetration median 1.2–1.7 mm, max 2.6 mm (rule D7 limit is 1.5 mm).
