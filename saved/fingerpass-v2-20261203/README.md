# FingerPass v2 (saved 2026-12-03)

Sharpa Wave hand, Isaac Lab / PhysX, thumb not involved. One round = slots 12 -> 23 -> 34 -> 23 -> 12.
v2 = every pass is close to a half turn (>= 150 deg, offset from 180 carried to the next pass), so the pen heading
closes after each round and rounds can be chained.

## What is here
- `mpc_chain_r1-seg4-seed2503/` — accepted MPC command chain: lead-in 0–11.6 s (old round, not part of v2), then the
  v2 round: passes at 12.57 / 13.38 / 15.28 / 17.52 s (turns 202 / 172 / 182 / 165 deg, round = 5.9 s, heading closure 28 deg).
- `rl/ref_v2_round1_L0.2.npz` — that round cut out as the RL tracking reference (355 steps at 60 Hz).
- `rl/model_1499.pt` — tracking policy (PPO, rsl_rl, 4096 envs, 1500 iterations, ~45 min): residual on the reference
  joint targets, reference-state initialisation, early termination, seam between rounds blended over 0.4 s.
- `rl/eval_60s_16envs/` (summary.json for all 16 environments, trajectories for 4) — acceptance run, mass and friction randomised +-5 %: 14 of 16 environments complete
  10 rounds (41 passes) in 60 s without dropping; 2 dropped in the first 1.3 s (cold-start problem of the freshly
  created simulation, see eval_track.py warm-up). 416 of 575 passes meet every rule of the definition.
- `rl/rl_v2_loop_30s.mp4`, `rl/video_run_30s/` — 30 s closed-loop video, 5 rounds.
- `definition_check.txt` — definition D1–D8 and per-pass verdicts (MPC chain, and RL env00).
- Code: the repository itself (`pen/mpc`, `pen/rl`, `pen/sim`, `tools/`).

## Known shortfalls
- Pass 12->23: pen out of contact 0.17–0.20 s (limit 0.15 s). Pass 23->12: 2.2–2.5 s (limit 2.5 s), with ~0.9 s of hesitation.
- Grip force peaks 8–17 N. Passes are squeeze-then-snap (peak ~1000 deg/s).
- One reference round only; the MPC chain is best-of-seeds, the RL policy is the closed-loop controller.

## Commands (from pen/, after `source ../env.sh pen`)
    # MPC search config used for v2 (see pen/mpc/stitch.py; EXTRA appended to its BASE options)
    EXTRA="--path-tilt-weight 30 --path-tilt-reference-deg 35 --turn-cap-deg 195 --pass-turn-deg 150 \
           --tracker-reset-block 116 --pivot-weight 2000 --pulse-fraction 0.4 --population 1024 --receiver-weight 100"
    # train
    $ISAAC_PY rl/train_track.py --reference REF.npz --out OUT --envs 4096 --iterations 1500
    # evaluate (FP_TURN_MIN=140 FP_TURN_MAX=225 for the v2 half-turn rule)
    $ISAAC_PY rl/eval_track.py --reference REF.npz --checkpoint model_1499.pt --out OUT --envs 16 --seconds 60
    $ISAAC_PY rl/eval_track.py --reference REF.npz --checkpoint model_1499.pt --out OUT --seconds 30 --record-video

## Polished policy (v2b)
- `rl/model_v2b_polished_2198.pt` — `model_1499.pt` fine-tuned for 700 iterations with penalties on finger force above 6 N,
  penetration and free flight (`--resume model_1499.pt --set force_weight=0.01 free_weight=0.1 penetration_weight=400`).
- `rl/rl_v2b_loop_24s.mp4` — 24 s closed-loop video, 4 rounds.
- 32 randomised environments, 120 s each: no drop, 19–20 rounds each; passes meeting every rule 74 % -> 84 %;
  finger force median 11.6 -> 6.5 N (max 28.5 -> 18.1 N); penetration max 7.8 -> 1.7 mm; free flight per pass 0.08 -> 0.02 s.
- Long run of `model_1499.pt`: 32/32 environments, 300 s, 50 rounds each, no drop; also 32/32 at +-15 % and +-30 % mass/friction (60 s).
- Remaining shortfall: pass 23->12 takes ~2.2 s with close to 1 s in which the pen does not turn (index finger un-curling).
