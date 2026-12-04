# FingerPass v1 (saved 2026-12-03)

Sharpa Wave hand, Isaac Lab / PhysX, palm up, thumb not involved. Slots 12 -> 23 -> 34 -> 23 -> 12 = one round.

## What is here
- `fingerpass_v1_two_rounds.mp4` — two consecutive rounds (11.85 s), left close view, right top view.
- `mpc_chain_d2-seg12-seed1137/` — the accepted command chain (request/response per 0.1 s block, 234 blocks used):
  lead-in round (0–11.55 s, not clean) + round A (11.55–17.57 s) + round B (17.57–23.40 s).
- `mpc_replay_with_video/` — continuous physics replay of that chain with cameras (no resets), `trajectory.npz`, `report.json`.
- `definition_check.txt` — the FingerPass definition (D1–D8) and the per-pass verdict for this run.
- `rl/` — tracking-policy validation: references cut from round B (`ref_v1_round3.npz`) and rounds A+B,
  trained policy `model_1499.pt`, 16-environment evaluation, comparison video `rl_v1_vs_reference.mp4`.
- `code/` — snapshot of `pen/mpc`, `pen/rl`, `pen/sim` at save time, `tracked_changes.patch` (git diff against
  `base_commit.txt`).
- `stitch2.py`, `stitch_d2.txt`, `d2-stitch_log.json` — the definition-aware segment search and its log.

## Result against the definition
Rounds A and B: 7 of 8 passes meet every per-pass rule (1.1–2.1 s each, tilt <= 37 deg, pen on the pivot finger,
no thumb contact, no drop). Not met: pass 8 (23->12) leaves the pivot finger by ~15 mm more than allowed, and the pen
heading does not close after a round (72 and 111 deg off), because passes turned between 122 and 242 deg.
This is a best-of-seeds trajectory replayed open-loop with state verification, not a robust controller.
RL policy: follows one full round in 16/16 randomised environments, drops at the seam to the next round.

## Replay with video (from the repo root)
    export PEN_GRASP=$PWD/pen/sim/grasp_slot12.json
    ./run.sh continuous runs/v1-replay 0 --fast-runtime --thumb-noise-scale 0 --pen-speed-weight 20 \
      --path-drift-weight 200 --population 256 --generations 3 --fingerpass-weight 60 --posture-weight 20 \
      --centre-x-weight 1000 --pen-sag-weight 2000 --path-tilt-weight 30 --path-tilt-reference-deg 35 \
      --pivot-weight 2000 --turn-cap-deg 200 --seed 1137 --seconds 24.0 \
      --thumb-return-prefix $PWD/saved/fingerpass-v1-20261203/mpc_chain_d2-seg12-seed1137 240
