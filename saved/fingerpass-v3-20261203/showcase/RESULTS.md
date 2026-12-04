# FingerPass on the Sharpa Wave hand — results (simulation, 2026-12-04)

**Task.** FingerPass with the thumb not involved: the pen is passed through the finger gaps
12 → 23 → 34 → 23 → 12 (1 = index … 4 = pinky); each pass swings the pen about half a turn around the finger the
two gaps share. One out-and-back sequence is one round. Isaac Lab / PhysX, original Sharpa Wave model.

**Method.** (1) The motion is written as eight checkable rules (order, half turn, pen stays flat, pen stays on the
pivot finger and is not thrown, no thumb, fluent, no drop / small penetration, heading closes after a round).
(2) A sampling MPC (iCEM, 1024 parallel physics rollouts per step, no learning) searches one pass at a time; accepted
passes are replayed with state verification and stitched into a reference round. (3) A PPO policy tracks that round
with a residual on the reference joint targets, reference-state initialisation and early termination, and loops it.
(4) The policy is fine-tuned with penalties on finger force, penetration and free flight, and with wide mass and
friction randomisation.

![one round](fingerpass_one_round_keyframes.png)

## Main numbers (recommended policy: v3 robust, `rl/model_v3c_robust_2497.pt`)
| | v2 | v3 robust |
|---|---|---|
| time per round | 5.9 s | 4.2 s |
| passes meeting all rules | 74 % (84 % after polishing) | 99.7 % |
| long run, 300 s per environment | 32 of 32 environments, 1,600 rounds, no drop | 62 of 64 environments, 4,452 rounds, 2 drops |
| mass and friction ±30 %, 32 environments | no drop (60 s) | no drop (120 s) |
| finger force, median / max | 6.5 / 18 N (polished) | 6.7 / ~21 N |
| penetration, median | 1.0 mm (polished) | 1.2–1.9 mm |

![results](fingerpass_results.png)

## Other pens
Reference pen: 140 mm, radius 4.5 mm, 10 g. The v3 robust policy works as is for 120 and 160 mm (16/16 each) and
5 g (14/16). For a thinner (r 3.5 mm), thicker (r 5.5 mm), longer (180 mm) or heavier (20 g, 40 g) pen it fails as
is, and works after 15 minutes of fine-tuning on that pen with the same reference motion: 158 of 160 environments
without a drop over 120 s, at least 99.9 % of passes meeting all rules. Details in `../pens/README.md`.

## Video
`fingerpass_showcase.mp4` — 25 s of continuous rounds (side and top view), then six pens side by side (3 rounds).

## Limits
Simulation only. One reference round; passes are fast squeeze-and-swing motions (peak about 1000 deg/s) with finger
forces up to about 20 N on a 10 g pen. Penetration is slightly above the 1.5 mm rule on average. The v3 policy drops
the pen about once per 2,000 rounds. One policy per pen, not one policy for all pens.
