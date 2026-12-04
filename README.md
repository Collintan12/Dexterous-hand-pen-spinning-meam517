<div align="center">

**English** | [简体中文](README.zh-CN.md)

# FingerPass Pen Spinning · Sharpa Wave Dexterous Hand

**Dexterous pen spinning (FingerPass) on the Sharpa Wave hand — iCEM planning + PPO tracking, in Isaac Lab / PhysX**

`Final version · 2026-12-04` &nbsp;|&nbsp; MEAM 517 course project &nbsp;|&nbsp; simulation results, not run on hardware

<img src="docs/media/fingerpass_loop.gif" width="760" alt="Two consecutive FingerPass rounds; left: side view, right: top view">

*An RL policy doing FingerPass in closed loop: the pen goes through the finger gaps 12 → 23 → 34 → 23 → 12, one round takes 4.2 s, the thumb is not involved.*

[Full technical report](docs/FINGERPASS_REPORT.md) · [One-page results](saved/fingerpass-v3-20261203/showcase/RESULTS.md) · [Showcase video (mp4)](saved/fingerpass-v3-20261203/showcase/fingerpass_showcase.mp4) · [Final policies and data](saved/fingerpass-v3-20261203)

</div>

---

## What this project does

It makes the 22-DoF Sharpa Wave hand perform the pen-spinning trick **FingerPass**. In pen-spinning notation
1 = index, 2 = middle, 3 = ring, 4 = pinky finger. The pen rests in the finger gaps 12 → 23 → 34 → 23 → 12 in turn,
which is one round; on each pass the pen swings about half a turn around the finger the two gaps share.

There are no human demonstrations and no existing policy. The method has two stages:

| Stage | What it does | What it yields |
|---|---|---|
| **1. iCEM sampling-based planning (no learning)** | Every 0.1 s, 1024 candidate finger motions for the next 0.8 s are rolled out in parallel physics on the GPU and the best one is executed. One pass is searched at a time; accepted passes are replayed with state verification and stitched together. | A 4.2 s reference round that meets the motion definition |
| **2. PPO tracking of the reference** | The policy outputs only a small residual on the reference joint targets, with random-phase starts and early termination; then penalties on grip force and penetration, and ±30 % mass and friction randomisation. | A closed-loop policy that repeats the round stably |

Whether the motion "is right" is not judged by eye: FingerPass is written as **eight automatically checkable rules**
(order, half turn, pen stays flat, pen stays on the pivot finger, no thumb contact, fluent, no drop and little
penetration, heading closes after a round). Every candidate motion and every policy version is run through this check.

<div align="center">
<img src="docs/media/fingerpass_one_round_keyframes.png" width="100%" alt="Keyframes of one round">
</div>

## Results

All evaluations run continuously in parallel environments with randomised pen mass and friction, with no reset in between.

| Metric | v2 (most stable) | **v3 robust (recommended)** |
|---|---|---|
| Time per round | 5.9 s | **4.2 s** |
| Passes meeting all eight rules | 74 % (84 % after polishing) | **99.7 %** |
| 5 minutes continuous | 32 / 32 environments, 1,600 rounds, **no drop** | 62 / 64 environments, 4,452 rounds, 2 drops |
| Pen mass and friction ±30 % | 32 / 32 without a drop | 32 / 32 without a drop |

<div align="center">
<img src="docs/media/fingerpass_results.png" width="92%" alt="Results overview">
</div>

### Other pens

The reference pen is 140 mm long, 4.5 mm in radius and weighs 10 g. Used as is, the policy copes with ±20 mm of length
and half the mass, and is most sensitive to thickness. For a thicker, thinner, longer or 2–4× heavier pen,
**15 minutes of fine-tuning on that pen** (same reference motion) is enough: 158 of 160 environments run 2 minutes without a drop.

<div align="center">
<img src="docs/media/fingerpass_six_pens.gif" width="92%" alt="Six pens side by side">
</div>

## Honest limits

- Validated in simulation only; never run on the real hand.
- The motion is "squeeze, then swing fast": peak rotation speed about 1000 °/s, grip force about 7 N median and 20 N peak (on a 10 g pen).
- Median penetration is 1.2–1.9 mm, slightly above our own 1.5 mm rule, with occasional brief spikes in long runs.
- v3 drops the pen about once per 2,000 rounds and the cause is not yet understood; v2 is more stable but slower and less clean.
- There is a single reference motion, stitched from the best random seed of each segment; the planner itself cannot do this motion in real time.
- Other pens need one policy each, not one policy for all pens.

The full list of shortfalls is in [section 10 of the report](docs/FINGERPASS_REPORT.md#10-shortfalls-and-limits).

## Installation

You need a Linux machine with an NVIDIA GPU (developed on Ubuntu 24.04, RTX 5080 16 GB) with **Isaac Sim 5.1** and
**Isaac Lab 2.3.2** already installed (Python 3.11; follow the [Isaac Lab documentation](https://isaac-sim.github.io/IsaacLab/)).

```bash
git clone https://github.com/Collintan12/Dexterous-hand-pen-spinning-meam517.git
cd Dexterous-hand-pen-spinning-meam517

# point ISAAC_PY at the python of your Isaac Lab environment
export ISAAC_PY=/path/to/your/isaaclab/env/bin/python

# one-time setup: fetch the Sharpa Wave model (about 300 MB, pinned commit), install numpy 1.26.4 and rsl-rl-lib 3.1.2
./setup.sh

# self-check: 77 unit tests, a few seconds, no simulator needed
source env.sh && (cd pen && $ISAAC_PY -m pytest -q mpc)
```

Recording videos additionally needs `ffmpeg` on the system.

## Quick start

Run everything from the repository root after `source env.sh`.

**1. Run the final policy**: 32 randomised environments for 2 minutes, checked pass by pass against the definition (about 3 minutes)

```bash
cd pen
FP_TURN_MIN=120 FP_TURN_MAX=225 $ISAAC_PY rl/eval_track.py \
    --reference ../saved/fingerpass-v3-20261203/rl/ref_v3_round2_L0.3.npz \
    --checkpoint ../saved/fingerpass-v3-20261203/rl/model_v3c_robust_2497.pt \
    --out ../runs/check --envs 32 --seconds 120
```

The last line prints the rounds completed per environment and the drop fraction; expect 27–28 rounds each and a drop fraction of 0 or close to it.

**2. Record a video** (side and top view, written to `runs/video/videos/`)

```bash
FP_TURN_MIN=120 FP_TURN_MAX=225 $ISAAC_PY rl/eval_track.py \
    --reference ../saved/fingerpass-v3-20261203/rl/ref_v3_round2_L0.3.npz \
    --checkpoint ../saved/fingerpass-v3-20261203/rl/model_v3c_robust_2497.pt \
    --out ../runs/video --seconds 25 --randomize 0 --record-video
```

**3. Retrain a policy from the reference motion** (4096 parallel environments, about 36 minutes, about 6 GB of GPU memory)

```bash
$ISAAC_PY rl/train_track.py --reference ../saved/fingerpass-v3-20261203/rl/ref_v3_round2_L0.3.npz \
    --out ../runs/my-policy --envs 4096 --iterations 1200
```

**4. Use another pen**: prefix a command with `PEN_RADIUS=0.0055`, `PEN_LENGTH=0.18` or `PEN_MASS=0.02` (metres, kilograms).
The matching policies are in `saved/fingerpass-v3-20261203/pens/`.

**5. Replay the planned reference round, or search a new one with iCEM**: see section 12 of the report. The archived
planner command chain can be replayed exactly, with the physics state verified block by block.

All five items were verified on a fresh clone (setup script, unit tests, policy evaluation, training, planning and replay).
The commands for searching a reference round, polishing and robust training, and fine-tuning on another pen are in
[section 12 of the report](docs/FINGERPASS_REPORT.md#12-reproduction-commands).

## Repository layout

```
setup.sh, env.sh, requirements.txt   installation and environment
run.sh, pen/run_mpc.sh               entry point for a single iCEM planner run
pen/sim/                             simulation scene: hand, pen, contact and penetration queries, video, start grasp
pen/mpc/                             iCEM planner, FingerPass gap detection and definition checker, stitcher, unit tests
pen/rl/                              reference extraction, tracking environment, PPO training and evaluation
tools/                               hardware watchdog, safe stop script
docs/FINGERPASS_REPORT.md            full technical report: definition, algorithms, cost and reward functions,
                                     debugging log, results (Chinese: FINGERPASS_REPORT.zh-CN.md)
saved/fingerpass-v3-20261203/        final version: reference motion, policies (recommended rl/model_v3c_robust_2497.pt),
                                     evaluation data, pens/ (other pens), showcase/ (video and figures), planner command chain
saved/fingerpass-v2-20261203/        v2: the most stable looping policy (rl/model_1499.pt)
```

## Where to find the details

| Topic | Report section |
|---|---|
| The eight rules and how the finger gap is detected | [Section 2](docs/FINGERPASS_REPORT.md#2-task-and-motion-definition) |
| iCEM sampling, update and the full cost function | [Section 5](docs/FINGERPASS_REPORT.md#5-where-the-reference-comes-from-icem-sampling-based-planning) |
| Stitching single passes into a full round | [Section 6](docs/FINGERPASS_REPORT.md#6-stitching-from-single-passes-to-a-full-round) |
| PPO observations, actions, reward function, hyperparameters | [Section 7](docs/FINGERPASS_REPORT.md#7-where-the-closed-loop-policy-comes-from-ppo-tracking-the-reference) |
| How it was debugged step by step (including dead ends) | [Section 8](docs/FINGERPASS_REPORT.md#8-debugging-log-where-each-step-got-stuck-and-how-it-was-solved) |

## Origin and acknowledgements

The FingerPass work in this repository — the motion definition and its automatic checker, gap tracking, the
FingerPass cost terms, segment stitching, the reference-tracking RL environment, training and evaluation, all policies
and all results — was developed in this project.

The project started from the pen-spinning part of **Dexterous Astra** by Jianglong Ye
([github.com/jianglongye/dexterous-astra](https://github.com/jianglongye/dexterous-astra)), and a part of that code is
still in use: by `git blame`, about 630 of the roughly 4,900 lines of code here come from it — most of the simulation
scene `pen/sim/pen_env.py` (hand and pen setup, contact queries), the constants in `pen/sim/spec.py`, and the skeleton
of the sampled keyframe planner in `pen/mpc/mpc_pen.py`. Its two original commits are kept in the git history.
The hand model is the original Sharpa Wave model from Sharpa Robotics.

## References

- C. Pinneri et al. *Sample-efficient Cross-Entropy Method for Real-time Planning.* CoRL 2020. (iCEM)
- X. Liu et al. *RoboPSer: Reliable and Diverse Robotic Pen Spinning via Guided Model-to-Policy Refinement.* arXiv:2611.41908.
- J. Schulman et al. *Proximal Policy Optimization Algorithms.* 2017.
- X. B. Peng et al. *DeepMimic.* SIGGRAPH 2018. (reference state initialisation, tracking reward, early termination)
- J. Ye. *Dexterous Astra* (code), github.com/jianglongye/dexterous-astra. (starting point of the simulation scene and planner skeleton)
- Simulation: NVIDIA Isaac Lab / PhysX; PPO implementation: `rsl_rl`; hand: original Sharpa Wave model.

The complete list is in [section 13 of the report](docs/FINGERPASS_REPORT.md#13-references-and-resources).
