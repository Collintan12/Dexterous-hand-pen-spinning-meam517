**English** | [简体中文](FINGERPASS_REPORT.zh-CN.md)

# FingerPass Pen Spinning on the Sharpa Wave Hand: Full Technical Report

Date: 2026-12-04　|　Environment: Isaac Lab / PhysX (simulation, not run on hardware)

This report explains what we did, how it was debugged step by step, how the code is organised, which algorithms are
used, how the experiments are set up, and what the results are. Every number comes from the evaluation data archived
in this repository (`saved/fingerpass-v2-20261203/`, `saved/fingerpass-v3-20261203/`). What does not meet the bar is
listed separately in section 10.

---

## Contents

1. [One-page summary](#1-one-page-summary)
2. [Task and motion definition](#2-task-and-motion-definition)
3. [Overall method](#3-overall-method)
4. [Simulation and experiment architecture](#4-simulation-and-experiment-architecture)
5. [Where the reference comes from: iCEM sampling-based planning](#5-where-the-reference-comes-from-icem-sampling-based-planning)
6. [Stitching: from single passes to a full round](#6-stitching-from-single-passes-to-a-full-round)
7. [Where the closed-loop policy comes from: PPO tracking the reference](#7-where-the-closed-loop-policy-comes-from-ppo-tracking-the-reference)
8. [Debugging log: where each step got stuck and how it was solved](#8-debugging-log-where-each-step-got-stuck-and-how-it-was-solved)
9. [Results](#9-results)
10. [Shortfalls and limits](#10-shortfalls-and-limits)
11. [Code structure](#11-code-structure)
12. [Reproduction commands](#12-reproduction-commands)
13. [References and resources](#13-references-and-resources)

---

## 1. One-page summary

**Task.** Make the Sharpa Wave dexterous hand perform the pen-spinning trick FingerPass. In pen-spinning notation
1 = index, 2 = middle, 3 = ring, 4 = pinky finger. The pen rests in the finger gaps 12 → 23 → 34 → 23 → 12 in turn,
which is one round. On each pass the pen swings about half a turn around the finger the two gaps share. The thumb is
not involved.

**Method** (two stages):

1. **iCEM sampling-based planning (MPC, no learning)** finds one valid reference round. The planner can only complete
   one pass at a time, so accepted passes are replayed exactly and the round is stitched segment by segment.
2. **PPO reinforcement learning** tracks this reference round: the policy outputs only a small residual on the
   reference joint targets, learns to stay on the motion, and chains the end of one round into the start of the next.

**Results** (recommended version: v3 robust, `saved/fingerpass-v3-20261203/rl/model_v3c_robust_2497.pt`):

| Metric | v2 | v3 robust |
|---|---|---|
| Time per round | 5.9 s | 4.2 s |
| Passes meeting the full definition | 74 % (84 % after polishing) | 99.7 % |
| 5-minute long run | 32/32 environments, 1,600 rounds, no drop | 62/64 environments, 4,452 rounds, 2 drops |
| Pen mass and friction ±30 % | 32/32 without a drop (60 s) | 32/32 without a drop (120 s) |
| Other pens (thicker, thinner, longer, 2× and 4× heavier) | not tested | 158/160 without a drop after 15 min of fine-tuning each |

![Keyframes of one round](../saved/fingerpass-v3-20261203/showcase/fingerpass_one_round_keyframes.png)

Video: [`saved/fingerpass-v3-20261203/showcase/fingerpass_showcase.mp4`](../saved/fingerpass-v3-20261203/showcase/fingerpass_showcase.mp4)
(25 s with 6 consecutive rounds, then 13 s with six pens side by side).

---

## 2. Task and motion definition

The original goal was continuous pen spinning with the thumb. It was later changed to the standard FingerPass
(following a tutorial video, bilibili BV1YG411x7fk, part 17), with one constraint: only the motion changes; the hand's
orientation, position and physical parameters stay as they were.

At first, "is the motion right" could only be judged by watching videos, which led to disagreement, and at one point a
worse version was mistaken for a better one. So the definition was first written as eight rules that can be checked
automatically, implemented in `pen/mpc/fingerpass_check.py`. Every candidate motion and every policy version goes
through this check, in addition to a frame-by-frame look at the video.

| Rule | Meaning | Criterion |
|---|---|---|
| D1 order | The pen visits the gaps 12 → 23 → 34 → 23 → 12 without skipping | each confirmed gap is the next one in the sequence |
| D2 half turn | Each pass turns the pen about half a revolution around the shared finger; outbound one way, return the other way | turn per pass within 120°–270° (from v2 on, the tracker requires ≥ 150° and carries the offset from 180° into the next pass) |
| D3 flat | The pen never stands up | angle between pen axis and the horizontal plane ≤ 45° |
| D4 pivot | The pen stays on the shared finger and is not thrown | shaft within 25 mm of the pivot finger; pivot within ±55 mm of the pen's midpoint; time with no finger touching the pen ≤ 0.15 s |
| D5 no thumb | The thumb does not touch the pen | thumb contact frames ≤ 2 |
| D6 fluent | No dithering, no turning back | a pass takes ≤ 2.5 s; pen not rotating for ≤ 1.0 s; reverse rotation ≤ 45° |
| D7 clean | No drop, little penetration | no drop; maximum penetration ≤ 1.5 mm |
| D8 closed | After a round the pen is back at its start heading | heading difference ≤ 30° |

**How the current gap is detected** (`pen/mpc/fingerpass_tools.py`):

- Points are sampled along each finger's phalanx segments; for the point closest to the shaft we record whether it is
  above or below the pen. This gives the "side" of the four fingers, `sides ∈ {−1, 0, +1}⁴` (0: the finger does not
  reach the shaft).
- If exactly one pair of adjacent fingers is on opposite sides, that pair is the current gap. All on the same side
  counts as 0 (pen lying on the hand); several changes count as a transitional state.
- **Pass confirmation**: the target gap holds for 6 control steps (0.1 s) *and* the pen has turned by the minimum angle
  since the last confirmation. Fingers hopping over a pen that does not turn is not a pass (this "fake pass" did occur
  early on).
- **Direction**: outbound (12→23→34) is positive, the return is the opposite direction.
- **Carried angle** (from v2): after each confirmation, "turned angle − 180°" is carried into the next pass, so turning
  too much or too little is compensated by the next pass and the round heading does not drift.

---

## 3. Overall method

```mermaid
flowchart LR
    A[Motion definition D1–D8<br/>automatic checker] --> B
    B[iCEM sampling-based planning<br/>one pass at a time] --> C[Stitching<br/>verified replay + new seeds for the next pass]
    C --> D[Reference round<br/>60 Hz joint targets + pen trajectory]
    D --> E[PPO tracking policy<br/>reference targets + residual]
    E --> F[Polishing and robustness<br/>force / penetration / free-flight penalties, ±30 % randomisation]
    F --> G[Closed-loop evaluation<br/>32–64 randomised environments, definition check]
    A -.every candidate is checked.-> C
    A -.every policy is checked.-> G
```

The division of labour is clear: **planning finds out how to do it, reinforcement learning does it reliably over and over**.

- Planning can discover a contact-rich motion with no demonstration at all, but what it finds is one trajectory
  stitched from the best seed of each segment. Replayed open loop it is very sensitive to tiny perturbations; it is not
  a controller.
- Reinforcement learning from scratch does not find this motion (see PPO v1 in section 8: 26 million steps taught it
  not to drop the pen, but it never completed a single pass). With a reference, the problem changes from exploration to
  tracking, and a looping policy trains in 45 minutes.

---

## 4. Simulation and experiment architecture

### 4.1 Simulation setup (`pen/sim/spec.py`, `pen/sim/pen_env.py`)

| Item | Value |
|---|---|
| Simulator | Isaac Lab / PhysX (GPU) |
| Hand | Sharpa Wave right hand, original USD model, 22 joints, fixed palm up |
| Pen | capsule, 140 mm long, 4.5 mm radius, 10 g; other pens via `PEN_LENGTH / PEN_RADIUS / PEN_MASS` |
| Friction | static and dynamic coefficient 1.0 for hand and pen |
| Physics step | 240 Hz |
| Control rate | 60 Hz (4 physics steps per control step), joint position targets |
| Start grasp | `pen/sim/grasp_slot12.json`: pen clamped between index and middle finger (index below, middle above, about 2.2 N each), thumb extended and parked |

The start grasp was found with `pen/sim/find_gap_grasp.py`: 512 hand postures sampled in parallel, physics settled for
1.5 s, then filtered.

### 4.2 Process structure of the planner (`pen/run_mpc.sh`, `pen/mpc/mpc_pen.py`)

One planner run is two processes that exchange data through files:

```mermaid
sequenceDiagram
    participant A as actor (1 environment, actually executes)
    participant P as planner (1024 parallel environments)
    loop every 0.1 s action block
        A->>P: request-NNNN.npz (joint and pen state, current targets, tracker state)
        P->>P: set all 1024 environments to this state, 3 iCEM generations, 0.8 s rollouts
        P->>A: response-NNNN.json (the best keyframe plan)
        A->>A: execute the first 0.1 s (6 control steps), update the gap tracker
    end
```

- Planning time is not part of simulation time and does not appear in the video, so this is not a real-time controller.
- Every 0.1 s request and response is written to disk; this is what "verified replay" relies on later.

### 4.3 Experiment layers

| Layer | Script | Purpose |
|---|---|---|
| Single planner run | `run.sh continuous OUT 0 [options]` | one seed for some seconds, optional video |
| Stitching | `pen/mpc/stitch.py` | replay accepted motion, search the next pass with new seeds, accept only what passes the definition check |
| Reference extraction | `pen/rl/build_reference.py` | cut one round out of the stitched trajectory as a 60 Hz reference |
| Training | `pen/rl/train_track.py` | PPO, 4096 parallel environments |
| Evaluation | `pen/rl/eval_track.py` | 16–64 randomised environments run continuously; per-environment trajectories and definition check; single-environment video |
| Hardware watchdog | `tools/watchdog.sh` | stops all experiments when CPU ≥ 92 °C or GPU ≥ 86 °C for 30 s, memory < 2 GB or disk < 20 GB; reaps orphaned processes |

### 4.4 Two rules for running experiments (both learned the hard way)

1. **Run one planner process on the GPU at a time and make its batch large.** Two planner processes sharing the GPU
   took 13.6 s per step each; a single process with 1024 environments takes 4.2 s per step (4× the candidates, 3×
   faster). Going to 4096 brought no further gain.
2. **Do not run video recording, evaluation or training together with planning.** Doing so caused out-of-memory errors
   and a CPU temperature of 95 °C that tripped the watchdog.

---

## 5. Where the reference comes from: iCEM sampling-based planning

Implementation: `pen/mpc/mpc_pen.py` (planning loop and cost), `pen/mpc/sampling.py` (sampling).
iCEM follows Pinneri et al., CoRL 2020 (paper in `paper/pinneri21a.pdf`); this is an adaptation, not a port.

### 5.1 Action representation

- A plan = **4 keyframes × 22 joint target angles**; each keyframe covers 12 control steps (0.2 s), giving a 0.8 s horizon.
- Keyframes are linearly interpolated into per-step joint targets.
- Only the first 6 control steps (0.1 s) are executed, then the planner replans (receding horizon).

### 5.2 Sampling and update (once per 0.1 s)

| Item | Value |
|---|---|
| Population | 1024 plans (128 and 256 earlier) |
| Generations | 3 |
| Initial standard deviation | 0.3 rad per joint; halved for abduction joints; thumb noise set to 0 (thumb not involved) |
| Temporally correlated noise | coloured noise along the keyframe axis, power spectrum 1/f^β, β = 2 |
| Warm start | the previous best plan shifted forward by 0.1 s is the new mean |
| Reserved slots | slot 0 = current mean (last generation) or "hold still"; slot 1 = best plan so far |
| Elite reuse | 30 % of the previous step's elites are shifted and put back into the population |
| Elite set | the top max(8, N/8) plans |
| Mean and std update | `mean ← 0.25·mean + 0.75·elite mean`; `std ← max(0.04, 0.25·std + 0.75·elite std)` |
| Directed pulse proposals | 40 % of the population is replaced by sparse pulses: 1–3 joints (flexion, abduction, proximal interphalangeal) chosen only among the three fingers involved in the current and target gap, amplitude 0.15–0.6 rad, shaped in time as a Gaussian bump or a held step, added to the current mean |

The directed pulses came from a discussion of the RoboPSer paper: a pass needs "one finger pushes, another receives",
and adding small noise to 17 joints at once rarely produces that coordination, so part of the population moves only a
few relevant joints with one short, strong action.

### 5.3 Cost function

Each candidate plan is rolled out for 0.8 s in parallel physics and then scored. Notation:

- `Δψ`: cumulative pen rotation in the target direction (the return passes use the opposite direction automatically).
- `a` pen axis unit vector, `p` pen centre, `p_ref` pen centre at the start grasp, `pen` penetration depth.
- Subscript `end` means the end of the horizon; `max`, `mean` are taken along the rollout.

**Base terms (rotation and safety)**

```
J =  20 · Δψ                                   # rotation reward
   + 0.15 · (number of fingers touching the pen)_end
   − 5 · |v_pen|_end − 0.04 · |ω_pen|_end        # do not end with velocity
   − 2 · |a_z|_end                              # do not end tilted
   − 500 · pen_max                              # penetration
   − 30 · max(0, ‖p_xy − p_ref,xy‖_end − 0.035)   # do not end far away
   − 200 · max(0, max‖p_xy − p_ref,xy‖ − 0.035)   # do not drift on the way
   − 20 · max(0, max|v_pen| − v_ref)             # do not throw the pen
   − 1000 · mean|p_x − p_ref,x|                  # pen must not slide along the fingers
   − 2000 · max(0, sag − 0.015)                  # pen must not sink into the palm
   − 30 · max(0, asin(max|a_z|) − 35°)           # do not stand up on the way (radians)
   − 20 · mean‖q_target − q_grasp‖² (posture joints)   # keep the hand shape reasonable
   − 1000 · [penetration > 2 mm or joint limit violation > 0.05 rad]   # infeasible: heavy penalty
```

**FingerPass terms**

```
   + 60 · ( M + 3 · I_target )
   − 2000 · C_pivot
   − 20 · ( max(0, R − max(cap, 0)) + max(0, Δψ − cap) )
   − 100 · mean‖q_target[MCP flexion and PIP of the receiving finger] − q_ready‖²    (return passes only)
```

where

- **Side match `M`**: `M = mean_t (0.3 + 0.7·g_t) · side_match_t`, with
  `side_match = mean_f clamp(c_f · d_f / 12 mm, −1, 1)`; `c_f` is the signed clearance of finger f from the pen and
  `d_f ∈ {±1}` is the side the target gap requires. `g_t = clamp((turned angle + Δψ_t) / 150°, 0, 1)` is a progress
  gate: until the pen has turned, the side match counts only 30 %, so the fingers do not just move into place while the
  pen stays put.
- **Arrival bonus `I_target`**: fraction of the last keyframe in which the detected gap equals the target and the
  progress gate is full.
- **Pivot cost `C_pivot`**: `mean_t [ max(0, min(d_pivot, 60 mm) − 16 mm) + max(0, |pivot offset from the pen midpoint along the axis| − 40 mm) ]`,
  keeping the pen on the shared finger with the pivot near the pen's middle.
- **Turn cap**: `cap = 195° − turned angle`. Once the pen has turned enough there is no more reward and the excess is
  charged, so a pass does not spin the pen more than a full turn.
- **Receiver ready**: the finger that takes the pen next is kept in an extended ready posture (the index finger's start
  posture is used as the ready posture). Enabled on the return passes only; see section 8 for why.

### 5.4 Full options used for v3

```
--fast-runtime --thumb-noise-scale 0 --pen-speed-weight 20 --path-drift-weight 200
--population 1024 --generations 3 --fingerpass-weight 60 --posture-weight 20
--centre-x-weight 1000 --pen-sag-weight 2000
--path-tilt-weight 30 --path-tilt-reference-deg 35 --turn-cap-deg 195 --pass-turn-deg 150
--tracker-reset-block 116 --pivot-weight 2000 --pulse-fraction 0.4
--receiver-weight 100 --receiver-return-only
```

All added terms are command-line switches that are off by default.

---

## 6. Stitching: from single passes to a full round

The planner cannot complete a round in one go: a pass requires "getting lucky" with a sequence of contact actions, and
getting four in a row is unlikely. So `pen/mpc/stitch.py` searches one pass at a time:

1. **Verified replay**: the accepted commands (the stored 0.1 s responses) are executed exactly, and at every block the
   physics state is checked to be bit-identical to the archive (`pen/mpc/verified_prefix.py`). There is no state reset
   anywhere.
2. **Search the next pass with a new seed**: from that state, plan for 3.5–4.5 s with a new random seed.
3. **Definition check**: a candidate that completes the pass is checked with the checker of section 2;
   cost = `10 × number of violated rules + duration`.
4. **At least 3 seeds**; if a fully clean candidate exists, the cheapest one is accepted. At most 6 seeds; failing
   that, the least-violating one is accepted and flagged.
5. The accepted run becomes the new prefix; go to step 1.

Why insist on verified replay rather than saving and restoring the simulator state: a restored state differs by tiny
numerical amounts, the motion diverges within a few dozen steps, and the stitched trajectory would not reproduce when
played from the start. Replay guarantees that the final video really is one continuous run.

**The three reference rounds**

| Version | Archive | Round | Pass durations | Turns | Round heading error |
|---|---|---|---|---|---|
| v1 | removed from the final repository (see git history, commit 603378b) | about 5.9 s | 1.3 / 1.5 / 1.9 / 1.4 s | 124° / 242° / 154° / 140° | 72° and 111°, not closed |
| v2 | `saved/fingerpass-v2-20261203` | 5.9 s | 0.97 / 0.82 / 1.90 / 2.23 s | 202° / 172° / 182° / 165° | 28° |
| v3 | `saved/fingerpass-v3-20261203` | 4.15 s | 1.33 / 0.83 / 0.97 / 1.02 s | 181° / 144° / 159° / 181° | 15° |

v3 is the first round in which all four passes and the round closure meet the definition. It was searched as a
continuation of the v2 round, so in the archived command chain 0–11.6 s is a lead-in, 11.6–17.5 s is the v2 round and
17.5–21.7 s is the v3 round.

---

## 7. Where the closed-loop policy comes from: PPO tracking the reference

Implementation: `pen/rl/track_env.py` (environment), `pen/rl/train_track.py`, `pen/rl/agent_cfg.py`, `pen/rl/eval_track.py`.
The approach is close to DeepMimic: reference state initialisation + tracking reward + early termination, plus a
residual on top of the reference targets.

### 7.1 Reference

`build_reference.py` cuts one round out of the stitched trajectory and stores it as 60 Hz arrays: joint angles, joint
velocities (finite differences), joint targets, pen position, orientation, axis, linear and angular velocity. The v3
reference has 253 steps (4.2 s). The round does not end exactly where it starts (v3: finger posture differs by 0.6 rad,
pen position by 17 mm, heading by 18°), so the joint reference of the last 0.4 s is blended linearly into the start and
the reference can be played in a loop.

**Reference data files** (in each archive's `rl/` directory, NumPy `.npz`)

| Version | File | Steps |
|---|---|---|
| v1 (not closed, used only to validate the tracking approach) | removed from the final repository (`saved/fingerpass-v1-20261203/rl/ref_v1_round3.npz` at commit 603378b) | 349 (5.8 s) |
| v2 | `saved/fingerpass-v2-20261203/rl/ref_v2_round1_L0.2.npz` | 355 (5.9 s) |
| v3 (reference of the recommended policy) | `saved/fingerpass-v3-20261203/rl/ref_v3_round2_L0.3.npz` | 253 (4.2 s) |

Arrays in each file (T steps at 60 Hz, positions in the environment's local frame):

| Key | Shape | Meaning |
|---|---|---|
| `q`, `qd` | T×22 | joint angles, joint velocities (finite differences of the angles) |
| `targets` | T×22 | joint position targets: the targets recorded by the planner every 0.1 s, linearly interpolated to 60 Hz |
| `pen_pos`, `pen_quat`, `pen_axis` | T×3, T×4, T×3 | pen centre, orientation quaternion, pen axis unit vector |
| `pen_linvel`, `pen_angvel` | T×3 | pen linear and angular velocity |
| `ref_centre` | 3 | pen centre at the start grasp (reference for observations and drop detection) |
| `pass_steps` | 4 | step index at which each of the four passes was confirmed |
| `source`, `first_step` | — | source planner run directory, and the step in the original trajectory where the slice starts |

`L0.3` in the file name means the cut is taken 0.3 s after the previous pass was confirmed; it was chosen because it
gives the smallest heading mismatch between end and start. The original planner command chain for the reference (every
0.1 s request and response, replayable exactly) is in the `mpc_chain_*/` directory of the same archive.

### 7.2 Observations and actions

- **Observation** (182 dimensions): 130 base dimensions = joint angles, joint velocities, current targets, previous
  action, pen position relative to the start, an unoriented encoding of the pen direction, pen linear and angular
  velocity, the five fingertip positions relative to the pen, contact flags and contact forces of the five fingers,
  tilt terms; plus 52 dimensions = sin/cos of the phase, difference between reference and current pen position and
  axis, difference between reference and current joint angles, difference between the reference targets 0.1 s ahead and
  the current targets.
- **Action** (22 dimensions, range ±1): a residual. `residual ← residual + 0.25·(0.3·a − residual)` (low-pass), and
  joint target = reference target of the next phase + residual. The thumb's residual is always 0.

### 7.3 Reward function

Per control step:

```
r =  0.3 · exp( −(e_pos / 15 mm)² )          # pen position close to the reference
   + 0.5 · exp( −(e_axis / 0.35 rad)² )       # pen heading close to the reference
   + 0.2 · exp( −(e_q / 0.6 rad)² )           # finger joints close to the reference
   − 0.01 · ‖a‖²                              # keep the residual small
   − w_pen · max(0, penetration − 1 mm)       # w_pen = 100 /m, 400 /m in the polishing stage
   − 0.05 · F_thumb                           # thumb must not touch the pen
   − w_F · Σ_f max(0, F_f − 6 N)              # w_F = 0, 0.01 in the polishing stage
   − w_free · [no finger touches the pen]     # w_free = 0, 0.1 in the polishing stage
   − 1.0 · [failed this step]
```

- `e_pos = sqrt( (offset perpendicular to the pen axis)² + (0.3 · offset along the pen axis)² )`: sliding along the
  pen's own axis counts only 30 %, because that is most of the mismatch at the seam between rounds.
- **Early termination (failure)**: `e_pos > 35 mm`, or heading error > 50°, or offset along the axis > 90 mm.
- **Episodes**: at most 8 s; the starting phase is drawn at random from the reference (reference state initialisation),
  with 0.005 rad of joint noise and randomised pen mass and friction.

### 7.4 PPO settings (rsl_rl)

| Item | Value |
|---|---|
| Parallel environments | 4096, 32 steps per environment per update |
| Networks | one MLP each for policy and value, hidden layers 512-256-128, ELU, observation normalisation |
| Initial action noise | 0.3 |
| Learning rate | 3e-4, adaptive on KL (target 0.01) |
| γ / λ | 0.98 / 0.95 |
| Clip / entropy coefficient | 0.2 / 0.002 |
| Per update | 5 epochs, 4 mini-batches, gradient clipping 1.0 |
| Speed | about 72,000 steps/s, 1.8 s per iteration |

### 7.5 Training schedule (v3)

| Stage | Iterations | Setting | Result |
|---|---|---|---|
| v3a base | 1200 (about 36 min) | tracking reward only, ±5 % randomisation | tracks and loops |
| v3b polished | +600 (about 18 min) | adds force, penetration and free-flight penalties | cleaner motion |
| v3c robust | +700 (about 21 min) | mass and friction randomisation widened to ±30 % | the start is no longer sensitive to the parameters; **recommended version** |
| Other pens | +500 (about 15 min each) | switch to the new pen, otherwise as v3c | one policy per pen |

---

## 8. Debugging log: where each step got stuck and how it was solved

In chronological order. Each row: symptom → how it was located → what was changed → result.

### 8.1 Before FingerPass (brief)

| Symptom | Diagnosis | Action |
|---|---|---|
| The original controller "turned many times" but the video did not look like pen spinning | the reward counted the pen's heading in the world frame, so twisting the hand with the pen pinched also counted; the pen stalled when the thumb pinched | built several metrics (rotation relative to the fingers, stall fraction, …), confirmed the problem, and changed the target to the standard FingerPass |
| The start grasp was not really a clamp between index and middle finger | frame by frame: the index finger unloaded after 0.2 s | searched the start grasp again and obtained a true 12 clamp, `grasp_slot12.json` |
| Fingers hopping over the pen were counted as "passes" | gap detection only looked at which side of the pen each finger is on | added "the pen must have turned enough" |

### 8.2 From a single pass to the first full round

| Symptom | Diagnosis | Action | Result |
|---|---|---|---|
| In a 10 s run the planner completed at most 2–3 passes | getting four lucky passes in a row is too unlikely | stitching: replay what works, search the next pass with new seeds | first four-pass chain (about 20 s, very slow) |
| On the "return" the pen did not actually turn back | the return used the same rotation direction as the outbound | return passes rotate the other way (mirror of the outbound) | the return worked immediately |
| "Pick the fastest seed per segment" was treated as polishing | only time was optimised; the user pointed out the motion was worse: the pen stood up (tilt 86°+) and one pass turned 396° | that version was discarded; the definition D1–D8 and the automatic checker were written first | a common standard for every later judgement |
| Pen leaving the pivot finger, more than a full turn in one pass | checker rules D2, D4 | added the pivot cost and the turn cap to the planner | the first two candidates passed all 8 rules; this gave v1 |

### 8.3 v1 → v2: making the round close

| Symptom | Diagnosis | Action | Result |
|---|---|---|---|
| The policy followed one v1 round but dropped the pen at the seam | v1 ended each round 70°–110° off: some passes were confirmed at 125°, others at 240° | the tracker requires ≥ 150° and carries the offset from 180° into the next pass | first three passes turned 202° / 194° / 177° |
| The last pass 23→12 failed with more than 20 seeds | ruled out one by one: more time (5.5 s; grip force rose to 20 N without rotation), a grip-force penalty (the hand froze), wrong target side (both signs stalled), relaxed pivot constraint, longer horizon (1.2 s) — none helped | printed the position of every finger and the pen at the start of the pass and compared with the working first pass | **the receiving index finger was curled into the palm** (two joints at 1.45 rad): the finger that should take the pen was not there |
| Same | within the 0.8 s horizon the planner sees no benefit in extending the index finger first | added the "receiver ready" term | candidates 2 and 3 succeeded; this gave v2 |

This was the most time-consuming debugging of the whole project. The lesson: when five rounds of parameter tuning fail
on the same kind of failure, look at the geometry earlier instead of trying more hyperparameters.

### 8.4 Reinforcement learning

| Symptom | Diagnosis | Action | Result |
|---|---|---|---|
| PPO v1 (task reward, from scratch): 26 million steps, no drop but 0 passes | exploration never finds a pass | parked until a reference existed | — |
| Tracking policy validated on v1: error < 9 mm within a round, drop at the seam | the reference end and start do not match | waited for v2; added the seam blend, a larger residual range, and 30 % weighting of sliding along the axis | the v2 policy runs 50 rounds in 5 minutes without a drop |
| A few environments dropped the pen in the first second of evaluation | the very first start after creating the simulation is unreliable | step 3 times and reset once more before evaluating | afterwards 1 of 96 environments |
| The v2 policy grips hard (median 11.6 N) and has penetration spikes | — | continued training with force, penetration and free-flight penalties | force 6.5 N, penetration max 7.8 → 1.7 mm, clean passes 74 % → 84 % |

### 8.5 v2 → v3: removing the hesitation on the return

| Symptom | Diagnosis | Action | Result |
|---|---|---|---|
| 23→12 takes 2.2 s, with almost 1 s in which the pen does not turn | in the reference the index finger is un-curling during that time; the hand is not idle, so training cannot remove it | searched a new reference round with "receiver ready" enabled throughout | the second outbound pass failed for all 6 candidates |
| Second outbound pass fails | the ready posture was the start posture, in which ring and pinky finger are folded away | the ready posture is the extended one for every finger (the index finger's start posture) | still failed 4 of 4 |
| Same | the term interferes with the outbound passes (they worked better in v2 without it) | enabled on the return passes only | all four passes clean, round 5.9 s → 4.15 s; this gave v3 |
| The v3 policy dropped the pen at the start when mass and friction were ±15 % or ±30 % off (4/32, 7/32) | the motion is faster and more sensitive; training randomised only ±5 % | continued training with ±30 % randomisation | 32/32 without a drop at both ±15 % and ±30 % |

### 8.6 Engineering problems

| Symptom | Diagnosis | Action |
|---|---|---|
| CPU at 95 °C | after a planner process crashed, its actor process did not exit and kept spinning on one core | the launcher force-kills both processes on exit; the stitcher cleans up by output directory after every candidate; the watchdog reaps orphans every 10 s |
| Two candidates in parallel were slower | the two processes pay a large cost for switching on the GPU | a single process with 1024 environments |
| Background experiments died when the session disconnected | the processes were children of the session | run detached, wait on marker files |
| One change made 8 candidates fail silently | a new request field was not on the whitelist of the replay verification | after every change, confirm that the first candidate gets through the replay before leaving it running |
| The first 4 candidates with directed pulses crashed at start | a new variable named `step` shadowed a function of the same name | renamed; same lesson as above |

---

## 9. Results

### 9.1 Overview figure

![Results overview](../saved/fingerpass-v3-20261203/showcase/fingerpass_results.png)

### 9.2 Comparison of the policy versions

Evaluation: pen mass and friction randomised per environment (±5 % by default), running continuously from the start of
a round with no reset.

| | v2 base | v2 polished | v3 polished | **v3 robust (recommended)** |
|---|---|---|---|---|
| File | `v2/rl/model_1499.pt` | `v2/rl/model_v2b_polished_2198.pt` | `v3/rl/model_v3b_polished_1798.pt` | `v3/rl/model_v3c_robust_2497.pt` |
| Time per round | 5.9 s | 5.9 s | 4.2 s | 4.2 s |
| Passes meeting the full definition | 74.3 % | 83.9 % | 99.9 % | 99.7 % |
| Pass durations | 1.0 / 0.9 / 1.7 / 2.2 s | 1.0 / 0.8 / 1.9 / 2.2 s | 1.1 / 1.1 / 0.9 / 1.1 s | same |
| Grip force, median / max | 11.6 / 28.5 N | 6.5 / 18.1 N | 7.1 / 20.9 N | 6.7 / 19–22 N |
| Penetration, median / max | 2.0 / 7.8 mm | 1.0 / 1.7 mm | 1.6 / 2.3 mm (120 s) | 1.2–1.7 / 2.6 mm (120 s) |
| 5-minute long run | 32/32, 1,600 rounds, no drop | — | 31/32, one drop at 207 s | 62/64, 4,452 rounds, 2 drops |
| Mass and friction ±15 % | 32/32 | — | 28/32 (drops at start) | 32/32 |
| Mass and friction ±30 % | 32/32 | — | 25/32 (drops at start) | 32/32 |

(`v2/` and `v3/` stand for `saved/fingerpass-v2-20261203/` and `saved/fingerpass-v3-20261203/`.)

**Answer to the acceptance question "how many rounds does the most stable version sustain":**

- v2 base: every environment completed all 50 rounds of the 5-minute test; the limit was not reached.
- v3 robust: about 70 rounds per environment in 5 minutes; 2 drops in 4,452 rounds, roughly one per two thousand rounds.

### 9.3 Other pens

Reference pen: 140 mm long, 4.5 mm radius, 10 g. The reference motion is unchanged.

| Pen | v3 robust used as is (16 environments, 60 s) | After 15 min of fine-tuning on that pen (32 environments, 120 s) | Passes meeting the definition |
|---|---|---|---|
| length 120 mm | 16/16 | — | — |
| length 160 mm | 16/16 | — | — |
| mass 5 g | 14/16 | — | — |
| mass 20 g | 8/16 | 32/32 | 100 % |
| length 180 mm | 0/16 | 32/32 | 100 % |
| radius 3.5 mm | 0/16 | 31/32 | 99.9 % |
| radius 5.5 mm | 0/16 | 31/32 | 100 % |
| mass 40 g | 0/16 | 32/32 | 100 % |

Conclusion: the policy adapts directly to some change in length and mass but not in thickness (1 mm is enough to
break it); however, a new pen does not need a new reference motion, only about fifteen minutes of fine-tuning on that
pen. Details in `saved/fingerpass-v3-20261203/pens/README.md`.

### 9.4 Planning-stage numbers

| | Value |
|---|---|
| Time per candidate (replay + 3.5 s search) | about 5 minutes (single process, 1024 environments) |
| Seeds tried / completed / fully clean, per segment of the v3 round | 12→23: 3 / 2 / 1; 23→34: 5 / 4 / 1; 34→23: 3 / 2 / 2; 23→12: 4 / 4 / 1 |
| Typical character of a pass | squeeze, then swing fast; peak rotation speed about 1000 °/s, peak grip force 7–12 N (v3) |

---

## 10. Shortfalls and limits

- **Validated in simulation only**; never run on the real hand.
- **Penetration slightly above the rule**: median 1.2–1.9 mm for v3 robust (rule D7 is 1.5 mm); in the 5-minute run a
  few environments showed brief spikes of about 10 mm.
- **Grip force is high**: about 7 N median and 20 N peak on a 10 g pen. The motion is essentially "squeeze, then swing fast".
- **v3 is less stable than v2**: about one drop per two thousand rounds; the cause is not yet understood.
- **The start is not 100 %**: 1 of 96 evaluated environments dropped the pen at 1.7 s.
- **There is a single reference**, stitched from the best seed of each segment; the planner itself cannot perform this
  motion in real-time closed loop.
- **One policy per pen.** One policy for many pens would need a different pen in each parallel environment; the current
  scene shares one pen across all environments.
- **Gap detection is a heuristic** (which side of the pen each finger is on). It agrees with what the videos show but
  is not a strict geometric definition.
- The colours of the results figure come from an existing colour-blind-safe palette; the validation script was not run.

---

## 11. Code structure

```
.
├── README.md                      project landing page (Chinese: README.zh-CN.md)
├── setup.sh                       run once after cloning: fetches the Sharpa Wave model, installs two extra Python packages
├── env.sh                         source it to get $ISAAC_PY (Isaac Lab's Python) and $SHARPA_ROOT
├── requirements.txt               packages needed on top of an Isaac Sim 5.1 / Isaac Lab 2.3.2 environment
├── run.sh                         single planner run: ./run.sh continuous OUT GPU [options]
├── pen/
│   ├── run_mpc.sh                 starts one actor and one planner process, force-kills both on exit
│   ├── sim/
│   │   ├── spec.py                joint list, pen size and mass (override with PEN_* variables), time steps, model path
│   │   ├── pen_env.py             shared scene PenSpinEnv: hand, pen, contact forces, penetration query, base observation
│   │   ├── contact_reduction.py   penetration depth computation
│   │   ├── isaac_video.py         Isaac camera recording (side and top view)
│   │   ├── find_gap_grasp.py      parallel search for the start grasp
│   │   └── grasp_slot12.json      start grasp: pen clamped between index and middle finger (default)
│   ├── mpc/
│   │   ├── mpc_pen.py             iCEM MPC main program: actor and planner roles, cost function, gap tracking
│   │   ├── sampling.py            coloured noise and iCEM sampling
│   │   ├── fingerpass_tools.py    finger sides, gap detection, target sides, SlotTracker
│   │   ├── fingerpass_check.py    automatic checker for the definition D1–D8
│   │   ├── stitch.py              stitching: replay accepted motion, search the next pass with new seeds
│   │   ├── verified_prefix.py     replay archived commands with block-by-block state verification
│   │   ├── objective_tools.py, model_tools.py   small helpers for the cost and the model
│   │   ├── handover_tools.py, stroke_library.py modules of the earlier thumb hand-over experiments (still imported by mpc_pen.py; their options are off by default)
│   │   └── test_*.py              unit tests (77)
│   └── rl/
│       ├── build_reference.py     cut one round out of a stitched trajectory as the reference
│       ├── track_env.py           tracking environment TrackEnv: residual action, reference state initialisation, reward, early termination
│       ├── agent_cfg.py           PPO hyperparameters
│       ├── train_track.py         training (--resume, --randomize, --set to override reward weights)
│       └── eval_track.py          evaluation: per-environment trajectories and definition check; --record-video
├── tools/
│   ├── watchdog.sh                hardware watchdog: stops experiments on overheating, low memory or disk; reaps orphans
│   └── stop_mpc.sh                safely stops all planner processes
├── saved/
│   ├── fingerpass-v3-20261203/    final version: reference motion, three policies, evaluation, pens/ (other pens), showcase/, planner command chain
│   └── fingerpass-v2-20261203/    v2: closed round, the most stable looping policy and its polished version, evaluation, videos
├── docs/                          this report (English and Chinese) and the images of the landing page
├── paper/                         the iCEM paper
└── runs/                          experiment outputs (not under version control)
```

Each archive directory has a `README.md` (results, shortfalls, commands) and a `definition_check.txt` (per-pass check
results). The v1 archive, the early "task reward from scratch" RL environment, the thumb-driven preset and the older
experiment notes are not in the final repository; they can be retrieved from git history (commit 603378b and earlier).

**Dependencies**: Ubuntu 24.04, an NVIDIA GPU (developed on an RTX 5080 16 GB), Python 3.11, Isaac Sim 5.1.0,
Isaac Lab 2.3.2, `rsl-rl-lib` 3.1.2, `numpy` 1.26.4, PyTorch 2.7 (installed with Isaac Lab). The hand model comes from
`github.com/sharpa-robotics/sharpa-urdf-usd-xml` (commit 0d447b6) and is downloaded to `third_party/` by `setup.sh`.

---

## 12. Reproduction commands

Before first use run `ISAAC_PY=<python of your Isaac Lab> ./setup.sh` in the repository root.
The commands below run in the repository root or in `pen/`; after `source env.sh`, `$ISAAC_PY` points to Isaac Lab's Python.

**Check a trajectory against the definition**

```bash
FP_TURN_MIN=120 FP_TURN_MAX=225 $ISAAC_PY pen/mpc/fingerpass_check.py --definition RUN_DIR
```

**Replay the archived v3 planner command chain exactly** (verifies that the planning result is reproducible: the state
is checked block by block; about 4 minutes; expect 8 passes at 12.57 / 13.38 / 15.28 / 17.52 / 18.85 / 19.68 / 20.65 / 21.67 s)

```bash
./run.sh continuous runs/replay 0 --fast-runtime --thumb-noise-scale 0 --pen-speed-weight 20 \
    --path-drift-weight 200 --population 1024 --generations 3 --fingerpass-weight 60 --posture-weight 20 \
    --centre-x-weight 1000 --pen-sag-weight 2000 --path-tilt-weight 30 --path-tilt-reference-deg 35 \
    --turn-cap-deg 195 --pass-turn-deg 150 --tracker-reset-block 116 --pivot-weight 2000 --pulse-fraction 0.4 \
    --receiver-weight 100 --receiver-return-only --seed 2815 --seconds 21.9 --no-record-video \
    --thumb-return-prefix saved/fingerpass-v3-20261203/mpc_chain_r4-seg8-seed2815 219
FP_TURN_MIN=120 FP_TURN_MAX=225 $ISAAC_PY pen/mpc/fingerpass_check.py runs/replay
```

**Search a reference round (stitching)**: continue from pass 4 of an existing command chain up to pass 8

```bash
OUT_DIR=runs/stitch TAG=r4- SEED_BASE=2800 SEARCH_S=3.5 MIN_ROUNDS=3 MAX_ROUNDS=6 FP_TURN_MIN=140 FP_TURN_MAX=225 \
EXTRA="--path-tilt-weight 30 --path-tilt-reference-deg 35 --turn-cap-deg 195 --pass-turn-deg 150 \
--tracker-reset-block 116 --pivot-weight 2000 --pulse-fraction 0.4 --population 1024 \
--receiver-weight 100 --receiver-return-only" \
$ISAAC_PY pen/mpc/stitch.py START_RUN 4 8
```

**Extract a reference, train, evaluate, record** (in `pen/`)

```bash
$ISAAC_PY rl/build_reference.py RUN REF.npz --first-pass 4 --lead 0.3
$ISAAC_PY rl/train_track.py --reference REF.npz --out OUT_A --envs 4096 --iterations 1200
$ISAAC_PY rl/train_track.py --reference REF.npz --out OUT_B --envs 4096 --iterations 600 \
    --resume OUT_A/model_1199.pt --set force_weight=0.01 free_weight=0.1 penetration_weight=400
$ISAAC_PY rl/train_track.py --reference REF.npz --out OUT_C --envs 4096 --iterations 700 \
    --resume OUT_B/model_1798.pt --randomize 0.3 --set force_weight=0.01 free_weight=0.1 penetration_weight=400
FP_TURN_MIN=120 FP_TURN_MAX=225 $ISAAC_PY rl/eval_track.py --reference REF.npz \
    --checkpoint OUT_C/model_2497.pt --out EVAL --envs 32 --seconds 120
FP_TURN_MIN=120 FP_TURN_MAX=225 $ISAAC_PY rl/eval_track.py --reference REF.npz \
    --checkpoint OUT_C/model_2497.pt --out VIDEO --seconds 25 --randomize 0 --record-video
```

**Other pens**: prefix the command with an environment variable, e.g. `PEN_RADIUS=0.0055`, `PEN_LENGTH=0.18`,
`PEN_MASS=0.02`; fine-tune with `--resume` from the v3 robust policy for 500 iterations.

**Evaluate the archived recommended policy directly**

```bash
cd pen && FP_TURN_MIN=120 FP_TURN_MAX=225 $ISAAC_PY rl/eval_track.py \
    --reference ../saved/fingerpass-v3-20261203/rl/ref_v3_round2_L0.3.npz \
    --checkpoint ../saved/fingerpass-v3-20261203/rl/model_v3c_robust_2497.pt \
    --out ../runs/check --envs 32 --seconds 120
```

---

## 13. References and resources

Written against the original text (the iCEM paper is in `paper/`; the RoboPSer PDF is not in the repository, obtain it
by its arXiv number):

1. C. Pinneri, S. Sawant, S. Blaes, J. Achterhold, J. Stückler, M. Rolínek, G. Martius.
   *Sample-efficient Cross-Entropy Method for Real-time Planning.* CoRL 2020. (`paper/pinneri21a.pdf`)
   — the iCEM used for planning: coloured-noise sampling, elite reuse, shifted-mean warm start. Ours is an adaptation,
   not a port; the population size is fixed because PhysX preallocates the parallel environments.
2. X. Liu, H. Cui, X. Feng, H. Wang, L. Yi.
   *RoboPSer: Reliable and Diverse Robotic Pen Spinning via Guided Model-to-Policy Refinement.* arXiv:2611.41908v2.
   — source of the two ideas "directed low-dimensional repair search" and "corrections as short pulses", which became
   the directed pulse proposals of section 5.2. We only borrowed the idea in a simplified form; we did not reproduce
   the method of that paper.

Methods we relied on, cited in the usual form (the originals are not in the repository and the citation details are
from memory; please verify them before formal use):

3. J. Schulman, F. Wolski, P. Dhariwal, A. Radford, O. Klimov. *Proximal Policy Optimization Algorithms.*
   arXiv:1707.06347, 2017. — the policy training algorithm.
4. J. Schulman, P. Moritz, S. Levine, M. Jordan, P. Abbeel.
   *High-Dimensional Continuous Control Using Generalized Advantage Estimation.* ICLR 2016. — advantage estimation (λ = 0.95).
5. X. B. Peng, P. Abbeel, S. Levine, M. van de Panne.
   *DeepMimic: Example-Guided Deep Reinforcement Learning of Physics-Based Character Skills.*
   ACM Transactions on Graphics (SIGGRAPH) 2018. — reference state initialisation, tracking reward, early termination.
6. N. Rudin, D. Hoeller, P. Reist, M. Hutter.
   *Learning to Walk in Minutes Using Massively Parallel Deep Reinforcement Learning.* CoRL 2021.
   — origin of the PPO implementation `rsl_rl` (version 3.1.2 here).
7. M. Mittal et al. *Orbit: A Unified Simulation Framework for Interactive Robot Learning Environments.*
   IEEE Robotics and Automation Letters, 2023. — predecessor and reference of Isaac Lab; the physics engine is NVIDIA PhysX.

Other resources:

8. FingerPass tutorial video: bilibili BV1YG411x7fk, part 17 — basis of the motion definition (gap notation 12/23/34, thumb not involved).
9. J. Ye. *Dexterous Astra* (code), `github.com/jianglongye/dexterous-astra`. — the starting point of this project.
   By `git blame`, about 630 of the roughly 4,900 lines of code here still come from it: most of the simulation scene
   `pen/sim/pen_env.py`, the constants in `pen/sim/spec.py`, and the skeleton of the sampled keyframe planner in
   `pen/mpc/mpc_pen.py`. Everything specific to FingerPass (definition and checker, gap tracking, cost terms, stitching,
   the RL tracking environment, training, evaluation, policies, results) was developed in this project.
10. Hand model: original Sharpa Wave USD model, unmodified.
