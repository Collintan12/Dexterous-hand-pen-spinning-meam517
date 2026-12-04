"""FingerPass RL task on the shared Sharpa pen scene (same hand pose, physics and pen as the MPC).

Start: true 12 slot (pen/sim/grasp_slot12.json; index below, middle above, thumb parked).
Goal: slot sequence 12 -> 23 -> 34 -> 23 -> 12 -> ..., one pass = target slot held 0.1 s after the pen
turned at least 120 degrees since the previous slot (fingers hopping over a still pen earns nothing).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
from isaaclab.utils import configclass

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sim"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mpc"))
from fingerpass_tools import MIN_PASS_TURN, finger_sides, side_match, slot_from_sides  # noqa: E402
from pen_env import N_OBS, PenSpinCfg, PenSpinEnv  # noqa: E402
from spec import CONTROL_DT, PEN  # noqa: E402

EXTRA_OBS = 4 + 4 + 3 + 1 + 1
CYCLE = (2, 3, 2, 1)
POSTURE_JOINTS = [6, 7, 8, 10, 11, 12, 14, 15, 16, 19, 20, 21]  # index..pinky abduction, PIP, DIP
HALF_SHAFT = PEN["length"] / 2 - PEN["radius"]


@configclass
class FingerPassCfg(PenSpinCfg):
    episode_length_s = 12.0
    observation_space = N_OBS + EXTRA_OBS
    fast_contact_queries = True
    mass_range = (0.9, 1.1)
    friction_range = (0.9, 1.1)
    joint_noise = 0.01
    action_scale = 0.03
    confirm_steps: int = 6
    # reward weights (per control step unless noted)
    pass_bonus: float = 20.0            # per confirmed pass
    turn_weight: float = 1.5            # per radian of forward pen rotation, saturating at 1 rev/s
    match_weight: float = 0.05          # finger sides of the next slot, scaled up as the pen turns
    drop_penalty: float = 20.0
    force_weight: float = 0.002         # per N above 4 N, summed over fingers
    penetration_weight: float = 200.0   # per metre above 1 mm
    speed_weight: float = 0.3           # per m/s of pen speed above 0.3 m/s
    posture_weight: float = 0.01        # per rad^2 of PIP/DIP/abduction targets away from the start
    action_weight: float = 0.002
    centre_weight: float = 2.0          # per metre of pen centre offset along the fingers


class FingerPassEnv(PenSpinEnv):
    cfg: FingerPassCfg

    def __init__(self, cfg: FingerPassCfg, render_mode=None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        dev, n = self.device, self.num_envs
        names = self.robot.body_names
        self.node_ids = torch.tensor([names.index(f"right_{f}_{part}") for f in ("index", "middle", "ring", "pinky")
                                      for part in ("PP", "MP", "DP", "fingertip")], device=dev)
        self.cycle = torch.tensor(CYCLE, device=dev)
        self.current = torch.ones(n, dtype=torch.long, device=dev)
        self.cycle_step = torch.zeros(n, dtype=torch.long, device=dev)
        self.target_slot = torch.full((n,), CYCLE[0], dtype=torch.long, device=dev)
        self.desired = torch.zeros(n, 4, device=dev)
        self.turned = torch.zeros(n, device=dev)
        self.stable = torch.zeros(n, dtype=torch.long, device=dev)
        self.passes = torch.zeros(n, dtype=torch.long, device=dev)
        self.just_passed = torch.zeros(n, dtype=torch.bool, device=dev)
        self.dropped = torch.zeros(n, dtype=torch.bool, device=dev)
        self.step_turn = torch.zeros(n, device=dev)
        self.clearance = torch.zeros(n, 4, device=dev)
        # Settle the start grasp once in every environment and reuse those states at resets.
        ids = torch.arange(n, device=dev)
        valid, q, pos, quat, _ = self.settle(ids, self.grasp_q.expand(n, -1), self.grasp_pen_pos.expand(n, -1),
                                             self.grasp_pen_quat.expand(n, -1), self.grasp_targets.expand(n, -1))
        if not bool(valid.any()):
            raise RuntimeError("FingerPass start grasp failed to settle in every environment")
        first = int(valid.float().argmax())
        self.bank = {"q": torch.where(valid[:, None], q, q[first]), "pos": torch.where(valid[:, None], pos, pos[first]),
                     "quat": torch.where(valid[:, None], quat, quat[first])}
        print(f"[fingerpass] settled start grasp valid in {int(valid.sum())}/{n} environments", flush=True)

    # ------------------------------------------------------------------ helpers
    def _sides(self):
        pos, _, axis = self._pen_state()
        nodes = self.robot.data.body_pos_w[:, self.node_ids].unflatten(1, (4, 4)) - self.scene.env_origins[:, None, None]
        sides, _, clearance = finger_sides(nodes, pos, axis, HALF_SHAFT)
        return sides, clearance, pos, axis

    def _desired(self, sides, current, target):
        pivot = torch.maximum(current, target)
        keep = sides.gather(1, (pivot - 1)[:, None]).squeeze(1)
        keep = torch.where(keep == 0, torch.ones_like(keep), keep)
        group_a = torch.where(pivot <= target, keep, -keep)
        finger = torch.arange(4, device=self.device)[None]
        return torch.where(finger < target[:, None], group_a[:, None], -group_a[:, None])

    # ------------------------------------------------------------------ MDP
    def _pre_physics_step(self, actions):
        actions = actions.clone()
        actions[:, :5] = 0  # the thumb stays parked: FingerPass uses index..pinky only
        super()._pre_physics_step(actions)

    def _get_observations(self):
        obs = super()._get_observations()["policy"]
        one_hot = torch.nn.functional.one_hot(self.target_slot - 1, 3).float()
        progress = (self.turned / MIN_PASS_TURN).clamp(-1, 1)
        extra = torch.cat([(self.clearance * 50).clamp(-1, 1), self.desired, one_hot, progress[:, None],
                           (self.passes.float() / 8).clamp(max=1)[:, None]], -1)
        return {"policy": torch.cat([obs, extra], -1)}

    def _get_dones(self):
        c = self.cfg
        sides, clearance, pos, axis = self._sides()
        heading = torch.atan2(axis[:, 1], axis[:, 0])
        dpsi = c.spin_sign * (torch.remainder(heading - self.heading + math.pi, 2 * math.pi) - math.pi)
        self.heading = heading
        self.progress += dpsi
        self.step_turn = dpsi
        self.clearance = clearance
        self.turned += dpsi
        slot = slot_from_sides(sides)
        ok = (slot == self.target_slot) & (self.turned >= MIN_PASS_TURN)
        self.stable = torch.where(ok, self.stable + 1, torch.zeros_like(self.stable))
        done = self.stable >= c.confirm_steps
        self.just_passed = done
        self.passes += done.long()
        self.current = torch.where(done, self.target_slot, self.current)
        self.cycle_step += done.long()
        self.target_slot = torch.where(done, self.cycle[self.cycle_step % len(CYCLE)], self.target_slot)
        self.desired = torch.where(done[:, None], self._desired(sides, self.current, self.target_slot), self.desired)
        self.turned = torch.where(done, torch.zeros_like(self.turned), self.turned)
        self.stable = torch.where(done, torch.zeros_like(self.stable), self.stable)
        self.dropped = (pos[:, 2] < self.ref_pos[:, 2] - 0.05) | ((pos[:, :2] - self.ref_pos[:, :2]).norm(dim=-1) > 0.10)
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        return self.dropped, time_out

    def _get_rewards(self):
        c = self.cfg
        per, _ = self._finger_forces()
        pos, _, _ = self._pen_state()
        progress = (self.turned / MIN_PASS_TURN).clamp(0, 1)
        turn = self.step_turn.clamp(-0.2, 2 * math.pi * CONTROL_DT)
        speed = self.pen.data.root_lin_vel_w.norm(dim=-1)
        terms = {
            "pass": c.pass_bonus * self.just_passed.float(),
            "turn": c.turn_weight * turn,
            "match": c.match_weight * (0.3 + 0.7 * progress) * side_match(self.clearance, self.desired),
            "drop": -c.drop_penalty * self.dropped.float(),
            "force": -c.force_weight * (per - 4.0).clamp(min=0).sum(-1),
            "penetration": -c.penetration_weight * (self.physx_penetration() - 0.001).clamp(min=0),
            "speed": -c.speed_weight * (speed - 0.3).clamp(min=0),
            "posture": -c.posture_weight * (self.targets[:, POSTURE_JOINTS] - self.grasp_targets[POSTURE_JOINTS]).square().sum(-1),
            "action": -c.action_weight * self.action[:, 5:].square().sum(-1),
            "centre": -c.centre_weight * (pos[:, 0] - self.ref_pos[:, 0]).abs(),
        }
        self.extras["log"] = {f"reward/{k}": v.mean() for k, v in terms.items()}
        self.extras["log"]["passes_per_episode_running"] = self.passes.float().mean()
        self.extras["log"]["max_passes"] = self.passes.float().max()
        return sum(terms.values())

    def _reset_idx(self, env_ids):
        env_ids = torch.as_tensor(env_ids, device=self.device)
        super(PenSpinEnv, self)._reset_idx(env_ids)
        k = len(env_ids)
        q = self.bank["q"][env_ids]
        targets = (self.grasp_targets.expand(k, -1) + self.cfg.joint_noise * torch.randn(k, 22, device=self.device))
        targets[:, :5] = self.grasp_targets[:5]
        targets = targets.clamp(self.q_lo, self.q_hi)
        pos, quat = self.bank["pos"][env_ids], self.bank["quat"][env_ids]
        self._write_state(env_ids, q, targets, pos, quat)
        self.targets[env_ids] = targets
        self.action[env_ids] = 0
        self.ref_pos[env_ids] = pos
        from isaaclab.utils.math import quat_apply
        axis = quat_apply(quat, torch.tensor([1.0, 0.0, 0.0], device=self.device).expand(k, 3))
        self.heading[env_ids] = torch.atan2(axis[:, 1], axis[:, 0])
        for buf in (self.progress, self.best, self.turned, self.step_turn):
            buf[env_ids] = 0
        self.holding[env_ids] = False
        self.current[env_ids] = 1
        self.cycle_step[env_ids] = 0
        self.target_slot[env_ids] = CYCLE[0]
        self.stable[env_ids] = 0
        self.passes[env_ids] = 0
        self.just_passed[env_ids] = False
        self.dropped[env_ids] = False
        # Start sides of the true 12 clamp: index below, the rest above (unmeasured fingers default to +).
        start = torch.tensor([-1.0, 1.0, 1.0, 1.0], device=self.device).expand(k, 4)
        self.desired[env_ids] = self._desired(start, self.current[env_ids], self.target_slot[env_ids])
        self.clearance[env_ids] = 0
