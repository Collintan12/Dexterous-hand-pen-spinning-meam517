"""Reference-tracking RL task: follow one recorded FingerPass round (from the stitched MPC) and loop it.

Same hand pose, physics and pen as the MPC. The policy outputs a residual on the reference joint targets;
episodes start at a random phase of the reference (reference state initialisation) and end early when the
pen leaves the reference (DeepMimic-style), so the policy learns to stay on the recorded motion and to
bridge the seam between the end of one round and the start of the next.
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sim"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mpc"))
from pen_env import N_OBS, PenSpinCfg, PenSpinEnv  # noqa: E402
from spec import PEN  # noqa: E402

EXTRA_OBS = 2 + 3 + 3 + 22 + 22
HALF_SHAFT = PEN["length"] / 2 - PEN["radius"]


@configclass
class TrackCfg(PenSpinCfg):
    episode_length_s = 8.0
    observation_space = N_OBS + EXTRA_OBS
    fast_contact_queries = True
    mass_range = (0.95, 1.05)
    friction_range = (0.95, 1.05)
    reference: str = os.environ.get("FP_REFERENCE", "")
    residual_scale: float = 0.3         # rad of joint-target residual at |action| = 1
    seam_blend_s: float = 0.4           # joints of the last part of the round are blended into the round's start
    along_weight: float = 0.3           # sliding along the pen's own axis counts this much in the position error
    residual_rate: float = 0.25         # low-pass on the residual (1: no filter)
    state_noise: float = 0.005          # rad of joint noise at reference-state resets
    start_at_zero: bool = False         # evaluation: every environment starts at phase 0
    # reward
    pos_weight: float = 0.3
    axis_weight: float = 0.5
    joint_weight: float = 0.2
    pos_scale: float = 0.015            # m
    axis_scale: float = 0.35            # rad
    joint_scale: float = 0.6            # rad (norm over the 17 finger joints)
    action_weight: float = 0.01
    penetration_weight: float = 100.0   # per metre above 1 mm
    thumb_weight: float = 0.05          # per N of thumb contact
    fail_penalty: float = 1.0
    force_weight: float = 0.0           # per N of finger force above force_limit (summed over fingers)
    force_limit: float = 6.0
    free_weight: float = 0.0            # per step with no finger touching the pen
    # early termination
    max_pos_error: float = 0.035
    max_along_error: float = 0.09
    max_axis_error_deg: float = 50.0


class TrackEnv(PenSpinEnv):
    cfg: TrackCfg

    def __init__(self, cfg: TrackCfg, render_mode=None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        dev, n = self.device, self.num_envs
        ref = np.load(cfg.reference)
        self.R = {k: torch.tensor(ref[k], dtype=torch.float32, device=dev)
                  for k in ("q", "qd", "targets", "pen_pos", "pen_quat", "pen_axis", "pen_linvel", "pen_angvel")}
        self.T = self.R["q"].shape[0] - 1          # phases 0..T-1; state T is the seam back to phase 0
        # The round does not end exactly where it starts: ease the joint references of the last part into the
        # start posture so that the wrap to phase 0 asks for no jump of the fingers.
        blend = int(cfg.seam_blend_s * 60)
        if blend > 0:
            w = torch.linspace(0, 1, blend + 1, device=dev)[1:, None]
            for k in ("q", "targets"):
                self.R[k][self.T - blend:self.T] = (1 - w) * self.R[k][self.T - blend:self.T] + w * self.R[k][0]
        self.centre = torch.tensor(ref["ref_centre"], dtype=torch.float32, device=dev)
        self.phase = torch.zeros(n, dtype=torch.long, device=dev)
        self.residual = torch.zeros(n, 22, device=dev)
        self.failed = torch.zeros(n, dtype=torch.bool, device=dev)
        self.pos_error = torch.zeros(n, device=dev)
        self.axis_error = torch.zeros(n, device=dev)
        self.laps = torch.zeros(n, device=dev)
        self.along_error = torch.zeros(n, device=dev)
        self.ref_pos[:] = self.centre
        print(f"[track] reference {cfg.reference}: {self.T} steps ({self.T / 60:.2f} s)", flush=True)

    # ------------------------------------------------------------------ MDP
    def _pre_physics_step(self, actions):
        self.action = actions.clamp(-1, 1).clone()
        self.action[:, :5] = 0  # the thumb stays where the reference keeps it
        c = self.cfg
        self.residual += c.residual_rate * (c.residual_scale * self.action - self.residual)
        nxt = (self.phase + 1) % self.T
        self.targets = (self.R["targets"][nxt] + self.residual).clamp(self.q_lo, self.q_hi)
        self.robot.set_joint_position_target(self._to_isaac(self.targets))

    def _errors(self):
        pos, _, axis = self._pen_state()
        r_pos, r_axis = self.R["pen_pos"][self.phase], self.R["pen_axis"][self.phase]
        offset = pos - r_pos
        along = (offset * r_axis).sum(-1)
        self.along_error = along.abs()
        pos_error = ((offset - along[:, None] * r_axis).square().sum(-1) + (self.cfg.along_weight * along).square()).sqrt()
        axis_error = torch.acos((axis * r_axis).sum(-1).clamp(-1, 1))
        return pos, axis, pos_error, axis_error

    def _get_observations(self):
        obs = super()._get_observations()["policy"]
        pos, axis, _, _ = self._errors()
        ang = 2 * math.pi * self.phase.float() / self.T
        look = (self.phase + 6) % self.T
        span = self.q_hi - self.q_lo
        extra = torch.cat([torch.sin(ang)[:, None], torch.cos(ang)[:, None], 20 * (self.R["pen_pos"][self.phase] - pos),
                           self.R["pen_axis"][self.phase] - axis, 2 * (self.R["q"][self.phase] - self._q()),
                           2 * (self.R["targets"][look] - self.targets)], -1)
        return {"policy": torch.cat([obs, torch.nan_to_num(extra).clamp(-10, 10)], -1)}

    def _get_dones(self):
        c = self.cfg
        wrapped = self.phase + 1 >= self.T
        self.laps += wrapped.float()
        self.phase = (self.phase + 1) % self.T
        _, _, self.pos_error, self.axis_error = self._errors()
        self.failed = ((self.pos_error > c.max_pos_error) | (self.axis_error > math.radians(c.max_axis_error_deg))
                       | (self.along_error > c.max_along_error))
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        return self.failed, time_out

    def _get_rewards(self):
        c = self.cfg
        per, _ = self._finger_forces()
        joint_error = (self._q()[:, 5:] - self.R["q"][self.phase][:, 5:]).norm(dim=-1)
        terms = {
            "pos": c.pos_weight * torch.exp(-(self.pos_error / c.pos_scale) ** 2),
            "axis": c.axis_weight * torch.exp(-(self.axis_error / c.axis_scale) ** 2),
            "joint": c.joint_weight * torch.exp(-(joint_error / c.joint_scale) ** 2),
            "action": -c.action_weight * self.action[:, 5:].square().sum(-1),
            "penetration": -c.penetration_weight * (self.physx_penetration() - 0.001).clamp(min=0),
            "thumb": -c.thumb_weight * per[:, 0],
            "force": -c.force_weight * (per[:, 1:] - c.force_limit).clamp(min=0).sum(-1),
            "free": -c.free_weight * (per[:, 1:].max(-1).values < 0.05).float(),
            "fail": -c.fail_penalty * self.failed.float(),
        }
        self.extras["log"] = {f"reward/{k}": v.mean() for k, v in terms.items()}
        self.extras["log"]["along_error_mm"] = 1000 * self.along_error.mean()
        self.extras["log"]["pos_error_mm"] = 1000 * self.pos_error.mean()
        self.extras["log"]["axis_error_deg"] = torch.rad2deg(self.axis_error).mean()
        self.extras["log"]["fail_rate"] = self.failed.float().mean()
        self.extras["log"]["laps_mean"] = self.laps.mean()
        return sum(terms.values())

    def _reset_idx(self, env_ids):
        env_ids = torch.as_tensor(env_ids, device=self.device)
        super(PenSpinEnv, self)._reset_idx(env_ids)
        k = len(env_ids)
        if self.cfg.start_at_zero:
            phase = torch.zeros(k, dtype=torch.long, device=self.device)
        else:
            phase = torch.randint(0, self.T, (k,), device=self.device)
        self.phase[env_ids] = phase
        q = (self.R["q"][phase] + self.cfg.state_noise * torch.randn(k, 22, device=self.device)).clamp(self.q_lo, self.q_hi)
        targets = self.R["targets"][phase]
        self.robot.write_joint_state_to_sim(self._to_isaac(q), self._to_isaac(self.R["qd"][phase]), env_ids=env_ids)
        self.robot.set_joint_position_target(self._to_isaac(targets), env_ids=env_ids)
        root = torch.zeros(k, 13, device=self.device)
        root[:, :3] = self.R["pen_pos"][phase] + self.scene.env_origins[env_ids]
        root[:, 3:7] = self.R["pen_quat"][phase]
        root[:, 7:10] = self.R["pen_linvel"][phase]
        root[:, 10:13] = self.R["pen_angvel"][phase]
        self.pen.write_root_state_to_sim(root, env_ids=env_ids)
        self.targets[env_ids] = targets
        self.action[env_ids] = 0
        self.residual[env_ids] = 0
        self.ref_pos[env_ids] = self.centre
        axis = quat_apply(self.R["pen_quat"][phase], torch.tensor([1.0, 0.0, 0.0], device=self.device).expand(k, 3))
        self.heading[env_ids] = torch.atan2(axis[:, 1], axis[:, 0])
        for buf in (self.progress, self.best, self.laps, self.pos_error, self.axis_error):
            buf[env_ids] = 0
        self.holding[env_ids] = False
        self.failed[env_ids] = False
