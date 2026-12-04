"""PPO (rsl_rl) on the FingerPass reference-tracking task.

usage (from pen/): $ISAAC_PY rl/train_track.py --reference REF.npz --out ../runs/rl-track/v1 --envs 2048 --iterations 1500
"""
import argparse
import os
import sys
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--reference", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
p.add_argument("--envs", type=int, default=2048)
p.add_argument("--iterations", type=int, default=1000)
p.add_argument("--steps", type=int, default=32)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--resume", type=Path)
p.add_argument("--randomize", type=float, help="mass/friction range half-width (default: the env's 0.05)")
p.add_argument("--set", nargs="*", default=[], help="cfg overrides name=value")
from isaaclab.app import AppLauncher
AppLauncher.add_app_launcher_args(p)
a = p.parse_args()
a.headless = True
HERE = Path(__file__).resolve().parent
os.environ.setdefault("PEN_GRASP", str(HERE.parent / "sim/grasp_slot12.json"))
os.environ["FP_REFERENCE"] = str(a.reference.resolve())
app = AppLauncher(a).app

import torch
from isaaclab_rl.rsl_rl import (RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg,
                                RslRlVecEnvWrapper)
from rsl_rl.runners import OnPolicyRunner

sys.path.insert(0, str(HERE))
from track_env import TrackCfg, TrackEnv

torch.manual_seed(a.seed)
cfg = TrackCfg()
cfg.reference = str(a.reference.resolve())
cfg.scene.num_envs = a.envs
cfg.sim.device = a.device
cfg.seed = a.seed
if a.randomize is not None:
    cfg.mass_range = (1 - a.randomize, 1 + a.randomize)
    cfg.friction_range = (1 - a.randomize, 1 + a.randomize)
for item in a.set:
    k, v = item.split("=")
    setattr(cfg, k, type(getattr(cfg, k))(float(v)) if not isinstance(getattr(cfg, k), bool) else v == "1")
env = TrackEnv(cfg)


from agent_cfg import agent_cfg

agent = agent_cfg(a.iterations, a.seed, a.device)
a.out.mkdir(parents=True, exist_ok=True)
runner = OnPolicyRunner(RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions), agent.to_dict(), log_dir=str(a.out), device=a.device)
if a.resume:
    runner.load(str(a.resume))
runner.learn(num_learning_iterations=a.iterations, init_at_random_ep_len=True)
print("[train] finished", flush=True)
os._exit(0)
