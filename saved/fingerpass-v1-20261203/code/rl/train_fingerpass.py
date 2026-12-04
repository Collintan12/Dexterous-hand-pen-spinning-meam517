"""PPO (rsl_rl) on the FingerPass task.

usage (from pen/): $ISAAC_PY rl/train_fingerpass.py --out ../runs/ppo-fingerpass --envs 1024 --iterations 300
"""
import argparse
import os
import sys
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--out", type=Path, required=True)
p.add_argument("--envs", type=int, default=1024)
p.add_argument("--iterations", type=int, default=300)
p.add_argument("--steps", type=int, default=32, help="Control steps per environment per PPO iteration")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--resume", type=Path, help="Checkpoint to continue from")
from isaaclab.app import AppLauncher
AppLauncher.add_app_launcher_args(p)
a = p.parse_args()
a.headless = True
HERE = Path(__file__).resolve().parent
os.environ.setdefault("PEN_GRASP", str(HERE.parent / "sim/grasp_slot12.json"))
app = AppLauncher(a).app

import torch
from isaaclab_rl.rsl_rl import (RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg,
                                RslRlVecEnvWrapper)
from rsl_rl.runners import OnPolicyRunner

sys.path.insert(0, str(HERE))
from fingerpass_env import FingerPassCfg, FingerPassEnv

torch.manual_seed(a.seed)
cfg = FingerPassCfg()
cfg.scene.num_envs = a.envs
cfg.sim.device = a.device
cfg.seed = a.seed
env = FingerPassEnv(cfg)
agent = RslRlOnPolicyRunnerCfg(
    seed=a.seed, device=a.device, num_steps_per_env=a.steps, max_iterations=a.iterations, save_interval=25,
    experiment_name="fingerpass", obs_groups={"policy": ["policy"], "critic": ["policy"]}, clip_actions=1.0,
    policy=RslRlPpoActorCriticCfg(init_noise_std=0.3, actor_obs_normalization=True, critic_obs_normalization=True,
                                  actor_hidden_dims=[512, 256, 128], critic_hidden_dims=[512, 256, 128], activation="elu"),
    algorithm=RslRlPpoAlgorithmCfg(num_learning_epochs=5, num_mini_batches=4, learning_rate=3e-4, schedule="adaptive",
                                   gamma=0.99, lam=0.95, entropy_coef=0.005, desired_kl=0.01, max_grad_norm=1.0,
                                   value_loss_coef=1.0, use_clipped_value_loss=True, clip_param=0.2),
)
a.out.mkdir(parents=True, exist_ok=True)
runner = OnPolicyRunner(RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions), agent.to_dict(), log_dir=str(a.out), device=a.device)
if a.resume:
    runner.load(str(a.resume))
runner.learn(num_learning_iterations=a.iterations, init_at_random_ep_len=True)
app.close()
