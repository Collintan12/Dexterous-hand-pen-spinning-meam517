from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg

STEPS = 32


def agent_cfg(iterations, seed, device):
    return RslRlOnPolicyRunnerCfg(
        seed=seed, device=device, num_steps_per_env=STEPS, max_iterations=iterations, save_interval=50,
        experiment_name="fingerpass-track", obs_groups={"policy": ["policy"], "critic": ["policy"]}, clip_actions=1.0,
        policy=RslRlPpoActorCriticCfg(init_noise_std=0.3, actor_obs_normalization=True, critic_obs_normalization=True,
                                      actor_hidden_dims=[512, 256, 128], critic_hidden_dims=[512, 256, 128], activation="elu"),
        algorithm=RslRlPpoAlgorithmCfg(num_learning_epochs=5, num_mini_batches=4, learning_rate=3e-4, schedule="adaptive",
                                       gamma=0.98, lam=0.95, entropy_coef=0.002, desired_kl=0.01, max_grad_norm=1.0,
                                       value_loss_coef=1.0, use_clipped_value_loss=True, clip_param=0.2),
    )
