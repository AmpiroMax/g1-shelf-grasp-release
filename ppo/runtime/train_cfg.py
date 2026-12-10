"""Shared rsl_rl runner/algorithm/policy config for training and playback.

Kept isaac-free (pure dict) so it can be imported without launching a
SimulationApp or parsing CLI args. Both train_grasp.py and play_video.py use
this so the network built for playback matches the one used for training.
"""


def make_train_cfg(args) -> dict:
    return {
        # also the truncated-BPTT window for the recurrent policy: gradients
        # flow at most this many steps back, i.e. the learnable memory horizon.
        # 96 steps @ 50 Hz ~= 2 s of interaction the LSTM can learn to use.
        "num_steps_per_env": 96,
        "save_interval": 100,
        "logger": getattr(args, "logger", "tensorboard"),
        "wandb_project": "g1_shelf_grasp",
        "experiment_name": f"grasp_{args.object}",
        "run_name": getattr(args, "run_name", ""),
        # asymmetric actor-critic: the critic additionally sees privileged state
        "obs_groups": {"policy": ["policy"], "critic": ["policy", "privileged"]},
        "policy": {
            "class_name": "GraspActorCriticRecurrent",
            "rnn_type": "lstm",
            "rnn_hidden_dim": 256,
            "rnn_num_layers": 2,
            "actor_hidden_dims": [256, 128],
            "critic_hidden_dims": [256, 128],
            "activation": "elu",
            "init_noise_std": 1.0,
            "actor_obs_normalization": True,
            "critic_obs_normalization": True,
        },
        "algorithm": {
            "class_name": "GraspPPO",
            "aux_fwd_coef": 0.5,
            "aux_sysid_coef": 0.5,
            "corr_every": 10,
            "num_learning_epochs": 5,
            "num_mini_batches": 8,
            "clip_param": 0.2,
            "gamma": 0.99,
            "lam": 0.95,
            "value_loss_coef": 1.0,
            "entropy_coef": 0.006,
            "learning_rate": 3.0e-4,
            "max_grad_norm": 1.0,
            "use_clipped_value_loss": True,
            "schedule": "adaptive",
            "desired_kl": 0.01,
        },
    }
