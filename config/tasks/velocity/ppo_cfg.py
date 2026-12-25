# Copyright (c) 2026, redDog RL contributors.
# SPDX-License-Identifier: BSD-3-Clause

"""HIM-59 + PPO training configuration (design.md sections 2.5, 3)."""

from __future__ import annotations

from isaaclab.utils import configclass


@configclass
class AmpCfg:
    """Adversarial motion prior for turn / lateral gaits (amp.py, enabled by train.py --amp)."""

    dataset_dir: str = "assets/redDog/datasets"
    clips: tuple[str, ...] = ("trot_left", "trot_right", "yaw_left", "yaw_right")
    mirror: bool = True
    std_floor: float = 0.05
    hidden_dims: tuple[int, ...] = (1024, 512, 256)
    learning_rate: float = 2.0e-4
    batch_size: int = 4096
    updates_per_iter: int = 20
    buffer_size: int = 262144
    min_buffer: int = 8192
    grad_penalty: float = 10.0
    logit_decay: float = 1.0e-2
    input_noise: float = 0.0
    # Fraction of discriminator negatives made by holding a reference pose still.
    frozen_fraction: float = 0.25
    # Same per-second units as RewardManager weights. At 50 Hz the max bonus is 0.04.
    reward_weight: float = 2.0
    warmup_iters: int = 300
    progress_tau: float = 0.10  # seconds, signed velocity smoothing
    lateral_deadband: float = 0.03  # m/s
    yaw_deadband: float = 0.05  # rad/s
    wheel_slip_weight: float = -0.5


@configclass
class RedDogPpoCfg:
    seed: int = 42
    device: str = "cuda:0"
    experiment_name: str = "red_dog_him_rough"
    run_name: str = ""
    max_iterations: int = 20000
    save_interval: int = 100

    # Rollout
    num_steps_per_env: int = 24

    # HIM-59 network
    history_length: int = 6
    frame_dim: int = 59
    latent_dim: int = 16
    encoder_hidden_dims: tuple[int, int] = (128, 64)
    target_hidden_dims: tuple[int, int] = (128, 64)
    actor_hidden_dims: tuple[int, int, int] = (512, 256, 128)
    critic_hidden_dims: tuple[int, int, int] = (512, 256, 128)
    activation: str = "elu"
    init_noise_std: float = 1.0
    num_prototype: int = 32
    temperature: float = 3.0
    sinkhorn_eps: float = 0.05
    sinkhorn_iters: int = 3
    velocity_scale: float = 2.0

    # PPO
    num_learning_epochs: int = 5
    num_mini_batches: int = 4
    learning_rate: float = 1.0e-3
    schedule: str = "adaptive"
    desired_kl: float = 0.01
    gamma: float = 0.99
    lam: float = 0.95
    clip_param: float = 0.2
    entropy_coef: float = 0.003
    value_loss_coef: float = 1.0
    max_grad_norm: float = 1.0
    normalize_advantage: bool = True

    # Estimator
    estimator_learning_rate: float = 1.0e-3
    estimator_max_grad_norm: float = 10.0

    amp: AmpCfg = AmpCfg()


@configclass
class RedDogFlatPpoCfg(RedDogPpoCfg):
    experiment_name: str = "red_dog_him_flat"
    max_iterations: int = 10000
