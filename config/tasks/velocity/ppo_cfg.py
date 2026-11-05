# Copyright (c) 2026, redDog RL contributors.
# SPDX-License-Identifier: BSD-3-Clause

"""HIM-59 + PPO training configuration (design.md sections 2.5, 3)."""

from __future__ import annotations

from isaaclab.utils import configclass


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


@configclass
class RedDogFlatPpoCfg(RedDogPpoCfg):
    experiment_name: str = "red_dog_him_flat"
    max_iterations: int = 10000
