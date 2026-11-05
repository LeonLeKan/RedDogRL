# Copyright (c) 2026, redDog RL contributors.
# SPDX-License-Identifier: BSD-3-Clause

"""redDog velocity task registration."""

import gymnasium as gym

from . import env_cfg, ppo_cfg

gym.register(
    id="RedDog-Velocity-Rough-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:RedDogVelocityEnvCfg",
        "train_cfg_entry_point": f"{__name__}.ppo_cfg:RedDogPpoCfg",
    },
)

gym.register(
    id="RedDog-Velocity-Flat-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:RedDogFlatEnvCfg",
        "train_cfg_entry_point": f"{__name__}.ppo_cfg:RedDogFlatPpoCfg",
    },
)
