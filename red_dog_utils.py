# Copyright (c) 2026, redDog RL contributors.
# SPDX-License-Identifier: BSD-3-Clause

"""Shared helpers for train/play/export/check_pose.

This module must stay importable before the simulator starts, so it does not import
``isaaclab`` or ``isaacsim`` at module scope.
"""

from __future__ import annotations

import argparse
import glob
import os
from datetime import datetime

LOG_ROOT = "logs"
DEFAULT_TASK = "RedDog-Velocity-Rough-v0"


def add_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("redDog")
    group.add_argument("--task", type=str, default=DEFAULT_TASK, help="Gym task id.")
    group.add_argument("--num_envs", type=int, default=None, help="Number of environments.")
    group.add_argument("--seed", type=int, default=None, help="Environment and torch seed.")
    group.add_argument("--max_iterations", type=int, default=None, help="Training iterations.")
    group.add_argument("--learning_rate", type=float, default=None, help="Override PPO/HIM learning rate.")
    group.add_argument("--checkpoint", type=str, default=None, help="Checkpoint file or run directory.")
    group.add_argument("--run_name", type=str, default="", help="Suffix for the generated run folder.")
    group.add_argument("--num_steps", type=int, default=1000, help="Playback steps (play only).")


def load_cfgs(task_name: str):
    """Return ``(env_cfg, train_cfg)`` resolved from the gym registry."""
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

    env_cfg = load_cfg_from_registry(task_name, "env_cfg_entry_point")
    train_cfg = load_cfg_from_registry(task_name, "train_cfg_entry_point")
    return env_cfg, train_cfg


def apply_cli(env_cfg, train_cfg, args: argparse.Namespace) -> None:
    if args.num_envs is not None:
        env_cfg.scene.num_envs = args.num_envs
    if args.seed is not None:
        env_cfg.seed = args.seed
        train_cfg.seed = args.seed
    if args.learning_rate is not None:
        train_cfg.learning_rate = args.learning_rate
    device = getattr(args, "device", None)
    if device is not None:
        env_cfg.sim.device = device
        train_cfg.device = device


def run_dir(experiment_name: str, run_name: str = "") -> str:
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    name = f"{stamp}_{run_name}" if run_name else stamp
    return os.path.join(LOG_ROOT, "him_ppo", experiment_name, name)


def experiment_dir(experiment_name: str) -> str:
    return os.path.join(LOG_ROOT, "him_ppo", experiment_name)


def resolve_checkpoint(checkpoint: str | None, experiment_name: str) -> str:
    root = os.path.abspath(experiment_dir(experiment_name))
    if checkpoint is None:
        files = glob.glob(os.path.join(root, "*", "model_*.pt"))
        if not files:
            raise FileNotFoundError(f"No checkpoint under {root}")
        return max(files, key=os.path.getmtime)

    path = os.path.abspath(os.path.expanduser(checkpoint))
    if os.path.isfile(path):
        return path
    if os.path.isdir(path):
        files = glob.glob(os.path.join(path, "model_*.pt"))
        if not files:
            raise FileNotFoundError(f"No checkpoint under {path}")
        return max(files, key=os.path.getmtime)
    matches = glob.glob(os.path.join(root, "*", checkpoint))
    if len(matches) == 1:
        return matches[0]
    raise FileNotFoundError(f"Could not resolve checkpoint '{checkpoint}' under {root}")


def dump_cfgs(env_cfg, train_cfg, target_dir: str) -> None:
    from isaaclab.utils.io import dump_yaml

    os.makedirs(target_dir, exist_ok=True)
    dump_yaml(os.path.join(target_dir, "env.yaml"), env_cfg)
    dump_yaml(os.path.join(target_dir, "train.yaml"), train_cfg)


def print_banner(mode: str, task_name: str, env_cfg, train_cfg, log_dir: str) -> None:
    print("=" * 78)
    print(f"redDog {mode}")
    print("=" * 78)
    print(f"  task       : {task_name}")
    print(f"  device     : {env_cfg.sim.device}")
    print(f"  num_envs   : {env_cfg.scene.num_envs}")
    print(f"  control    : {1.0 / (env_cfg.sim.dt * env_cfg.decimation):.1f} Hz, episode {env_cfg.episode_length_s}s")
    print(f"  action     : 16 (12 leg positions + 4 wheel velocities)")
    print(f"  policy obs : 59 x 6 = 354, newest-first")
    print(f"  run dir    : {log_dir}")
    print("=" * 78)
