# Copyright (c) 2026, redDog RL contributors.
# SPDX-License-Identifier: BSD-3-Clause

"""Inspect the configured redDog pose with a single robot.

Run with the GUI::

    python check_pose.py --visualizer kit
    python check_pose.py --visualizer kit --settle 100

The robot is spawned with ``events = None``, so the printed default pose is exactly the K204
pose in ``config/red_dog_cfg.py``.  With ``--settle`` the script holds zero actions for N control
steps and prints the pose after the PD droop, the base height and the wheel contact forces.
"""

import argparse
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from isaaclab.app import add_launcher_args, launch_simulation

import red_dog_utils as utils

parser = argparse.ArgumentParser(description="Inspect the redDog K204 default pose.")
parser.add_argument("--task", type=str, default="RedDog-Velocity-Flat-v0")
parser.add_argument("--settle", type=int, default=0, help="Control steps to hold zero actions.")
add_launcher_args(parser)
args_cli = parser.parse_args()
if getattr(args_cli, "visualizer", None) is None:
    args_cli.visualizer = ["kit"]


def main(env_cfg) -> None:
    import gymnasium as gym
    import torch

    from config.red_dog_cfg import JOINT_NAMES, WHEEL_BODY_NAMES

    env = gym.make(args_cli.task, cfg=env_cfg).unwrapped
    env.reset()
    robot = env.scene["robot"]

    def report(tag: str) -> None:
        base_z = robot.data.root_pos_w.torch[0, 2] - env.scene.env_origins[0, 2]
        print(f"\n{tag}")
        print(f"  base height above env origin: {base_z.item():.4f} m")
        print(f"  base position: {robot.data.root_pos_w.torch[0].tolist()}")
        joint_pos = robot.data.joint_pos.torch[0]
        default = robot.data.default_joint_pos.torch[0]
        print(f"  {'joint':<18} {'default':>9} {'actual':>9} {'delta':>9}")
        for index, name in enumerate(robot.joint_names):
            if name not in JOINT_NAMES:
                continue
            print(
                f"  {name:<18} {default[index].item():9.4f} {joint_pos[index].item():9.4f} "
                f"{(joint_pos[index] - default[index]).item():9.4f}"
            )
        contact = env.scene.sensors["contact_forces"]
        forces = contact.data.net_forces_w_history.torch[0, -1]
        wheel_ids = contact.find_sensors(WHEEL_BODY_NAMES, preserve_order=True)[0]
        print("  wheel contact force [N]: " + ", ".join(
            f"{name} {forces[index].norm().item():.1f}" for name, index in zip(WHEEL_BODY_NAMES, wheel_ids)
        ))

    report("default pose (no physics steps)")
    if args_cli.settle > 0:
        zero = torch.zeros(1, env.action_manager.total_action_dim, device=env.device)
        for _ in range(args_cli.settle):
            obs, _, terminated, time_outs, _ = env.step(zero)
            if bool((terminated | time_outs).any()):
                print("[WARN] episode terminated during settle; stopping.")
                break
        report(f"pose after {args_cli.settle} zero-action steps")

    env.close()


if __name__ == "__main__":
    args_cli.require_kit = True
    with launch_simulation(None, args_cli):
        import config.tasks  # noqa: F401

        env_cfg, _ = utils.load_cfgs(args_cli.task)
        env_cfg.scene.num_envs = 1
        env_cfg.seed = 0
        for event_name in vars(env_cfg.events):
            if event_name != "reset_scene_to_default":
                setattr(env_cfg.events, event_name, None)
        env_cfg.curriculum = None
        env_cfg.compute_final_obs = False
        main(env_cfg)
