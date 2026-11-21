# Copyright (c) 2026, redDog RL contributors.
# SPDX-License-Identifier: BSD-3-Clause

"""Check that the AMP reference clips and the simulator's ``amp_obs`` describe the same thing.

Every frame of a clip is written into its own environment (root pose, root velocity, leg joints),
then ``mdp.amp_obs`` is evaluated and compared with ``amp.frame_features`` of the dataset.  The
position-like blocks (joint angles, gravity, wheel centres) validate the joint order, signs and
frames; the velocity blocks only need to be close because PhysX may not refresh link velocities
without a step.

    python check_amp_data.py --visualizer none --clips trot_left yaw_left
"""

import argparse
import json
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from isaaclab.app import add_launcher_args, launch_simulation

import red_dog_utils as utils

parser = argparse.ArgumentParser(description="Validate AMP reference data against the simulator.")
parser.add_argument("--task", type=str, default="RedDog-Velocity-Flat-v0")
parser.add_argument("--clips", nargs="+", default=["trot_left", "trot_right", "yaw_left", "yaw_right"])
parser.add_argument("--dataset_dir", type=str, default=os.path.join(PROJECT_ROOT, "assets/redDog/datasets"))
add_launcher_args(parser)
args_cli = parser.parse_args()

BLOCKS = (
    ("joint_pos", slice(0, 12)),
    ("joint_vel", slice(12, 24)),
    ("lin_vel_b", slice(24, 27)),
    ("ang_vel_b", slice(27, 30)),
    ("gravity_b", slice(30, 33)),
    ("wheel_pos_b", slice(33, 45)),
    ("wheel_vel_b", slice(45, 57)),
)


def main(env_cfg) -> None:
    import gymnasium as gym
    import torch

    import amp
    from config.tasks.velocity import mdp
    from isaaclab.utils.math import quat_apply

    env = gym.make(args_cli.task, cfg=env_cfg).unwrapped
    env.reset()
    robot = env.scene["robot"]
    cache = mdp._amp_cache(env)
    all_ids = torch.arange(env.num_envs, device=env.device)

    for clip in args_cli.clips:
        with open(os.path.join(args_cli.dataset_dir, f"{clip}.json")) as handle:
            raw = torch.tensor(json.load(handle)["Frames"], dtype=torch.float32, device=env.device)
        n = min(raw.shape[0], env.num_envs)
        raw = raw[:n]
        ids = all_ids[:n]
        feat = amp.frame_features(raw)

        origins = env.scene.env_origins[:n]
        pose = torch.cat([origins + torch.tensor([0.0, 0.0, 1.0], device=env.device) * raw[:, 2:3], raw[:, 3:7]], dim=1)
        lin_w = quat_apply(raw[:, 3:7], raw[:, 31:34])
        ang_w = quat_apply(raw[:, 3:7], raw[:, 34:37])
        robot.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
        robot.write_root_velocity_to_sim_index(root_velocity=torch.cat([lin_w, ang_w], dim=1), env_ids=ids)
        robot.write_joint_state_to_sim_index(
            position=feat[:, 0:12], velocity=feat[:, 12:24], joint_ids=cache["leg_ids"], env_ids=ids
        )
        sim = mdp.amp_obs(env)[:n]

        print(f"\n== {clip}: {n} frames")
        print(f"  {'block':<12} {'max|err|':>9} {'mean|err|':>10} {'mean|ref|':>10}")
        for name, sl in BLOCKS:
            err = (sim[:, sl] - feat[:, sl]).abs()
            print(f"  {name:<12} {err.max().item():9.4f} {err.mean().item():10.4f} {feat[:, sl].abs().mean().item():10.4f}")
        if clip == args_cli.clips[0]:
            idx = 0
            print("  frame 0 wheel_pos sim:", [round(v, 3) for v in sim[idx, 33:45].tolist()])
            print("  frame 0 wheel_pos ref:", [round(v, 3) for v in feat[idx, 33:45].tolist()])

    env.close()


if __name__ == "__main__":
    args_cli.require_kit = True
    with launch_simulation(None, args_cli):
        import config.tasks  # noqa: F401

        env_cfg, _ = utils.load_cfgs(args_cli.task)
        env_cfg.scene.num_envs = 101
        env_cfg.seed = 0
        for event_name in vars(env_cfg.events):
            if event_name != "reset_scene_to_default":
                setattr(env_cfg.events, event_name, None)
        env_cfg.curriculum = None
        env_cfg.compute_final_obs = False
        main(env_cfg)
