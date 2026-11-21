# Copyright (c) 2026, redDog RL contributors.
# SPDX-License-Identifier: BSD-3-Clause

"""Fixed-command benchmark for turn-in-place and pure lateral motion on flat ground.

Every env gets the same (vx=0, vy, wz) command for ``--seconds``; the first ``--skip`` seconds are
a transient and not scored.  Reported per checkpoint and command:

* tracking: mean body-frame vy / wz against the command, and the vx drift
* ``slip``: contact-point speed of the loaded wheels [m/s, summed over the wheels] -- the
  scuffing metric (a planted or cleanly rolling wheel is 0, a wheel dragged sideways is not)
* ``slip95``: 95th percentile of that per-step sum
* ``loaded``: mean number of wheels carrying load (a stepping gait lifts two at a time)
* height and fall rate

    python eval_turn_lateral.py --checkpoints logs/him_ppo/red_dog_him_rough/<run>/model_9999.pt
    python eval_turn_lateral.py --checkpoints <a> <b> --vy 0.2 0.4 --wz 0.3 0.8 --out result.json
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

parser = argparse.ArgumentParser(description="Turn / lateral benchmark for redDog checkpoints.")
utils.add_args(parser)
add_launcher_args(parser)
parser.add_argument("--checkpoints", nargs="+", required=True)
parser.add_argument("--vy", type=float, nargs="*", default=[0.2, 0.4], help="Lateral commands [m/s]; each is run left (+) and right (-).")
parser.add_argument("--wz", type=float, nargs="*", default=[0.3, 0.8], help="Yaw-rate commands [rad/s]; each is run left (+) and right (-).")
parser.add_argument("--seconds", type=float, default=10.0)
parser.add_argument("--skip", type=float, default=2.0)
parser.add_argument("--friction", type=float, default=None, help="Fix friction of every body (default: training randomisation).")
parser.add_argument("--stochastic", action="store_true")
parser.add_argument("--out", type=str, default=None)
args_cli = parser.parse_args()
if args_cli.num_envs is None:
    args_cli.num_envs = 128
if args_cli.task == utils.DEFAULT_TASK:
    args_cli.task = "RedDog-Velocity-Flat-v0"


def load_actor(train_cfg, checkpoint, device):
    import torch

    from him import HimActor

    actor = HimActor(
        history_length=train_cfg.history_length,
        frame_dim=train_cfg.frame_dim,
        latent_dim=train_cfg.latent_dim,
        encoder_hidden_dims=train_cfg.encoder_hidden_dims,
        target_hidden_dims=train_cfg.target_hidden_dims,
        actor_hidden_dims=train_cfg.actor_hidden_dims,
        activation=train_cfg.activation,
        num_prototype=train_cfg.num_prototype,
    )
    state = torch.load(checkpoint, map_location=device, weights_only=False)
    actor.load_state_dict(state["actor"])
    return actor.to(device).eval(), state.get("iteration", "?")


def run_trial(env, actor, vy, wz, seconds, skip):
    import torch

    from config.red_dog_cfg import WHEEL_BODY_NAMES
    from config.tasks.velocity import mdp
    from isaaclab.managers import SceneEntityCfg

    term = env.command_manager.get_term("base_velocity")
    robot = env.scene["robot"]
    sensor = env.scene.sensors["contact_forces"]
    wheel_sensor_ids = sensor.find_sensors(WHEEL_BODY_NAMES, preserve_order=True)[0]
    asset_cfg = SceneEntityCfg("robot", body_names=WHEEL_BODY_NAMES, preserve_order=True)
    asset_cfg.resolve(env.scene)
    leg_sensor_ids = sensor.find_sensors(
        ["fl_hipx", "fl_hipy", "fl_knee", "fr_hipx", "fr_hipy", "fr_knee",
         "hl_hipx", "hl_hipy", "hl_knee", "hr_hipx", "hr_hipy", "hr_knee"])[0]

    def set_command():
        term.vel_command_b[:, 0] = 0.0
        term.vel_command_b[:, 1] = vy
        term.vel_command_b[:, 2] = wz
        term.is_standing_env[:] = False

    n = env.num_envs
    env.reset()
    set_command()
    obs = env.observation_manager.compute(update_history=True)

    steps = int(round(seconds / env.step_dt))
    skip_steps = int(round(skip / env.step_dt))
    alive = torch.ones(n, dtype=torch.bool, device=env.device)
    fell = torch.zeros(n, dtype=torch.bool, device=env.device)
    acc = {k: torch.zeros(n, device=env.device) for k in ("vy", "wz", "vx", "slip", "loaded", "height", "leg_contact", "count")}
    slip_samples = []
    with torch.no_grad():
        for step in range(steps):
            set_command()
            actions = actor.act_deterministic(obs["policy"])
            obs, _, terminated, time_outs, _ = env.step(actions)
            set_command()
            fell |= alive & terminated
            if step >= skip_steps:
                forces = sensor.data.net_forces_w_history.torch.norm(dim=-1).max(dim=1)[0]
                loaded = forces[:, wheel_sensor_ids] > 1.0
                speed = mdp.wheel_contact_point_speed(env, asset_cfg)
                slip = (speed * loaded).sum(dim=1)
                live = alive.float()
                v = robot.data.root_lin_vel_b.torch
                acc["vy"] += v[:, 1] * live
                acc["vx"] += v[:, 0] * live
                acc["wz"] += robot.data.root_ang_vel_b.torch[:, 2] * live
                acc["slip"] += slip * live
                acc["loaded"] += loaded.float().sum(dim=1) * live
                acc["height"] += (robot.data.root_pos_w.torch[:, 2] - env.scene.env_origins[:, 2]) * live
                acc["leg_contact"] += (forces[:, leg_sensor_ids] > 1.0).any(dim=1).float() * live
                acc["count"] += live
                slip_samples.append(torch.where(alive, slip, torch.full_like(slip, float("nan"))))
            alive &= ~(terminated | time_outs)
    count = acc["count"].clamp(min=1.0)
    ok = acc["count"] > 0
    mean = lambda key: (acc[key][ok] / count[ok]).mean().item()  # noqa: E731
    samples = torch.stack(slip_samples)
    samples = samples[~torch.isnan(samples)]
    return {
        "vy": mean("vy"), "wz": mean("wz"), "vx": mean("vx"), "slip": mean("slip"),
        "slip95": torch.quantile(samples, 0.95).item() if samples.numel() else float("nan"),
        "loaded": mean("loaded"), "height": mean("height"), "leg_contact": mean("leg_contact"),
        "fall": fell.float().mean().item(),
    }


def main(task_name, env_cfg, train_cfg):
    import gymnasium as gym

    env_cfg.events.reset_base.params["pose_range"]["yaw"] = (-3.14, 3.14)
    env_cfg.observations.policy.k204.params["noise"] = None
    env_cfg.events.push_robot = None
    env_cfg.events.apply_external_force = None
    if args_cli.friction is not None:
        material = env_cfg.events.randomize_rigid_body_material.params
        material["static_friction_range"] = (args_cli.friction, args_cli.friction)
        material["dynamic_friction_range"] = (args_cli.friction, args_cli.friction)

    env = gym.make(task_name, cfg=env_cfg).unwrapped
    term = env.command_manager.get_term("base_velocity")
    term._resample_command = lambda env_ids: None
    term._update_command = lambda: None

    commands = [("lat", s * v) for v in args_cli.vy for s in (1.0, -1.0)] + [("yaw", s * w) for w in args_cli.wz for s in (1.0, -1.0)]
    results = []
    for path in args_cli.checkpoints:
        checkpoint = utils.resolve_checkpoint(path, train_cfg.experiment_name)
        actor, iteration = load_actor(train_cfg, checkpoint, env.device)
        print(f"\n=== {checkpoint} (iteration {iteration}) ===")
        print(f"{'cmd':>10} | {'vy':>6} {'wz':>6} {'vx':>6} | {'slip':>6} {'slip95':>6} {'loaded':>6} {'h[m]':>6} {'legC':>5} {'fall':>5}")
        for kind, value in commands:
            vy, wz = (value, 0.0) if kind == "lat" else (0.0, value)
            row = run_trial(env, actor, vy, wz, args_cli.seconds, args_cli.skip)
            row.update(checkpoint=checkpoint, iteration=iteration, kind=kind, command=value)
            results.append(row)
            print(f"{kind + f'{value:+.2f}':>10} | {row['vy']:>+6.2f} {row['wz']:>+6.2f} {row['vx']:>+6.2f} | "
                  f"{row['slip']:>6.3f} {row['slip95']:>6.3f} {row['loaded']:>6.2f} {row['height']:>6.3f} "
                  f"{row['leg_contact']:>5.2f} {row['fall']:>5.2f}")
    if args_cli.out:
        with open(args_cli.out, "w") as handle:
            json.dump(results, handle, indent=2)
        print(f"[INFO] wrote {args_cli.out}")
    env.close()


if __name__ == "__main__":
    args_cli.require_kit = True
    with launch_simulation(None, args_cli):
        import config.tasks  # noqa: F401

        env_cfg, train_cfg = utils.load_cfgs(args_cli.task)
        utils.apply_cli(env_cfg, train_cfg, args_cli)
        main(args_cli.task, env_cfg, train_cfg)
