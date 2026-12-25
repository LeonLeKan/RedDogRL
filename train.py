# Copyright (c) 2026, redDog RL contributors.
# SPDX-License-Identifier: BSD-3-Clause

"""Train redDog with HIM-59 PPO.

Examples::

    python train.py --task RedDog-Velocity-Rough-v0
    python train.py --task RedDog-Velocity-Flat-v0 --num_envs 2048
    python train.py --checkpoint logs/him_ppo/red_dog_him_rough/<run>/model_2000.pt
"""

import argparse
import os
import sys
import time

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from isaaclab.app import add_launcher_args, launch_simulation

import red_dog_utils as utils

parser = argparse.ArgumentParser(description="Train the redDog HIM-59 policy.")
utils.add_args(parser)
add_launcher_args(parser)
parser.add_argument("--stair_max_level", type=int, default=None,
                    help="Cap the terrain curriculum at this row (experiment only; default 9).")
parser.add_argument("--stair_command_mix", type=float, nargs=3, default=None, metavar=("FWD", "BACK", "LAT"),
                    help="Override the stair command shares (forward backward lateral; turn gets the rest).")
parser.add_argument("--amp", action="store_true",
                    help="Enable the AMP style reward for turn / lateral commands on flat tiles (amp.py).")
parser.add_argument("--amp_weight", type=float, default=None, help="Final AMP reward per second, before progress and style scaling.")
parser.add_argument("--amp_warmup", type=int, default=None, help="Override the AMP reward ramp length [iterations].")
parser.add_argument("--amp_clips", nargs="+", default=None, help="Reference clip names under assets/redDog/datasets.")
parser.add_argument("--wheel_slip_weight", type=float, default=None, help="Override the wheel contact-slip reward weight.")
parser.add_argument("--amp_gait_scale", type=float, default=1.0,
                    help="Multiply the hand-written turn/lateral gait rewards (air time, rotation gait, feet slide).")
args_cli = parser.parse_args()


def main(task_name: str, env_cfg, train_cfg, log_dir: str) -> None:
    import gymnasium as gym
    import torch

    from him import HimActor, HimCritic, HimPPO, read_log_dir

    torch.manual_seed(train_cfg.seed)
    torch.cuda.manual_seed_all(train_cfg.seed)

    env = gym.make(task_name, cfg=env_cfg).unwrapped
    obs, _ = env.reset()
    print(f"[INFO] policy obs: {obs['policy'].shape}, critic obs: {obs['critic'].shape}, actions: {env.action_manager.total_action_dim}")

    actor = HimActor(
        history_length=train_cfg.history_length,
        frame_dim=train_cfg.frame_dim,
        latent_dim=train_cfg.latent_dim,
        encoder_hidden_dims=train_cfg.encoder_hidden_dims,
        target_hidden_dims=train_cfg.target_hidden_dims,
        actor_hidden_dims=train_cfg.actor_hidden_dims,
        activation=train_cfg.activation,
        init_noise_std=train_cfg.init_noise_std,
        num_prototype=train_cfg.num_prototype,
        temperature=train_cfg.temperature,
        sinkhorn_eps=train_cfg.sinkhorn_eps,
        sinkhorn_iters=train_cfg.sinkhorn_iters,
        estimator_learning_rate=train_cfg.estimator_learning_rate,
        estimator_max_grad_norm=train_cfg.estimator_max_grad_norm,
    )
    critic = HimCritic(
        critic_obs_dim=obs["critic"].shape[1],
        hidden_dims=train_cfg.critic_hidden_dims,
        activation=train_cfg.activation,
    )
    ppo = HimPPO(actor, critic, train_cfg, device=env.device)

    amp = None
    if args_cli.amp:
        from amp import AmpReward, AmpTrainer
        from config.tasks.velocity.mdp import amp_targets

        amp = AmpTrainer(train_cfg.amp, os.path.join(PROJECT_ROOT, train_cfg.amp.dataset_dir), env.device)
        amp_reward = AmpReward(train_cfg.amp, env.num_envs, env.step_dt, env.device)
        print(f"[INFO] AMP: {amp.expert.shape[0]} reference transitions from {amp.clip_names}")

    start_iteration = 0
    if args_cli.checkpoint is not None:
        checkpoint = utils.resolve_checkpoint(args_cli.checkpoint, train_cfg.experiment_name)
        print(f"[INFO] loading checkpoint: {checkpoint}")
        state = torch.load(checkpoint, map_location=env.device, weights_only=False)
        ppo.load_state_dict(state)
        if args_cli.learning_rate is not None:
            ppo.learning_rate = args_cli.learning_rate
            for group in ppo.policy_optimizer.param_groups:
                group["lr"] = args_cli.learning_rate
            for group in ppo.actor.estimator.optimizer.param_groups:
                group["lr"] = args_cli.learning_rate
        start_iteration = int(state.get("iteration", -1)) + 1
        if amp is not None and "amp" in state:
            amp.load_state_dict(state["amp"])
            print("[INFO] AMP discriminator restored from checkpoint")

    writer = read_log_dir(log_dir)
    os.makedirs(log_dir, exist_ok=True)
    utils.dump_cfgs(env_cfg, train_cfg, log_dir)
    utils.print_banner("training", task_name, env_cfg, train_cfg, log_dir)

    obs, _ = env.reset()
    for iteration in range(start_iteration, train_cfg.max_iterations):
        start = time.time()
        rollout_reward = torch.zeros(env.num_envs, device=env.device)
        log_info = {}
        amp_weight = 0.0
        if amp is not None:
            ramp = min(1.0, (iteration - start_iteration + 1) / max(train_cfg.amp.warmup_iters, 1))
            amp_weight = train_cfg.amp.reward_weight * ramp
        for _ in range(train_cfg.num_steps_per_env):
            if amp is not None:
                amp_prev = obs["amp"]
                targets = amp_targets(env)
            actions = ppo.act(obs)
            obs, rewards, terminated, time_outs, extras = env.step(actions)
            has_reset = bool((terminated | time_outs).any())
            next_obs = extras["final_obs"] if has_reset and "final_obs" in extras else obs
            if amp is not None:
                # Never reward an episode boundary or put a reset jump in the replay buffer.
                targets.masked_fill_((terminated | time_outs)[:, None], 0.0)
                amp_next = next_obs["amp"]
                style = amp.style_reward(amp_prev, amp_next)
                rewards = rewards + amp_reward.compute(targets, amp_next, style, amp_weight)
                # Stalled and wrong-way transitions must remain available as negatives.
                amp.collect(amp_prev, amp_next, targets.ne(0).any(dim=1))
            ppo.process_env_step(next_obs, rewards, terminated, time_outs)
            rollout_reward += rewards
            if has_reset and extras.get("log"):
                log_info = extras["log"]
        collect_time = time.time() - start
        amp_stats = amp.update() if amp is not None else None

        ppo.compute_returns(obs)
        start = time.time()
        losses = ppo.update()
        learn_time = time.time() - start

        mean_reward = rollout_reward.mean().item()
        stair_course = getattr(env, "_reddog_stair_course", None)
        stair_stats = stair_course.flush_stats() if stair_course is not None else {}
        print(
            f"[{iteration:05d}] reward/step {mean_reward:.4f} | "
            f"value {losses['value_loss']:.4f} | surrogate {losses['surrogate_loss']:.4f} | "
            f"entropy {losses['entropy']:.3f} | est {losses['estimation_loss']:.4f} | "
            f"swap {losses['swap_loss']:.4f} | kl {losses['kl']:.4f} | "
            f"grad {losses['grad_norm']:.2f} | skip {int(losses['skipped'])} | "
            f"logstd {losses['log_std_min']:.2f}..{losses['log_std_max']:.2f} | "
            f"lr {losses['learning_rate']:.2e} | collect {collect_time:.1f}s learn {learn_time:.1f}s"
        )

        if amp_stats is not None:
            motion = amp_reward.flush_stats(train_cfg.num_steps_per_env * env.num_envs)
            print(
                f"        amp: w/s {amp_weight:.2f} | gated {motion['gated_fraction']:.3f} | "
                f"style {motion['style_reward']:.3f} progress {motion['progress']:.3f} "
                f"bonus/step {motion['bonus_per_step']:.5f} | "
                f"D exp {amp_stats.expert_score:+.2f} pol {amp_stats.policy_score:+.2f} | "
                f"acc exp {amp_stats.expert_acc:.2f} pol {amp_stats.policy_acc:.2f} | "
                f"loss {amp_stats.loss:.3f} gp {amp_stats.grad_pen:.3f} | buf {amp.count}"
            )

        if stair_stats.get("Stair/episodes", 0) > 0:
            print(
                f"        stair: eps {stair_stats['Stair/episodes']:.0f} | "
                f"pass {stair_stats['Stair/pass_rate']:.2f} fall {stair_stats['Stair/fall_rate']:.2f} "
                f"stuck0 {stair_stats['Stair/stuck_zero_rate']:.2f} "
                f"partial {stair_stats['Stair/stuck_partial_rate']:.2f} | "
                f"best {stair_stats['Stair/best_mean']:.2f} | "
                f"level mean {stair_stats.get('Stair/level_mean', 0.0):.2f} "
                f"max {stair_stats.get('Stair/level_max', 0.0):.0f} "
                f"({stair_stats.get('Stair/step_height_cm_max', 0.0):.1f} cm) | "
                f"stalled {stair_stats.get('Stair/stalled_frac', 0.0):.2f}"
            )

        cmd_parts = []
        for tag in ("up_fwd", "up_back", "up_turn", "down_fwd", "down_back"):
            ratio = stair_stats.get(f"StairCmd/travel_ratio_{tag}")
            if ratio is not None:
                fall = stair_stats.get(f"StairCmd/fall_{tag}")
                cmd_parts.append(f"{tag} r{ratio:.2f}" + (f" fall{fall:.2f}" if fall is not None else ""))
        if cmd_parts:
            print("        cmd:   " + " | ".join(cmd_parts))

        if writer is not None:
            writer.add_scalar("Train/mean_step_reward", mean_reward, iteration)
            for key, value in losses.items():
                writer.add_scalar(f"Loss/{key}", value, iteration)
            # Per-step mean over ALL envs, in contrast to Episode_Reward/* which is only for
            # the envs that happened to reset on the last step of this iteration.
            term_rewards = env.reward_manager._step_reward.mean(dim=0)
            for term_name, term_value in zip(env.reward_manager.active_terms, term_rewards):
                writer.add_scalar(f"Step_Reward/{term_name}", term_value.item(), iteration)
            for key, value in stair_stats.items():
                writer.add_scalar(key, value, iteration)
            if amp_stats is not None:
                for key, value in motion.items():
                    writer.add_scalar(f"AMP/{key}", value, iteration)
                writer.add_scalar("AMP/weight", amp_weight, iteration)
                for key in amp_stats.__dataclass_fields__:
                    writer.add_scalar(f"AMP/{key}", getattr(amp_stats, key), iteration)
            for key, value in log_info.items():
                if isinstance(value, torch.Tensor) and value.numel() == 1:
                    value = value.item()
                if isinstance(value, (int, float)):
                    writer.add_scalar(key, value, iteration)

        if iteration % train_cfg.save_interval == 0 or iteration == train_cfg.max_iterations - 1:
            path = os.path.join(log_dir, f"model_{iteration}.pt")
            extra = {"amp": amp.state_dict()} if amp is not None else {}
            torch.save({"iteration": iteration, **ppo.state_dict(), **extra}, path)

    if writer is not None:
        writer.close()
    env.close()
    print(f"[INFO] done: {log_dir}")


if __name__ == "__main__":
    args_cli.require_kit = True
    with launch_simulation(None, args_cli):
        import config.tasks  # noqa: F401

        env_cfg, train_cfg = utils.load_cfgs(args_cli.task)
        utils.apply_cli(env_cfg, train_cfg, args_cli)
        if args_cli.max_iterations is not None:
            train_cfg.max_iterations = args_cli.max_iterations
        env_cfg.seed = train_cfg.seed
        if args_cli.amp:
            amp_cfg = train_cfg.amp
            if args_cli.amp_weight is not None:
                amp_cfg.reward_weight = args_cli.amp_weight
            if args_cli.amp_warmup is not None:
                amp_cfg.warmup_iters = args_cli.amp_warmup
            if args_cli.amp_clips is not None:
                amp_cfg.clips = tuple(args_cli.amp_clips)
            if args_cli.wheel_slip_weight is not None:
                amp_cfg.wheel_slip_weight = args_cli.wheel_slip_weight
            env_cfg.rewards.wheel_contact_slip.weight = amp_cfg.wheel_slip_weight
            if args_cli.amp_gait_scale != 1.0:
                for name in ("feet_air_time_ang_z_M20", "rotation_gait_status", "rotation_gait_symmetry", "feet_slide_ang_z_cmd"):
                    term = getattr(env_cfg.rewards, name)
                    term.weight *= args_cli.amp_gait_scale
        if args_cli.stair_max_level is not None:
            env_cfg.curriculum.terrain_levels.params["max_level"] = args_cli.stair_max_level
        if args_cli.stair_command_mix is not None:
            fwd, back, lat = args_cli.stair_command_mix
            assert fwd + back + lat <= 1.0 + 1e-6, "stair command shares must sum to <= 1"
            cmd_cfg = env_cfg.commands.base_velocity
            cmd_cfg.stair_forward_frac, cmd_cfg.stair_backward_frac, cmd_cfg.stair_lateral_frac = fwd, back, lat

        if args_cli.checkpoint is not None:
            checkpoint = utils.resolve_checkpoint(args_cli.checkpoint, train_cfg.experiment_name)
            # A named run creates a separate experiment directory, which is useful when
            # transferring a flat-ground checkpoint to the rough task. With no run name,
            # preserve the existing resume-in-place behavior.
            if args_cli.run_name:
                log_dir = utils.run_dir(train_cfg.experiment_name, args_cli.run_name)
            else:
                log_dir = os.path.dirname(os.path.abspath(checkpoint))
        else:
            log_dir = utils.run_dir(train_cfg.experiment_name, args_cli.run_name)

        main(args_cli.task, env_cfg, train_cfg, log_dir)
