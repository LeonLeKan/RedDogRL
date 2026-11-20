# Copyright (c) 2026, redDog RL contributors.
# SPDX-License-Identifier: BSD-3-Clause

"""Fixed stair benchmark for HIM-59 checkpoints.

Every env is placed on the same stair tile (one height, one command), runs one full
episode with the deterministic policy, and is scored with a geometric criterion that does
not depend on the reward/curriculum code: how many risers the base centre has crossed.
That makes results comparable across checkpoints trained with different reward terms,
curricula or terrain row counts.

Examples::

    python eval_stairs.py --checkpoints logs/him_ppo/red_dog_him_rough/<runA>/model_6800.pt \
        logs/him_ppo/red_dog_him_rough/<runB>/model_900.pt
    python eval_stairs.py --checkpoints <ckpt> --heights 15 17.5 20 --vx 0.5 1.0 -0.5
    python eval_stairs.py --checkpoints <ckpt> --terrain stairs_down --out result.json

Per (checkpoint, height, vx) it prints the success rate (base reached ``--goal_steps``
risers before the episode ended), the fall rate (non-timeout termination), the mean
riser index reached and the mean time to reach the goal.  Push and external-force
disturbances are disabled by default (``--disturb`` re-enables them); friction, mass and
initial-pose randomisation stay on so the numbers reflect the training distribution.
"""

import argparse
import json
import math
import os
import sys

SNAP_NAMES = ("rear_gap_mean", "rear_gap_max", "rear_h_mean", "rear_h_min", "front_beyond", "front_h_mean",
              "body_above_ring", "pitch_deg", "body_vx", "rear_force_N", "front_force_N", "rear_leg_tq_frac",
              "rear_wheel_tq_frac", "rear_leg_lim_margin", "yaw_deg")
SNAP_AGES = (0.5, 1.0, 2.0, 4.0)
SERIES_F = 10
SERIES_NAMES = ("rear_wheel_speed", "rear_wheel_vel", "rear_contact", "rear_leg_dev", "rear_leg_act", "rear_wheel_act",
                "front_wheel_vel", "pitch_deg", "body_vx", "rear_leg_speed")
TURN_SECONDS = 6.0  # time allowed for the in-place turn before the command resumes
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from isaaclab.app import add_launcher_args, launch_simulation

import red_dog_utils as utils

parser = argparse.ArgumentParser(description="Fixed stair benchmark for redDog checkpoints.")
utils.add_args(parser)
add_launcher_args(parser)
parser.add_argument("--checkpoints", nargs="+", required=True, help="Checkpoint files or run directories.")
parser.add_argument("--terrain", choices=("stairs_up", "stairs_down", "flat"), default="stairs_up")
parser.add_argument("--heights", type=float, nargs="+", default=[10.0, 12.5, 15.0, 17.5, 20.0, 22.5, 25.0],
                    help="Step heights to test [cm]; snapped to the row whose real riser height is closest.")
parser.add_argument("--vx", type=float, nargs="+", default=[0.5, 1.0],
                    help="Fixed vx commands [m/s]; negative drives backwards.")
parser.add_argument("--goal_steps", type=int, default=8, help="Risers the base must cross to count as success.")
parser.add_argument("--reverse_at", type=int, default=None,
                    help="Flip the vx command sign once the base reaches this riser; reports reversal behaviour.")
parser.add_argument("--turn_deg", type=float, default=None,
                    help="Stop and turn in place by this angle [deg] (heading controller), then resume vx.")
parser.add_argument("--turn_at", type=int, default=0, help="Riser the base must reach before the turn starts (0 = at start).")
parser.add_argument("--sampled", action="store_true",
                    help="Use the training command distribution (resampled every 10 s) instead of a fixed vx; "
                         "reports pass rate by which command types the episode contained.")
parser.add_argument("--stochastic", action="store_true",
                    help="Sample actions from the policy distribution (as in training) instead of the mean.")
parser.add_argument("--trace_top", action="store_true",
                    help="Report how the last riser (outer ring) is reached: front/rear timing and the state of "
                         "envs whose front wheels are on the ring but a rear wheel is not.")
parser.add_argument("--friction", type=float, default=None,
                    help="Fix static/dynamic friction of every body to this value (default: training randomisation 0.35-1.5).")
parser.add_argument("--trace_path", action="store_true",
                    help="Print a once-per-second trajectory summary (position, speed, contacts, per-wheel progress).")
parser.add_argument("--obs_noise", action="store_true",
                    help="Keep the training observation noise (default off, so results stay comparable with clean runs).")
parser.add_argument("--disturb", action="store_true", help="Keep push / external-force events.")
parser.add_argument("--out", type=str, default=None, help="Write all results to this JSON file.")
args_cli = parser.parse_args()
if args_cli.num_envs is None:
    args_cli.num_envs = 128


def stair_geometry(generator):
    """Riser count, platform half width and tread width, matching IsaacLab's stair mesh."""
    stairs = generator.sub_terrains["stairs_up"]
    scale = float(generator.horizontal_scale)
    pixels = int(round(float(generator.size[0]) / scale)) - 2 * int(round(float(stairs.border_width) / scale))
    width = int(round(float(stairs.step_width) / scale))
    platform = int(round(float(stairs.platform_width) / scale))
    risers = (pixels - platform) // (2 * width) + 1
    # The mesh centre platform is what is left after ``risers`` treads per side, not ``platform_width``.
    return risers, 0.5 * (pixels - 2 * risers * width) * scale, width * scale


def level_for_height(terrain, column: int, risers: int, height_m: float):
    """Row of ``column`` whose real riser height is closest to ``height_m``, and that height.

    Every tile draws its own random difficulty offset, so the real height is read back from the
    tile origin (platform surface is ``risers + 1`` steps from the outer ring), not interpolated.
    """
    heights = terrain.terrain_origins[:, column, 2].abs() / (risers + 1.0)
    level = int((heights - height_m).abs().argmin())
    return level, float(heights[level])


def terrain_column(terrain, name: str) -> int:
    """First terrain column of the named sub-terrain (same mapping as play.py)."""
    generator = terrain.cfg.terrain_generator
    names = list(generator.sub_terrains)
    total = sum(generator.sub_terrains[n].proportion for n in names)
    running = 0.0
    bounds = []
    for n in names:
        running += generator.sub_terrains[n].proportion / total
        bounds.append(running)
    for column in range(generator.num_cols):
        position = column / generator.num_cols + 1e-3
        if names[next(i for i, b in enumerate(bounds) if position < b)] == name:
            return column
    raise ValueError(f"terrain {name} not found")


def load_actor(train_cfg, checkpoint: str, device):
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


def run_trial(env, actor, geometry, terrain_name, column, level, vx, goal_steps, reverse_at=None, turn_deg=None, turn_at=0, sampled=False, stochastic=False, trace=False, trace_path=False):
    """One full first episode on every env; returns per-env tensors."""
    import torch

    terrain = env.scene.terrain
    risers, platform_half, step_width = geometry
    n = env.num_envs

    category = 0 if terrain_name == "flat" else 1
    direction = {"stairs_up": 1.0, "stairs_down": -1.0, "flat": 0.0}[terrain_name]
    terrain.terrain_levels[:] = level
    terrain.terrain_types[:] = column
    terrain.env_origins[:] = terrain.terrain_origins[level, column]
    env.reddog_terrain_category[:] = category
    env.reddog_terrain_direction[:] = direction
    command_term = env.command_manager.get_term("base_velocity")
    command_term.terrain_category[:] = category
    command_term.terrain_direction[:] = direction

    command = env.command_manager.get_command("base_velocity")
    command_term.heading_target[:] = 0.0
    command_term.yaw_rate_cmd[:] = 0.0
    command_term.yaw_rate_timer[:] = 0.0
    command_term.filtered_yaw_rate[:] = 0.0
    command_term.is_standing_env[:] = False
    if not sampled:
        command[:, 0] = vx
        command[:, 1] = 0.0

    env.reset()
    # Reset computed the first observation before our command was applied; rebuild it.
    command_term.heading_target[:] = command_term.heading_unwrapped
    command_term._update_command()
    if not sampled:
        command[:, 0] = vx
        command[:, 1] = 0.0
    obs = env.observation_manager.compute(update_history=True)

    robot = env.scene["robot"]
    origin = terrain.env_origins.clone()
    alive = torch.ones(n, dtype=torch.bool, device=env.device)
    fell = torch.zeros(n, dtype=torch.bool, device=env.device)
    best = torch.zeros(n, device=env.device)
    reach_time = torch.full((n,), float("nan"), device=env.device)
    z_gain = torch.zeros(n, device=env.device)
    course = env._reddog_stair_course
    flip_time = torch.full((n,), float("nan"), device=env.device)
    back_time = torch.full((n,), float("nan"), device=env.device)  # moving back toward the start after the flip
    top_time = torch.full((n,), float("nan"), device=env.device)  # all four wheels on the top surface
    nan = lambda: torch.full((n,), float("nan"), device=env.device)  # noqa: E731
    turn_t0, stamp, move_delay, dist5, align_err = nan(), nan(), nan(), nan(), nan()
    start_xy = torch.zeros(n, 2, device=env.device)
    flip_radius = torch.zeros(n, device=env.device)
    home_time = torch.full((n,), float("nan"), device=env.device)  # back on the start platform after the flip
    start_z = robot.data.root_pos_w.torch[:, 2].clone()
    from config.red_dog_cfg import WHEEL_RADIUS

    causes = {}
    ring = course.top_step
    t_front, t_all, t_end = nan(), nan(), nan()
    snap = {k: torch.zeros(n, device=env.device) for k in
            ("rear_min_hs", "rear_contact", "pitch", "radius", "speed_ratio", "cmd_fwd", "rear_best_min")}
    front_only_steps = torch.zeros(n, device=env.device)
    lift_sum = torch.zeros(n, device=env.device)  # integrated rear_lift reward (per second, unweighted)
    lift_steps = torch.zeros(n, device=env.device)
    lift_before_ring = torch.zeros(n, device=env.device)
    gate_dbg = torch.zeros(8, device=env.device)  # window steps, then how many fail each gate condition
    ks = torch.arange(1, ring + 1, device=env.device, dtype=torch.float)
    tf_k = torch.full((n, ring), float("nan"), device=env.device)  # front pair on riser k
    tr_k = torch.full((n, ring), float("nan"), device=env.device)  # rear pair on riser k
    from config.red_dog_cfg import JOINT_NAMES

    jids = robot.find_joints(JOINT_NAMES, preserve_order=True)[0]
    snaps = torch.full((len(SNAP_AGES), n, len(SNAP_NAMES)), float("nan"), device=env.device)
    edge_r = course.platform_half + course.risers * course.step_width  # radial where the ring starts
    series_refs = (5, ring)  # aligned on the front pair first reaching these risers
    n_bins = 16  # 0.5 s each
    series = [torch.zeros(n, n_bins, SERIES_F, device=env.device) for _ in series_refs]
    series_cnt = [torch.zeros(n, n_bins, device=env.device) for _ in series_refs]
    seen = torch.zeros(n, 4, dtype=torch.bool, device=env.device)  # command types met in the episode
    course_best = torch.zeros(n, device=env.device)
    max_steps = int(env.max_episode_length) + 2
    for step in range(max_steps):
        with torch.no_grad():
            history = obs["policy"].to(env.device)
            actions = actor.distribution(history).sample() if stochastic else actor.act_deterministic(history)
        obs, _, terminated, time_outs, _ = env.step(actions)
        now = (step + 1) * env.step_dt

        # Score the pre-reset state of envs that are still on their first episode.
        pos = robot.data.root_pos_w.torch
        radius = (pos[:, :2] - origin[:, :2]).abs().amax(dim=1)
        index = torch.where(
            radius < platform_half,
            torch.zeros_like(radius),
            torch.floor((radius - platform_half) / step_width) + 1.0,
        ).clamp(max=risers)
        done = terminated | time_outs
        scored = alive & ~done  # a done env has already been reset to the start pose
        best = torch.where(scored, torch.maximum(best, index), best)
        z_gain = torch.where(scored, torch.maximum(z_gain, (pos[:, 2] - start_z).abs()), z_gain)
        course_best = torch.where(scored, torch.maximum(course_best, course.best), course_best)
        vx_now = torch.full((n,), float(vx), device=env.device)
        if reverse_at is not None:
            flip = scored & (best >= reverse_at) & torch.isnan(flip_time)
            flip_time[flip] = now
            flip_radius[flip] = radius[flip]
            vx_now = torch.where(~torch.isnan(flip_time), -vx_now, vx_now)
            back = scored & ~torch.isnan(flip_time) & torch.isnan(back_time) & (radius <= flip_radius - 0.30)
            back_time[back] = now - flip_time[back]
            home = scored & ~torch.isnan(flip_time) & torch.isnan(home_time) & (index == 0)
            home_time[home] = now - flip_time[home]
        if turn_deg is not None:
            # Stop, turn in place by turn_deg through the heading controller, then resume vx.
            trigger = scored & torch.isnan(turn_t0) & (best >= turn_at)
            turn_t0[trigger] = now
            command_term.heading_target[trigger] = command_term.heading_unwrapped[trigger] + math.radians(turn_deg)
            resume_t = turn_t0 + TURN_SECONDS
            vx_now = torch.where(~torch.isnan(turn_t0) & (now < resume_t), torch.zeros_like(vx_now), vx_now)
            first = scored & ~torch.isnan(turn_t0) & (now >= resume_t) & torch.isnan(stamp)
            stamp[first] = now
            start_xy[first] = pos[first, :2]
            err = (command_term.heading_target - command_term.heading_unwrapped).abs()
            align_err[first] = err[first]
            moved = scored & ~torch.isnan(stamp) & torch.isnan(move_delay) & (torch.linalg.norm(pos[:, :2] - start_xy, dim=1) >= 0.3)
            move_delay[moved] = now - stamp[moved]
            late = scored & ~torch.isnan(stamp) & torch.isnan(dist5) & (now - stamp >= 5.0)
            dist5[late] = torch.linalg.norm(pos[late, :2] - start_xy[late], dim=1)
        if sampled:
            seen[scored, course.command_type()[scored]] = True
        else:
            command[:, 0] = vx_now

        if trace_path and step % 50 == 0 and step <= 600:
            ct = env.scene.sensors[course.sensor_cfg.name].data.current_contact_time.torch[:, course.sensor_cfg.body_ids] > 0.0
            wp = robot.data.body_pos_w.torch[:, course.asset_cfg.body_ids, :]
            rel_x = (wp[:, :, 0] - origin[:, None, 0])  # world x relative to tile centre, per wheel
            base_x = (pos[:, 0] - origin[:, 0])
            a = scored
            if a.any():
                prog = course.progress_reward[a].mean().item()
                print(f"      t={step * env.step_dt:5.1f}s alive={int(a.sum()):3d} base_x={base_x[a].mean():+.2f} "
                      f"vx_b={robot.data.root_lin_vel_b.torch[a, 0].mean():+.2f} cmd={command[a, 0].mean():+.2f} "
                      f"contact(fl,fr,hl,hr)={[round(v, 2) for v in ct[a].float().mean(0).tolist()]} "
                      f"wheel_x(hl,hr)={[round(v, 2) for v in rel_x[a][:, 2:].mean(0).tolist()]} "
                      f"wheel_best={[round(v, 1) for v in course.wheel_best[a].mean(0).tolist()]} "
                      f"hs={[round(v, 1) for v in course.height_steps[a].mean(0).tolist()]} "
                      f"pitch={torch.rad2deg(torch.asin((-robot.data.projected_gravity_b.torch[a, 0]).clamp(-1, 1))).mean():+.0f} "
                      f"prog={prog:.3f} stall={course.stall_penalty()[a].mean():.2f}")
        lift_now = course.rear_lift
        lift_sum += torch.where(scored, lift_now * env.step_dt, torch.zeros_like(lift_now))
        lift_steps += (scored & (lift_now != 0)).float()
        lift_before_ring += torch.where(scored & (course.wheel_best.max(1).values < ring - 1), lift_now.abs(), torch.zeros_like(lift_now))
        if trace:
            hs = course.height_steps
            z = robot.data.body_pos_w.torch[:, course.asset_cfg.body_ids, 2] - WHEEL_RADIUS
            hc = (z - origin[:, 2:3]) / course.step_height[:, None]
            win = scored & ((hc[:, 2:] > 10.1) & (hc[:, 2:] < 10.9)).any(1) & (hs[:, :2].min(1).values >= 11)
            gr = robot.data.projected_gravity_b.torch
            ct = env.scene.sensors[course.sensor_cfg.name].data.current_contact_time.torch[:, course.sensor_cfg.body_ids] > 0.0
            stable_ = (-gr[:, 2] > 0.85) & (torch.linalg.norm(robot.data.root_ang_vel_b.torch, dim=1) < 1.5)
            ref_ok = ((course.wheel_best[:, 2:] == 10) & (hc[:, 2:] > 10.1) & (hc[:, 2:] < 10.9)).any(1)
            gate_dbg += torch.stack([win.sum().float(), (win & ~stable_).sum().float(),
                                     (win & ~ct[:, :2].any(1)).sum().float(), (win & ~ref_ok).sum().float(),
                                     (win & (command[:, 0] <= 0.1)).sum().float(),
                                     (win & course.rear_gate_prev.any(1)).sum().float(), torch.zeros((), device=env.device),
                                     torch.zeros((), device=env.device)])
            wb = course.wheel_best
            front_on = (wb[:, :2] >= ring).all(1)
            all_on = (wb >= ring).all(1)
            t_front[scored & front_on & torch.isnan(t_front)] = now
            t_all[scored & all_on & torch.isnan(t_all)] = now
            front_only_steps += (scored & front_on & ~all_on).float()
            for times, pair in ((tf_k, wb[:, :2].min(1).values), (tr_k, wb[:, 2:].min(1).values)):
                hit = scored[:, None] & (pair[:, None] >= ks[None]) & torch.isnan(times)
                times[hit] = now
            contact = env.scene.sensors[course.sensor_cfg.name].data.current_contact_time.torch[
                :, course.sensor_cfg.body_ids] > 0.0
            jp = robot.data.joint_pos.torch[:, jids]
            jv = robot.data.joint_vel.torch[:, jids]
            dflt = robot.data.default_joint_pos.torch[:, jids]
            legs = [9, 10, 13, 14]
            feats = torch.stack([
                jv[:, [11, 15]].abs().mean(1), jv[:, [11, 15]].mean(1), contact[:, 2:].float().mean(1),
                (jp[:, legs] - dflt[:, legs]).abs().mean(1), actions[:, legs].abs().mean(1), actions[:, [11, 15]].mean(1),
                jv[:, [3, 7]].mean(1), torch.rad2deg(torch.asin((-robot.data.projected_gravity_b.torch[:, 0]).clamp(-1, 1))),
                robot.data.root_lin_vel_b.torch[:, 0], jv[:, legs].abs().mean(1),
            ], dim=1)
            for ref_i, k in enumerate(series_refs):
                age = now - tf_k[:, k - 1]
                live = scored & ~torch.isnan(age) & (age >= 0.0) & (age < n_bins * 0.5)
                idx = live.nonzero().squeeze(1)
                if idx.numel():
                    b = (age[idx] / 0.5).long().clamp(0, n_bins - 1)
                    series[ref_i][idx, b] += feats[idx]
                    series_cnt[ref_i][idx, b] += 1.0
            age_ring = now - tf_k[:, ring - 1]
            due = [(a, scored & ~torch.isnan(age_ring) & (age_ring >= a - 1e-6) & torch.isnan(snaps[i, :, 0]))
                   for i, a in enumerate(SNAP_AGES)]
            if any(m.any() for _, m in due):
                wheel_pos = robot.data.body_pos_w.torch[:, course.asset_cfg.body_ids, :]
                rad = (wheel_pos[:, :, :2] - origin[:, None, :2]).abs().amax(dim=2)
                hcont = (wheel_pos[:, :, 2] - WHEEL_RADIUS - origin[:, None, 2]) / course.step_height[:, None]
                force = torch.linalg.norm(
                    env.scene.sensors[course.sensor_cfg.name].data.net_forces_w.torch[:, course.sensor_cfg.body_ids], dim=2)
                try:
                    tq = robot.data.applied_torque.torch[:, jids].abs()
                except Exception:  # noqa: BLE001
                    tq = torch.zeros_like(jp)
                try:
                    lo = robot.data.joint_pos_limits_lower.torch[:, jids]
                    hi = robot.data.joint_pos_limits_upper.torch[:, jids]
                except Exception:  # noqa: BLE001
                    lo, hi = jp - 1.0, jp + 1.0
                margin = torch.minimum(jp - lo, hi - jp)[:, legs].min(1).values
                gap = edge_r - rad
                yaw = torch.rad2deg(command_term.heading_unwrapped)
                snap_feats = torch.stack([
                    gap[:, 2:].mean(1), gap[:, 2:].max(1).values, hcont[:, 2:].mean(1), hcont[:, 2:].min(1).values,
                    -gap[:, :2].mean(1), hcont[:, :2].mean(1),
                    robot.data.root_pos_w.torch[:, 2] - (origin[:, 2] + ring * course.step_height),
                    torch.rad2deg(torch.asin((-robot.data.projected_gravity_b.torch[:, 0]).clamp(-1, 1))),
                    robot.data.root_lin_vel_b.torch[:, 0], force[:, 2:].sum(1), force[:, :2].sum(1),
                    (tq[:, legs] / 76.4).max(1).values, (tq[:, [11, 15]] / 21.6).max(1).values, margin, yaw,
                ], dim=1)
                for i, (_, m) in enumerate(due):
                    snaps[i][m] = snap_feats[m]
            gravity = robot.data.projected_gravity_b.torch
            cmd = command[:, :2]
            cmd_speed = torch.linalg.norm(cmd, dim=1).clamp(min=0.1)
            travel = (robot.data.root_lin_vel_b.torch[:, :2] * cmd).sum(1) / cmd_speed
            for key, value in (
                ("rear_min_hs", course.height_steps[:, 2:].min(1).values),
                ("rear_contact", contact[:, 2:].float().mean(1)),
                ("pitch", torch.asin((-gravity[:, 0]).clamp(-1, 1))),
                ("radius", radius),
                ("speed_ratio", travel / cmd_speed),
                ("cmd_fwd", (command[:, 0] > 0.1).float()),
                ("rear_best_min", wb[:, 2:].min(1).values),
            ):
                snap[key] = torch.where(scored, value, snap[key])
            t_end = torch.where(scored, torch.full_like(t_end, now), t_end)
        surface = robot.data.body_pos_w.torch[:, course.asset_cfg.body_ids, 2] - WHEEL_RADIUS
        top_z = origin[:, 2] + origin[:, 2].abs()  # outer ring of the inverted pyramid (0 m)
        top = scored & torch.isnan(top_time) & ((surface.min(1).values - top_z) >= -0.03)
        top_time[top] = now
        newly = scored & (best >= goal_steps) & torch.isnan(reach_time)
        reach_time[newly] = now
        newly_fell = alive & terminated & ~time_outs
        for name in env.termination_manager.active_terms:
            hit = env.termination_manager.get_term(name)[newly_fell]
            causes[name] = causes.get(name, 0) + int(hit.sum())
        fell |= newly_fell
        alive &= ~done
        if not alive.any():
            break
    return {"best": best, "fell": fell, "reach_time": reach_time, "flip_time": flip_time, "back_time": back_time,
            "top_time": top_time, "home_time": home_time, "turn_t0": turn_t0, "stamp": stamp,
            "move_delay": move_delay, "dist5": dist5, "align_err": align_err, "causes": causes, "course_best": course_best, "seen": seen, "trace": {"t_front": t_front, "t_all": t_all, "t_end": t_end, "snap": snap,
                                       "front_only_steps": front_only_steps, "tf_k": tf_k, "tr_k": tr_k,
                                       "series": series, "series_cnt": series_cnt, "series_refs": series_refs, "snaps": snaps,
                                       "lift_sum": lift_sum, "lift_steps": lift_steps, "lift_before_ring": lift_before_ring, "gate_dbg": gate_dbg}}


def _mean(values):
    import torch

    values = values[~torch.isnan(values)]
    return values.mean().item() if values.numel() else float("nan")


def _sampled_stats(r):
    """Pass rate under sampled commands, split by whether the episode contained a forward command."""
    seen = r["seen"]
    if not seen.any():
        return {}
    passed = r["course_best"] >= 11.0  # the curriculum's requirement for the upper rows
    fwd = seen[:, 0]
    out = {"pass_course": passed.float().mean().item(), "ep_with_fwd": fwd.float().mean().item()}
    out["pass_if_fwd"] = passed[fwd].float().mean().item() if fwd.any() else float("nan")
    out["pass_if_no_fwd"] = passed[~fwd].float().mean().item() if (~fwd).any() else float("nan")
    out["ep_with_back"] = seen[:, 1].float().mean().item()
    return out


def _trace_stats(r):
    import torch

    t = r["trace"]
    front = ~torch.isnan(t["t_front"])
    allon = ~torch.isnan(t["t_all"])
    stuck = front & ~allon
    out = {"front_ring": front.float().mean().item(), "all_ring": allon.float().mean().item(),
           "stuck_front_only": stuck.float().mean().item()}
    gap = (t["t_all"] - t["t_front"])[allon]
    out["front_to_all_s"] = gap.mean().item() if gap.numel() else float("nan")
    out["front_t_mean"] = _mean(t["t_front"])
    out["front_to_end_s"] = _mean((t["t_end"] - t["t_front"])[front])
    per = []
    for k in range(t["tf_k"].shape[1]):
        reached = ~torch.isnan(t["tf_k"][:, k])
        if reached.any():
            lag = (t["tr_k"][:, k] - t["tf_k"][:, k])[reached & ~torch.isnan(t["tr_k"][:, k])]
            per.append({"k": k + 1, "front": int(reached.sum()),
                        "rear_never": round(float((reached & torch.isnan(t["tr_k"][:, k])).sum() / reached.sum()), 3),
                        "lag_mean": round(lag.mean().item(), 2) if lag.numel() else None,
                        "lag_p90": round(lag.quantile(0.9).item(), 2) if lag.numel() else None})
    out["per_riser"] = per
    got = allon
    out["rear_lift_total_ok"] = t["lift_sum"][got].mean().item() if got.any() else float("nan")
    out["rear_lift_total_stuck"] = t["lift_sum"][stuck].mean().item() if stuck.any() else float("nan")
    out["gate_dbg"] = [round(v, 0) for v in t["gate_dbg"].tolist()[:6]]
    out["rear_lift_before_ring"] = t["lift_before_ring"].sum().item()
    if stuck.any():
        snap = t["snap"]
        out["stuck"] = {
            "rear_hs_mean": snap["rear_min_hs"][stuck].mean().item(),
            "rear_on_ring_frac": (snap["rear_min_hs"][stuck] >= 11).float().mean().item(),
            "rear_contact": snap["rear_contact"][stuck].mean().item(),
            "pitch_deg": math.degrees(snap["pitch"][stuck].mean().item()),
            "radius": snap["radius"][stuck].mean().item(),
            "travel_ratio": snap["speed_ratio"][stuck].mean().item(),
            "cmd_fwd": snap["cmd_fwd"][stuck].mean().item(),
            "stuck_seconds": (t["front_only_steps"][stuck] * 0.02).mean().item(),
        }
    return out


def _series_table(r):
    """Per-0.5 s feature means after the front pair reaches riser 5 (reference) / the ring, by outcome."""
    import torch

    t = r["trace"]
    ring = t["tf_k"].shape[1]
    ok_ring = ~torch.isnan(t["tf_k"][:, ring - 1]) & ~torch.isnan(t["tr_k"][:, ring - 1])
    stuck_ring = ~torch.isnan(t["tf_k"][:, ring - 1]) & torch.isnan(t["tr_k"][:, ring - 1])
    mid_ok = ~torch.isnan(t["tf_k"][:, 4]) & ~torch.isnan(t["tr_k"][:, 4])
    groups = (("mid_riser5", 0, mid_ok), ("ring_ok", 1, ok_ring), ("ring_stuck", 1, stuck_ring))
    tables = {}
    for name, ref_i, mask in groups:
        if not mask.any():
            continue
        total = t["series"][ref_i][mask]  # [m, bins, F]
        cnt = t["series_cnt"][ref_i][mask].unsqueeze(-1)
        per_env = total / cnt.clamp(min=1.0)
        valid = (cnt > 0).float()
        mean = (per_env * valid).sum(0) / valid.sum(0).clamp(min=1.0)
        tables[name] = {"n": int(mask.sum()), "mean": mean.cpu(), "support": valid.sum(0).squeeze(-1).cpu()}
    return tables


def _snap_table(r):
    """State at fixed ages after the front pair reaches the ring, for envs that go on to get stuck vs succeed."""
    import torch

    t = r["trace"]
    ring = t["tf_k"].shape[1]
    ok = ~torch.isnan(t["tf_k"][:, ring - 1]) & ~torch.isnan(t["tr_k"][:, ring - 1])
    stuck = ~torch.isnan(t["tf_k"][:, ring - 1]) & torch.isnan(t["tr_k"][:, ring - 1])
    lines = []
    for i, age in enumerate(SNAP_AGES):
        snap = t["snaps"][i]
        have = ~torch.isnan(snap[:, 0])
        for name, mask in (("ok", ok), ("stuck", stuck)):
            m = mask & have
            if m.sum() < 2:
                continue
            lines.append((age, name, int(m.sum()), snap[m].mean(0).tolist(), snap[m].std(0).tolist()))
    return lines


def summarize(r, goal_steps):
    import torch

    def frac(t):
        return (~torch.isnan(t)).float().mean().item()

    return {
        "success": (r["best"] >= goal_steps).float().mean().item(),
        "fall": r["fell"].float().mean().item(),
        "mean_steps": r["best"].mean().item(),
        "mean_time_to_goal": _mean(r["reach_time"]),
        "all_wheels_top": frac(r["top_time"]),
        "flipped": frac(r["flip_time"]),
        "reversed": frac(r["back_time"]),
        "returned": frac(r["home_time"]),
        "reverse_delay": _mean(r["back_time"]),
        "turned": frac(r["stamp"]),
        "turn_err": _mean(r["align_err"]),
        "moved": frac(r["move_delay"]),
        "move_delay": _mean(r["move_delay"]),
        "dist5": _mean(r["dist5"]),
        "causes": r["causes"],
        "course_best": r["course_best"].mean().item(),
        **_sampled_stats(r),
        **({"trace": _trace_stats(r)} if "trace" in r and not torch.isnan(r["trace"]["t_end"]).all() else {}),
    }


def main(task_name: str, env_cfg, train_cfg) -> None:
    import gymnasium as gym

    # Straight spawn so the heading target (0) matches the climbing direction.
    env_cfg.events.reset_base.params["pose_range"]["yaw"] = (0.0, 0.0)
    env_cfg.curriculum.terrain_levels = None
    if not args_cli.obs_noise:
        env_cfg.observations.policy.k204.params["noise"] = None
    if args_cli.friction is not None:
        material = env_cfg.events.randomize_rigid_body_material.params
        material["static_friction_range"] = (args_cli.friction, args_cli.friction)
        material["dynamic_friction_range"] = (args_cli.friction, args_cli.friction)
    if not args_cli.disturb:
        env_cfg.events.push_robot = None
        env_cfg.events.apply_external_force = None

    env = gym.make(task_name, cfg=env_cfg).unwrapped
    command_term = env.command_manager.get_term("base_velocity")
    # Keep our fixed command across resets instead of sampling a new one.
    if not args_cli.sampled:
        command_term._resample_command = lambda env_ids: None

    terrain = env.scene.terrain
    generator = terrain.cfg.terrain_generator
    geometry = stair_geometry(generator)
    column = terrain_column(terrain, args_cli.terrain)
    goal = min(args_cli.goal_steps, geometry[0])
    print(f"[INFO] {geometry[0]} risers, platform half {geometry[1]:.2f} m, tread {geometry[2]:.2f} m; "
          f"goal = {goal} risers; terrain {args_cli.terrain}; {env.num_envs} envs per trial")

    results = []
    for path in args_cli.checkpoints:
        checkpoint = utils.resolve_checkpoint(path, train_cfg.experiment_name)
        actor, iteration = load_actor(train_cfg, checkpoint, env.device)
        print(f"\n=== {checkpoint} (iteration {iteration}) ===")
        print(f"{'height[cm]':>10} {'vx':>6} | {'success':>8} {'fall':>6} {'steps':>6} {'t_goal[s]':>9}")
        for height_cm in args_cli.heights:
            level, height = level_for_height(terrain, column, geometry[0], height_cm / 100.0)
            for vx in args_cli.vx:
                outcome = run_trial(env, actor, geometry, args_cli.terrain, column, level, vx, goal,
                                    args_cli.reverse_at, args_cli.turn_deg, args_cli.turn_at, args_cli.sampled,
                                    args_cli.stochastic, args_cli.trace_top, args_cli.trace_path)
                stats = summarize(outcome, goal)
                row = {"checkpoint": checkpoint, "iteration": iteration, "terrain": args_cli.terrain,
                       "level": level, "height_cm": round(height * 100.0, 2), "vx": vx, **stats}
                results.append(row)
                print(f"{row['height_cm']:>10.1f} {vx:>+6.2f} | {stats['success']:>8.2%} {stats['fall']:>6.1%} "
                      f"{stats['mean_steps']:>6.2f} {stats['mean_time_to_goal']:>9.2f} | top {stats['all_wheels_top']:.0%} course {stats['course_best']:.1f}"
                      + (f" | flip {stats['flipped']:.0%} retreat0.3m {stats['reversed']:.0%} home {stats['returned']:.0%} delay {stats['reverse_delay']:.2f}s"
                         if args_cli.reverse_at is not None else "")
                      + (f" | turned {stats['turned']:.0%} err {stats['turn_err']:.2f}rad moved0.3m {stats['moved']:.0%} "
                         f"delay {stats['move_delay']:.2f}s dist5s {stats['dist5']:.2f}m"
                         if args_cli.turn_deg is not None else "")
                      + (f" | pass11 {stats['pass_course']:.0%} withFwd {stats['ep_with_fwd']:.0%} "
                         f"pass|fwd {stats['pass_if_fwd']:.0%} pass|noFwd {stats['pass_if_no_fwd']:.0%}"
                         if "pass_course" in stats else "")
                      + (f" | causes {stats['causes']}" if stats["fall"] > 0 else ""))
                if args_cli.trace_top and "trace" in stats:
                    print(f"           trace: {json.dumps({k: v for k, v in stats['trace'].items() if k != 'per_riser'}, default=lambda v: round(v, 3))}")
                    tables = _series_table(outcome)
                    for name, tab in tables.items():
                        print(f"           series [{name}] n={tab['n']}  (columns: seconds after the front pair reached the step)")
                        print("             t     " + " ".join(f"{n[:11]:>11}" for n in SERIES_NAMES))
                        for b in range(0, 16, 2):
                            if tab["support"][b] < 2:
                                continue
                            print(f"             {b * 0.5:4.1f}  " + " ".join(f"{v:11.3f}" for v in tab["mean"][b].tolist()))
                    print("           snapshots (mean over envs; ok = rear later reaches the ring, stuck = never)")
                    print("             age grp    n  " + " ".join(f"{n[:11]:>11}" for n in SNAP_NAMES))
                    for age, name, count, mean, _ in _snap_table(outcome):
                        print(f"             {age:3.1f} {name:>5} {count:4d}  " + " ".join(f"{v:11.3f}" for v in mean))
                    for item in stats["trace"].get("per_riser", []):
                        print(f"           riser {item['k']:>2}: front {item['front']:>3} rear_never {item['rear_never']:.3f} "
                              f"lag mean {item['lag_mean']} p90 {item['lag_p90']}")

    print("\n=== summary: mean success per checkpoint (all heights x vx) ===")
    for path in dict.fromkeys(r["checkpoint"] for r in results):
        rows = [r for r in results if r["checkpoint"] == path]
        print(f"{sum(r['success'] for r in rows) / len(rows):>8.2%}  {path}")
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
