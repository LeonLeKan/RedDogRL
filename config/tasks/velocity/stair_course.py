# Copyright (c) 2026, redDog RL contributors.
# SPDX-License-Identifier: BSD-3-Clause

"""Per-wheel stair landing progress for the redDog pyramid-stair terrain.

The reward follows the W1W_2 stair-course design: a wheel earns progress only after it
has actually landed on a higher tread.  Lifting a wheel without landing earns nothing.
The same state also drives stair-specific curriculum promotion and the posture relief.
"""

from __future__ import annotations

import torch

from config.red_dog_cfg import STAND_HEIGHT, WHEEL_RADIUS


class StairStats:
    """Observer-only stair statistics, accumulated between two ``flush`` calls.

    Nothing here feeds back into rewards, curriculum or commands.  Episode counters are
    recorded when a stair env resets (grouped by the terrain row it just played); step
    counters are accumulated every control step.  ``train.py`` flushes once per PPO
    iteration, so every number is a per-iteration window, not a running average.
    """

    EPISODE_KEYS = (
        "n", "passed", "fell", "timed", "stuck_zero", "stuck_partial", "practiced",
        "completed", "best_sum", "up", "down",
    )
    STEP_KEYS = ("near", "stalled", "airborne", "span", "ratio", "negotiating")
    # Command types for the per-command breakdown.  Turn means |yaw-rate command| > 0.25 rad/s
    # (it wins over the vx sign); forward/back are by the sign of vx, lateral is vx ~ 0.
    CMD_TYPES = ("fwd", "back", "lat", "turn")
    TERRAIN_DIRS = ("up", "down")

    def __init__(self, course):
        self.course = course
        self.rows = int(course.num_rows)
        device = course.device
        self.ep = {k: torch.zeros(self.rows, device=device) for k in self.EPISODE_KEYS}
        self.step_row = {k: torch.zeros(self.rows, device=device) for k in self.STEP_KEYS}
        self.dir_n = torch.zeros(2, device=device)  # index = (terrain going up): [down terrain, up terrain]
        self.dir_pass = torch.zeros(2, device=device)
        # [terrain dir, command type, (steps, stalled steps, summed travel ratio)]
        self.cmd_step = torch.zeros(2, 4, 3, device=device)
        # [terrain dir, command type, (episodes ended, of which fell)]
        self.cmd_ep = torch.zeros(2, 4, 2, device=device)
        self.env_steps = torch.zeros((), device=device)
        self.active_steps = torch.zeros((), device=device)
        self.contact_loss_sum = torch.zeros((), device=device)

    def record_episodes(self, env_ids, levels, failed, timed_out, new_levels, cmd_type=None) -> None:
        course = self.course
        stair = course.is_stair[env_ids]
        if not torch.any(stair):
            return
        lv = levels[stair].long().clamp(0, self.rows - 1)
        failed = failed[stair]
        timed_out = timed_out[stair]
        best = course.best[env_ids][stair]
        required = course.required_steps[lv]
        completed = best >= required
        practiced = course.requested_distance[env_ids][stair] >= 2.0
        passed = completed & ~failed
        new = new_levels[stair].long()
        up_terrain = (course.direction[env_ids][stair] > 0).long()

        def add(key, value):
            self.ep[key].index_add_(0, lv, value.float())

        add("n", torch.ones_like(best))
        add("passed", passed)
        add("fell", failed)
        add("timed", timed_out)
        add("stuck_zero", ~failed & ~completed & (best < 1.0))
        add("stuck_partial", ~failed & ~completed & (best >= 1.0))
        add("practiced", practiced)
        add("completed", completed)
        add("best_sum", best)
        add("up", new > lv)
        add("down", new < lv)
        if cmd_type is not None:
            flat = (1 - up_terrain) * 4 + cmd_type[stair].long()  # row 0 = up terrain, row 1 = down terrain
            view = self.cmd_ep.view(8, 2)
            view.index_add_(0, flat, torch.stack([torch.ones_like(best), failed.float()], dim=1))
        self.dir_n.index_add_(0, up_terrain, torch.ones_like(best))
        self.dir_pass.index_add_(0, up_terrain, passed.float())

    def step(self, levels, stair, active_cmd, near_steps, negotiating, stalled, airborne, span, ratio, contact_loss,
             cmd_type=None, up_terrain=None):
        rows = self.rows
        lv = levels.long().clamp(0, rows - 1)
        self.env_steps += stair.sum()
        self.active_steps += active_cmd.sum()
        self.contact_loss_sum += contact_loss[stair].sum()

        def add(key, mask, value):
            self.step_row[key].index_add_(0, lv[mask], value[mask].float())

        if cmd_type is not None:
            flat = (1 - up_terrain.long()) * 4 + cmd_type.long()
            view = self.cmd_step.view(8, 3)
            payload = torch.stack([torch.ones_like(span), stalled.float(), ratio], dim=1)[active_cmd]
            view.index_add_(0, flat[active_cmd], payload)

        add("near", near_steps, torch.ones_like(span))
        add("stalled", near_steps & stalled, torch.ones_like(span))
        add("airborne", negotiating, airborne)
        add("span", negotiating, span)
        add("ratio", near_steps, ratio)
        add("negotiating", negotiating, torch.ones_like(span))

    def flush(self) -> dict[str, float]:
        course = self.course
        out: dict[str, float] = {}
        ep = {k: v.cpu() for k, v in self.ep.items()}
        sr = {k: v.cpu() for k, v in self.step_row.items()}
        total = ep["n"].sum().item()
        out["Stair/episodes"] = total
        if total > 0:
            for key, name in (
                ("passed", "pass_rate"), ("fell", "fall_rate"), ("timed", "timeout_rate"),
                ("stuck_zero", "stuck_zero_rate"), ("stuck_partial", "stuck_partial_rate"),
                ("practiced", "practiced_rate"), ("completed", "completed_rate"),
                ("up", "promote_rate"), ("down", "demote_rate"),
            ):
                out[f"Stair/{name}"] = ep[key].sum().item() / total
            out["Stair/best_mean"] = ep["best_sum"].sum().item() / total
        for i, label in enumerate(("down", "up")):  # index = (direction > 0)
            if self.dir_n[i] > 0:
                out[f"Stair/pass_rate_{label}_terrain"] = (self.dir_pass[i] / self.dir_n[i]).item()

        for row in range(self.rows):
            n = ep["n"][row].item()
            if n <= 0:
                continue
            tag = f"{row:02d}"
            out[f"StairLevel/episodes_L{tag}"] = n
            out[f"StairLevel/pass_L{tag}"] = ep["passed"][row].item() / n
            out[f"StairLevel/fall_L{tag}"] = ep["fell"][row].item() / n
            out[f"StairLevel/stuck_zero_L{tag}"] = ep["stuck_zero"][row].item() / n
            out[f"StairLevel/stuck_partial_L{tag}"] = ep["stuck_partial"][row].item() / n
            out[f"StairLevel/best_L{tag}"] = ep["best_sum"][row].item() / n
            out[f"StairLevel/promote_L{tag}"] = ep["up"][row].item() / n
            out[f"StairLevel/demote_L{tag}"] = ep["down"][row].item() / n
            near = sr["near"][row].item()
            if near > 0:
                out[f"StairLevel/stalled_L{tag}"] = sr["stalled"][row].item() / near
                out[f"StairLevel/travel_ratio_L{tag}"] = sr["ratio"][row].item() / near
            neg = sr["negotiating"][row].item()
            if neg > 0:
                out[f"StairLevel/airborne_wheels_L{tag}"] = sr["airborne"][row].item() / neg
                out[f"StairLevel/wheel_span_cm_L{tag}"] = 100.0 * sr["span"][row].item() / neg

        cmd_step = self.cmd_step.cpu()
        cmd_ep = self.cmd_ep.cpu()
        active_total = cmd_step[..., 0].sum().item()
        for d, dname in enumerate(self.TERRAIN_DIRS):
            for t, tname in enumerate(self.CMD_TYPES):
                tag = f"{dname}_{tname}"
                steps = cmd_step[d, t, 0].item()
                if steps > 0:
                    out[f"StairCmd/steps_frac_{tag}"] = steps / active_total
                    out[f"StairCmd/stalled_{tag}"] = cmd_step[d, t, 1].item() / steps
                    out[f"StairCmd/travel_ratio_{tag}"] = cmd_step[d, t, 2].item() / steps
                if cmd_ep[d, t, 0] > 0:
                    out[f"StairCmd/fall_{tag}"] = (cmd_ep[d, t, 1] / cmd_ep[d, t, 0]).item()

        env_steps = self.env_steps.item()
        if env_steps > 0:
            out["Stair/command_active_frac"] = self.active_steps.item() / env_steps
            out["Stair/contact_loss_mean"] = self.contact_loss_sum.item() / env_steps
            out["Stair/near_steps_frac"] = sr["near"].sum().item() / env_steps
            near_all = sr["near"].sum().item()
            if near_all > 0:
                out["Stair/stalled_frac"] = sr["stalled"].sum().item() / near_all
                out["Stair/travel_ratio"] = sr["ratio"].sum().item() / near_all
            neg_all = sr["negotiating"].sum().item()
            if neg_all > 0:
                out["Stair/airborne_wheels_edge"] = sr["airborne"].sum().item() / neg_all
                out["Stair/wheel_span_cm_edge"] = 100.0 * sr["span"].sum().item() / neg_all

        # Snapshot of where the stair envs are right now.
        stair = course.is_stair
        if torch.any(stair):
            levels = course.env.scene.terrain.terrain_levels[stair].long().clamp(0, self.rows - 1)
            counts = torch.bincount(levels, minlength=self.rows).float().cpu()
            frac = counts / counts.sum()
            out["Stair/level_mean"] = levels.float().mean().item()
            out["Stair/level_max"] = levels.max().item()
            out["Stair/step_height_cm_mean"] = 100.0 * course.step_height[stair].mean().item()
            out["Stair/step_height_cm_max"] = 100.0 * course.step_height[stair].max().item()
            for row in range(self.rows):
                out[f"StairLevel/env_frac_L{row:02d}"] = frac[row].item()

        for value in (*self.ep.values(), *self.step_row.values(), self.dir_n, self.dir_pass, self.cmd_step, self.cmd_ep,
                      self.env_steps, self.active_steps, self.contact_loss_sum):
            value.zero_()
        return out


class StairCourse:
    """Stateful stair progress for every environment on a stair tile."""

    def __init__(self, env, sensor_cfg, asset_cfg):
        self.env = env
        self.device = env.device
        self.num_envs = env.num_envs
        self.sensor_cfg = sensor_cfg
        self.asset_cfg = asset_cfg
        self.enabled = False
        self.stats = None
        self._last_step = -1

        # State is allocated even for the flat task so reward terms can stay registered.
        self.best = torch.zeros(self.num_envs, device=self.device)
        self.wheel_best = torch.zeros(self.num_envs, 4, device=self.device)
        self.requested_distance = torch.zeros(self.num_envs, device=self.device)
        self.directed_distance = torch.zeros(self.num_envs, device=self.device)
        self.moving_time = torch.zeros(self.num_envs, device=self.device)
        self.relief = torch.zeros(self.num_envs, device=self.device)
        self.progress_reward = torch.zeros(self.num_envs, device=self.device)
        # Dense shaping for the rear wheels climbing onto the outer ring (see ``rear_lift``).
        self.rear_lift = torch.zeros(self.num_envs, device=self.device)
        self.rear_h_prev = torch.zeros(self.num_envs, 2, device=self.device)
        self.rear_gate_prev = torch.zeros(self.num_envs, 2, dtype=torch.bool, device=self.device)
        self.contact_loss = torch.zeros(self.num_envs, device=self.device)
        self.last_contacts = torch.zeros(self.num_envs, 4, dtype=torch.bool, device=self.device)
        self.is_stair = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.direction = torch.ones(self.num_envs, device=self.device)
        self.step_height = torch.zeros(self.num_envs, device=self.device)
        self.height_steps = torch.zeros(self.num_envs, 4, device=self.device)
        self.body_radius = torch.zeros(self.num_envs, device=self.device)

        terrain = env.scene.terrain
        generator = getattr(terrain.cfg, "terrain_generator", None)
        if getattr(terrain.cfg, "terrain_type", "") != "generator" or generator is None:
            return
        stairs = generator.sub_terrains.get("stairs_up")
        if stairs is None or not hasattr(env.cfg, "stair_required_steps"):
            return

        self.enabled = True
        self.generator = generator
        self.stairs = stairs
        self.min_step_height = float(stairs.step_height_range[0])
        self.max_step_height = float(stairs.step_height_range[1])
        self.num_rows = int(generator.num_rows)
        self.horizontal_scale = float(generator.horizontal_scale)
        self.vertical_scale = float(generator.vertical_scale)
        self.map_half = float(generator.size[0]) / 2.0

        # Match the integer-grid pyramid used by IsaacLab's stair terrain.  The stair
        # generator first removes its own border from the tile, then computes
        # ``floor((terrain_size - platform_width) / (2 * step_width)) + 1``.  Using
        # the full generator tile here would turn this 8 m tile into two inferred
        # risers even though the generated mesh has ten.
        tile_pixels = int(round(float(generator.size[0]) / self.horizontal_scale))
        border_pixels = int(round(float(stairs.border_width) / self.horizontal_scale))
        pixels = tile_pixels - 2 * border_pixels
        width = int(round(float(stairs.step_width) / self.horizontal_scale))
        platform = int(round(float(stairs.platform_width) / self.horizontal_scale))
        self.step_width = width * self.horizontal_scale
        self.risers = (pixels - platform) // (2 * width) + 1
        # IsaacLab's mesh stairs size the centre platform from the step count, not from
        # ``platform_width`` (which only decides how many steps fit): it is whatever is left
        # of the tile after ``risers`` treads on each side. For this tile that is 1.0 m, not 1.5 m.
        terrain_extent = float(generator.size[0]) - 2.0 * float(stairs.border_width)
        self.platform_half = 0.5 * (terrain_extent - 2.0 * self.risers * self.step_width)
        # The outer ring of the inverted pyramid is one more riser above the last tread
        # (centre platform is ``risers + 1`` steps below it).  It is a 1 m strip: this tile's
        # 0.5 m border plus the neighbour's, so it extends to ``map_half + border``.
        self.top_step = self.risers + 1
        self.top_extent = self.map_half + float(stairs.border_width)
        self.required_steps = torch.tensor(
            env.cfg.stair_required_steps, dtype=torch.float, device=self.device
        )

        category = getattr(env, "reddog_terrain_category", None)
        if category is not None:
            self.is_stair = category == 1  # FLAT=0, STAIRS=1
        direction = getattr(env, "reddog_terrain_direction", None)
        if direction is not None:
            self.direction = direction.float()
        self._refresh_step_height()
        self.stats = StairStats(self)

    def _refresh_step_height(self) -> None:
        # Nominal height for envs that are not on a stair tile (keeps the divisions finite).
        levels = self.env.scene.terrain.terrain_levels.float()
        height = self.min_step_height + levels / max(self.num_rows - 1, 1) * (
            self.max_step_height - self.min_step_height
        )
        nominal = torch.round(height / self.vertical_scale) * self.vertical_scale
        # The generator draws every tile's difficulty as ``(row + eta) / num_rows`` with a random
        # ``eta``, so the real riser height differs per tile (several cm over ten steps) and is not
        # a function of the row alone. The tile origin sits on the centre platform, which is
        # ``(risers + 1)`` steps below (inverted pyramid) or above (pyramid) the outer ring.
        origin_z = self.env.scene.terrain.env_origins[:, 2]
        actual = origin_z.abs() / (self.risers + 1.0)
        self.step_height = torch.where(self.is_stair & (actual > 1.0e-3), actual, nominal)

    def reset(self, env_ids=None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        for value in (
            self.best,
            self.wheel_best,
            self.requested_distance,
            self.directed_distance,
            self.moving_time,
            self.relief,
            self.progress_reward,
            self.rear_lift,
            self.contact_loss,
            self.height_steps,
            self.body_radius,
        ):
            value[ids] = 0.0
        self.last_contacts[ids] = False
        self.rear_gate_prev[ids] = False
        self._last_step = -1

    # --------------------------------------------------------------------------------------------
    # Per-step accounting
    # --------------------------------------------------------------------------------------------

    def update(self) -> None:
        if not self.enabled:
            return
        step = int(self.env.common_step_counter)
        if step == self._last_step:
            return
        self._last_step = step

        env = self.env
        category = getattr(env, "reddog_terrain_category", None)
        if category is not None:
            self.is_stair = category == 1
        direction = getattr(env, "reddog_terrain_direction", None)
        if direction is not None:
            self.direction = direction.float()
        self._refresh_step_height()
        robot = env.scene[self.asset_cfg.name]
        sensor = env.scene.sensors[self.sensor_cfg.name]
        command = env.command_manager.get_command("base_velocity")
        origins = env.scene.env_origins

        speed = torch.linalg.norm(command[:, :2], dim=1)
        moving = torch.linalg.norm(command[:, :3], dim=1) > 0.1
        travel = (robot.data.root_lin_vel_b.torch[:, :2] * command[:, :2]).sum(1) / speed.clamp(min=0.1)
        self.requested_distance += speed * env.step_dt
        self.directed_distance += travel * env.step_dt
        self.moving_time += moving.float() * env.step_dt

        wheel_pos = robot.data.body_pos_w.torch[:, self.asset_cfg.body_ids, :]
        surface = wheel_pos[:, :, 2] - WHEEL_RADIUS
        self.height_steps = torch.round(
            (surface - origins[:, 2].unsqueeze(1))
            * self.direction.unsqueeze(1)
            / self.step_height.unsqueeze(1)
        )
        radial = (wheel_pos[:, :, :2] - origins[:, None, :2]).abs().amax(dim=2)
        contact = sensor.data.current_contact_time.torch[:, self.sensor_cfg.body_ids] > 0.0
        gravity = robot.data.projected_gravity_b.torch
        stable = (-gravity[:, 2] > 0.85) & (
            torch.linalg.norm(robot.data.root_ang_vel_b.torch, dim=1) < 1.5
        )
        active = (speed > 0.1) & stable & self.is_stair
        boundary = self.platform_half + (self.height_steps - 1.0) * self.step_width
        is_top = self.height_steps >= self.top_step
        on_patch = radial < torch.where(is_top, torch.full_like(radial, self.top_extent), torch.full_like(radial, self.map_half))
        upper = torch.where(
            is_top, torch.full_like(boundary, self.top_extent), boundary + self.step_width + self.horizontal_scale
        )
        matching = (
            (self.height_steps >= 1.0)
            & (self.height_steps <= self.top_step)
            & (radial >= boundary - self.horizontal_scale)
            & (radial <= upper)
            & on_patch
        )
        rear_ref = self.wheel_best[:, 2:].clone()  # levels landed on before this step
        landed = contact & matching & active[:, None]
        candidate = torch.where(landed, self.height_steps, self.wheel_best)
        gain = (candidate - self.wheel_best).clamp(min=0.0)
        self.wheel_best = torch.maximum(self.wheel_best, candidate)
        self.progress_reward = gain.mean(1) / env.step_dt

        # Rear-wheel lift onto the outer ring.  All four wheels stalled at the last riser with
        # the rear pair pushing against it was the one failure the landing reward could not
        # tell apart from progress: nothing changed until a wheel actually landed.  While the
        # front pair is already on the ring and a rear wheel stands on the last tread, reward the
        # *change* in how far that wheel has risen towards the ring.  It is a potential
        # difference (clamped to one riser) counted only when the gate was open on both
        # consecutive steps, so lifting and lowering again earns nothing; landing itself is
        # still paid by ``progress_reward``.
        height_cont = (
            (surface - origins[:, 2].unsqueeze(1)) * self.direction.unsqueeze(1) / self.step_height.unsqueeze(1)
        )
        rear_h = height_cont[:, 2:]
        front_on_ring = (self.height_steps[:, :2].min(1).values >= self.top_step) & contact[:, :2].any(1)
        gate = (
            (active & (self.direction > 0) & (command[:, 0] > 0.1) & front_on_ring)[:, None]
            & (rear_ref == self.top_step - 1)
        )
        potential = (rear_h - (self.top_step - 1)).clamp(0.0, 1.0)
        potential_prev = (self.rear_h_prev - (self.top_step - 1)).clamp(0.0, 1.0)
        both = gate & self.rear_gate_prev
        self.rear_lift = ((potential - potential_prev) * both.float()).sum(1) / (4.0 * env.step_dt)
        self.rear_h_prev = rear_h.clone()
        self.rear_gate_prev = gate

        steps = self.wheel_best.min(1).values
        body_gain = (robot.data.root_pos_w.torch[:, 2] - origins[:, 2] - STAND_HEIGHT) * self.direction
        self.body_radius = (robot.data.root_pos_w.torch[:, :2] - origins[:, :2]).abs().amax(dim=1)
        supported = contact.sum(1) >= 3
        complete = (
            active
            & supported
            & (self.height_steps.min(1).values >= steps)
            & (body_gain >= steps * self.step_height - 0.10)
            & (self.body_radius >= self.platform_half + (steps - 1.0) * self.step_width)
            & (self.body_radius <= self.map_half + 0.5)
        )
        self.best = torch.maximum(self.best, torch.where(complete, steps, torch.zeros_like(steps)))

        # Relief is only granted when the body is stable, moving, and at least three
        # wheels still support it.  It relaxes posture/contact penalties, not the
        # landing progress itself.
        span = (self.height_steps.max(1).values - self.height_steps.min(1).values) * self.step_height
        self.relief = ((span - 0.03) / 0.17).clamp(0.0, 1.0) * (
            moving & stable & supported
        ).float()
        edges = self.platform_half + torch.arange(self.top_step, device=self.device) * self.step_width
        near_edge = ((radial[:, :, None] - edges).abs().amin(dim=(1, 2)) < 0.14)
        negotiating = active & near_edge & supported
        edge_relief = (self.step_height / 0.20).clamp(0.0, 1.0) * negotiating.float()
        self.relief = torch.maximum(self.relief, edge_relief)

        # Contact loss is only charged on stairs.  Flat turning deliberately lifts a
        # diagonal pair, so applying it there would fight the flat gait rewards.
        contact_filt = contact | self.last_contacts
        self.last_contacts = contact.clone()
        airborne = (~contact_filt).sum(1).float()
        upright = (-gravity[:, 2]).clamp(0.0, 0.7) / 0.7
        factor = torch.where(airborne == 1.0, 1.0 - 0.5 * self.relief, torch.ones_like(airborne))
        self.contact_loss = airborne * moving.float() * upright * factor * self.is_stair.float()

        # Observer-only statistics; nothing below feeds back into the reward terms.
        near_steps = self.is_stair & (speed > 0.1) & (self.body_radius > self.platform_half - 0.5)
        self.stats.step(
            levels=env.scene.terrain.terrain_levels,
            stair=self.is_stair,
            active_cmd=self.is_stair & (speed > 0.1),
            near_steps=near_steps,
            negotiating=negotiating,
            stalled=travel < 0.25 * speed,
            airborne=(~contact).sum(1).float(),
            span=span,
            ratio=(travel / speed.clamp(min=0.1)).clamp(-1.0, 2.0),
            contact_loss=self.contact_loss,
            cmd_type=self.command_type(),
            up_terrain=self.direction > 0,
        )

    def command_type(self) -> torch.Tensor:
        """0 forward, 1 backward, 2 lateral, 3 turn (|yaw-rate command| > 0.25 rad/s) per env."""
        command = self.env.command_manager.get_command("base_velocity")
        kind = torch.where(command[:, 0] > 0.1, 0, torch.where(command[:, 0] < -0.1, 1, 2))
        return torch.where(command[:, 2].abs() > 0.25, torch.full_like(kind, 3), kind)

    def flush_stats(self) -> dict[str, float]:
        return self.stats.flush() if self.stats is not None else {}

    def stall_penalty(self) -> torch.Tensor:
        if not self.enabled:
            return torch.zeros(self.num_envs, device=self.device)
        env = self.env
        command = env.command_manager.get_command("base_velocity")
        speed = torch.linalg.norm(command[:, :2], dim=1)
        travel = (
            env.scene[self.asset_cfg.name].data.root_lin_vel_b.torch[:, :2] * command[:, :2]
        ).sum(1) / speed.clamp(min=0.1)
        near_steps = self.body_radius > self.platform_half - 0.5
        active = self.is_stair & (speed > 0.1) & near_steps & (self.moving_time > 1.0)
        return ((0.5 * speed - travel) / speed.clamp(min=0.1)).clamp(0.0, 1.0) * active.float()

    def stair_levels(self, env_ids, failed: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return self.env.scene.terrain.terrain_levels[env_ids]
        terrain = self.env.scene.terrain
        levels = terrain.terrain_levels[env_ids]
        required = self.required_steps[levels.long()]
        practiced = self.requested_distance[env_ids] >= 2.0
        completed = self.best[env_ids] >= required
        mature = (
            self.env.episode_length_buf[env_ids].float() * self.env.step_dt
            >= 0.8 * self.env.max_episode_length_s
        )
        stair = self.is_stair[env_ids]
        up = stair & practiced & completed & mature & ~failed
        down = stair & practiced & (failed | ((self.best[env_ids] < 1.0) & ~completed)) & ~up
        max_level = terrain.terrain_origins.shape[0] - 1
        return (levels + up.long() - down.long()).clamp(0, max_level)


def get_stair_course(env, sensor_cfg, asset_cfg) -> StairCourse:
    course = getattr(env, "_reddog_stair_course", None)
    if course is None:
        course = StairCourse(env, sensor_cfg, asset_cfg)
        env._reddog_stair_course = course
    return course
