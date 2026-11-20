# Copyright (c) 2026, redDog RL contributors.
# SPDX-License-Identifier: BSD-3-Clause

"""K204-style heading command with fixed-proportion buckets and terrain speed caps.

Implements ``docs/design.md`` section 4.3. The heading controller tracks a continuous heading
error and has a bounded output of ``+/-0.8 rad/s``. Yaw-rate inputs are low-pass filtered and
integrated into a continuous ``heading_target``, matching the K204 keyboard/joystick behavior
instead of a fixed heading-offset step.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch

from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import wrap_to_pi

# Terrain categories used by the speed cap and by the wheel-contact / stumble rewards.
FLAT, STAIRS, ROUGH = 0, 1, 2

TERRAIN_SPEED_CAP = (2.0, 2.0, 1.0)


class RedDogVelocityCommand(CommandTerm):
    """SE(2) command sampled from the buckets in design.md section 4.3."""

    cfg: RedDogVelocityCommandCfg

    def __init__(self, cfg: RedDogVelocityCommandCfg, env):
        super().__init__(cfg, env)
        self.robot = env.scene[cfg.asset_name]

        self.vel_command_b = torch.zeros(self.num_envs, 3, device=self.device)
        self.heading_target = torch.zeros(self.num_envs, device=self.device)
        # ``heading_w`` is wrapped by Isaac Lab. Keep an unwrapped copy so a sustained
        # command can continue through +/-pi without changing turn direction.
        self.heading_wrapped = self.robot.data.heading_w.clone()
        self.heading_unwrapped = self.heading_wrapped.clone()
        # K204 keyboard semantics: a filtered yaw-rate input is integrated into the heading
        # target while it is held.  The policy still sees only the resulting wz command.
        self.yaw_rate_cmd = torch.zeros(self.num_envs, device=self.device)
        self.yaw_rate_timer = torch.zeros(self.num_envs, device=self.device)
        self.filtered_yaw_rate = torch.zeros(self.num_envs, device=self.device)
        # True for the stop bucket only.  Turn-in-place also has vx=vy=0 but must keep its
        # heading-controller wz, so this flag is set from the sampled bucket, not from vx/vy.
        self.is_standing_env = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        self.terrain_category = self._resolve_terrain_category()
        self.terrain_direction = self._resolve_terrain_direction()
        # Shared with reward terms (wheel contact, stumble, stair course).
        env.reddog_terrain_category = self.terrain_category
        env.reddog_terrain_direction = self.terrain_direction

    # --------------------------------------------------------------------------------------------
    # Terrain category
    # --------------------------------------------------------------------------------------------

    def _resolve_terrain_category(self) -> torch.Tensor:
        terrain = self._env.scene.terrain
        generator: dict | None = terrain.cfg.terrain_generator
        if terrain.cfg.terrain_type != "generator" or generator is None:
            return torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

        sub_terrains = generator.sub_terrains
        names = list(sub_terrains.keys())
        proportions = torch.tensor(
            [sub_terrains[name].proportion for name in names], dtype=torch.float, device=self.device
        )
        proportions /= proportions.sum()

        # TerrainGenerator._generate_curriculum_terrains assigns one sub-terrain to each column.
        cumulative = proportions.cumsum(0)
        columns = []
        for column in range(generator.num_cols):
            hit = torch.nonzero(column / generator.num_cols + 0.001 < cumulative, as_tuple=False)
            columns.append(int(hit[0]))
        category_of_name = {
            "flat": FLAT,
            "stairs_up": STAIRS,
            "stairs_down": STAIRS,
            "boxes": ROUGH,
            "rough": ROUGH,
            "slopes": ROUGH,
        }
        column_category = torch.tensor(
            [category_of_name.get(names[index], ROUGH) for index in columns], dtype=torch.long, device=self.device
        )
        return column_category[terrain.terrain_types]

    def _resolve_terrain_direction(self) -> torch.Tensor:
        terrain = self._env.scene.terrain
        generator = terrain.cfg.terrain_generator
        if terrain.cfg.terrain_type != "generator" or generator is None:
            return torch.zeros(self.num_envs, device=self.device)

        sub_terrains = generator.sub_terrains
        names = list(sub_terrains.keys())
        proportions = torch.tensor(
            [sub_terrains[name].proportion for name in names], dtype=torch.float, device=self.device
        )
        proportions /= proportions.sum()
        cumulative = proportions.cumsum(0)
        columns = []
        for column in range(generator.num_cols):
            hit = torch.nonzero(column / generator.num_cols + 0.001 < cumulative, as_tuple=False)
            columns.append(int(hit[0]))
        direction_of_name = {"stairs_up": 1.0, "stairs_down": -1.0}
        column_direction = torch.tensor(
            [direction_of_name.get(names[index], 0.0) for index in columns],
            dtype=torch.float,
            device=self.device,
        )
        return column_direction[terrain.terrain_types]

    # --------------------------------------------------------------------------------------------
    # CommandTerm interface
    # --------------------------------------------------------------------------------------------

    @property
    def command(self) -> torch.Tensor:
        return self.vel_command_b

    def _update_metrics(self):
        pass

    def reset(self, env_ids=None):
        # K204 computes the heading yaw before the first inference of an episode, so the first
        # 59-D frame must already contain the heading command rather than a stale zero.
        if env_ids is None:
            ids = slice(None)
        else:
            ids = env_ids
        self.heading_wrapped[ids] = self.robot.data.heading_w[ids]
        self.heading_unwrapped[ids] = self.robot.data.heading_w[ids]
        extras = super().reset(env_ids)
        self._update_command()
        return extras

    def compute(self, dt: float):
        """CommandTerm.compute with a smoothed yaw-rate input and heading target.

        Reimplemented because the base class calls ``_update_command`` directly; the yaw
        target must advance exactly once per environment step, including in manual play.
        """
        self._update_metrics()
        current_heading = self.robot.data.heading_w
        heading_delta = wrap_to_pi(current_heading - self.heading_wrapped)
        self.heading_unwrapped += heading_delta
        self.heading_wrapped.copy_(current_heading)
        self.time_left -= dt
        resample_ids = (self.time_left <= 0.0).nonzero().flatten()
        if len(resample_ids) > 0:
            self._resample(resample_ids)
        self._advance_yaw_rate(dt)
        self._update_command()

    def _advance_yaw_rate(self, dt: float):
        """Low-pass the yaw-rate input and advance the continuous heading target."""
        active = torch.where(
            self.yaw_rate_timer > 0.0, self.yaw_rate_cmd, torch.zeros_like(self.yaw_rate_cmd)
        )
        active = torch.clamp(
            active, min=-self.cfg.max_heading_yaw_rate, max=self.cfg.max_heading_yaw_rate
        )
        alpha = 1.0 - math.exp(-2.0 * math.pi * self.cfg.yaw_rate_cutoff_hz * dt)
        self.filtered_yaw_rate += alpha * (active - self.filtered_yaw_rate)
        self.filtered_yaw_rate.clamp_(
            min=-self.cfg.max_heading_yaw_rate, max=self.cfg.max_heading_yaw_rate
        )
        # Keep the internal target continuous. Wrapping the target itself creates a
        # discontinuity when a sustained turn crosses +/-pi.
        self.heading_target += self.filtered_yaw_rate * dt
        self.yaw_rate_timer[:] = torch.clamp(self.yaw_rate_timer - dt, min=0.0)

    def _resample_command(self, env_ids: Sequence[int] | slice):
        if isinstance(env_ids, slice):
            ids = torch.arange(self.num_envs, device=self.device)[env_ids]
        else:
            ids = env_ids
        n = len(ids)
        if n == 0:
            return

        cfg = self.cfg
        u = torch.empty(n, device=self.device).uniform_(0.0, 1.0)
        category = self.terrain_category[ids]
        cap = torch.tensor(TERRAIN_SPEED_CAP, dtype=torch.float, device=self.device)[category]

        mask_stop = u < cfg.rel_stop
        cum = cfg.rel_stop
        mask_straight = (u >= cum) & (u < cum + cfg.rel_straight)
        cum += cfg.rel_straight
        mask_turn = (u >= cum) & (u < cum + cfg.rel_turn)
        cum += cfg.rel_turn
        mask_precision = (u >= cum) & (u < cum + cfg.rel_precision)
        cum += cfg.rel_precision
        mask_lateral = (u >= cum) & (u < cum + cfg.rel_lateral)
        cum += cfg.rel_lateral
        mask_high = (u >= cum) & (u < cum + cfg.rel_high_speed) & (category == FLAT)
        # High-speed slots on non-flat terrain, and the remaining slots, use the combined bucket.
        mask_combined = ~(mask_stop | mask_straight | mask_turn | mask_precision | mask_lateral | mask_high)

        vx = torch.zeros(n, device=self.device)
        vy = torch.zeros(n, device=self.device)
        yaw_rate = torch.zeros(n, device=self.device)
        side = torch.where(torch.rand(n, device=self.device) < 0.5, -1.0, 1.0)
        direction = torch.where(torch.rand(n, device=self.device) < 0.5, -1.0, 1.0)
        lateral_cap = torch.tensor(cfg.lateral_speed_cap, dtype=torch.float, device=self.device)[category]
        backward_cap = torch.full_like(cap, cfg.backward_speed_limit)

        # straight: forward and backward 0.5-2.0 m/s.
        if mask_straight.any():
            low = torch.full_like(vx, cfg.straight_vx[0])
            high = torch.minimum(torch.full_like(vx, cfg.straight_vx[1]), cap)
            high = torch.where(direction < 0.0, torch.minimum(high, backward_cap), high)
            high = torch.maximum(high, low)
            vx = torch.where(mask_straight, direction * (low + torch.rand_like(vx) * (high - low)), vx)

        # turn in place: yaw-rate input +/- [0.1, 0.8] rad/s (K204 keyboard max is 0.8)
        if mask_turn.any():
            mag = cfg.turn_yaw_rate[0] + torch.rand_like(vx) * (
                cfg.turn_yaw_rate[1] - cfg.turn_yaw_rate[0]
            )
            yaw_rate = torch.where(mask_turn, side * mag, yaw_rate)

        # precision: vx in {0, 0.5, 1, 2} clipped to cap, yaw rate +/- [0.1, 0.3]
        if mask_precision.any():
            choices = torch.tensor(cfg.precision_vx, dtype=torch.float, device=self.device)
            allowed = (choices.unsqueeze(0) <= cap.unsqueeze(1)).float()
            weights = allowed / allowed.sum(dim=1, keepdim=True)
            pick = torch.multinomial(weights, 1).squeeze(1)
            vx = torch.where(mask_precision, choices[pick], vx)
            mag = cfg.precision_yaw_rate[0] + torch.rand_like(vx) * (
                cfg.precision_yaw_rate[1] - cfg.precision_yaw_rate[0]
            )
            yaw_rate = torch.where(mask_precision, side * mag, yaw_rate)

        # pure lateral: vx = 0, |vy| in [min, cap], hold heading (yaw-rate input 0).
        # Sampling away from zero gives the policy a meaningful sideways command
        # instead of many near-zero samples.
        if mask_lateral.any():
            lateral_min = torch.tensor(cfg.lateral_speed_min, dtype=torch.float, device=self.device)[category]
            mag = lateral_min + torch.rand_like(vy) * (lateral_cap - lateral_min)
            vy = torch.where(mask_lateral, side * mag, vy)

        # high speed: 1.5-2.0 m/s; one third straight, one third small yaw rate,
        # one third 0.1-0.3 rad/s so 2 m/s can be combined with a real turn.
        if mask_high.any():
            low, high = cfg.high_speed_vx
            vx = torch.where(mask_high, low + torch.rand_like(vx) * (high - low), vx)
            roll = torch.rand_like(vx)
            small = cfg.high_speed_small_yaw_rate[0] + torch.rand_like(vx) * (
                cfg.high_speed_small_yaw_rate[1] - cfg.high_speed_small_yaw_rate[0]
            )
            large = cfg.high_speed_turn_yaw_rate[0] + torch.rand_like(vx) * (
                cfg.high_speed_turn_yaw_rate[1] - cfg.high_speed_turn_yaw_rate[0]
            )
            mag = torch.where(roll < 0.5, small, large)
            no_turn = roll < 1.0 / 3.0
            yaw_rate = torch.where(mask_high & ~no_turn, side * mag, yaw_rate)

        # combined: forward and backward 0.2-2.0 m/s; vy +/- cap (zero at high |vx|);
        # yaw rate +/- [0.1, 0.5]
        if mask_combined.any():
            low = torch.full_like(vx, cfg.combined_vx[0])
            high = torch.minimum(torch.full_like(vx, cfg.combined_vx[1]), cap)
            high = torch.where(direction < 0.0, torch.minimum(high, backward_cap), high)
            high = torch.maximum(high, low)
            vx = torch.where(mask_combined, direction * (low + torch.rand_like(vx) * (high - low)), vx)
            combined_vy = (2.0 * torch.rand_like(vy) - 1.0) * lateral_cap
            combined_vy = torch.where(
                torch.abs(vx) >= cfg.high_speed_vy_cutoff, torch.zeros_like(combined_vy), combined_vy
            )
            vy = torch.where(mask_combined, combined_vy, vy)
            mag = cfg.combined_yaw_rate[0] + torch.rand_like(vx) * (
                cfg.combined_yaw_rate[1] - cfg.combined_yaw_rate[0]
            )
            yaw_rate = torch.where(mask_combined, side * mag, yaw_rate)

        # Stair environments get a stair-specific command: no stop bucket,
        # 40% forward / 40% backward / 0% lateral / 20% turn.  Backward is needed
        # because deployment and play can reverse onto a flight; without it the policy
        # never sees a negative vx while the wheels are on steps.
        stair = category == STAIRS
        if stair.any():
            draw = torch.rand(n, device=self.device)
            stair_speed = torch.empty(n, device=self.device).uniform_(*cfg.stair_forward_speed)
            stair_back_speed = torch.empty(n, device=self.device).uniform_(*cfg.stair_backward_speed)
            stair_side_speed = torch.empty(n, device=self.device).uniform_(*cfg.stair_lateral_speed)
            edge_fwd = cfg.stair_forward_frac
            edge_back = edge_fwd + cfg.stair_backward_frac
            edge_lat = edge_back + cfg.stair_lateral_frac
            forward = stair & (draw < edge_fwd)
            backward = stair & (draw >= edge_fwd) & (draw < edge_back)
            lateral = stair & (draw >= edge_back) & (draw < edge_lat)
            turn = stair & (draw >= edge_lat)
            vx = torch.where(forward, stair_speed, vx)
            vy = torch.where(forward, torch.zeros_like(vy), vy)
            yaw_rate = torch.where(forward, torch.zeros_like(yaw_rate), yaw_rate)
            vx = torch.where(backward, -stair_back_speed, vx)
            vy = torch.where(backward, torch.zeros_like(vy), vy)
            yaw_rate = torch.where(backward, torch.zeros_like(yaw_rate), yaw_rate)
            vx = torch.where(lateral, torch.zeros_like(vx), vx)
            vy = torch.where(lateral, side * stair_side_speed, vy)
            yaw_rate = torch.where(lateral, torch.zeros_like(yaw_rate), yaw_rate)
            vx = torch.where(turn, torch.full_like(vx, 0.30), vx)
            vy = torch.where(turn, torch.zeros_like(vy), vy)
            yaw_rate = torch.where(turn, side * 0.30, yaw_rate)
        self.is_standing_env[ids] = mask_stop & ~stair

        # K204 integrates the rate for the hold time, then latches the heading target.
        duration = cfg.yaw_rate_duration[0] + torch.rand_like(vx) * (
            cfg.yaw_rate_duration[1] - cfg.yaw_rate_duration[0]
        )
        duration = torch.where(yaw_rate.abs() > 1.0e-6, duration, torch.zeros_like(duration))

        self.vel_command_b[ids, 0] = vx
        self.vel_command_b[ids, 1] = vy

        self.heading_target[ids] = self.heading_unwrapped[ids]
        self.yaw_rate_cmd[ids] = yaw_rate
        self.yaw_rate_timer[ids] = duration
        self.filtered_yaw_rate[ids] = 0.0

    def _update_command(self):
        if self.cfg.heading_command:
            heading_error = self.heading_target - self.heading_unwrapped
            self.vel_command_b[:, 2] = torch.clamp(
                self.cfg.heading_control_stiffness * heading_error,
                min=-self.cfg.max_heading_yaw_rate,
                max=self.cfg.max_heading_yaw_rate,
            )
        # A standing robot must not fight heading drift: that wz looks like a turn command to
        # the policy and activates the rotation-gait rewards.  Turn-in-place is not standing.
        self.vel_command_b[self.is_standing_env] = 0.0

    def __str__(self) -> str:
        return (
            "RedDogVelocityCommand:\n"
            f"\tCommand dimension: {tuple(self.command.shape[1:])}\n"
            f"\tResampling time range: {self.cfg.resampling_time_range}\n"
            f"\tHeading command: {self.cfg.heading_command}\n"
            f"\tBuckets (stop/straight/turn/precision/lateral/high/combined): "
            f"{self.cfg.rel_stop}/{self.cfg.rel_straight}/{self.cfg.rel_turn}/"
            f"{self.cfg.rel_precision}/{self.cfg.rel_lateral}/{self.cfg.rel_high_speed}/{self.cfg.rel_combined}"
        )


@configclass
class RedDogVelocityCommandCfg(CommandTermCfg):
    class_type: type = RedDogVelocityCommand

    asset_name: str = "robot"
    heading_command: bool = True
    heading_control_stiffness: float = 1.0
    # Keep the deployment-facing heading command within the yaw-rate range seen during
    # training. This also prevents a lagging body from receiving a clipped 1.0 rad/s demand.
    max_heading_yaw_rate: float = 0.8

    rel_stop: float = 0.10
    rel_straight: float = 0.15
    rel_turn: float = 0.20
    rel_precision: float = 0.15
    rel_lateral: float = 0.20
    rel_high_speed: float = 0.15
    rel_combined: float = 0.05

    straight_vx: tuple[float, float] = (0.5, 2.0)
    # Yaw-rate input after 0.5 Hz smoothing. It is integrated into the continuous heading
    # target and then exposed through the bounded heading controller above.
    turn_yaw_rate: tuple[float, float] = (0.1, 0.8)
    precision_yaw_rate: tuple[float, float] = (0.1, 0.3)
    precision_vx: tuple[float, ...] = (0.0, 0.5, 1.0, 2.0)
    high_speed_vx: tuple[float, float] = (1.5, 2.0)
    high_speed_small_yaw_rate: tuple[float, float] = (0.05, 0.1)
    high_speed_turn_yaw_rate: tuple[float, float] = (0.1, 0.3)
    combined_vx: tuple[float, float] = (0.2, 2.0)
    combined_yaw_rate: tuple[float, float] = (0.1, 0.5)
    backward_speed_limit: float = 2.0
    # Stair-specific commands.  Forward and backward use the same speed range.
    # Share of stair-env command samples; the remainder is turning.  Forward and backward are
    # equal (the robot is front/back symmetric).  Lateral is off on stairs: the wheels only roll
    # along x, the centre platform is ~1 m wide, and 10k iterations never moved it (travel ratio 0.03).
    stair_forward_frac: float = 0.40
    stair_backward_frac: float = 0.40
    stair_lateral_frac: float = 0.0
    stair_forward_speed: tuple[float, float] = (0.5, 2.0)
    stair_backward_speed: tuple[float, float] = (0.5, 2.0)
    stair_lateral_speed: tuple[float, float] = (0.15, 0.20)
    yaw_rate_duration: tuple[float, float] = (1.0, 2.5)
    yaw_rate_cutoff_hz: float = 0.5

    # Lateral speed cap by terrain category (flat, stairs, rough).  Kept at the K204
    # keyboard limit for flat (0.2 raw * 2.0 = 0.4 m/s); the lower bound avoids wasting
    # the pure-lateral bucket on near-zero commands.
    lateral_speed_cap: tuple[float, float, float] = (0.4, 0.2, 0.3)
    lateral_speed_min: tuple[float, float, float] = (0.2, 0.12, 0.15)
    # HIMLoco zeroes vy on its high-speed environments once |vx| >= 1.0; apply the same rule
    # to the combined bucket so 2 m/s is not combined with a large lateral command.
    high_speed_vy_cutoff: float = 1.0

    def __post_init__(self):
        total = (
            self.rel_stop
            + self.rel_straight
            + self.rel_turn
            + self.rel_precision
            + self.rel_lateral
            + self.rel_high_speed
            + self.rel_combined
        )
        if not math.isclose(total, 1.0, abs_tol=1e-6):
            raise ValueError(f"Command bucket proportions must sum to 1.0, got {total}.")
