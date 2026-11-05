# Copyright (c) 2026, redDog RL contributors.
# SPDX-License-Identifier: BSD-3-Clause

"""Heading command with fixed-proportion buckets and terrain-dependent speed cap.

Implements ``docs/design.md`` section 4.3.  The heading controller itself is the K204 one:
``wz = clip(stiffness * wrap(heading_target - heading), -1, 1)`` with ``stiffness = 1.0``.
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

TERRAIN_SPEED_CAP = (2.0, 0.5, 1.0)


class RedDogVelocityCommand(CommandTerm):
    """SE(2) command sampled from the buckets in design.md section 4.3."""

    cfg: RedDogVelocityCommandCfg

    def __init__(self, cfg: RedDogVelocityCommandCfg, env):
        super().__init__(cfg, env)
        self.robot = env.scene[cfg.asset_name]

        self.vel_command_b = torch.zeros(self.num_envs, 3, device=self.device)
        self.heading_target = torch.zeros(self.num_envs, device=self.device)
        # True for the stop bucket only.  Turn-in-place also has vx=vy=0 but must keep its
        # heading-controller wz, so this flag is set from the sampled bucket, not from vx/vy.
        self.is_standing_env = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        self.terrain_category = self._resolve_terrain_category()
        # Shared with reward terms (wheel contact, stumble).
        env.reddog_terrain_category = self.terrain_category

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
        extras = super().reset(env_ids)
        self._update_command()
        return extras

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
        delta = torch.zeros(n, device=self.device)
        side = torch.where(torch.rand(n, device=self.device) < 0.5, -1.0, 1.0)
        lateral_cap = torch.tensor(cfg.lateral_speed_cap, dtype=torch.float, device=self.device)[category]

        # straight: vx in [0.5, min(2.0, cap)]
        if mask_straight.any():
            low = torch.full_like(vx, cfg.straight_vx[0])
            high = torch.minimum(torch.full_like(vx, cfg.straight_vx[1]), cap)
            high = torch.maximum(high, low)
            vx = torch.where(mask_straight, low + torch.rand_like(vx) * (high - low), vx)

        # turn in place: +/- [0.1, pi] rad heading offset (M20's full yaw range)
        if mask_turn.any():
            mag = cfg.turn_heading[0] + torch.rand_like(vx) * (cfg.turn_heading[1] - cfg.turn_heading[0])
            delta = torch.where(mask_turn, side * mag, delta)

        # precision: vx in {0, 0.5, 1, 2} clipped to cap, +/- [0.1, 0.3] rad heading offset
        if mask_precision.any():
            choices = torch.tensor(cfg.precision_vx, dtype=torch.float, device=self.device)
            allowed = (choices.unsqueeze(0) <= cap.unsqueeze(1)).float()
            weights = allowed / allowed.sum(dim=1, keepdim=True)
            pick = torch.multinomial(weights, 1).squeeze(1)
            vx = torch.where(mask_precision, choices[pick], vx)
            mag = cfg.precision_heading[0] + torch.rand_like(vx) * (
                cfg.precision_heading[1] - cfg.precision_heading[0]
            )
            delta = torch.where(mask_precision, side * mag, delta)

        # pure lateral: vx = 0, vy +/- cap, heading stays at the current heading
        if mask_lateral.any():
            vy = torch.where(mask_lateral, (2.0 * torch.rand_like(vy) - 1.0) * lateral_cap, vy)

        # high speed: 1.5-2.0 m/s; one third straight, one third small heading,
        # one third 0.2-0.5 rad so 2 m/s can be combined with a real turn command.
        if mask_high.any():
            low, high = cfg.high_speed_vx
            vx = torch.where(mask_high, low + torch.rand_like(vx) * (high - low), vx)
            roll = torch.rand_like(vx)
            small = torch.rand_like(vx) * cfg.high_speed_heading
            large = cfg.high_speed_turn_heading[0] + torch.rand_like(vx) * (
                cfg.high_speed_turn_heading[1] - cfg.high_speed_turn_heading[0]
            )
            mag = torch.where(roll < 0.5, small, large)
            no_turn = roll < 1.0 / 3.0
            delta = torch.where(mask_high & ~no_turn, side * mag, delta)

        # combined: vx in [0.2, min(2.0, cap)], vy +/- cap (zero at high vx), heading +/- [0.1, 0.5]
        if mask_combined.any():
            low = torch.full_like(vx, cfg.combined_vx[0])
            high = torch.minimum(torch.full_like(vx, cfg.combined_vx[1]), cap)
            high = torch.maximum(high, low)
            vx = torch.where(mask_combined, low + torch.rand_like(vx) * (high - low), vx)
            combined_vy = (2.0 * torch.rand_like(vy) - 1.0) * lateral_cap
            combined_vy = torch.where(vx >= cfg.high_speed_vy_cutoff, torch.zeros_like(combined_vy), combined_vy)
            vy = torch.where(mask_combined, combined_vy, vy)
            mag = cfg.combined_heading[0] + torch.rand_like(vx) * (
                cfg.combined_heading[1] - cfg.combined_heading[0]
            )
            delta = torch.where(mask_combined, side * mag, delta)

        # Stop keeps the current heading (heading target offset 0) and is zeroed every step.
        delta = torch.where(mask_stop, torch.zeros_like(delta), delta)
        self.is_standing_env[ids] = mask_stop

        self.vel_command_b[ids, 0] = vx
        self.vel_command_b[ids, 1] = vy

        heading = self.robot.data.heading_w[ids]
        self.heading_target[ids] = wrap_to_pi(heading + delta)

    def _update_command(self):
        if self.cfg.heading_command:
            heading_error = wrap_to_pi(self.heading_target - self.robot.data.heading_w)
            self.vel_command_b[:, 2] = torch.clamp(
                self.cfg.heading_control_stiffness * heading_error, min=-1.0, max=1.0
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

    rel_stop: float = 0.10
    rel_straight: float = 0.15
    rel_turn: float = 0.20
    rel_precision: float = 0.15
    rel_lateral: float = 0.10
    rel_high_speed: float = 0.15
    rel_combined: float = 0.15

    straight_vx: tuple[float, float] = (0.5, 2.0)
    # M20 samples the full heading range for its pure-yaw bucket; large errors also
    # exercise the saturated wz=+/-1 region instead of only small corrections.
    turn_heading: tuple[float, float] = (0.1, math.pi)
    precision_heading: tuple[float, float] = (0.1, 0.3)
    precision_vx: tuple[float, ...] = (0.0, 0.5, 1.0, 2.0)
    high_speed_vx: tuple[float, float] = (1.5, 2.0)
    high_speed_heading: float = 0.1
    high_speed_turn_heading: tuple[float, float] = (0.2, 0.5)
    combined_vx: tuple[float, float] = (0.2, 2.0)
    combined_heading: tuple[float, float] = (0.1, 0.5)

    # Lateral speed cap by terrain category (flat, stairs, rough).  Kept below the forward
    # cap: a wheeled robot has much less lateral authority, especially on steps.
    lateral_speed_cap: tuple[float, float, float] = (0.4, 0.2, 0.3)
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
