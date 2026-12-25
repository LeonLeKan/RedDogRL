# Copyright (c) 2026, redDog RL contributors.
# SPDX-License-Identifier: BSD-3-Clause

"""MDP terms for the K204 redDog environment.

Every term below is the implementation of ``docs/design.md`` sections 2 and 4.  Terms that
originate from rl_training's wheeled M20 are marked in the docstring; the reward formulas are
ported, the weights and the redDog adaptations are the ones written in the design document.
"""

from __future__ import annotations

import math

import torch

from amp import motion_targets
from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import ActionTerm, ActionTermCfg, ManagerTermBase
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor, RayCaster
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply_inverse

from config.red_dog_cfg import (
    ACTION_CLIP,
    ACTION_SCALE,
    COMMAND_SCALE,
    DEFAULT_WHEEL_XY,
    DOF_VEL_SCALE,
    JOINT_NAMES,
    LEG_JOINT_NAMES,
    OBS_FRAME_DIM,
    OBS_HISTORY,
    OMEGA_SCALE,
    PHASE_CYCLE_TIME,
    WHEEL_BODY_NAMES,
    WHEEL_RADIUS,
    WHEELBASE,
)

from .stair_course import get_stair_course

# ------------------------------------------------------------------------------------------------
# Gait curriculum scalar (design.md section 4.7)
# ------------------------------------------------------------------------------------------------

FLAT = 0
STAIRS = 1
gait_level: float = 0.0
"""Global gait curriculum scalar in [0, 1]; flat terrain keeps it at 0."""


def update_gait_level_from_terrain_mean(terrain_level_mean: float | torch.Tensor) -> float:
    """M20 mapping: 0 -> 0, (0, 3) -> exp(mean - 3), >= 3 -> 1."""
    global gait_level
    mean = float(torch.as_tensor(terrain_level_mean, dtype=torch.float32).mean())
    if mean <= 0.0:
        gait_level = 0.0
    elif mean < 3.0:
        gait_level = math.exp(mean - 3.0)
    else:
        gait_level = 1.0
    return gait_level


def gait_level_tensor(env) -> torch.Tensor:
    """Per-env gait level: flat tiles stay at 0, stairs/rough use the global terrain mean.

    M20 avoids this by training flat and rough as separate tasks.  We put flat tiles into the
    rough terrain mix for a single policy, so the global gait level would otherwise switch on
    rotation/air-time rewards on flat tiles as well.
    """
    level = torch.full((env.num_envs,), gait_level, device=env.device)
    category = getattr(env, "reddog_terrain_category", None)
    if category is None:
        return level
    return torch.where(category == 0, torch.zeros_like(level), level)  # 0 == FLAT


# ------------------------------------------------------------------------------------------------
# K204 action term (16 targets, per-leg order)
# ------------------------------------------------------------------------------------------------


class K204Action(ActionTerm):
    """Applies the K204 16-D action: 12 leg position targets + 4 wheel velocity targets."""

    cfg: K204ActionCfg

    def __init__(self, cfg: K204ActionCfg, env):
        super().__init__(cfg, env)
        joint_ids, joint_names = self._asset.find_joints(cfg.joint_names, preserve_order=True)
        self._joint_ids = joint_ids
        self._joint_names = joint_names
        self._leg_cols = [i for i, name in enumerate(joint_names) if not name.endswith("_wheel_joint")]
        self._wheel_cols = [i for i, name in enumerate(joint_names) if name.endswith("_wheel_joint")]
        self._leg_ids = [joint_ids[i] for i in self._leg_cols]
        self._wheel_ids = [joint_ids[i] for i in self._wheel_cols]

        default = self._asset.data.default_joint_pos.torch[:, joint_ids]
        self._scale = torch.tensor(cfg.scale, dtype=torch.float, device=self.device)
        # The wheel target is action * scale; the four wheel slots have no default offset.
        self._offset = default.clone()
        self._offset[:, self._wheel_cols] = 0.0

        self._raw_actions = torch.zeros(self.num_envs, len(joint_ids), device=self.device)
        self._processed_actions = self._offset.clone()

    @property
    def action_dim(self) -> int:
        return len(self._joint_ids)

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._processed_actions

    def process_actions(self, actions: torch.Tensor):
        clipped = torch.clamp(actions, -self.cfg.clip, self.cfg.clip)
        self._raw_actions[:] = clipped
        self._processed_actions[:] = clipped * self._scale + self._offset

    def apply_actions(self):
        self._asset.actuators.target_command.set_position_index(
            value=self._processed_actions[:, self._leg_cols], joint_ids=self._leg_ids
        )
        self._asset.actuators.target_command.set_velocity_index(
            value=self._processed_actions[:, self._wheel_cols], joint_ids=self._wheel_ids
        )

    def reset(self, env_ids=None):
        if env_ids is None:
            env_ids = slice(None)
        # K204 OnEnter: last_action is zeroed and the default pose is commanded on the first step.
        self._raw_actions[env_ids] = 0.0
        self._processed_actions[env_ids] = self._offset[env_ids]
        # Write the default pose into the PD target right away.  The actuator delay replays the
        # oldest command since reset while its buffer fills; without this that command is the
        # articulation's zero target (straight legs), which lifts the body after every reset.
        self.apply_actions()


@configclass
class K204ActionCfg(ActionTermCfg):
    class_type: type = K204Action
    joint_names: list[str] = JOINT_NAMES
    scale: list[float] = ACTION_SCALE
    clip: float = ACTION_CLIP


# ------------------------------------------------------------------------------------------------
# Observations
# ------------------------------------------------------------------------------------------------


def _k204_cache(env) -> dict:
    cache = getattr(env, "_reddog_k204_cache", None)
    if cache is None:
        asset: Articulation = env.scene["robot"]
        joint_ids, joint_names = asset.find_joints(JOINT_NAMES, preserve_order=True)
        cache = {
            "joint_ids": joint_ids,
            "wheel_cols": [i for i, name in enumerate(joint_names) if name.endswith("_wheel_joint")],
            "history": torch.zeros(env.num_envs, OBS_HISTORY, OBS_FRAME_DIM, device=env.device),
            "last_step": torch.full((env.num_envs,), -1, dtype=torch.long, device=env.device),
        }
        env._reddog_k204_cache = cache
    return cache


def k204_obs(
    env,
    action_name: str = "k204",
    command_name: str = "base_velocity",
    noise: dict | None = None,
) -> torch.Tensor:
    """The 59-D K204 frame, repeated/rolled into a newest-first 354-D history.

    ``noise`` holds uniform +-scale noise for the measured channels (``omega``, ``gravity``,
    ``joint_pos``, ``joint_vel``, raw units).  It is applied here, before the frame enters the
    history, because the deployed history also stores noisy measurements; ObsGroup corruption
    would only perturb the already-stacked tensor.
    """
    cache = _k204_cache(env)
    asset: Articulation = env.scene["robot"]

    command = env.command_manager.get_command(command_name) * torch.tensor(
        COMMAND_SCALE, device=env.device
    )
    phase = ((env.episode_length_buf.float() * env.step_dt) % PHASE_CYCLE_TIME) / PHASE_CYCLE_TIME
    phase_obs = torch.cat([torch.sin(2 * math.pi * phase).unsqueeze(1), torch.cos(2 * math.pi * phase).unsqueeze(1)], dim=1)
    omega = asset.data.root_ang_vel_b.torch
    gravity = asset.data.projected_gravity_b.torch

    joint_ids = cache["joint_ids"]
    joint_pos = asset.data.joint_pos.torch[:, joint_ids] - asset.data.default_joint_pos.torch[:, joint_ids]
    joint_vel = asset.data.joint_vel.torch[:, joint_ids]
    if noise:
        def jitter(value, scale):
            return value + (torch.rand_like(value) * 2.0 - 1.0) * scale

        omega = jitter(omega, noise["omega"])
        gravity = jitter(gravity, noise["gravity"])
        joint_pos = jitter(joint_pos, noise["joint_pos"])
        joint_vel = jitter(joint_vel, noise["joint_vel"])
    omega = omega * OMEGA_SCALE
    joint_pos[:, cache["wheel_cols"]] = 0.0
    joint_vel = joint_vel * DOF_VEL_SCALE
    last_action = env.action_manager.get_term(action_name).raw_actions

    frame = torch.cat([command, phase_obs, omega, gravity, joint_pos, joint_vel, last_action], dim=1)
    frame = torch.clamp(frame, -100.0, 100.0)

    history = cache["history"]
    step = env.episode_length_buf
    reset_mask = step == 0
    changed = step != cache["last_step"]
    history[reset_mask] = frame[reset_mask].unsqueeze(1)
    append_mask = changed & ~reset_mask
    if append_mask.any():
        history[append_mask] = torch.cat([frame[append_mask].unsqueeze(1), history[append_mask][:, :-1]], dim=1)
    cache["last_step"] = step.clone()
    return history.reshape(env.num_envs, -1)


def k204_critic_obs(
    env,
    command_name: str = "base_velocity",
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("height_scanner"),
    action_name: str = "k204",
) -> torch.Tensor:
    """243-D asymmetric critic observation."""
    asset: Articulation = env.scene["robot"]
    cache = _k204_cache(env)
    joint_ids = cache["joint_ids"]
    leg_cols = [i for i in range(len(joint_ids)) if i not in cache["wheel_cols"]]

    command = env.command_manager.get_command(command_name)
    joint_pos = (
        asset.data.joint_pos.torch[:, joint_ids][:, leg_cols]
        - asset.data.default_joint_pos.torch[:, joint_ids][:, leg_cols]
    )
    joint_vel = asset.data.joint_vel.torch[:, joint_ids]
    last_action = env.action_manager.get_term(action_name).raw_actions
    base_lin_vel = asset.data.root_lin_vel_b.torch

    sensor: RayCaster = env.scene.sensors[sensor_cfg.name]
    scan = sensor.data.pos_w.torch[:, 2].unsqueeze(1) - sensor.data.ray_hits_w.torch[..., 2] - 0.5

    return torch.cat(
        [
            asset.data.root_ang_vel_b.torch,
            asset.data.projected_gravity_b.torch,
            command,
            joint_pos,
            joint_vel,
            last_action,
            base_lin_vel,
            scan,
        ],
        dim=1,
    )


# ------------------------------------------------------------------------------------------------
# Reward helpers
# ------------------------------------------------------------------------------------------------


def _terrain_category(env) -> torch.Tensor:
    return env.reddog_terrain_category


def _small_scan_height(env, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    sensor: RayCaster = env.scene.sensors[sensor_cfg.name]
    hits = sensor.data.ray_hits_w.torch[..., 2] - env.scene.env_origins[:, 2:3]
    valid = torch.isfinite(hits)
    safe = torch.where(valid, hits, torch.zeros_like(hits))
    count = valid.sum(dim=1).clamp(min=1)
    return safe.sum(dim=1) / count


def _joint_pos_penalty(
    env,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    stand_still_scale: float = 5.0,
    velocity_threshold: float = 0.5,
    command_threshold: float = 0.1,
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    cmd = torch.linalg.norm(env.command_manager.get_command(command_name)[:, :2], dim=1)
    body_vel = torch.linalg.norm(asset.data.root_lin_vel_b.torch[:, :2], dim=1)
    deviation = torch.linalg.norm(
        asset.data.joint_pos.torch[:, asset_cfg.joint_ids]
        - asset.data.default_joint_pos.torch[:, asset_cfg.joint_ids],
        dim=1,
    )
    return torch.where(torch.logical_or(cmd > command_threshold, body_vel > velocity_threshold), deviation, stand_still_scale * deviation)


def track_lin_vel_xy_exp(env, std: float, command_name: str, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    asset: Articulation = env.scene[asset_cfg.name]
    error = torch.sum(
        torch.square(env.command_manager.get_command(command_name)[:, :2] - asset.data.root_lin_vel_b.torch[:, :2]),
        dim=1,
    )
    return torch.exp(-error / std**2)


def _yaw_target(term, command: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Use the filtered rate during a turn, then the latched heading correction."""
    active_rate = getattr(term, "filtered_yaw_rate", torch.zeros_like(command[:, 2]))
    rate_active = getattr(term, "yaw_rate_timer", torch.zeros_like(command[:, 2])) > 0.0
    return torch.where(rate_active, active_rate, command[:, 2]), rate_active


def track_ang_vel_z_exp(
    env,
    command_name: str,
    std: float = 0.3,
    active_std: float = 0.15,
    zero_std: float = 0.1,
    zero_threshold: float = 0.05,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    """Track the active K204 yaw-rate input, then settle the heading target.

    During the filtered yaw-rate hold, the direct rate target gives the policy a clear
    gradient for producing real body yaw. Once the input expires, use the deployment
    heading-error command so the robot can settle its heading.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    term = env.command_manager.get_term(command_name)
    yaw_command, rate_active = _yaw_target(term, command)
    error = torch.square(yaw_command - asset.data.root_ang_vel_b.torch[:, 2])
    # Keep stop/straight strict, but let a pure-lateral command yaw a little while it
    # tries to generate sideways motion instead of being forced to hold heading.
    lateral = torch.abs(command[:, 1]) > 0.1
    strict = (torch.abs(yaw_command) < zero_threshold) & ~lateral
    std_t = torch.where(rate_active, active_std, torch.where(strict, zero_std, std))
    return torch.exp(-error / std_t**2)


def command_gait_level(
    env,
    command_name: str,
    lin_threshold: float = 0.5,
    yaw_threshold: float = 0.1,
    side_threshold: float = 0.1,
) -> torch.Tensor:
    """Enable the existing lift gait only for commands that need it.

    Flat walking keeps the M20 gait curriculum disabled. Pure turning and lateral
    commands keep a half-strength lift gait on flat terrain and increase with the
    terrain curriculum, while stairs and rough terrain retain the curriculum value.
    """
    level = gait_level_tensor(env)
    command = env.command_manager.get_command(command_name)
    turn = (torch.linalg.norm(command[:, :2], dim=1) < lin_threshold) & (
        torch.abs(command[:, 2]) > yaw_threshold
    )
    side = (torch.abs(command[:, 1]) > side_threshold) & (
        torch.linalg.norm(torch.stack((command[:, 0], command[:, 2]), dim=1), dim=1) < lin_threshold
    )
    terrain_lift = (_terrain_category(env) != FLAT) & (torch.abs(command[:, 0]) > side_threshold)
    # Keep turning/lateral lift available on flat terrain, but let the terrain curriculum
    # strengthen it instead of switching the full gait reward on at the first turn sample.
    lift_command = turn | side | terrain_lift
    lift_level = 0.5 + 0.5 * level
    return torch.where(lift_command, torch.maximum(level, lift_level), level)


class SupportedStairProgress(ManagerTermBase):
    """Reward a wheel only after it lands on a higher stair tread."""

    def __init__(self, cfg: RewTerm, env):
        super().__init__(cfg, env)
        self.course = get_stair_course(env, cfg.params["sensor_cfg"], cfg.params["asset_cfg"])

    def reset(self, env_ids=None):
        self.course.reset(env_ids)

    def __call__(self, env, command_name, sensor_cfg, asset_cfg):
        self.course.update()
        return self.course.progress_reward


class StairRearLift(ManagerTermBase):
    """Dense shaping for a rear wheel rising onto the outer ring once the front pair is up."""

    def __init__(self, cfg: RewTerm, env):
        super().__init__(cfg, env)
        self.course = get_stair_course(env, cfg.params["sensor_cfg"], cfg.params["asset_cfg"])

    def __call__(self, env, command_name, sensor_cfg, asset_cfg):
        self.course.update()
        return self.course.rear_lift


class StairStall(ManagerTermBase):
    """Penalize holding a stair without making progress along the command."""

    def __init__(self, cfg: RewTerm, env):
        super().__init__(cfg, env)
        self.course = get_stair_course(env, cfg.params["sensor_cfg"], cfg.params["asset_cfg"])

    def __call__(self, env, command_name, sensor_cfg, asset_cfg):
        self.course.update()
        return self.course.stall_penalty()


class WheelContactLoss(ManagerTermBase):
    """Penalize unnecessary airborne wheels while a stair command is active."""

    def __init__(self, cfg: RewTerm, env):
        super().__init__(cfg, env)
        self.course = get_stair_course(env, cfg.params["sensor_cfg"], cfg.params["asset_cfg"])

    def __call__(self, env, command_name, sensor_cfg, asset_cfg):
        self.course.update()
        return self.course.contact_loss


class StairPitchPosture(ManagerTermBase):
    """Encourage the body to pitch with the front/rear wheel height difference.

    The target comes from the actual wheel steps, not from the command direction, so it
    also works when the robot backs onto a flight.  Lateral/turn commands do not get a
    pitch target.
    """

    def __init__(self, cfg: RewTerm, env):
        super().__init__(cfg, env)
        self.course = get_stair_course(env, cfg.params["sensor_cfg"], cfg.params["asset_cfg"])

    def __call__(self, env, command_name, sensor_cfg, asset_cfg, std: float = 0.15):
        self.course.update()
        command = env.command_manager.get_command(command_name)
        # height_steps is direction-adjusted; multiply back to get physical height.
        steps = self.course.height_steps * self.course.direction.unsqueeze(1)
        front = steps[:, :2].mean(dim=1)
        rear = steps[:, 2:].mean(dim=1)
        target = torch.clamp(
            torch.atan((front - rear) * self.course.step_height / WHEELBASE),
            min=-0.60,
            max=0.60,
        )
        pitch = torch.asin(
            torch.clamp(-env.scene[asset_cfg.name].data.projected_gravity_b.torch[:, 0], min=-1.0, max=1.0)
        )
        gate = (
            self.course.is_stair
            & (torch.abs(command[:, 0]) > 0.2)
            & (torch.abs(command[:, 1]) < 0.1)
            & (torch.abs(command[:, 2]) < 0.1)
            & (self.course.relief > 0.05)
        )
        return torch.exp(-torch.square((pitch - target) / std)) * gate.float()


def lin_vel_z_l2(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    asset: RigidObject = env.scene[asset_cfg.name]
    return torch.square(asset.data.root_lin_vel_b.torch[:, 2])


def ang_vel_xy_l2(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    asset: RigidObject = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.root_ang_vel_b.torch[:, :2]), dim=1)


def terrain_orientation_l2(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    stair_pitch_deadband: float = 0.40,
    stair_pitch_scale: float = 0.25,
):
    """Keep the body level on flat ground, but let it pitch on stairs.

    Roll is still penalized on stairs; only pitch is released inside the deadband so the
    body can follow a 5-20 cm riser without fighting a -30 leveling term.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    gravity = asset.data.projected_gravity_b.torch
    pitch = torch.asin(torch.clamp(-gravity[:, 0], min=-1.0, max=1.0))
    roll = torch.asin(torch.clamp(-gravity[:, 1], min=-1.0, max=1.0))
    flat = torch.square(pitch) + torch.square(roll)
    pitch_error = torch.clamp(torch.abs(pitch) - stair_pitch_deadband, min=0.0)
    stair = torch.square(roll) + stair_pitch_scale * torch.square(pitch_error)
    return torch.where(_terrain_category(env) == STAIRS, stair, flat)


def flat_straight_stance(
    env,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    deadband: float = 0.03,
    scale: float = 0.05,
    speed_threshold: float = 0.5,
    lateral_threshold: float = 0.1,
    yaw_threshold: float = 0.1,
):
    """Penalize wheel centers moving away from the nominal stance in flat straight running.

    This covers both a front/rear axle that shifts sideways and a wheelbase that shrinks:
    it compares the actual wheel centers in the body frame with the K204 default-pose
    centers, with a deadband so normal leg compliance is free.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    gate = (
        (_terrain_category(env) == FLAT)
        & (torch.abs(command[:, 0]) > speed_threshold)
        & (torch.abs(command[:, 1]) < lateral_threshold)
        & (torch.abs(command[:, 2]) < yaw_threshold)
    )

    relative = asset.data.body_pos_w.torch[:, asset_cfg.body_ids, :] - asset.data.root_pos_w.torch[:, None, :]
    quat = asset.data.root_quat_w.torch[:, None, :].expand(-1, len(asset_cfg.body_ids), -1)
    wheel_b = quat_apply_inverse(quat, relative)

    nominal = getattr(env, "_reddog_nominal_wheel_xy", None)
    if nominal is None:
        nominal = torch.tensor(DEFAULT_WHEEL_XY, dtype=wheel_b.dtype, device=wheel_b.device)
        env._reddog_nominal_wheel_xy = nominal
    error = wheel_b[:, :, :2] - nominal
    excess = torch.clamp(torch.abs(error) - deadband, min=0.0)
    penalty = torch.sum(torch.square(excess / scale), dim=(1, 2))
    return penalty * gate.float()


def base_height_l2(
    env,
    target_height: float,
    deadband: float = 0.04,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    sensor_cfg: SceneEntityCfg | None = SceneEntityCfg("height_scanner_base"),
):
    """Height error with a deadband; on steps the target is terrain-relative."""
    asset: RigidObject = env.scene[asset_cfg.name]
    if sensor_cfg is not None:
        terrain_height = _small_scan_height(env, sensor_cfg)
    else:
        terrain_height = torch.zeros(env.num_envs, device=env.device)
    height = asset.data.root_pos_w.torch[:, 2] - env.scene.env_origins[:, 2] - terrain_height
    error = torch.clamp(torch.abs(height - target_height) - deadband, min=0.0)
    return torch.square(error)


def joint_torques_l2(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    asset: Articulation = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.applied_torque.torch[:, asset_cfg.joint_ids]), dim=1)


def joint_acc_l2(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    asset: Articulation = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.joint_acc.torch[:, asset_cfg.joint_ids]), dim=1)


def action_rate_l2(env):
    return torch.sum(torch.square(env.action_manager.action - env.action_manager.prev_action), dim=1)


def action_smooth_l2(env):
    cache_name = "_reddog_prev_prev_action"
    if not hasattr(env, cache_name):
        setattr(env, cache_name, torch.zeros_like(env.action_manager.action))
    prev_prev = getattr(env, cache_name)
    diff = torch.square(env.action_manager.action + prev_prev - 2.0 * env.action_manager.prev_action)
    diff = diff * (env.action_manager.prev_action != 0) * (prev_prev != 0)
    setattr(env, cache_name, env.action_manager.prev_action.clone())
    return torch.sum(diff, dim=1)


def stand_still(env, command_name: str, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    asset: Articulation = env.scene[asset_cfg.name]
    deviation = torch.sum(
        torch.abs(
            asset.data.joint_pos.torch[:, asset_cfg.joint_ids]
            - asset.data.default_joint_pos.torch[:, asset_cfg.joint_ids]
        ),
        dim=1,
    )
    command = env.command_manager.get_command(command_name)
    return deviation * (torch.linalg.norm(command, dim=1) < 0.1)


def hipx_joint_pos_penalty(env, asset_cfg: SceneEntityCfg):
    asset: Articulation = env.scene[asset_cfg.name]
    return torch.sum(
        torch.abs(
            asset.data.joint_pos.torch[:, asset_cfg.joint_ids]
            - asset.data.default_joint_pos.torch[:, asset_cfg.joint_ids]
        ),
        dim=1,
    )


def joint_pos_penalty_except_turn_side_cmd(
    env,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    stand_still_scale: float = 5.0,
    velocity_threshold: float = 0.5,
    command_threshold: float = 0.1,
    ang_cmd_threshold: float = 0.1,
    y_cmd_threshold: float = 0.1,
    xy_norm_max: float = 0.1,
    xz_norm_max: float = 0.1,
    sensor_cfg: SceneEntityCfg | None = SceneEntityCfg("height_scanner_base"),
    terrain_height_threshold: float = 0.06,
    high_terrain_penalty_scale: float = 0.1,
    low_speed_lin_threshold: float = 0.2,
    low_speed_ang_threshold: float = 0.1,
):
    """M20 term: disable for pure turn / pure lateral; reduce on high terrain only while moving."""
    reward = _joint_pos_penalty(
        env,
        command_name,
        asset_cfg,
        stand_still_scale,
        velocity_threshold,
        command_threshold,
    )
    command = env.command_manager.get_command(command_name)
    gate_turn = (torch.abs(command[:, 2]) > ang_cmd_threshold) & (
        torch.linalg.norm(command[:, :2], dim=1) < xy_norm_max
    )
    gate_side = (torch.abs(command[:, 1]) > y_cmd_threshold) & (
        torch.linalg.norm(torch.stack((command[:, 0], command[:, 2]), dim=1), dim=1) < xz_norm_max
    )
    reward = reward * (~(gate_turn | gate_side)).float()

    if sensor_cfg is not None:
        high = _small_scan_height(env, sensor_cfg) > terrain_height_threshold
        # Keep the full posture penalty when parked/low-speed on a step; the 0.1 scale is only
        # meant to free the legs while walking or turning on high terrain.
        low_speed = (torch.linalg.norm(command[:, :2], dim=1) < low_speed_lin_threshold) & (
            torch.abs(command[:, 2]) < low_speed_ang_threshold
        )
        scale = torch.where(
            high & ~low_speed,
            torch.full_like(reward, high_terrain_penalty_scale),
            torch.ones_like(reward),
        )
        reward = reward * scale
    return reward


def feet_air_time_ang_z_cmd_M20(
    env,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    threshold: float,
    cmd_threshold: float = 0.1,
    foot_height_threshold: float = 0.05,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    asset: Articulation = env.scene[asset_cfg.name]

    first_contact = contact_sensor.compute_first_contact(env.step_dt).torch[:, sensor_cfg.body_ids]
    last_air_time = contact_sensor.data.last_air_time.torch[:, sensor_cfg.body_ids]
    in_contact = contact_sensor.data.current_contact_time.torch[:, sensor_cfg.body_ids] > 0.0

    foot_height = asset.data.body_pos_w.torch[:, asset_cfg.body_ids, 2] - env.scene.env_origins[:, 2].unsqueeze(1)
    state_name = "_reddog_air_time_state"
    state = getattr(env, state_name, None)
    if state is None or state["ground_height"].shape != foot_height.shape:
        state = {"ground_height": foot_height.clone(), "max_air_height": foot_height.clone()}
        setattr(env, state_name, state)

    ground_height = state["ground_height"]
    max_air_height = torch.where(in_contact, state["max_air_height"], torch.maximum(state["max_air_height"], foot_height))
    cleared_ground = (max_air_height - ground_height) > foot_height_threshold
    reward = torch.sum((last_air_time - threshold) * first_contact * cleared_ground, dim=1)

    state["ground_height"] = torch.where(in_contact, foot_height, ground_height)
    state["max_air_height"] = torch.where(in_contact, foot_height, max_air_height)

    command = env.command_manager.get_command(command_name)
    # Flat turning/lateral still uses the original lift gait.  Stairs use the landed
    # stair-progress reward instead, so air-time must not compete with it.
    lift_cmd = (
        (torch.abs(command[:, 2]) > cmd_threshold)
        | (torch.abs(command[:, 1]) > cmd_threshold)
    ) & (_terrain_category(env) == FLAT)
    reward *= lift_cmd
    return reward * command_gait_level(env, command_name)


def rotation_gait_status(
    env,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg,
    target_height: float = 0.05,
    lin_vel_threshold: float = 0.5,
    ang_vel_threshold: float = 0.05,
):
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    asset: Articulation = env.scene[asset_cfg.name]

    command = env.command_manager.get_command(command_name)
    gate = (torch.linalg.norm(command[:, :2], dim=1) < lin_vel_threshold) & (
        torch.abs(command[:, 2]) > ang_vel_threshold
    ) & (_terrain_category(env) == FLAT)

    contact = contact_sensor.data.current_contact_time.torch[:, sensor_cfg.body_ids] > 0.0
    height = asset.data.body_pos_w.torch[:, asset_cfg.body_ids, 2]
    # Sensor/asset order is fl, fr, hl, hr; groups are fl+hr and fr+hl.
    group_a_contact = contact[:, [0, 3]]
    group_b_contact = contact[:, [1, 2]]
    mean_z_a = height[:, [0, 3]].mean(dim=1)
    mean_z_b = height[:, [1, 2]].mean(dim=1)

    pattern_a = group_a_contact.all(dim=1).float() * (mean_z_b - mean_z_a > target_height).float()
    pattern_b = group_b_contact.all(dim=1).float() * (mean_z_a - mean_z_b > target_height).float()
    reward = torch.maximum(pattern_a, pattern_b) * gate.float()
    return reward * command_gait_level(env, command_name)


class RotationGaitSymmetry(ManagerTermBase):
    """M20 term: reward a 50/50 contact duty cycle for both diagonal wheel pairs."""

    def __init__(self, cfg: RewTerm, env):
        super().__init__(cfg, env)
        self.contact_sensor: ContactSensor = env.scene.sensors[cfg.params["sensor_cfg"].name]
        self.all_ids = list(cfg.params["sensor_cfg"].body_ids)
        self.buffer_size = int(5.0 / env.step_dt)
        self.contact_buffer = torch.zeros(env.num_envs, len(self.all_ids), self.buffer_size, device=env.device)
        self.buffer_count = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.buffer_idx = 0

    def reset(self, env_ids: torch.Tensor | slice | None = None):
        if env_ids is None:
            env_ids = slice(None)
        self.contact_buffer[env_ids] = 0.0
        self.buffer_count[env_ids] = 0

    def __call__(
        self,
        env,
        command_name: str,
        sensor_cfg: SceneEntityCfg,
        target_duty: float,
        std: float,
        lin_vel_threshold: float,
        ang_vel_threshold: float,
    ):
        in_contact = (
            self.contact_sensor.data.current_contact_time.torch[:, self.all_ids] > 0.0
        ).float()
        self.contact_buffer[:, :, self.buffer_idx] = in_contact
        # A reset clears only selected environments. Track their valid history separately so
        # a newly reset environment does not inherit a full-window symmetry reward.
        self.buffer_count += 1
        self.buffer_count.clamp_(max=self.buffer_size)
        self.buffer_idx = (self.buffer_idx + 1) % self.buffer_size

        command = env.command_manager.get_command(command_name)
        gate = (torch.linalg.norm(command[:, :2], dim=1) < lin_vel_threshold) & (
            torch.abs(command[:, 2]) > ang_vel_threshold
        ) & (_terrain_category(env) == FLAT)
        duty_a = self.contact_buffer[:, [0, 3], :].mean(dim=(1, 2))
        duty_b = self.contact_buffer[:, [1, 2], :].mean(dim=(1, 2))
        reward = torch.exp(-torch.square(duty_a - target_duty) / std**2) * torch.exp(
            -torch.square(duty_b - target_duty) / std**2
        )
        warmup = self.buffer_count.float() / self.buffer_size
        reward = reward * warmup
        return reward * gate.float() * command_gait_level(env, command_name)


def _feet_slide(env, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contacts = (
        contact_sensor.data.net_forces_w_history.torch[:, :, sensor_cfg.body_ids, :].norm(dim=-1).max(dim=1)[0] > 1.0
    )
    asset: Articulation = env.scene[asset_cfg.name]
    foot_vel = asset.data.body_lin_vel_w.torch[:, asset_cfg.body_ids, :] - asset.data.root_lin_vel_w.torch[:, None, :]
    foot_vel_b = quat_apply_inverse(
        asset.data.root_quat_w.torch[:, None, :].expand(-1, len(asset_cfg.body_ids), -1),
        foot_vel,
    )
    lateral_speed = torch.sqrt(torch.sum(torch.square(foot_vel_b[:, :, :2]), dim=2))
    return torch.sum(lateral_speed * contacts, dim=1)


def feet_slide_ang_z_cmd(
    env,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    cmd_lin_threshold: float = 0.1,
    cmd_ang_threshold: float = 0.1,
):
    reward = _feet_slide(env, sensor_cfg, asset_cfg)
    command = env.command_manager.get_command(command_name)
    gate = (torch.linalg.norm(command[:, :2], dim=1) < cmd_lin_threshold) & (
        torch.abs(command[:, 2]) > cmd_ang_threshold
    )
    return reward * gate.float() * command_gait_level(env, command_name)


def contact_forces(env, threshold: float, sensor_cfg: SceneEntityCfg):
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    forces = contact_sensor.data.net_forces_w_history.torch[:, :, sensor_cfg.body_ids, :]
    peak = forces.norm(dim=-1).max(dim=1)[0]
    return torch.sum(torch.clamp(peak - threshold, min=0.0), dim=1)


def undesired_contacts(env, threshold: float, sensor_cfg: SceneEntityCfg):
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    forces = contact_sensor.data.net_forces_w_history.torch[:, :, sensor_cfg.body_ids, :]
    is_contact = forces.norm(dim=-1).max(dim=1)[0] > threshold
    return torch.sum(is_contact, dim=1).float()


def bad_orientation_penalty(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    asset: RigidObject = env.scene[asset_cfg.name]
    gravity = asset.data.projected_gravity_b.torch
    bad = (gravity[:, 2] > 0.0) | (gravity[:, :2].abs() > 0.7).any(dim=-1)
    return bad.float()


def wheel_contact(
    env,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    yaw_threshold: float = 0.1,
    side_threshold: float = 0.1,
):
    """Reward wheel support on flat terrain while leaving room for stair clearance."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    in_contact = contact_sensor.data.current_contact_time.torch[:, sensor_cfg.body_ids] > 0.0
    command = env.command_manager.get_command(command_name)
    lift_command = (
        (torch.abs(command[:, 2]) > yaw_threshold)
        | (torch.abs(command[:, 1]) > side_threshold)
    )
    flat = _terrain_category(env) == FLAT
    return in_contact.float().mean(dim=1) * (~lift_command).float() * flat.float()


def feet_stumble(env, sensor_cfg: SceneEntityCfg):
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    forces = contact_sensor.data.net_forces_w.torch[:, sensor_cfg.body_ids, :]
    forces_z = torch.abs(forces[:, :, 2])
    forces_xy = torch.linalg.norm(forces[:, :, :2], dim=2)
    hit_vertical = torch.any(forces_xy > 5.0 * forces_z, dim=1).float()
    return hit_vertical * (gait_level_tensor(env) > 0.1)


def is_terminated(env) -> torch.Tensor:
    return env.reset_terminated.float()


# ------------------------------------------------------------------------------------------------
# Terminations
# ------------------------------------------------------------------------------------------------


def _debounced(env, name: str, trigger: torch.Tensor, duration: float) -> torch.Tensor:
    buffer = getattr(env, name, None)
    if buffer is None:
        buffer = torch.zeros(env.num_envs, device=env.device)
        setattr(env, name, buffer)
    buffer[env.episode_length_buf == 1] = 0.0
    buffer = torch.where(trigger, buffer + env.step_dt, torch.zeros_like(buffer))
    setattr(env, name, buffer)
    return buffer > duration


def bad_orientation(env, limit_angle: float = 0.7, debounce: float = 0.05, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    asset: RigidObject = env.scene[asset_cfg.name]
    gravity = asset.data.projected_gravity_b.torch
    bad = (gravity[:, 2] > 0.0) | (gravity[:, :2].abs() > limit_angle).any(dim=-1)
    return _debounced(env, "_reddog_bad_orientation_time", bad, debounce)


def low_height(env, threshold: float = 0.18, debounce: float = 0.1, sensor_cfg: SceneEntityCfg = SceneEntityCfg("height_scanner_base")):
    sensor: RayCaster = env.scene.sensors[sensor_cfg.name]
    hits = sensor.data.ray_hits_w.torch[..., 2]
    base_z = sensor.data.pos_w.torch[:, 2]
    fallback = base_z - 0.4755
    safe = torch.where(torch.isfinite(hits), hits, fallback.unsqueeze(1))
    ground_z = safe.median(dim=1).values
    return _debounced(env, "_reddog_low_height_time", (base_z - ground_z) < threshold, debounce)


def base_contact(env, threshold: float = 0.15, sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces")):
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    base_id = getattr(env, "_reddog_base_body_id", None)
    if base_id is None:
        base_id = contact_sensor.find_sensors("base_link")[0][0]
        env._reddog_base_body_id = base_id
    return contact_sensor.data.current_contact_time.torch[:, base_id] > threshold


def terrain_out_of_bounds(
    env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"), distance_buffer: float = 3.0
) -> torch.Tensor:
    terrain_type = env.cfg.scene.terrain.terrain_type
    if terrain_type == "plane":
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    terrain_cfg = env.scene.terrain.cfg.terrain_generator
    width, length = terrain_cfg.size
    map_width = terrain_cfg.num_rows * width + 2 * terrain_cfg.border_width
    map_height = terrain_cfg.num_cols * length + 2 * terrain_cfg.border_width
    asset: RigidObject = env.scene[asset_cfg.name]
    x_out = torch.abs(asset.data.root_pos_w.torch[:, 0]) > 0.5 * map_width - distance_buffer
    y_out = torch.abs(asset.data.root_pos_w.torch[:, 1]) > 0.5 * map_height - distance_buffer
    return torch.logical_or(x_out, y_out)


# ------------------------------------------------------------------------------------------------
# Curriculum
# ------------------------------------------------------------------------------------------------


def terrain_levels_vel(
    env,
    env_ids,
    max_level: int = 9,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Distance curriculum for flat/rough, stair-course promotion for stairs."""
    asset: Articulation = env.scene[asset_cfg.name]
    terrain = env.scene.terrain
    # At env construction the curriculum runs before the first reset places the robot on its
    # terrain tile, so a level update there would compare two different coordinate frames.
    if env.common_step_counter == 0:
        mean_level = terrain.terrain_levels.float().mean()
        update_gait_level_from_terrain_mean(mean_level)
        return mean_level
    command = env.command_manager.get_command("base_velocity")
    distance = torch.linalg.norm(asset.data.root_pos_w.torch[env_ids, :2] - env.scene.env_origins[env_ids, :2], dim=1)
    max_level = min(max_level, terrain.terrain_origins.shape[0] - 1)
    move_up = distance > terrain.cfg.terrain_generator.size[0] / 2
    move_up &= terrain.terrain_levels[env_ids] < max_level
    expected = torch.linalg.norm(command[env_ids, :2], dim=1) * env.max_episode_length_s * 0.5
    move_down = distance < expected
    move_down *= ~move_up

    levels = terrain.terrain_levels[env_ids] + move_up.long() - move_down.long()
    course = getattr(env, "_reddog_stair_course", None)
    if course is not None:
        failed = env.reset_terminated[env_ids] & ~env.reset_time_outs[env_ids]
        stair_levels = course.stair_levels(env_ids, failed)
        if course.stats is not None:
            course.stats.record_episodes(
                env_ids,
                terrain.terrain_levels[env_ids],
                failed,
                env.reset_time_outs[env_ids],
                stair_levels,
                course.command_type()[env_ids],
            )
        levels = torch.where(course.is_stair[env_ids], stair_levels, levels)
    levels = levels.clamp(0, max_level)
    terrain.terrain_levels[env_ids] = levels
    terrain.env_origins[env_ids] = terrain.terrain_origins[levels, terrain.terrain_types[env_ids]]
    mean_level = terrain.terrain_levels.float().mean()
    update_gait_level_from_terrain_mean(mean_level)
    return mean_level


def gait_level_curve(env, env_ids) -> torch.Tensor:
    return torch.tensor(gait_level, device=env.device)


# ------------------------------------------------------------------------------------------------
# Events
# ------------------------------------------------------------------------------------------------


def push_robot(env, env_ids, velocity_range: tuple[float, float] = (0.5, 1.0), asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    asset: Articulation = env.scene[asset_cfg.name]
    velocity = asset.data.root_vel_w.torch[env_ids].clone()
    n = velocity.shape[0]
    magnitude = torch.empty(n, 2, device=env.device).uniform_(*velocity_range)
    sign = torch.where(torch.rand(n, 2, device=env.device) < 0.5, -1.0, 1.0)
    velocity[:, :2] += magnitude * sign
    asset.write_root_velocity_to_sim_index(root_velocity=velocity, env_ids=env_ids)


# ------------------------------------------------------------------------------------------------
# AMP (see amp.py for the feature layout)
# ------------------------------------------------------------------------------------------------


def _amp_cache(env) -> dict:
    cache = getattr(env, "_reddog_amp_cache", None)
    if cache is None:
        asset: Articulation = env.scene["robot"]
        leg_ids, _ = asset.find_joints(LEG_JOINT_NAMES, preserve_order=True)
        wheel_ids, _ = asset.find_bodies(WHEEL_BODY_NAMES, preserve_order=True)
        cache = {"leg_ids": leg_ids, "wheel_ids": wheel_ids}
        env._reddog_amp_cache = cache
    return cache


def amp_obs(env) -> torch.Tensor:
    """The 57-D AMP frame: leg joints, base velocities, gravity and wheel-centre kinematics."""
    cache = _amp_cache(env)
    asset: Articulation = env.scene["robot"]
    root_quat = asset.data.root_quat_w.torch
    root_pos = asset.data.root_pos_w.torch
    lin_vel_b = asset.data.root_lin_vel_b.torch
    ang_vel_b = asset.data.root_ang_vel_b.torch

    wheel_ids = cache["wheel_ids"]
    quat = root_quat[:, None, :].expand(-1, len(wheel_ids), -1)
    wheel_pos_b = quat_apply_inverse(quat, asset.data.body_pos_w.torch[:, wheel_ids] - root_pos[:, None, :])
    wheel_rel_vel_w = asset.data.body_lin_vel_w.torch[:, wheel_ids] - asset.data.root_lin_vel_w.torch[:, None, :]
    # d/dt of the base-frame position (what the dataset stores): R^T (v - v_root) - w x p.
    wheel_vel_b = quat_apply_inverse(quat, wheel_rel_vel_w) - torch.cross(
        ang_vel_b[:, None, :].expand_as(wheel_pos_b), wheel_pos_b, dim=-1
    )

    return torch.cat(
        [
            asset.data.joint_pos.torch[:, cache["leg_ids"]],
            asset.data.joint_vel.torch[:, cache["leg_ids"]],
            lin_vel_b,
            ang_vel_b,
            asset.data.projected_gravity_b.torch,
            wheel_pos_b.reshape(env.num_envs, 12),
            wheel_vel_b.reshape(env.num_envs, 12),
        ],
        dim=1,
    )


def amp_targets(
    env,
    command_name: str = "base_velocity",
    lin_max: float = 0.3,
    side_min: float = 0.05,
    yaw_min: float = 0.1,
) -> torch.Tensor:
    """Snapshot the same targets as velocity tracking before step() advances the command."""
    command = env.command_manager.get_command(command_name)
    yaw, _ = _yaw_target(env.command_manager.get_term(command_name), command)
    return motion_targets(command, yaw, _terrain_category(env) == FLAT, lin_max, side_min, yaw_min)


def amp_gate(
    env,
    command_name: str = "base_velocity",
    lin_max: float = 0.3,
    side_min: float = 0.05,
    yaw_min: float = 0.1,
) -> torch.Tensor:
    """Keep the slip penalty active even when the policy is stalled."""
    return amp_targets(env, command_name, lin_max, side_min, yaw_min).ne(0).any(dim=1)


def wheel_contact_slip(
    env,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg,
    deadband: float = 0.05,
    cap: float = 1.0,
) -> torch.Tensor:
    """Ground speed of the contact point of each loaded wheel, for turn / lateral commands.

    A wheel that is planted (stepping gait) or rolling without slip has zero contact-point
    speed; a wheel dragged sideways while the base shuffles does not.  The contact point is the
    lowest point of the wheel, so the link angular velocity (which includes the spin) enters.
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    loaded = contact_sensor.data.net_forces_w_history.torch[:, :, sensor_cfg.body_ids, :].norm(dim=-1).max(dim=1)[0] > 1.0
    speed = wheel_contact_point_speed(env, asset_cfg)
    slip = torch.clamp(speed - deadband, min=0.0, max=cap)
    return torch.sum(slip * loaded, dim=1) * amp_gate(env, command_name).float()


def wheel_contact_point_speed(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Horizontal speed of the lowest point of each wheel, shape (num_envs, 4)."""
    asset: Articulation = env.scene[asset_cfg.name]
    v = asset.data.body_lin_vel_w.torch[:, asset_cfg.body_ids]
    w = asset.data.body_ang_vel_w.torch[:, asset_cfg.body_ids]
    # w x (0, 0, -r) = (-r * wy, r * wx, 0)
    vx = v[..., 0] - WHEEL_RADIUS * w[..., 1]
    vy = v[..., 1] + WHEEL_RADIUS * w[..., 0]
    return torch.sqrt(vx * vx + vy * vy)
