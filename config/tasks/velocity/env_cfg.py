# Copyright (c) 2026, redDog RL contributors.
# SPDX-License-Identifier: BSD-3-Clause

"""redDog velocity environment: K204 interface, redDog terrain, HIM-59 training signals."""

from __future__ import annotations

import math

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.envs import mdp as base_mdp
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.terrains import (
    HfPyramidSlopedTerrainCfg,
    HfRandomUniformTerrainCfg,
    MeshInvertedPyramidStairsTerrainCfg,
    MeshPlaneTerrainCfg,
    MeshPyramidStairsTerrainCfg,
    MeshRandomGridTerrainCfg,
    TerrainGeneratorCfg,
)
from isaaclab.utils import configclass
from isaaclab_physx.physics import PhysxCfg

from config.red_dog_cfg import (
    ACTION_CLIP,
    ACTION_SCALE,
    HIPX_JOINT_NAMES,
    HIPY_JOINT_NAMES,
    JOINT_NAMES,
    KNEE_JOINT_NAMES,
    LEG_BODY_NAMES,
    LEG_JOINT_NAMES,
    OBS_NOISE,
    RED_DOG_CFG,
    STAND_HEIGHT,
    WHEEL_BODY_NAMES,
    WHEEL_JOINT_NAMES,
)

from . import mdp
from .commands import RedDogVelocityCommandCfg

# ------------------------------------------------------------------------------------------------
# Terrain (design.md section 4.2)
# ------------------------------------------------------------------------------------------------

RED_DOG_TERRAINS_CFG = TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=10,
    num_cols=20,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    curriculum=True,
    sub_terrains={
        "flat": MeshPlaneTerrainCfg(proportion=0.18),
        "stairs_up": MeshInvertedPyramidStairsTerrainCfg(
            proportion=0.21,
            step_height_range=(0.05, 0.20),
            step_width=0.30,
            platform_width=1.5,
            border_width=0.5,
        ),
        "stairs_down": MeshPyramidStairsTerrainCfg(
            proportion=0.21,
            step_height_range=(0.05, 0.20),
            step_width=0.30,
            platform_width=1.5,
            border_width=0.5,
        ),
        "boxes": MeshRandomGridTerrainCfg(
            proportion=0.10,
            grid_width=0.45,
            grid_height_range=(0.05, 0.20),
            platform_width=1.5,
        ),
        "rough": HfRandomUniformTerrainCfg(
            proportion=0.15,
            noise_range=(0.02, 0.10),
            noise_step=0.02,
            border_width=0.25,
        ),
        "slopes": HfPyramidSlopedTerrainCfg(
            proportion=0.10,
            slope_range=(0.0, 0.20),
            platform_width=1.5,
            border_width=0.25,
        ),
    },
)

# ------------------------------------------------------------------------------------------------
# Scene (design.md section 4.1)
# ------------------------------------------------------------------------------------------------


@configclass
class SceneCfg(InteractiveSceneCfg):
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=RED_DOG_TERRAINS_CFG,
        max_init_terrain_level=1,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.35, 0.35, 0.38)),
        debug_vis=False,
    )
    robot = RED_DOG_CFG
    height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/Geometry/base_link",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=(1.6, 1.0)),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
    )
    height_scanner_base = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/Geometry/base_link",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.05, size=(0.1, 0.1)),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
    )
    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*",
        history_length=3,
        track_air_time=True,
        update_period=0.005,
        force_threshold=1.0,
    )
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(intensity=1000.0, color=(0.75, 0.75, 0.75)),
    )


# ------------------------------------------------------------------------------------------------
# MDP configuration
# ------------------------------------------------------------------------------------------------


@configclass
class CommandsCfg:
    base_velocity = RedDogVelocityCommandCfg(
        resampling_time_range=(10.0, 10.0),
        heading_command=True,
        heading_control_stiffness=1.0,
    )


@configclass
class ActionsCfg:
    k204 = mdp.K204ActionCfg(
        asset_name="robot",
        joint_names=JOINT_NAMES,
        scale=ACTION_SCALE,
        clip=ACTION_CLIP,
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        """The 354-D K204 history; the newest 59-D frame is at the head."""

        k204 = ObsTerm(
            func=mdp.k204_obs,
            params={"action_name": "k204", "command_name": "base_velocity", "noise": OBS_NOISE},
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        """243-D asymmetric observations: 53 + true base linear velocity + 187 height points."""

        k204 = ObsTerm(
            func=mdp.k204_critic_obs,
            params={"action_name": "k204", "command_name": "base_velocity", "sensor_cfg": SceneEntityCfg("height_scanner")},
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class AmpCfg(ObsGroup):
        """57-D AMP frame (amp.py); only read by the AMP trainer, never by the policy."""

        frame = ObsTerm(func=mdp.amp_obs)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()
    amp: AmpCfg = AmpCfg()


@configclass
class RewardsCfg:
    # General
    is_terminated = RewTerm(func=mdp.is_terminated, weight=0.0)
    # Stair-course terms.  The progress term also updates the per-wheel course state for
    # the stall/contact terms and the stair curriculum.
    supported_stair_progress = RewTerm(
        func=mdp.SupportedStairProgress,
        weight=0.5,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=WHEEL_BODY_NAMES, preserve_order=True),
            "asset_cfg": SceneEntityCfg("robot", body_names=WHEEL_BODY_NAMES, preserve_order=True),
        },
    )
    stair_rear_lift = RewTerm(
        func=mdp.StairRearLift,
        weight=0.25,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=WHEEL_BODY_NAMES, preserve_order=True),
            "asset_cfg": SceneEntityCfg("robot", body_names=WHEEL_BODY_NAMES, preserve_order=True),
        },
    )
    stair_stall = RewTerm(
        func=mdp.StairStall,
        weight=-0.5,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=WHEEL_BODY_NAMES, preserve_order=True),
            "asset_cfg": SceneEntityCfg("robot", body_names=WHEEL_BODY_NAMES, preserve_order=True),
        },
    )
    wheel_contact_loss = RewTerm(
        func=mdp.WheelContactLoss,
        weight=-0.2,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=WHEEL_BODY_NAMES, preserve_order=True),
            "asset_cfg": SceneEntityCfg("robot", body_names=WHEEL_BODY_NAMES, preserve_order=True),
        },
    )
    stair_pitch_posture = RewTerm(
        func=mdp.StairPitchPosture,
        weight=0.5,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=WHEEL_BODY_NAMES, preserve_order=True),
            "asset_cfg": SceneEntityCfg("robot", body_names=WHEEL_BODY_NAMES, preserve_order=True),
        },
    )
    track_lin_vel_xy_exp = RewTerm(
        func=mdp.track_lin_vel_xy_exp, weight=5.0, params={"std": 0.5, "command_name": "base_velocity"}
    )
    track_ang_vel_z_exp = RewTerm(
        func=mdp.track_ang_vel_z_exp,
        weight=3.0,
        params={
            "command_name": "base_velocity",
            "std": 0.3,
            "active_std": 0.1,
            "zero_std": 0.1,
            "zero_threshold": 0.05,
        },
    )

    # Root penalties
    lin_vel_z_l2 = RewTerm(func=mdp.lin_vel_z_l2, weight=-2.0)
    ang_vel_xy_l2 = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.02)
    terrain_orientation_l2 = RewTerm(
        func=mdp.terrain_orientation_l2,
        weight=-30.0,
        params={"stair_pitch_deadband": 0.40, "stair_pitch_scale": 0.25},
    )
    base_height_l2 = RewTerm(
        func=mdp.base_height_l2,
        weight=-0.5,
        params={
            "target_height": STAND_HEIGHT,
            "deadband": 0.04,
            "sensor_cfg": SceneEntityCfg("height_scanner_base"),
        },
    )

    # Joint penalties
    joint_torques_l2 = RewTerm(
        func=mdp.joint_torques_l2, weight=-2.5e-5, params={"asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINT_NAMES)}
    )
    joint_acc_l2 = RewTerm(
        func=mdp.joint_acc_l2, weight=-2e-7, params={"asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINT_NAMES)}
    )
    joint_acc_wheel_l2 = RewTerm(
        func=mdp.joint_acc_l2, weight=-1e-7, params={"asset_cfg": SceneEntityCfg("robot", joint_names=WHEEL_JOINT_NAMES)}
    )
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.01)
    action_smooth_l2 = RewTerm(func=mdp.action_smooth_l2, weight=-0.025)
    stand_still = RewTerm(
        func=mdp.stand_still,
        weight=-1.0,
        params={"command_name": "base_velocity", "asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINT_NAMES)},
    )
    hipx_joint_pos_penalty = RewTerm(
        func=mdp.hipx_joint_pos_penalty,
        weight=-3.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=HIPX_JOINT_NAMES)},
    )

    hipy_joint_pos_penalty = RewTerm(
        func=mdp.joint_pos_penalty_except_turn_side_cmd,
        weight=-1.5,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg("robot", joint_names=HIPY_JOINT_NAMES),
            "sensor_cfg": SceneEntityCfg("height_scanner_base"),
            "low_speed_lin_threshold": 0.2,
            "low_speed_ang_threshold": 0.1,
        },
    )
    knee_joint_pos_penalty = RewTerm(
        func=mdp.joint_pos_penalty_except_turn_side_cmd,
        weight=-0.75,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg("robot", joint_names=KNEE_JOINT_NAMES),
            "sensor_cfg": SceneEntityCfg("height_scanner_base"),
            "low_speed_lin_threshold": 0.2,
            "low_speed_ang_threshold": 0.1,
        },
    )
    # Wheel centers in the body frame: constrain the stance on straight flat running.
    # This covers both an axle shifting sideways and the wheelbase shrinking at speed.
    flat_straight_stance = RewTerm(
        func=mdp.flat_straight_stance,
        weight=-0.5,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg("robot", body_names=WHEEL_BODY_NAMES, preserve_order=True),
            "speed_threshold": 0.5,
            "deadband": 0.03,
            "scale": 0.05,
        },
    )

    # Gait shaping (scaled by the M20 gait level)
    feet_air_time_ang_z_M20 = RewTerm(
        func=mdp.feet_air_time_ang_z_cmd_M20,
        weight=10.0,
        params={
            "command_name": "base_velocity",
            "threshold": 0.2,
            "foot_height_threshold": 0.05,
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=WHEEL_BODY_NAMES, preserve_order=True),
            "asset_cfg": SceneEntityCfg("robot", body_names=WHEEL_BODY_NAMES, preserve_order=True),
        },
    )
    rotation_gait_status = RewTerm(
        func=mdp.rotation_gait_status,
        weight=2.0,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=WHEEL_BODY_NAMES, preserve_order=True),
            "asset_cfg": SceneEntityCfg("robot", body_names=WHEEL_BODY_NAMES, preserve_order=True),
        },
    )
    rotation_gait_symmetry = RewTerm(
        func=mdp.RotationGaitSymmetry,
        weight=7.5,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=WHEEL_BODY_NAMES, preserve_order=True),
            "target_duty": 0.5,
            "std": 0.2,
            "lin_vel_threshold": 0.5,
            "ang_vel_threshold": 0.05,
        },
    )
    feet_slide_ang_z_cmd = RewTerm(
        func=mdp.feet_slide_ang_z_cmd,
        weight=-2.0,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=WHEEL_BODY_NAMES, preserve_order=True),
            "asset_cfg": SceneEntityCfg("robot", body_names=WHEEL_BODY_NAMES, preserve_order=True),
        },
    )

    # Contacts and orientation
    contact_forces = RewTerm(
        func=mdp.contact_forces,
        weight=-1.5e-4,
        params={
            "threshold": 100.0,
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=WHEEL_BODY_NAMES, preserve_order=True),
        },
    )
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-1.0,
        params={
            "threshold": 1.0,
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=LEG_BODY_NAMES, preserve_order=True),
        },
    )
    # Rough transfer already has debounced orientation/base-contact terminations. Keep a
    # finite fall penalty without letting a short burst of failures dominate PPO updates.
    bad_orientation_penalty = RewTerm(func=mdp.bad_orientation_penalty, weight=-250.0)

    # redDog stair additions
    wheel_contact = RewTerm(
        func=mdp.wheel_contact,
        weight=0.3,
        params={
            "command_name": "base_velocity",
            "yaw_threshold": 0.1,
            "side_threshold": 0.1,
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=WHEEL_BODY_NAMES, preserve_order=True),
        },
    )
    # Turn / lateral on flat tiles: contact-point speed of loaded wheels.  Weight 0 (term removed)
    # unless train.py --amp sets it; the AMP discriminator never sees the wheels.
    wheel_contact_slip = RewTerm(
        func=mdp.wheel_contact_slip,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=WHEEL_BODY_NAMES, preserve_order=True),
            "asset_cfg": SceneEntityCfg("robot", body_names=WHEEL_BODY_NAMES, preserve_order=True),
        },
    )
    feet_stumble = RewTerm(
        func=mdp.feet_stumble,
        weight=-0.5,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=WHEEL_BODY_NAMES, preserve_order=True)},
    )


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=base_mdp.time_out, time_out=True)
    bad_orientation = DoneTerm(
        func=mdp.bad_orientation,
        params={"limit_angle": 0.7, "debounce": 0.05, "asset_cfg": SceneEntityCfg("robot")},
    )
    low_height = DoneTerm(
        func=mdp.low_height,
        params={"threshold": 0.18, "debounce": 0.1, "sensor_cfg": SceneEntityCfg("height_scanner_base")},
    )
    base_contact = DoneTerm(
        func=mdp.base_contact,
        params={"threshold": 0.15, "sensor_cfg": SceneEntityCfg("contact_forces")},
    )
    terrain_out_of_bounds = DoneTerm(
        func=mdp.terrain_out_of_bounds,
        params={"asset_cfg": SceneEntityCfg("robot"), "distance_buffer": 3.0},
        time_out=True,
    )


@configclass
class EventCfg:
    # reset to the K204 pose first; the randomizations below override it for training
    reset_scene_to_default = EventTerm(func=base_mdp.reset_scene_to_default, mode="reset")

    # startup
    randomize_rigid_body_material = EventTerm(
        func=base_mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.35, 1.5),
            "dynamic_friction_range": (0.35, 1.5),
            "restitution_range": (0.0, 0.3),
            "num_buckets": 1024,
        },
    )
    randomize_rigid_body_mass_base = EventTerm(
        func=base_mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base_link"),
            "mass_distribution_params": (-1.0, 3.0),
            "operation": "add",
            "recompute_inertia": True,
        },
    )
    randomize_rigid_body_mass_links = EventTerm(
        func=base_mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="^(?!.*base_link).*"),
            "mass_distribution_params": (0.85, 1.15),
            "operation": "scale",
            "recompute_inertia": True,
        },
    )
    randomize_rigid_body_inertia = EventTerm(
        func=base_mdp.randomize_rigid_body_inertia,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "inertia_distribution_params": (0.85, 1.15),
            "operation": "scale",
            "diagonal_only": True,
        },
    )
    randomize_com_positions = EventTerm(
        func=base_mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base_link"),
            "com_range": {"x": (-0.03, 0.03), "y": (-0.03, 0.03), "z": (-0.03, 0.03)},
        },
    )

    # reset
    reset_base = EventTerm(
        func=base_mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {
                # The stairs/boxes/slopes platform is 1.5 m wide and a wheel reaches ~0.30 m
                # from the root; +-0.5 m could place a wheel on the first step at level 9.
                "x": (-0.2, 0.2),
                "y": (-0.2, 0.2),
                "z": (0.002, 0.005),
                "roll": (-0.3, 0.3),
                "pitch": (-0.3, 0.3),
                "yaw": (-math.pi, math.pi),
            },
            "velocity_range": {"x": (-0.2, 0.2), "y": (-0.2, 0.2), "roll": (-0.05, 0.05), "pitch": (-0.05, 0.05)},
        },
    )
    reset_joints = EventTerm(
        func=base_mdp.reset_joints_by_offset,
        mode="reset",
        params={
            "position_range": (-0.1, 0.1),
            "velocity_range": (0.0, 0.0),
            "asset_cfg": SceneEntityCfg("robot", joint_names=JOINT_NAMES, preserve_order=True),
        },
    )
    randomize_actuator_gains = EventTerm(
        func=base_mdp.randomize_actuator_gains,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=JOINT_NAMES, preserve_order=True),
            "stiffness_distribution_params": (0.85, 1.15),
            "damping_distribution_params": (0.85, 1.15),
            "operation": "scale",
        },
    )

    # interval
    push_robot = EventTerm(
        func=mdp.push_robot,
        mode="interval",
        interval_range_s=(10.0, 16.0),
        params={
            "velocity_range": (0.5, 1.0),
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )
    apply_external_force = EventTerm(
        func=base_mdp.apply_external_force_torque,
        mode="interval",
        interval_range_s=(8.0, 8.0),
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base_link"),
            "force_range": (-30.0, 30.0),
            "torque_range": (0.0, 0.0),
        },
    )


@configclass
class CurriculumCfg:
    # Rough/stairs now use the per-stair course for stair envs; non-stair envs keep
    # the distance curriculum.  Do not cap the whole task at row 3 again.
    terrain_levels = CurrTerm(func=mdp.terrain_levels_vel, params={"max_level": 9})
    gait_level = CurrTerm(func=mdp.gait_level_curve)


# ------------------------------------------------------------------------------------------------
# Environment
# ------------------------------------------------------------------------------------------------


@configclass
class RedDogVelocityEnvCfg(ManagerBasedRLEnvCfg):
    scene: SceneCfg = SceneCfg(num_envs=4096, env_spacing=2.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()
    # Required whole-body stair progress per terrain row.  Row 9 is the 20 cm target;
    # the first rows are short flights so the stair course can promote early.  11 = all four
    # wheels on the outer ring above the tenth riser (the 10 treads plus the last step up).
    stair_required_steps: tuple[int, ...] = (3, 4, 6, 7, 8, 11, 11, 11, 11, 11)

    sim: SimulationCfg = SimulationCfg(
        dt=0.005,
        render_interval=4,
        physics=PhysxCfg(gpu_max_rigid_patch_count=10 * 2**15),
    )
    decimation: int = 4
    episode_length_s: float = 20.0
    is_finite_horizon: bool = False
    compute_final_obs: bool = True
    seed: int = 42


@configclass
class RedDogFlatEnvCfg(RedDogVelocityEnvCfg):
    """Stage P1: flat ground only, same MDP and K204 interface."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        self.scene.terrain.max_init_terrain_level = None
        self.curriculum.terrain_levels = None
