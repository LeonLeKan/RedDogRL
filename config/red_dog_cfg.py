# Copyright (c) 2026, redDog RL contributors.
# SPDX-License-Identifier: BSD-3-Clause

"""redDog articulation and the K204 deployment interface constants.

Every value here is the deployment truth from
``K204_deploy_current_20261027/.../k204_control_parameters.cpp`` unless the doc says it is a
mechanical limit only.  See ``docs/design.md`` sections 1-2.
"""

from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import DelayedPDActuatorCfg
from isaaclab.assets import ArticulationCfg

PROJECT_ROOT = Path(__file__).resolve().parents[1]
URDF_PATH = PROJECT_ROOT / "assets" / "redDog" / "urdf" / "redDog.urdf"
USD_DIR = PROJECT_ROOT / "assets" / "redDog" / "usd"

# ------------------------------------------------------------------------------------------------
# K204 interface (design.md section 1.2 and 2.2)
# ------------------------------------------------------------------------------------------------

STAND_HEIGHT = 0.4755
"""Base link height with the K204 tucked pose, measured on the MuJoCo model."""

WHEEL_RADIUS = 0.095
"""Wheel radius from the URDF collision cylinder."""

# Order is fl -> fr -> hl -> hr, and within a leg hipx -> hipy -> knee -> wheel (URDF order).
JOINT_NAMES = [
    "fl_hipx_joint",
    "fl_hipy_joint",
    "fl_knee_joint",
    "fl_wheel_joint",
    "fr_hipx_joint",
    "fr_hipy_joint",
    "fr_knee_joint",
    "fr_wheel_joint",
    "hl_hipx_joint",
    "hl_hipy_joint",
    "hl_knee_joint",
    "hl_wheel_joint",
    "hr_hipx_joint",
    "hr_hipy_joint",
    "hr_knee_joint",
    "hr_wheel_joint",
]

DEFAULT_JOINT_POS = {
    "fl_hipx_joint": 0.0,
    "fl_hipy_joint": -0.8,
    "fl_knee_joint": -1.4,
    "fl_wheel_joint": 0.0,
    "fr_hipx_joint": 0.0,
    "fr_hipy_joint": 0.8,
    "fr_knee_joint": 1.4,
    "fr_wheel_joint": 0.0,
    "hl_hipx_joint": 0.0,
    "hl_hipy_joint": 0.8,
    "hl_knee_joint": 1.4,
    "hl_wheel_joint": 0.0,
    "hr_hipx_joint": 0.0,
    "hr_hipy_joint": -0.8,
    "hr_knee_joint": -1.4,
    "hr_wheel_joint": 0.0,
}

LEG_JOINT_NAMES = [name for name in JOINT_NAMES if not name.endswith("_wheel_joint")]
WHEEL_JOINT_NAMES = [name for name in JOINT_NAMES if name.endswith("_wheel_joint")]
WHEEL_BODY_NAMES = ["fl_wheel", "fr_wheel", "hl_wheel", "hr_wheel"]
LEG_BODY_NAMES = [
    "fl_hipx",
    "fl_hipy",
    "fl_knee",
    "fr_hipx",
    "fr_hipy",
    "fr_knee",
    "hl_hipx",
    "hl_hipy",
    "hl_knee",
    "hr_hipx",
    "hr_hipy",
    "hr_knee",
]
HIPX_JOINT_NAMES = [name for name in JOINT_NAMES if name.endswith("_hipx_joint")]
HIPY_JOINT_NAMES = [name for name in JOINT_NAMES if name.endswith("_hipy_joint")]
KNEE_JOINT_NAMES = [name for name in JOINT_NAMES if name.endswith("_knee_joint")]

# Wheel centers in base_link at the K204 default pose, same fl/fr/hl/hr order as
# WHEEL_BODY_NAMES.  Forward kinematics of the URDF (xy only; z = -0.3805).
DEFAULT_WHEEL_XY = (
    (0.281822, 0.206179),
    (0.281822, -0.206179),
    (-0.281822, 0.206179),
    (-0.281822, -0.206179),
)
WHEELBASE = 2.0 * DEFAULT_WHEEL_XY[0][0]

ACTION_SCALE = [0.125, 0.25, 0.25, 5.0] * 4
"""Per-joint action scale in ``JOINT_NAMES`` order (design.md section 2.2)."""

ACTION_CLIP = 100.0
"""Global action clip.  The K204 runner clips the ONNX output to +/-100."""

OBS_HISTORY = 6
OBS_FRAME_DIM = 59

COMMAND_SCALE = (2.0, 2.0, 1.0)
OMEGA_SCALE = 0.25
DOF_VEL_SCALE = 0.05
PHASE_CYCLE_TIME = 0.5

# ------------------------------------------------------------------------------------------------
# Actuators (design.md section 2.3)
# ------------------------------------------------------------------------------------------------

LEG_KP, LEG_KD = 80.0, 2.0
WHEEL_KP, WHEEL_KD = 0.0, 0.6
LEG_EFFORT, LEG_VELOCITY = 76.4, 12.57
WHEEL_EFFORT, WHEEL_VELOCITY = 21.6, 79.3
WHEEL_ARMATURE = 0.00243216

# DelayedPDActuator delay in physics steps, as written in design.md section 2.3 ("max_delay=1").
# The design text also calls this "0-20 ms", but IsaacLab counts delay in physics steps, so
# max_delay=1 is 0-5 ms.  The literal config is used because a larger delay makes the
# zero-initialized delay buffer kick the legs at every episode reset.
# IsaacLab delay unit is one physics step (5 ms): 0-3 steps = 0-15 ms.  The deployed chain has the
# 200 Hz observation snapshot, ONNX inference and EtherCAT before a command reaches the drive.
MIN_DELAY, MAX_DELAY = 0, 3

# Uniform +-scale noise added to the policy's measured channels (raw units, before the observation
# scales).  Real IMU / encoder velocities are noisy and MuJoCo is not; a policy trained on clean
# observations amplifies that noise into joint-target jitter.  Command, phase and last_action are
# not measurements and stay clean.  Values follow the common legged-gym noise level 1.
OBS_NOISE = {"omega": 0.2, "gravity": 0.05, "joint_pos": 0.01, "joint_vel": 1.5}

RED_DOG_CFG = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=sim_utils.UrdfFileCfg(
        asset_path=str(URDF_PATH),
        usd_dir=str(USD_DIR),
        usd_file_name="redDog.usd",
        fix_base=False,
        merge_fixed_joints=False,
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=4,
            solver_velocity_iteration_count=1,
        ),
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            target_type="position",
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=0.0),
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, STAND_HEIGHT),
        joint_pos=DEFAULT_JOINT_POS,
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "legs": DelayedPDActuatorCfg(
            joint_names_expr=[".*_hipx_joint", ".*_hipy_joint", ".*_knee_joint"],
            stiffness=LEG_KP,
            damping=LEG_KD,
            actuator_effort_limit=LEG_EFFORT,
            actuator_velocity_limit=LEG_VELOCITY,
            joint_effort_limit=LEG_EFFORT,
            joint_velocity_limit=LEG_VELOCITY,
            friction=0.0,
            armature=0.0,
            min_delay=MIN_DELAY,
            max_delay=MAX_DELAY,
        ),
        "wheels": DelayedPDActuatorCfg(
            joint_names_expr=[".*_wheel_joint"],
            stiffness=WHEEL_KP,
            damping=WHEEL_KD,
            actuator_effort_limit=WHEEL_EFFORT,
            actuator_velocity_limit=WHEEL_VELOCITY,
            joint_effort_limit=WHEEL_EFFORT,
            joint_velocity_limit=WHEEL_VELOCITY,
            friction=0.0,
            armature=WHEEL_ARMATURE,
            min_delay=MIN_DELAY,
            max_delay=MAX_DELAY,
        ),
    },
)
