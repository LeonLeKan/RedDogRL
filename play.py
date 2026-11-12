# Copyright (c) 2026, redDog RL contributors.
# SPDX-License-Identifier: BSD-3-Clause

"""Play a trained HIM-59 policy.  The policy is deterministic (distribution mean).

The viewport follows a single robot's translation and draws two flat arrows at the base:

* orange: commanded base-frame linear velocity ``(vx, vy)``, along the robot heading
* blue: measured world-frame horizontal linear velocity ``(vx, vy)``

Arrow length is proportional to speed (0.55 m per m/s, clamped to 0.18-1.10 m),
with a 1.8 cm shaft and a 5.5 cm head.  Change the constants below to retune.

The viewport camera follows the robot; Alt+LMB orbits around it and the wheel zooms.
RMB looks around in place and MMB pans (Isaac Sim viewport defaults).

``--manual`` replaces random command sampling with keyboard setpoints: W/S adjust
``vx`` by 0.2, A/D adjust ``vy`` by 0.1, and Q/E hold a smoothed yaw-rate input
(0.8 rad/s max, 0.5 Hz low-pass integrated into the heading target). SPACE stops and
holds the current heading. Releasing Q/E also locks the target to the current heading.
Digits 1-6 select flat/stairs_up/stairs_down/boxes/rough/slopes, UP/DOWN change
the terrain difficulty level, and R resets the robot on the current tile.
"""

import argparse
import os
import sys
import time

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from isaaclab.app import add_launcher_args, launch_simulation

import red_dog_utils as utils

TERRAIN_NAMES = ("flat", "stairs_up", "stairs_down", "boxes", "rough", "slopes")
TERRAIN_KEYS = {str(index + 1): name for index, name in enumerate(TERRAIN_NAMES)}
TERRAIN_CATEGORY = {"flat": 0, "stairs_up": 1, "stairs_down": 1, "boxes": 2, "rough": 2, "slopes": 2}
TERRAIN_DIRECTION = {"flat": 0.0, "stairs_up": 1.0, "stairs_down": -1.0, "boxes": 0.0, "rough": 0.0, "slopes": 0.0}

parser = argparse.ArgumentParser(description="Play the redDog HIM-59 policy.")
utils.add_args(parser)
add_launcher_args(parser)
parser.add_argument("--no_follow", action="store_true", help="Free camera instead of following the robot.")
parser.add_argument(
    "--manual",
    action="store_true",
    help="Keyboard control: W/S vx, A/D vy, Q/E hold to turn, SPACE stop, R reset, 1-6 terrain.",
)
parser.add_argument("--cmd_vx", type=float, default=None, help="Initial manual vx [m/s].")
parser.add_argument("--cmd_vy", type=float, default=None, help="Initial manual vy [m/s].")
parser.add_argument(
    "--terrain", choices=TERRAIN_NAMES, default=None, help="Initial terrain type (requires a terrain generator)."
)
parser.add_argument("--terrain_level", type=int, default=0, help="Initial terrain difficulty row (0-9).")
args_cli = parser.parse_args()

# Manual mode: any explicit command/terrain option also disables random resampling.
MANUAL_COMMAND = args_cli.manual or args_cli.cmd_vx is not None or args_cli.cmd_vy is not None
MANUAL_TERRAIN = args_cli.manual or args_cli.terrain is not None


# Arrow geometry.  Length grows with speed; the head shrinks for short arrows.
ARROW_LENGTH_PER_MPS = 0.55
ARROW_MIN_LENGTH = 0.18
ARROW_MAX_LENGTH = 1.10
ARROW_MIN_SPEED = 0.03
ARROW_SHAFT_RADIUS = 0.018
ARROW_HEAD_MAX_LENGTH = 0.15
ARROW_HEAD_MAX_RADIUS = 0.055
ARROW_COMMAND_COLOR = (1.0, 0.45, 0.05)
ARROW_ACTUAL_COLOR = (0.05, 0.45, 1.0)
ARROW_COMMAND_Z = 0.26
ARROW_ACTUAL_Z = 0.20
CAMERA_EYE = (2.0, -2.0, 1.2)
CAMERA_LOOKAT = (0.0, 0.0, 0.18)


class VelocityArrow:
    """A flat arrow made from a cylinder shaft and a cone head."""

    def __init__(self, prim_path: str, color: tuple[float, float, float], z_offset: float):
        from isaaclab import sim as sim_utils
        from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg

        material = sim_utils.PreviewSurfaceCfg(diffuse_color=color, roughness=0.8)
        cfg = VisualizationMarkersCfg(
            prim_path=prim_path,
            markers={
                "shaft": sim_utils.CylinderCfg(radius=1.0, height=1.0, axis="X", visual_material=material),
                "head": sim_utils.ConeCfg(radius=1.0, height=1.0, axis="X", visual_material=material),
            },
        )
        self.markers = VisualizationMarkers(cfg)
        self.z_offset = z_offset

    def update(self, base_pos_w, velocity_xy, yaw: "torch.Tensor", env_ids: "torch.Tensor") -> None:
        """Draw a horizontal arrow along ``yaw + atan2(vy, vx)``."""
        import torch

        speed = torch.linalg.norm(velocity_xy, dim=-1)
        heading = yaw + torch.atan2(velocity_xy[:, 1], velocity_xy[:, 0])

        half = 0.5 * heading
        zeros = torch.zeros_like(half)
        orientation = torch.stack((zeros, zeros, torch.sin(half), torch.cos(half)), dim=-1)
        direction = torch.stack((torch.cos(heading), torch.sin(heading), zeros), dim=-1)

        visible = (speed >= ARROW_MIN_SPEED).to(speed.dtype)
        length = (speed * ARROW_LENGTH_PER_MPS).clamp(ARROW_MIN_LENGTH, ARROW_MAX_LENGTH) * visible
        head_length = (0.25 * length).clamp(0.05, ARROW_HEAD_MAX_LENGTH) * visible
        head_radius = (0.55 * head_length).clamp(0.02, ARROW_HEAD_MAX_RADIUS) * visible
        shaft_length = (length - head_length).clamp_min(0.0)

        radius = torch.full_like(shaft_length, ARROW_SHAFT_RADIUS) * visible
        shaft_scale = torch.stack((shaft_length, radius, radius), dim=-1)
        head_scale = torch.stack((head_length, head_radius, head_radius), dim=-1)

        origin = base_pos_w.clone()
        origin[:, 2] += self.z_offset
        shaft_pos = origin + direction * (0.5 * shaft_length).unsqueeze(-1)
        head_pos = origin + direction * (shaft_length + 0.5 * head_length).unsqueeze(-1)

        translations = torch.stack((shaft_pos, head_pos), dim=1).reshape(-1, 3)
        orientations = orientation.repeat_interleave(2, dim=0)
        scales = torch.stack((shaft_scale, head_scale), dim=1).reshape(-1, 3)
        marker_indices = torch.arange(2, device=speed.device).repeat(env_ids.numel()).to(torch.int32)
        self.markers.visualize(
            translations,
            orientations,
            scales,
            marker_indices,
            env_ids.repeat_interleave(2),
        )


def configure_view(env_cfg) -> None:
    """Place the viewport near env 0 without pinning its orientation every frame."""
    from isaaclab_visualizers.kit import KitVisualizerCfg

    # "asset" tracking rewrites the camera every step, which also cancels mouse orbit/zoom.
    camera = {"eye": CAMERA_EYE, "lookat": CAMERA_LOOKAT, "origin_type": "env", "origin_env_index": 0}
    env_cfg.sim.default_visualizer_cfg = KitVisualizerCfg(**camera)


class FollowCamera:
    """Translate the viewport with the robot while preserving manual orbit/zoom."""

    # Shift the current center of interest by the robot's displacement instead of
    # recomputing eye/lookat, so the view direction set with the mouse is never reset.
    def __init__(self, sim, robot, env_index: int = 0):
        from omni.kit.viewport.utility import get_active_viewport
        from omni.kit.viewport.utility.camera_state import ViewportCameraState
        from pxr import Gf

        self._sim = sim
        self._robot = robot
        self._env_index = env_index
        self._get_active_viewport = get_active_viewport
        self._camera_state_type = ViewportCameraState
        self._gf = Gf
        self.recenter()

    def _root_position(self) -> np.ndarray:
        position = self._robot.data.root_pos_w.torch[self._env_index]
        return position.detach().cpu().numpy().copy()

    def recenter(self) -> None:
        """Place the robot in the middle of the view and reset the follow anchor."""
        root = self._root_position()
        eye = root + np.array(CAMERA_EYE)
        target = root + np.array(CAMERA_LOOKAT)
        self._sim.set_camera_view(tuple(eye), tuple(target))
        self._last_root = root

    def _camera_state(self):
        viewport = self._get_active_viewport()
        if viewport is None:
            return None
        camera_path = viewport.get_active_camera() or "/OmniverseKit_Persp"
        return self._camera_state_type(camera_path, viewport)

    def update(self) -> None:
        """Shift the camera by the robot's displacement, keeping its current orientation."""
        root = self._root_position()
        delta = root - self._last_root
        self._last_root = root
        if np.linalg.norm(delta) < 1e-6:
            return
        state = self._camera_state()
        if state is None:
            return
        target = state.target_world
        state.set_target_world(
            self._gf.Vec3d(
                target[0] + float(delta[0]),
                target[1] + float(delta[1]),
                target[2] + float(delta[2]),
            ),
            False,
        )


def terrain_columns(terrain) -> dict[int, str]:
    """Map terrain column index to sub-terrain name, using the generator proportions."""
    generator = terrain.cfg.terrain_generator
    names = list(generator.sub_terrains)
    total = sum(generator.sub_terrains[name].proportion for name in names)
    cumulative = []
    running = 0.0
    for name in names:
        running += generator.sub_terrains[name].proportion / total
        cumulative.append(running)

    columns = {}
    for column in range(generator.num_cols):
        position = column / generator.num_cols + 1e-3
        index = next(i for i, bound in enumerate(cumulative) if position < bound)
        columns[column] = names[index]
    return columns


def set_terrain(env, name: str, level: int, env_id: int = 0) -> int:
    """Place one env on the requested terrain tile and keep its command category in sync."""
    terrain = env.scene.terrain
    columns = terrain_columns(terrain)
    column = next(key for key, value in columns.items() if value == name)
    level = max(0, min(level, terrain.terrain_origins.shape[0] - 1))

    terrain.terrain_levels[env_id] = level
    terrain.terrain_types[env_id] = column
    terrain.env_origins[env_id] = terrain.terrain_origins[level, column]
    category = TERRAIN_CATEGORY[name]
    env.reddog_terrain_category[env_id] = category
    direction = TERRAIN_DIRECTION[name]
    env.reddog_terrain_direction[env_id] = direction
    command_term = env.command_manager.get_term("base_velocity")
    command_term.terrain_category[env_id] = category
    command_term.terrain_direction[env_id] = direction
    return level


def current_terrain(terrain) -> tuple[str, int]:
    """Return the sub-terrain name and level of env 0."""
    columns = terrain_columns(terrain)
    return columns[int(terrain.terrain_types[0])], int(terrain.terrain_levels[0])


def apply_manual_velocity(command, values) -> None:
    """Write a (vx, vy) setpoint to every env's command buffer."""
    command[:, 0] = values[0]
    command[:, 1] = values[1]


class ManualKeyboard:
    """Keyboard setpoints for the command and terrain; Q/E are held yaw-rate inputs."""

    def __init__(self):
        import carb
        import omni.appwindow

        self.command = [0.0, 0.0]
        self.yaw_rate = 0.0
        self.request_heading_hold = False
        self.request_terrain = None
        self.request_reset = False
        self._held = set()
        self._last_release = {}

        self._carb = carb
        self._appwindow = omni.appwindow.get_default_app_window()
        self._input = carb.input.acquire_input_interface()
        self._keyboard = self._appwindow.get_keyboard()
        self._subscription = self._input.subscribe_to_keyboard_events(self._keyboard, self._on_key)

    def _on_key(self, event, *args):
        event_type = event.type
        pressed = event_type == self._carb.input.KeyboardEventType.KEY_PRESS
        released = event_type == self._carb.input.KeyboardEventType.KEY_RELEASE
        if not (pressed or released):
            # CHAR/REPEAT events can carry a plain string in ``event.input``.
            return True

        key = event.input
        name = key if isinstance(key, str) else getattr(key, "name", str(key))
        name = name.rsplit(".", 1)[-1].removeprefix("KEY_").removeprefix("NUMPAD_")
        if released:
            self._held.discard(name)
            self._last_release[name] = time.monotonic()
            if name in ("Q", "E"):
                self._update_yaw_rate()
                if abs(self.yaw_rate) < 1e-6:
                    self.request_heading_hold = True
            return True
        # X11 auto-repeat emits a RELEASE/PRESS pair every ~33 ms.  Re-add the key on
        # the repeat PRESS, but do not run the one-shot command increment again.
        if name in self._held:
            return True
        self._held.add(name)
        if time.monotonic() - self._last_release.get(name, -1.0) < 0.05:
            if name in ("Q", "E"):
                self._update_yaw_rate()
            return True

        if name == "W":
            self.command[0] += 0.2
        elif name == "S":
            self.command[0] -= 0.2
        elif name == "A":
            self.command[1] += 0.1
        elif name == "D":
            self.command[1] -= 0.1
        elif name in ("Q", "E"):
            self._update_yaw_rate()
            print(f"[MANUAL] yaw rate {self.yaw_rate:+.2f} rad/s")
            return True
        elif name == "SPACE":
            self.command = [0.0, 0.0]
            self._held.discard("Q")
            self._held.discard("E")
            self.yaw_rate = 0.0
            self.request_heading_hold = True
            print("[MANUAL] stop (hold heading)")
        elif name == "R":
            self.request_reset = True
            return True
        elif name in ("UP", "DOWN"):
            self.request_terrain = (None, 1 if name == "UP" else -1)
            return True
        else:
            if name in TERRAIN_KEYS:
                self.request_terrain = (TERRAIN_KEYS[name], 0)
            return True

        self.command[0] = min(2.0, max(-2.0, self.command[0]))
        self.command[1] = min(0.4, max(-0.4, self.command[1]))
        print(f"[MANUAL] cmd vx {self.command[0]:+.2f} vy {self.command[1]:+.2f}")
        return True

    def _update_yaw_rate(self) -> None:
        rate = 0.0
        if "Q" in self._held:
            rate += 0.8
        if "E" in self._held:
            rate -= 0.8
        self.yaw_rate = rate

    def close(self) -> None:
        if self._subscription is not None:
            self._input.unsubscribe_to_keyboard_events(self._keyboard, self._subscription)
            self._subscription = None


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def main(task_name: str, env_cfg, train_cfg, checkpoint: str) -> None:
    import gymnasium as gym
    import torch

    from isaaclab.utils.math import euler_xyz_from_quat

    from him import HimActor

    if args_cli.num_envs is None:
        env_cfg.scene.num_envs = 1
    if MANUAL_COMMAND:
        # Straight spawn makes the heading target deterministic for manual tests.
        env_cfg.events.reset_base.params["pose_range"]["yaw"] = (0.0, 0.0)
    if MANUAL_TERRAIN:
        env_cfg.curriculum.terrain_levels = None
    configure_view(env_cfg)

    env = gym.make(task_name, cfg=env_cfg).unwrapped

    command = env.command_manager.get_command("base_velocity")
    command_term = env.command_manager.get_term("base_velocity")
    if MANUAL_COMMAND:
        # Keep the setpoint across resets instead of sampling a new random command.
        command_term._resample_command = lambda env_ids: None

    initial_command = [
        clamp(args_cli.cmd_vx if args_cli.cmd_vx is not None else 0.0, -2.0, 2.0),
        clamp(args_cli.cmd_vy if args_cli.cmd_vy is not None else 0.0, -0.4, 0.4),
    ]
    if MANUAL_COMMAND:
        command_term.heading_target[:] = 0.0
        command_term.yaw_rate_cmd[:] = 0.0
        command_term.yaw_rate_timer[:] = 0.0
        command_term.filtered_yaw_rate[:] = 0.0
        command_term._update_command()
        apply_manual_velocity(command, initial_command)

    terrain = env.scene.terrain
    has_terrain = terrain.terrain_origins is not None
    terrain_name, terrain_level = ("flat", 0)
    if has_terrain:
        terrain_name, terrain_level = current_terrain(terrain)
    if MANUAL_TERRAIN and args_cli.terrain is not None:
        if has_terrain:
            terrain_name = args_cli.terrain
            terrain_level = set_terrain(env, terrain_name, args_cli.terrain_level, 0)
        else:
            print("[WARN] this task has no terrain generator; --terrain is ignored")

    obs, _ = env.reset()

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
    state = torch.load(checkpoint, map_location=env.device, weights_only=False)
    actor.load_state_dict(state["actor"])
    actor.to(env.device).eval()
    print(f"[INFO] loaded {checkpoint} (iteration {state.get('iteration', '?')})")
    utils.print_banner("play", task_name, env_cfg, train_cfg, checkpoint)
    print("  arrows     : orange = command, blue = actual | 1 m/s = 0.55 m")
    camera_hint = "free camera" if args_cli.no_follow else "follow robot"
    print(f"  camera     : {camera_hint} | Alt+LMB orbit | wheel zoom")
    if MANUAL_COMMAND:
        print(f"  command    : manual vx {initial_command[0]:+.2f} vy {initial_command[1]:+.2f}")
    if MANUAL_TERRAIN:
        print(f"  terrain    : {terrain_name} level {terrain_level} (env 0)")
    keyboard = None
    if args_cli.manual:
        if env.sim.has_gui:
            keyboard = ManualKeyboard()
            keyboard.command = list(initial_command)
            print("  keyboard   : click viewport first | W/S vx | A/D vy | Q/E hold to turn | SPACE stop | R reset")
            print("               Q/E uses heading target: 0.8 rad/s max, 0.5 Hz smoothing")
            print("               1 flat  2 stairs_up  3 stairs_down  4 boxes  5 rough  6 slopes | UP/DOWN level")
        else:
            print("  keyboard   : disabled in headless mode")

    robot = env.scene["robot"]
    camera = None
    if not args_cli.no_follow and env.sim.has_gui:
        camera = FollowCamera(env.sim, robot)

    def update_manual() -> None:
        """Apply the manual setpoint; zero the whole command when parked (P0 stop semantics)."""
        values = keyboard.command if keyboard is not None else initial_command
        apply_manual_velocity(command, values)
        yaw_rate = keyboard.yaw_rate if keyboard is not None else 0.0
        command_term.yaw_rate_cmd[:] = yaw_rate
        command_term.yaw_rate_timer[:] = 1.0e9 if abs(yaw_rate) > 1e-6 else 0.0
        if keyboard is not None and keyboard.request_heading_hold and abs(yaw_rate) < 1e-6:
            command_term.heading_target[:] = command_term.heading_unwrapped
            keyboard.request_heading_hold = False
        parked = (
            abs(values[0]) < 1e-6
            and abs(values[1]) < 1e-6
            and abs(yaw_rate) < 1e-6
        )
        heading_error = command_term.heading_target - command_term.heading_unwrapped
        command_term.is_standing_env[:] = (torch.abs(heading_error) < 0.05) if parked else False
        command_term._update_command()

    env_ids = torch.arange(env.num_envs, device=env.device)
    arrows = None
    if env.sim.has_gui or env.sim.visualizers:
        arrows = {
            "command": VelocityArrow("/Visuals/redDog/velocity_command", ARROW_COMMAND_COLOR, ARROW_COMMAND_Z),
            "actual": VelocityArrow("/Visuals/redDog/velocity_actual", ARROW_ACTUAL_COLOR, ARROW_ACTUAL_Z),
        }

    error_vx = 0.0
    error_vy = 0.0
    error_wz = 0.0
    count = 0
    command = env.command_manager.get_command("base_velocity")
    if MANUAL_COMMAND:
        update_manual()
        # Reset computes observations before the manual command is written. Recompute the
        # policy observation so the first HIM frame uses the same command semantics as training.
        obs = env.observation_manager.compute(update_history=True)
    for step in range(args_cli.num_steps):
        if MANUAL_COMMAND:
            update_manual()
        with torch.no_grad():
            actions = actor.act_deterministic(obs["policy"].to(env.device))
        obs, _, terminated, time_outs, _ = env.step(actions)
        if camera is not None:
            camera.update()

        if MANUAL_COMMAND:
            reset_ids = (terminated | time_outs).nonzero(as_tuple=False).flatten()
            if reset_ids.numel() > 0:
                command_term.heading_target[reset_ids] = 0.0
                command_term.yaw_rate_cmd[reset_ids] = 0.0
                command_term.yaw_rate_timer[reset_ids] = 0.0
                command_term.filtered_yaw_rate[reset_ids] = 0.0
                command_term._update_command()

        if keyboard is not None:
            if keyboard.request_terrain is not None:
                name, delta = keyboard.request_terrain
                keyboard.request_terrain = None
                if has_terrain:
                    apply_manual_velocity(command, keyboard.command)
                    command_term.heading_target[0] = 0.0
                    command_term.yaw_rate_cmd[0] = 0.0
                    command_term.yaw_rate_timer[0] = 0.0
                    command_term.filtered_yaw_rate[0] = 0.0
                    command_term.is_standing_env[0] = (
                        abs(keyboard.command[0]) < 1e-6 and abs(keyboard.command[1]) < 1e-6
                    )
                    command_term._update_command()
                    name = terrain_name if name is None else name
                    level = terrain_level + delta if delta else terrain_level
                    terrain_name = name
                    terrain_level = set_terrain(env, name, level, 0)
                    obs, _ = env.reset(torch.tensor([0], device=env.device))
                    update_manual()
                    print(f"[MANUAL] terrain {terrain_name} level {terrain_level}")
                else:
                    print("[MANUAL] no terrain generator in this task")
                keyboard.request_reset = False
            if keyboard.request_reset:
                keyboard.request_reset = False
                apply_manual_velocity(command, keyboard.command)
                command_term.heading_target[0] = 0.0
                command_term.yaw_rate_cmd[0] = 0.0
                command_term.yaw_rate_timer[0] = 0.0
                command_term.filtered_yaw_rate[0] = 0.0
                command_term.is_standing_env[0] = (
                    abs(keyboard.command[0]) < 1e-6 and abs(keyboard.command[1]) < 1e-6
                )
                command_term._update_command()
                obs, _ = env.reset(torch.tensor([0], device=env.device))
                update_manual()
        if MANUAL_COMMAND:
            update_manual()

        command = env.command_manager.get_command("base_velocity")
        velocity = robot.data.root_lin_vel_b.torch
        yaw_rate = robot.data.root_ang_vel_b.torch[:, 2]
        error_vx += torch.abs(velocity[:, 0] - command[:, 0]).mean().item()
        error_vy += torch.abs(velocity[:, 1] - command[:, 1]).mean().item()
        error_wz += torch.abs(yaw_rate - command[:, 2]).mean().item()
        count += 1

        if arrows is not None:
            # IsaacLab 3.x quaternions are (x, y, z, w); use the shared helper instead of
            # unpacking them as (w, x, y, z).
            yaw = euler_xyz_from_quat(robot.data.root_quat_w.torch)[2]
            base_pos = robot.data.root_pos_w.torch
            arrows["command"].update(base_pos, command[:, :2], yaw, env_ids)
            # Actual velocity is already in world frame, so no yaw rotation is needed.
            arrows["actual"].update(base_pos, robot.data.root_lin_vel_w.torch[:, :2], 0.0 * yaw, env_ids)

        if step % 100 == 0:
            print(
                f"[{step:05d}] cmd vx {command[:, 0].mean():+.2f} vy {command[:, 1].mean():+.2f} "
                f"wz {command[:, 2].mean():+.2f} | "
                f"vx {velocity[:, 0].mean():+.2f} vy {velocity[:, 1].mean():+.2f} wz {yaw_rate.mean():+.2f} | "
                f"base z {robot.data.root_pos_w.torch[:, 2].mean():.3f} | "
                f"resets {(terminated | time_outs).sum().item()}"
            )

    if count:
        print(
            f"[INFO] mean |vx error| {error_vx / count:.3f} m/s, "
            f"|vy error| {error_vy / count:.3f} m/s, "
            f"|wz error| {error_wz / count:.3f} rad/s"
        )
    if keyboard is not None:
        keyboard.close()
    env.close()


if __name__ == "__main__":
    args_cli.require_kit = True
    with launch_simulation(None, args_cli):
        import config.tasks  # noqa: F401

        env_cfg, train_cfg = utils.load_cfgs(args_cli.task)
        utils.apply_cli(env_cfg, train_cfg, args_cli)
        checkpoint = utils.resolve_checkpoint(args_cli.checkpoint, train_cfg.experiment_name)
        main(args_cli.task, env_cfg, train_cfg, checkpoint)
