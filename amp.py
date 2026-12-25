# Copyright (c) 2026, redDog RL contributors.
# SPDX-License-Identifier: BSD-3-Clause

"""AMP (adversarial motion prior) for the redDog turn / lateral gaits.

The reference clips in ``assets/redDog/datasets`` were captured on the wheel-less K204 model, so
the discriminator only sees the 12 leg joints, the base state and the wheel *centres* (never the
wheel joints).  Everything here is plain torch so it can be imported before the simulator starts;
the simulator-side feature function is ``config/tasks/velocity/mdp.py::amp_obs`` and must produce
exactly the layout of :func:`frame_features`.

Per-frame feature layout (``AMP_FRAME_DIM = 57``), leg order fl, fr, hl, hr (the env order):

====================  ====  =====================================================
leg joint position      12  absolute, rad
leg joint velocity      12  rad/s
base linear velocity     3  base frame
base angular velocity    3  base frame
projected gravity        3  base frame
wheel centre position   12  base frame, 4 x (x, y, z)
wheel centre velocity   12  d/dt of the base-frame position (matches the dataset)
====================  ====  =====================================================

The absolute base height is deliberately not a feature: ``base_height_l2`` already owns it, and
with only a few hundred reference transitions the discriminator would latch onto the millimetre
offset between the MuJoCo capture and the simulator.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass

import torch
import torch.nn as nn

AMP_FRAME_DIM = 57

# Dataset leg order is FR, FL, HR, HL; the env order is fl, fr, hl, hr.
_DATASET_LEG_TO_ENV = (1, 0, 3, 2)
_LEG_PERM = [3 * leg + k for leg in _DATASET_LEG_TO_ENV for k in range(3)]

DEFAULT_CLIPS = ("trot_left", "trot_right", "yaw_left", "yaw_right")


def motion_targets(
    command: torch.Tensor, yaw_target: torch.Tensor, flat: torch.Tensor,
    lin_max: float = 0.3, side_min: float = 0.05, yaw_min: float = 0.1,
) -> torch.Tensor:
    """Snapshot one signed target per env, [vy, wz]. All zeros means AMP is off.

    Lateral commands take priority: correcting heading must never pay for a stalled sidestep.
    """
    eligible = flat & (command[:, 0].abs() < lin_max)
    vy = command[:, 1]
    lateral = eligible & (vy.abs() > side_min)
    turn = eligible & ~lateral & (yaw_target.abs() > yaw_min)
    return torch.stack((torch.where(lateral, vy, 0.0), torch.where(turn, yaw_target, 0.0)), dim=1)


class AmpReward:
    """Turn a raw discriminator style score into a task-aligned per-step bonus."""

    def __init__(self, cfg, num_envs: int, dt: float, device: str):
        self.dt = dt
        self.alpha = 1.0 - math.exp(-dt / cfg.progress_tau) if cfg.progress_tau > 0 else 1.0
        self.deadband = torch.tensor([cfg.lateral_deadband, cfg.yaw_deadband], device=device)
        self.velocity = torch.zeros(num_envs, 2, device=device)
        self.direction = torch.zeros_like(self.velocity)
        self.totals = torch.zeros(4, 6, device=device)

    @torch.no_grad()
    def compute(self, targets: torch.Tensor, nxt: torch.Tensor, style: torch.Tensor, weight: float) -> torch.Tensor:
        """Use pre-step targets and post-step velocity. Pass zero targets on episode boundaries."""
        direction = targets.sign()
        speed = torch.stack((nxt[:, 25], nxt[:, 29]), dim=1)  # base-frame vy, wz
        # Do not carry momentum between tasks, directions or episodes. Filter signed
        # velocities before rectification to suppress rocking in place.
        self.velocity.masked_fill_(direction != self.direction, 0.0)
        self.velocity.lerp_(speed, self.alpha)
        self.direction.copy_(direction)
        along = torch.minimum(direction * self.velocity, direction * speed)
        fraction = (along - self.deadband) / (targets.abs() - self.deadband).clamp_min(1e-6)
        progress = fraction.clamp(0.0, 1.0).amax(dim=1)
        bonus = self.dt * weight * progress * style

        # Aggregate on device. Keep raw style separate from what PPO actually receives.
        vy, wz = targets.unbind(1)
        groups = torch.stack((vy > 0, vy < 0, wz > 0, wz < 0), dim=0)
        values = torch.stack(
            (torch.ones_like(style), style, progress, bonus, targets.abs().sum(1), (direction * speed).sum(1)),
            dim=1,
        )
        self.totals += groups.float() @ values
        return bonus

    def flush_stats(self, num_steps: int) -> dict[str, float]:
        """Summarize one rollout, retaining motion history across rollout boundaries."""
        rows = self.totals.tolist()
        self.totals.zero_()
        count, style, progress, bonus, _, _ = map(sum, zip(*rows))
        stats = {
            "gated_fraction": count / num_steps,
            "style_reward": style / max(count, 1),
            "progress": progress / max(count, 1),
            "bonus_per_step": bonus / num_steps,
        }
        for name, row in zip(("left", "right", "yaw_left", "yaw_right"), rows):
            n = row[0]
            stats[f"{name}/samples"] = n
            if n:
                for key, value in zip(("style", "progress", "bonus", "target_speed", "speed_along"), row[1:]):
                    stats[f"{name}/{key}"] = value / n
        return stats


def frozen_pairs(pairs: torch.Tensor) -> torch.Tensor:
    """Hard negatives: hold an expert pose for both frames with all velocities zero."""
    frame = pairs[:, :AMP_FRAME_DIM].clone()
    frame[:, 12:30] = 0.0  # joint velocities and base twist
    frame[:, 45:57] = 0.0  # wheel-centre velocities
    return torch.cat((frame, frame), dim=1)


def frame_features(raw: torch.Tensor) -> torch.Tensor:
    """Dataset frames ``[..., 61]`` -> AMP features ``[..., 57]`` in the env leg order."""
    joint_pos = raw[..., 7:19][..., _LEG_PERM]
    joint_vel = raw[..., 37:49][..., _LEG_PERM]
    lin_vel = raw[..., 31:34]
    ang_vel = raw[..., 34:37]
    x, y, z, w = raw[..., 3], raw[..., 4], raw[..., 5], raw[..., 6]
    # gravity_b = -R^T[:, 2] for a unit quaternion (x, y, z, w).
    gravity = -torch.stack(
        (2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)), dim=-1
    )
    wheel_pos = raw[..., 19:31].reshape(*raw.shape[:-1], 4, 3)[..., list(_DATASET_LEG_TO_ENV), :]
    wheel_vel = raw[..., 49:61].reshape(*raw.shape[:-1], 4, 3)[..., list(_DATASET_LEG_TO_ENV), :]
    # The dataset lists legs FR, FL, HR, HL; index the env order explicitly.
    wheel_pos = wheel_pos.reshape(*raw.shape[:-1], 12)
    wheel_vel = wheel_vel.reshape(*raw.shape[:-1], 12)
    return torch.cat([joint_pos, joint_vel, lin_vel, ang_vel, gravity, wheel_pos, wheel_vel], dim=-1)


def mirror_features(feat: torch.Tensor) -> torch.Tensor:
    """Left/right mirror of AMP features (reflection y -> -y), env leg order fl, fr, hl, hr."""
    out = torch.empty_like(feat)

    def swap_legs(block: torch.Tensor, sign: float = 1.0) -> torch.Tensor:
        legs = block.reshape(*block.shape[:-1], 4, 3)
        legs = legs[..., [1, 0, 3, 2], :]
        return legs.reshape(block.shape) * sign

    # Joint angles/velocities: q_left = -q_right (design.md 1.4), including hipx.
    out[..., 0:12] = swap_legs(feat[..., 0:12], -1.0)
    out[..., 12:24] = swap_legs(feat[..., 12:24], -1.0)
    flip_vec = feat.new_tensor([1.0, -1.0, 1.0])  # y -> -y
    flip_axial = feat.new_tensor([-1.0, 1.0, -1.0])  # pseudovector under a y reflection
    out[..., 24:27] = feat[..., 24:27] * flip_vec
    out[..., 27:30] = feat[..., 27:30] * flip_axial
    out[..., 30:33] = feat[..., 30:33] * flip_vec
    for start in (33, 45):
        legs = feat[..., start : start + 12].reshape(*feat.shape[:-1], 4, 3)[..., [1, 0, 3, 2], :]
        out[..., start : start + 12] = (legs * flip_vec).reshape(*feat.shape[:-1], 12)
    return out


def load_reference(dataset_dir: str, clips: tuple[str, ...], mirror: bool) -> tuple[torch.Tensor, list[str]]:
    """Return transition pairs ``[N, 2 * AMP_FRAME_DIM]`` (frame t, frame t + 1) and their names."""
    pairs, names = [], []
    for clip in clips:
        path = os.path.join(dataset_dir, f"{clip}.json")
        with open(path) as handle:
            data = json.load(handle)
        raw = torch.tensor(data["Frames"], dtype=torch.float32)
        assert raw.shape[1] == 61, f"{path}: expected 61-D frames, got {raw.shape[1]}"
        assert abs(data["FrameDuration"] - 0.02) < 1e-9, f"{path}: frame duration != control period"
        feat = frame_features(raw)
        variants = [(clip, feat)]
        if mirror:
            variants.append((clip + "_mirror", mirror_features(feat)))
        for name, f in variants:
            pairs.append(torch.cat([f[:-1], f[1:]], dim=-1))
            names.append(name)
    return torch.cat(pairs, dim=0), names


@dataclass
class AmpStats:
    loss: float = 0.0
    expert_score: float = 0.0
    policy_score: float = 0.0
    expert_acc: float = 0.0
    policy_acc: float = 0.0
    frozen_score: float = 0.0
    grad_pen: float = 0.0


class Discriminator(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: tuple[int, ...]):
        super().__init__()
        layers: list[nn.Module] = []
        last = input_dim
        for width in hidden_dims:
            layers += [nn.Linear(last, width), nn.ReLU()]
            last = width
        self.trunk = nn.Sequential(*layers)
        self.logit = nn.Linear(last, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.logit(self.trunk(x)).squeeze(-1)


class AmpTrainer:
    """Discriminator, replay buffer and style reward."""

    def __init__(self, cfg, dataset_dir: str, device: str):
        self.cfg = cfg
        self.device = device
        if not 0 <= cfg.frozen_fraction < 1:
            raise ValueError("AMP frozen_fraction must be in [0, 1)")
        self.n_frozen = int(cfg.batch_size * cfg.frozen_fraction)
        self.n_policy = cfg.batch_size - self.n_frozen
        self.expert, names = load_reference(dataset_dir, tuple(cfg.clips), cfg.mirror)
        self.expert = self.expert.to(device)
        self.frozen = frozen_pairs(self.expert)
        self.clip_names = names

        frames = torch.cat([self.expert[:, :AMP_FRAME_DIM], self.expert[:, AMP_FRAME_DIM:]], dim=0)
        self.mean = frames.mean(dim=0)
        self.std = frames.std(dim=0).clamp(min=cfg.std_floor)

        self.disc = Discriminator(2 * AMP_FRAME_DIM, tuple(cfg.hidden_dims)).to(device)
        self.optimizer = torch.optim.Adam(self.disc.parameters(), lr=cfg.learning_rate)
        self.capacity = int(cfg.buffer_size)
        self.buffer = torch.zeros(self.capacity, 2 * AMP_FRAME_DIM, device=device)
        self.count = 0
        self.head = 0
        self._pending: list[torch.Tensor] = []

    # ------------------------------------------------------------------------------------------

    def _normalize(self, pair: torch.Tensor) -> torch.Tensor:
        mean = torch.cat([self.mean, self.mean])
        std = torch.cat([self.std, self.std])
        return ((pair - mean) / std).clamp(-10.0, 10.0)

    @torch.no_grad()
    def style_reward(self, prev: torch.Tensor, nxt: torch.Tensor) -> torch.Tensor:
        score = self.disc(self._normalize(torch.cat([prev, nxt], dim=-1)))
        return torch.clamp(1.0 - 0.25 * torch.square(score - 1.0), min=0.0)

    def collect(self, prev: torch.Tensor, nxt: torch.Tensor, mask: torch.Tensor) -> None:
        """Queue the masked policy transitions of one environment step."""
        if mask.any():
            self._pending.append(torch.cat([prev[mask], nxt[mask]], dim=-1))

    def _flush_pending(self) -> None:
        if not self._pending:
            return
        new = torch.cat(self._pending, dim=0)
        self._pending = []
        if new.shape[0] > self.capacity:
            new = new[torch.randperm(new.shape[0], device=self.device)[: self.capacity]]
        n = new.shape[0]
        first = min(n, self.capacity - self.head)
        self.buffer[self.head : self.head + first] = new[:first]
        if n > first:
            self.buffer[: n - first] = new[first:]
        self.head = (self.head + n) % self.capacity
        self.count = min(self.count + n, self.capacity)

    @property
    def ready(self) -> bool:
        return self.count >= self.cfg.min_buffer

    def _sample_negatives(self) -> torch.Tensor:
        """Replay first (including mirrored failures), then stationary reference poses."""
        policy = self.buffer[torch.randint(self.count, (self.n_policy,), device=self.device)]
        if self.cfg.mirror and self.n_policy >= 2:
            # Draws are exchangeable. Reflect both frames of half of the sampled pairs.
            half = self.n_policy // 2
            policy[:half] = mirror_features(policy[:half].view(half, 2, AMP_FRAME_DIM)).flatten(1)
        if not self.n_frozen:
            return policy
        idx = torch.randint(self.frozen.shape[0], (self.n_frozen,), device=self.device)
        return torch.cat((policy, self.frozen[idx]), dim=0)

    def update(self) -> AmpStats:
        self._flush_pending()
        stats = AmpStats()
        if not self.ready:
            return stats
        cfg = self.cfg
        for _ in range(cfg.updates_per_iter):
            negatives = self._normalize(self._sample_negatives())
            expert = self.expert[torch.randint(0, self.expert.shape[0], (cfg.batch_size,), device=self.device)]
            expert = self._normalize(expert)
            if cfg.input_noise > 0.0:
                negatives = negatives + cfg.input_noise * torch.randn_like(negatives)
                expert = expert + cfg.input_noise * torch.randn_like(expert)
            expert.requires_grad_(True)

            d_expert = self.disc(expert)
            d_negative = self.disc(negatives)
            d_policy = d_negative[:self.n_policy]
            if self.n_frozen:
                stats.frozen_score += d_negative[self.n_policy:].mean().item()
            loss_gan = 0.5 * (torch.square(d_expert - 1.0).mean() + torch.square(d_negative + 1.0).mean())
            grad = torch.autograd.grad(d_expert.sum(), expert, create_graph=True)[0]
            grad_pen = grad.square().sum(dim=-1).mean()
            loss = loss_gan + 0.5 * cfg.grad_penalty * grad_pen + cfg.logit_decay * self.disc.logit.weight.square().sum()

            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()

            stats.loss += loss.item()
            stats.expert_score += d_expert.mean().item()
            stats.policy_score += d_policy.mean().item()
            stats.expert_acc += (d_expert > 0).float().mean().item()
            stats.policy_acc += (d_policy < 0).float().mean().item()
            stats.grad_pen += grad_pen.item()
        n = cfg.updates_per_iter
        for key in stats.__dataclass_fields__:
            setattr(stats, key, getattr(stats, key) / n)
        return stats

    # ------------------------------------------------------------------------------------------

    def state_dict(self) -> dict:
        return {
            "disc": self.disc.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "mean": self.mean,
            "std": self.std,
        }

    def load_state_dict(self, state: dict) -> None:
        self.disc.load_state_dict(state["disc"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.mean = state["mean"].to(self.device)
        self.std = state["std"].to(self.device)
