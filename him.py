# Copyright (c) 2026, redDog RL contributors.
# SPDX-License-Identifier: BSD-3-Clause

"""HIM-59 estimator, actor-critic and PPO trainer.

Architecture and losses follow ``docs/design.md`` section 3 and the HIM reference in
``HIMLoco/rsl_rl/rsl_rl/modules/{him_estimator,him_actor_critic}.py``.  The 59-D frame is the
K204 one, newest frame first in the 354-D history; the actor input is
``current 59 + predicted velocity 3 + latent 16 = 78``.
"""

from __future__ import annotations

import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:  # tensorboard is optional for play/export only
    SummaryWriter = None

FRAME_DIM = 59
VELOCITY_SLICE = slice(53, 56)  # critic layout: 53 M20 dims, then true base linear velocity


def get_activation(name: str) -> nn.Module:
    activations = {
        "elu": nn.ELU,
        "relu": nn.ReLU,
        "selu": nn.SELU,
        "silu": nn.SiLU,
        "lrelu": nn.LeakyReLU,
        "tanh": nn.Tanh,
    }
    if name not in activations:
        raise ValueError(f"Unsupported activation: {name}")
    return activations[name]()


def _mlp(input_dim: int, hidden_dims: tuple[int, ...], output_dim: int, activation: str) -> nn.Sequential:
    layers: list[nn.Module] = []
    dim = input_dim
    for hidden in hidden_dims:
        layers += [nn.Linear(dim, hidden), get_activation(activation)]
        dim = hidden
    layers.append(nn.Linear(dim, output_dim))
    return nn.Sequential(*layers)


@torch.no_grad()
def sinkhorn(out: torch.Tensor, eps: float = 0.05, iters: int = 3) -> torch.Tensor:
    """HIMLoco's Sinkhorn normalization."""
    q = torch.exp(out / eps).T
    k, b = q.shape[0], q.shape[1]
    q /= q.sum()
    for _ in range(iters):
        q /= torch.sum(q, dim=1, keepdim=True)
        q /= k
        q /= torch.sum(q, dim=0, keepdim=True)
        q /= b
    return (q * b).T


class HimEstimator(nn.Module):
    """354 -> 128 -> 64 -> 19 (3 velocity + 16 latent), target 59 -> 128 -> 64 -> 16."""

    def __init__(
        self,
        history_length: int = 6,
        frame_dim: int = FRAME_DIM,
        latent_dim: int = 16,
        encoder_hidden_dims: tuple[int, int] = (128, 64),
        target_hidden_dims: tuple[int, int] = (128, 64),
        num_prototype: int = 32,
        temperature: float = 3.0,
        sinkhorn_eps: float = 0.05,
        sinkhorn_iters: int = 3,
        learning_rate: float = 1.0e-3,
        max_grad_norm: float = 10.0,
        activation: str = "elu",
    ):
        super().__init__()
        self.history_length = history_length
        self.frame_dim = frame_dim
        self.latent_dim = latent_dim
        self.temperature = temperature
        self.sinkhorn_eps = sinkhorn_eps
        self.sinkhorn_iters = sinkhorn_iters
        self.max_grad_norm = max_grad_norm

        self.encoder = _mlp(history_length * frame_dim, encoder_hidden_dims, latent_dim + 3, activation)
        self.target = _mlp(frame_dim, target_hidden_dims, latent_dim, activation)
        self.proto = nn.Embedding(num_prototype, latent_dim)
        self.optimizer = torch.optim.Adam(self.parameters(), lr=learning_rate)

    def encode(self, history: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        parts = self.encoder(history)
        velocity, latent = parts[..., :3], parts[..., 3:]
        latent = F.normalize(latent, dim=-1, p=2, eps=1e-12)
        return velocity, latent

    def update(
        self,
        history: torch.Tensor,
        target_input: torch.Tensor,
        velocity_label: torch.Tensor,
        learning_rate: float | None = None,
    ) -> tuple[float, float]:
        if learning_rate is not None:
            for group in self.optimizer.param_groups:
                group["lr"] = learning_rate

        velocity, latent_s = self.encode(history)
        latent_t = F.normalize(self.target(target_input), dim=-1, p=2, eps=1e-12)

        with torch.no_grad():
            self.proto.weight.copy_(F.normalize(self.proto.weight, dim=-1, p=2, eps=1e-12))
        scores_s = latent_s @ self.proto.weight.T
        scores_t = latent_t @ self.proto.weight.T
        with torch.no_grad():
            q_s = sinkhorn(scores_s, self.sinkhorn_eps, self.sinkhorn_iters)
            q_t = sinkhorn(scores_t, self.sinkhorn_eps, self.sinkhorn_iters)

        log_p_s = F.log_softmax(scores_s / self.temperature, dim=-1)
        log_p_t = F.log_softmax(scores_t / self.temperature, dim=-1)
        swap_loss = -0.5 * (q_s * log_p_t + q_t * log_p_s).mean()
        estimation_loss = F.mse_loss(velocity, velocity_label)
        loss = estimation_loss + swap_loss
        if not torch.isfinite(loss):
            self.optimizer.zero_grad(set_to_none=True)
            return 0.0, 0.0

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = nn.utils.clip_grad_norm_(self.parameters(), self.max_grad_norm)
        if not torch.isfinite(grad_norm):
            self.optimizer.zero_grad(set_to_none=True)
            return 0.0, 0.0
        self.optimizer.step()
        return estimation_loss.item(), swap_loss.item()


class HimActor(nn.Module):
    """The deployable network: estimator + 78 -> 512 -> 256 -> 128 -> 16 actor."""

    def __init__(
        self,
        history_length: int = 6,
        frame_dim: int = FRAME_DIM,
        latent_dim: int = 16,
        encoder_hidden_dims: tuple[int, int] = (128, 64),
        target_hidden_dims: tuple[int, int] = (128, 64),
        actor_hidden_dims: tuple[int, int, int] = (512, 256, 128),
        num_actions: int = 16,
        activation: str = "elu",
        init_noise_std: float = 1.0,
        num_prototype: int = 32,
        temperature: float = 3.0,
        sinkhorn_eps: float = 0.05,
        sinkhorn_iters: int = 3,
        estimator_learning_rate: float = 1.0e-3,
        estimator_max_grad_norm: float = 10.0,
    ):
        super().__init__()
        self.frame_dim = frame_dim
        self.estimator = HimEstimator(
            history_length=history_length,
            frame_dim=frame_dim,
            latent_dim=latent_dim,
            encoder_hidden_dims=encoder_hidden_dims,
            target_hidden_dims=target_hidden_dims,
            num_prototype=num_prototype,
            temperature=temperature,
            sinkhorn_eps=sinkhorn_eps,
            sinkhorn_iters=sinkhorn_iters,
            learning_rate=estimator_learning_rate,
            max_grad_norm=estimator_max_grad_norm,
            activation=activation,
        )
        self.actor = _mlp(frame_dim + 3 + latent_dim, actor_hidden_dims, num_actions, activation)
        self.log_std = nn.Parameter(torch.zeros(num_actions))
        with torch.no_grad():
            self.log_std.fill_(math.log(init_noise_std))

    def mean(self, history: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            velocity, latent = self.estimator.encode(history)
        return self.actor(torch.cat([history[:, : self.frame_dim], velocity, latent], dim=-1))

    def distribution(self, history: torch.Tensor) -> Normal:
        mean = self.mean(history)
        # Keep the action scale away from 0 and away from overflow even if the parameter drifts.
        std = self.log_std.clamp(-5.0, 2.0).exp().expand_as(mean)
        # The training loop checks every distribution and skips non-finite minibatches; validating
        # here would raise before that check can act on a single bad batch.
        return Normal(mean, std, validate_args=False)

    def act_deterministic(self, history: torch.Tensor) -> torch.Tensor:
        return self.mean(history)


class HimCritic(nn.Module):
    """243 -> 512 -> 256 -> 128 -> 1."""

    def __init__(self, critic_obs_dim: int = 243, hidden_dims: tuple[int, int, int] = (512, 256, 128), activation: str = "elu"):
        super().__init__()
        self.critic = _mlp(critic_obs_dim, hidden_dims, 1, activation)

    def forward(self, critic_obs: torch.Tensor) -> torch.Tensor:
        return self.critic(critic_obs).squeeze(-1)


class HimPPO:
    """PPO with the HIM estimator auxiliary loss, matching design.md section 3.2."""

    def __init__(self, actor: HimActor, critic: HimCritic, cfg, device: str = "cuda:0"):
        self.actor = actor.to(device)
        self.critic = critic.to(device)
        self.cfg = cfg
        self.device = device
        self.learning_rate = cfg.learning_rate

        self._policy_parameters = [
            *self.actor.actor.parameters(),
            self.actor.log_std,
            *self.critic.parameters(),
        ]
        self.policy_optimizer = torch.optim.Adam(self._policy_parameters, lr=cfg.learning_rate)
        self._reset_buffers()

    # --------------------------------------------------------------------------------------------
    # Rollout
    # --------------------------------------------------------------------------------------------

    def _reset_buffers(self):
        self._history: list[torch.Tensor] = []
        self._critic_obs: list[torch.Tensor] = []
        self._actions: list[torch.Tensor] = []
        self._log_probs: list[torch.Tensor] = []
        self._values: list[torch.Tensor] = []
        self._mu: list[torch.Tensor] = []
        self._sigma: list[torch.Tensor] = []
        self._rewards: list[torch.Tensor] = []
        self._dones: list[torch.Tensor] = []
        self._targets: list[torch.Tensor] = []
        self._velocities: list[torch.Tensor] = []

    @staticmethod
    def _snapshot(params) -> list[torch.Tensor]:
        return [p.detach().clone() for p in params]

    @staticmethod
    def _restore(params, snapshot, optimizer) -> None:
        with torch.no_grad():
            for parameter, saved in zip(params, snapshot):
                parameter.copy_(saved)
        # The moments for the poisoned parameters are not trustworthy after a NaN step.
        optimizer.state.clear()

    @staticmethod
    def _finite(params) -> bool:
        return all(torch.isfinite(parameter).all() for parameter in params)

    @torch.no_grad()
    def act(self, obs: dict) -> torch.Tensor:
        history = obs["policy"].to(self.device)
        critic_obs = obs["critic"].to(self.device)
        distribution = self.actor.distribution(history)
        if not (
            torch.isfinite(history).all()
            and torch.isfinite(distribution.mean).all()
            and torch.isfinite(distribution.stddev).all()
        ):
            raise FloatingPointError("non-finite policy observation or action distribution")
        actions = torch.clamp(distribution.sample(), -100.0, 100.0)
        log_prob = distribution.log_prob(actions).sum(dim=-1)
        value = self.critic(critic_obs)

        self._history.append(history)
        self._critic_obs.append(critic_obs)
        self._actions.append(actions)
        self._log_probs.append(log_prob)
        self._values.append(value)
        self._mu.append(distribution.mean)
        self._sigma.append(distribution.stddev)
        return actions

    @torch.no_grad()
    def act_deterministic(self, obs: dict) -> torch.Tensor:
        return self.actor.act_deterministic(obs["policy"].to(self.device))

    @torch.no_grad()
    def process_env_step(self, next_obs: dict, rewards: torch.Tensor, terminated: torch.Tensor, time_outs: torch.Tensor):
        """Record the target ``o_{t+1}`` (terminal frame for reset envs) and the reward."""
        next_policy = next_obs["policy"].to(self.device)
        next_critic = next_obs["critic"].to(self.device)

        velocity_label = next_critic[:, VELOCITY_SLICE] * self.cfg.velocity_scale
        target_input = torch.cat([next_policy[:, 3 : self.actor.frame_dim], velocity_label], dim=-1)

        step_reward = rewards.to(self.device) + self.cfg.gamma * self._values[-1] * time_outs.to(self.device).float()
        self._rewards.append(step_reward)
        self._dones.append((terminated | time_outs).to(self.device).float())
        self._targets.append(target_input)
        self._velocities.append(velocity_label)

    @torch.no_grad()
    def compute_returns(self, last_obs: dict):
        values = torch.stack(self._values)
        rewards = torch.stack(self._rewards)
        dones = torch.stack(self._dones)
        last_value = self.critic(last_obs["critic"].to(self.device))

        advantages = torch.zeros_like(values)
        returns = torch.zeros_like(values)
        running = torch.zeros_like(values[0])
        for step in reversed(range(values.shape[0])):
            next_value = last_value if step == values.shape[0] - 1 else values[step + 1]
            non_terminal = 1.0 - dones[step]
            delta = rewards[step] + self.cfg.gamma * non_terminal * next_value - values[step]
            running = delta + self.cfg.gamma * self.cfg.lam * non_terminal * running
            returns[step] = running + values[step]
        advantages = returns - values
        self._returns = returns
        self._advantages = advantages

    # --------------------------------------------------------------------------------------------
    # Update
    # --------------------------------------------------------------------------------------------

    def update(self) -> dict[str, float]:
        cfg = self.cfg
        num_steps = len(self._rewards)
        num_envs = self._rewards[0].shape[0]
        batch_size = num_steps * num_envs

        history = torch.stack(self._history).reshape(batch_size, -1)
        critic_obs = torch.stack(self._critic_obs).reshape(batch_size, -1)
        actions = torch.stack(self._actions).reshape(batch_size, -1)
        old_log_probs = torch.stack(self._log_probs).reshape(batch_size)
        old_values = torch.stack(self._values).reshape(batch_size)
        old_mu = torch.stack(self._mu).reshape(batch_size, -1)
        old_sigma = torch.stack(self._sigma).reshape(batch_size, -1)
        targets = torch.stack(self._targets).reshape(batch_size, -1)
        velocities = torch.stack(self._velocities).reshape(batch_size, -1)
        returns = self._returns.reshape(batch_size)
        advantages = self._advantages.reshape(batch_size)
        if cfg.normalize_advantage:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        stats = {
            "value_loss": 0.0,
            "surrogate_loss": 0.0,
            "entropy": 0.0,
            "estimation_loss": 0.0,
            "swap_loss": 0.0,
            "kl": 0.0,
            "grad_norm": 0.0,
            "ratio_max": 0.0,
            "skipped": 0.0,
        }
        updates = 0
        policy_snapshot = self._snapshot(self._policy_parameters)
        estimator_snapshot = self._snapshot(self.actor.estimator.parameters())

        for _ in range(cfg.num_learning_epochs):
            permutation = torch.randperm(batch_size, device=self.device)
            for idx in torch.chunk(permutation, cfg.num_mini_batches):
                hist_b = history[idx]
                critic_b = critic_obs[idx]
                action_b = actions[idx]
                old_log_prob_b = old_log_probs[idx]
                old_mu_b = old_mu[idx]
                old_sigma_b = old_sigma[idx]
                target_b = targets[idx]
                velocity_b = velocities[idx]
                returns_b = returns[idx]
                advantages_b = advantages[idx]
                old_values_b = old_values[idx]

                distribution = self.actor.distribution(hist_b)
                log_prob = distribution.log_prob(action_b).sum(dim=-1)
                entropy = distribution.entropy().sum(dim=-1)
                value = self.critic(critic_b)

                # A single non-finite minibatch must never reach the optimizer: its gradient can
                # be inf/NaN, and clip_grad_norm_ would turn that into NaN weights.
                if not (
                    torch.isfinite(distribution.mean).all()
                    and torch.isfinite(distribution.stddev).all()
                    and torch.isfinite(log_prob).all()
                    and torch.isfinite(entropy).all()
                    and torch.isfinite(value).all()
                    and torch.isfinite(old_log_prob_b).all()
                    and torch.isfinite(old_mu_b).all()
                    and torch.isfinite(old_sigma_b).all()
                    and torch.isfinite(returns_b).all()
                    and torch.isfinite(advantages_b).all()
                    and torch.isfinite(old_values_b).all()
                ):
                    stats["skipped"] += 1
                    continue

                with torch.no_grad():
                    kl = torch.sum(
                        torch.log(distribution.stddev / old_sigma_b + 1e-5)
                        + (torch.square(old_sigma_b) + torch.square(old_mu_b - distribution.mean))
                        / (2.0 * torch.square(distribution.stddev))
                        - 0.5,
                        dim=-1,
                    ).mean()
                    if not torch.isfinite(kl):
                        stats["skipped"] += 1
                        continue
                    stats["kl"] += kl.item()
                    if cfg.schedule == "adaptive":
                        if kl > cfg.desired_kl * 2.0:
                            self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                        elif kl < cfg.desired_kl / 2.0 and kl > 0.0:
                            self.learning_rate = min(1e-2, self.learning_rate * 1.5)
                        for group in self.policy_optimizer.param_groups:
                            group["lr"] = self.learning_rate

                estimation_loss, swap_loss = self.actor.estimator.update(
                    hist_b, target_b, velocity_b, learning_rate=self.learning_rate
                )
                if not self._finite(self.actor.estimator.parameters()):
                    self._restore(
                        self.actor.estimator.parameters(),
                        estimator_snapshot,
                        self.actor.estimator.optimizer,
                    )
                    stats["skipped"] += 1
                    continue

                # Clamp the log ratio before exp: a bad sample cannot produce an infinite PPO ratio.
                log_ratio = (log_prob - old_log_prob_b).clamp(-20.0, 20.0)
                ratio = torch.exp(log_ratio)
                surrogate = -advantages_b * ratio
                surrogate_clipped = -advantages_b * torch.clamp(ratio, 1.0 - cfg.clip_param, 1.0 + cfg.clip_param)
                surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

                value_clipped = old_values_b + (value - old_values_b).clamp(-cfg.clip_param, cfg.clip_param)
                value_loss = torch.max((value - returns_b).pow(2), (value_clipped - returns_b).pow(2)).mean()
                loss = surrogate_loss + cfg.value_loss_coef * value_loss - cfg.entropy_coef * entropy.mean()

                if not torch.isfinite(loss):
                    stats["skipped"] += 1
                    continue

                self.policy_optimizer.zero_grad(set_to_none=True)
                loss.backward()
                grad_norm = nn.utils.clip_grad_norm_(self._policy_parameters, cfg.max_grad_norm)
                if not torch.isfinite(grad_norm):
                    self.policy_optimizer.zero_grad(set_to_none=True)
                    stats["skipped"] += 1
                    continue
                self.policy_optimizer.step()
                if not self._finite(self._policy_parameters):
                    self._restore(self._policy_parameters, policy_snapshot, self.policy_optimizer)
                    stats["skipped"] += 1
                    continue
                with torch.no_grad():
                    self.actor.log_std.clamp_(-5.0, 2.0)

                updates += 1
                stats["value_loss"] += value_loss.item()
                stats["surrogate_loss"] += surrogate_loss.item()
                stats["entropy"] += entropy.mean().item()
                stats["estimation_loss"] += estimation_loss
                stats["swap_loss"] += swap_loss
                stats["grad_norm"] += grad_norm.item()
                stats["ratio_max"] = max(stats["ratio_max"], ratio.max().item())

        num_updates = max(updates, 1)
        for key in ["value_loss", "surrogate_loss", "entropy", "estimation_loss", "swap_loss", "kl", "grad_norm"]:
            stats[key] /= num_updates
        stats["learning_rate"] = self.learning_rate
        stats["log_std_min"] = self.actor.log_std.min().item()
        stats["log_std_max"] = self.actor.log_std.max().item()

        self._reset_buffers()
        del self._returns, self._advantages
        return stats

    # --------------------------------------------------------------------------------------------
    # Checkpoints
    # --------------------------------------------------------------------------------------------

    def state_dict(self) -> dict:
        return {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "policy_optimizer": self.policy_optimizer.state_dict(),
            "estimator_optimizer": self.actor.estimator.optimizer.state_dict(),
            "learning_rate": self.learning_rate,
        }

    def load_state_dict(self, state: dict):
        self.actor.load_state_dict(state["actor"])
        self.critic.load_state_dict(state["critic"])
        self.policy_optimizer.load_state_dict(state["policy_optimizer"])
        self.actor.estimator.optimizer.load_state_dict(state["estimator_optimizer"])
        self.learning_rate = state.get("learning_rate", self.cfg.learning_rate)


# ------------------------------------------------------------------------------------------------
# ONNX export
# ------------------------------------------------------------------------------------------------


class HimPolicyONNX(nn.Module):
    """Encoder + L2 latent + actor, input [batch, 354], output [batch, 16]."""

    def __init__(self, actor: HimActor):
        super().__init__()
        self.encoder = copy.deepcopy(actor.estimator.encoder)
        self.actor = copy.deepcopy(actor.actor)
        self.frame_dim = actor.frame_dim

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        parts = self.encoder(obs)
        velocity, latent = parts[..., :3], F.normalize(parts[..., 3:], dim=-1, p=2, eps=1e-12)
        return self.actor(torch.cat([obs[:, : self.frame_dim], velocity, latent], dim=-1))


def build_onnx_model(actor: HimActor) -> HimPolicyONNX:
    model = HimPolicyONNX(actor)
    model.eval()
    return model


def read_log_dir(path: str):
    """Create a TensorBoard writer; returns None when tensorboard is unavailable."""
    if SummaryWriter is None:
        return None
    return SummaryWriter(path)
