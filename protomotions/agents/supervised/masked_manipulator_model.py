# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MaskedManipulator student architectures (Tessler et al., SIGGRAPH Asia 2025, Fig. 4).

All three are trained by :class:`SupervisedAgent` with DAgger-style online
distillation from the MimicManipulator teacher (or behavior cloning on teacher
rollouts when ``rollout_actor=EXPERT``, the paper's "offline" baseline).

* :class:`DeterministicStudentModel` - transformer -> MLP -> mean action.
* :class:`MaskedManipulatorCVAEModel` - MaskedMimic learned-prior C-VAE, with the
  paper's change that the residual encoder is given the prior's output
  ``N(mu_prior, sigma_prior)`` (configure the encoder with ``prior_mu`` /
  ``prior_logvar`` in its ``in_keys``).
* :class:`DiffusionStudentModel` - DDPM-trained, DDIM-sampled action diffusion;
  the transformer gets two extra tokens (noisy action, diffusion timestep).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import torch
from tensordict import TensorDict

from protomotions.agents.base_agent.config import BaseModelConfig, OptimizerConfig
from protomotions.agents.base_agent.model import BaseModel
from protomotions.agents.common.config import ModuleContainerConfig
from protomotions.agents.supervised.masked_mimic_model import MaskedMimicModel
from protomotions.utils.hydra_replacement import get_class

NOISY_ACTION_KEY = "diffusion_noisy_action"
TIMESTEP_KEY = "diffusion_timestep"
EPS_KEY = "diffusion_eps"


# =============================================================================
# Deterministic
# =============================================================================


@dataclass
class DeterministicStudentConfig(BaseModelConfig):
    _target_: str = (
        "protomotions.agents.supervised.masked_manipulator_model.DeterministicStudentModel"
    )
    network: ModuleContainerConfig = field(default_factory=ModuleContainerConfig)
    optimizer: OptimizerConfig = field(default_factory=lambda: OptimizerConfig(lr=2e-5))


class DeterministicStudentModel(BaseModel):
    def __init__(self, config: DeterministicStudentConfig):
        super().__init__(config)
        self._network = get_class(config.network._target_)(config=config.network)
        self.in_keys = list(self._network.in_keys)
        self.out_keys = ["action", "mean_action"]

    def forward(self, tensordict: TensorDict, log_internals: bool = False) -> TensorDict:
        tensordict = self._network(tensordict)
        action = tensordict[self._network.out_keys[0]]
        tensordict["action"] = action
        tensordict["mean_action"] = action
        return tensordict


# =============================================================================
# C-VAE
# =============================================================================


class MaskedManipulatorCVAEModel(MaskedMimicModel):
    """MaskedMimic C-VAE whose residual encoder also observes the prior output."""

    def __init__(self, config):
        super().__init__(config)
        produced = set(self._prior.out_keys)
        self.in_keys = [k for k in self.in_keys if k not in produced]

    def get_inference_in_keys(self) -> list:
        produced = set(self._prior.out_keys)
        return [k for k in super().get_inference_in_keys() if k not in produced]


# =============================================================================
# Diffusion
# =============================================================================


@dataclass
class DiffusionStudentConfig(BaseModelConfig):
    _target_: str = (
        "protomotions.agents.supervised.masked_manipulator_model.DiffusionStudentModel"
    )
    # Denoiser: reads observations + NOISY_ACTION_KEY + TIMESTEP_KEY, writes EPS_KEY.
    network: ModuleContainerConfig = field(default_factory=ModuleContainerConfig)
    num_actions: int = 153
    num_train_timesteps: int = 100
    num_inference_steps: int = 10
    timestep_embedding_dim: int = 64
    beta_start: float = 1e-4
    beta_end: float = 2e-2
    action_norm_momentum: float = 1e-3
    clip_sample: float = 5.0
    optimizer: OptimizerConfig = field(default_factory=lambda: OptimizerConfig(lr=2e-5))


class DiffusionStudentModel(BaseModel):
    """Epsilon-prediction DDPM policy conditioned on state and sparse goals.

    During ``SupervisedAgent`` optimization the batch carries ``expert_actions``;
    the model then performs one noising step and stores the epsilon prediction
    and target, and :meth:`compute_model_loss` returns the denoising MSE.
    Otherwise (rollout / evaluation) it runs DDIM sampling from pure noise.
    """

    def __init__(self, config: DiffusionStudentConfig):
        super().__init__(config)
        self._network = get_class(config.network._target_)(config=config.network)
        produced = {NOISY_ACTION_KEY, TIMESTEP_KEY}
        self.in_keys = [k for k in self._network.in_keys if k not in produced]
        self.out_keys = ["action", "mean_action"]

        betas = torch.linspace(
            config.beta_start, config.beta_end, config.num_train_timesteps
        )
        alphas_cumprod = torch.cumprod(1.0 - betas, dim=0)
        self.register_buffer("alphas_cumprod", alphas_cumprod, persistent=False)
        self.register_buffer("action_mean", torch.zeros(config.num_actions))
        self.register_buffer("action_var", torch.ones(config.num_actions))
        self.register_buffer("action_stats_init", torch.zeros(()))

    # -------------------------------------------------------------- helpers
    def _timestep_embedding(self, t: torch.Tensor) -> torch.Tensor:
        half = self.config.timestep_embedding_dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float) / half
        )
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)

    def _eps(self, tensordict: TensorDict, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        tensordict[NOISY_ACTION_KEY] = x
        tensordict[TIMESTEP_KEY] = self._timestep_embedding(t)
        tensordict = self._network(tensordict)
        return tensordict[self._network.out_keys[0]]

    def _normalize(self, a):
        return (a - self.action_mean) / torch.sqrt(self.action_var + 1e-5)

    def _denormalize(self, a):
        return a * torch.sqrt(self.action_var + 1e-5) + self.action_mean

    @torch.no_grad()
    def _update_action_stats(self, a: torch.Tensor):
        mean, var = a.mean(0), a.var(0, unbiased=False)
        if self.action_stats_init.item() == 0:
            self.action_mean.copy_(mean)
            self.action_var.copy_(var.clamp(min=1e-4))
            self.action_stats_init.fill_(1.0)
        else:
            m = self.config.action_norm_momentum
            self.action_mean.lerp_(mean, m)
            self.action_var.lerp_(var.clamp(min=1e-4), m)

    # -------------------------------------------------------------- sampling
    @torch.no_grad()
    def sample(self, tensordict: TensorDict) -> torch.Tensor:
        cfg = self.config
        batch = tensordict.batch_size[0]
        device = self.alphas_cumprod.device
        x = torch.randn(batch, cfg.num_actions, device=device)
        steps = torch.linspace(
            cfg.num_train_timesteps - 1, 0, cfg.num_inference_steps, device=device
        ).round().long()
        for i, t in enumerate(steps):
            ab = self.alphas_cumprod[t]
            ab_prev = (
                self.alphas_cumprod[steps[i + 1]]
                if i + 1 < len(steps)
                else torch.ones((), device=device)
            )
            eps = self._eps(tensordict, x, t.expand(batch))
            x0 = (x - torch.sqrt(1 - ab) * eps) / torch.sqrt(ab)
            x0 = x0.clamp(-cfg.clip_sample, cfg.clip_sample)
            eps = (x - torch.sqrt(ab) * x0) / torch.sqrt(1 - ab)
            x = torch.sqrt(ab_prev) * x0 + torch.sqrt(1 - ab_prev) * eps  # DDIM (eta=0)
        return self._denormalize(x)

    def forward(self, tensordict: TensorDict, log_internals: bool = False) -> TensorDict:
        if "expert_actions" in tensordict.keys():
            target = tensordict["expert_actions"]
            if self.training:
                self._update_action_stats(target)
            x0 = self._normalize(target)
            batch = x0.shape[0]
            t = torch.randint(
                0, self.config.num_train_timesteps, (batch,), device=x0.device
            )
            noise = torch.randn_like(x0)
            ab = self.alphas_cumprod[t].unsqueeze(-1)
            xt = torch.sqrt(ab) * x0 + torch.sqrt(1 - ab) * noise
            tensordict["diffusion_eps_pred"] = self._eps(tensordict, xt, t)
            tensordict["diffusion_eps_target"] = noise
            # Placeholders so generic buffers / logging keep working.
            tensordict["action"] = target
            tensordict["mean_action"] = target
            return tensordict
        action = self.sample(tensordict)
        tensordict["action"] = action
        tensordict["mean_action"] = action
        return tensordict

    def compute_model_loss(
        self,
        tensordict: Optional[TensorDict],
        current_epoch: int,
        zero_loss: torch.Tensor,
        log_prefix: str = "model",
    ) -> Tuple[torch.Tensor, Dict]:
        if tensordict is None or "diffusion_eps_pred" not in tensordict.keys():
            return zero_loss * 0.0, {}
        loss = torch.nn.functional.mse_loss(
            tensordict["diffusion_eps_pred"], tensordict["diffusion_eps_target"]
        )
        return loss, {f"{log_prefix}/diffusion_loss": loss.detach()}
