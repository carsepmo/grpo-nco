from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from rl4co.envs.common.base import RL4COEnvBase
from rl4co.models.rl.common.base import RL4COLitModule
from rl4co.utils.ops import batchify, unbatchify
from rl4co.utils.pylogger import get_pylogger

log = get_pylogger(__name__)


def _flatten_grouped_tensor(x_bg: torch.Tensor) -> torch.Tensor:
    """Convert [B, G, ...] back to RL4CO batchified layout [B*G, ...]."""
    dims = list(range(x_bg.dim()))
    perm = [1, 0] + dims[2:]
    return x_bg.permute(*perm).contiguous().view(-1, *x_bg.shape[2:])


class GRPO(RL4COLitModule):
    """Group Relative Policy Optimization for RL4CO (outcome supervision only).

    This version is intentionally aligned with RL4CO's current PPO design:
    - constructive autoregressive decoding is treated at the algorithm level as a sequence-level decision
    - one rollout batch is collected with the old policy
    - the same sampled actions are re-evaluated for multiple inner epochs
    - PPO clipping is applied on sequence-level log-probability ratios

    The difference with PPO is that the critic/value head is removed and
    advantages are estimated from intra-group reward normalization.
    """

    def __init__(
        self,
        env: RL4COEnvBase,
        policy: nn.Module,
        group_size: int = 4,
        clip_range: float = 0.2,
        ppo_epochs: int = 2,
        mini_batch_size: int | float = 0.25,
        entropy_lambda: float = 0.0,
        normalize_adv: bool = False,
        max_grad_norm: float = 0.5,
        adv_std_min: float = 1e-3,
        rollout_temperature: float = 1.0,
        metrics: dict | None = None,
        **kwargs,
    ):
        metrics = metrics or {
            "train": ["reward", "loss", "surrogate_loss", "entropy", "kl", "temperature"],
            "val": ["reward"],
            "test": ["reward"],
        }
        super().__init__(env, policy, metrics=metrics, **kwargs)
        self.save_hyperparameters(logger=False, ignore=["env", "policy"])
        self.automatic_optimization = False

        if group_size < 2:
            raise ValueError("GRPO requires group_size >= 2")

        if isinstance(mini_batch_size, float) and (mini_batch_size <= 0 or mini_batch_size > 1):
            log.warning("mini_batch_size float must be in (0,1]; defaulting to 0.25")
            mini_batch_size = 0.25
        if isinstance(mini_batch_size, int) and mini_batch_size <= 0:
            log.warning("mini_batch_size int must be positive; defaulting to 128")
            mini_batch_size = 128

        self.grpo_cfg = {
            "group_size": int(group_size),
            "clip_range": float(clip_range),
            "ppo_epochs": int(ppo_epochs),
            "mini_batch_size": mini_batch_size,
            "entropy_lambda": float(entropy_lambda),
            "normalize_adv": bool(normalize_adv),
            "max_grad_norm": float(max_grad_norm),
            "adv_std_min": float(adv_std_min),
            "rollout_temperature": float(rollout_temperature),
        }
        self._current_temperature = float(rollout_temperature)

    def configure_optimizers(self):
        return super().configure_optimizers(self.policy.parameters())

    def on_train_epoch_end(self):
        super().on_train_epoch_end()
        try:
            sch = self.lr_schedulers()
        except Exception:
            sch = None
        if isinstance(sch, torch.optim.lr_scheduler.MultiStepLR):
            sch.step()

    def _resolve_mini_batch_size(self, batch_size: int) -> int:
        mini_batch_size = self.grpo_cfg["mini_batch_size"]
        if isinstance(mini_batch_size, float):
            mini_batch_size = max(1, int(batch_size * mini_batch_size))
        elif isinstance(mini_batch_size, int):
            mini_batch_size = mini_batch_size
        else:
            raise ValueError("mini_batch_size must be an integer or a float.")
        return min(mini_batch_size, batch_size)

    def _compute_group_advantages(self, reward: torch.Tensor) -> torch.Tensor:
        group_size = self.grpo_cfg["group_size"]
        reward_bg = unbatchify(reward, group_size)  # [B, G]
        mean_b = reward_bg.mean(dim=1, keepdim=True)
        std_b = reward_bg.std(dim=1, keepdim=True, unbiased=False).clamp_min(self.grpo_cfg["adv_std_min"])
        adv_bg = (reward_bg - mean_b) / std_b

        if self.grpo_cfg["normalize_adv"]:
            adv_mean = adv_bg.mean()
            adv_std = adv_bg.std(unbiased=False).clamp_min(1e-8)
            adv_bg = (adv_bg - adv_mean) / adv_std

        return _flatten_grouped_tensor(adv_bg)

    def shared_step(self, batch: Any, batch_idx: int, phase: str, dataloader_idx: int = None):
        if phase != "train":
            td = self.env.reset(batch)
            out = self.policy(td, self.env, phase=phase)
            metrics = self.log_metrics(out, phase, dataloader_idx=dataloader_idx)
            return {"loss": out.get("loss", None), **metrics}

        temperature = float(getattr(self, "_current_temperature", self.grpo_cfg["rollout_temperature"]))
        group_size = self.grpo_cfg["group_size"]

        with torch.no_grad():
            td = self.env.reset(batch)
            td_group = batchify(td, group_size)
            rollout = self.policy(
                td_group.clone(),
                env=self.env,
                phase="train",
                temperature=temperature,
                return_entropy=False,
                return_sum_log_likelihood=True,
            )

        reward = rollout["reward"]
        old_logprobs = rollout["log_likelihood"]
        actions = rollout["actions"]
        adv = self._compute_group_advantages(reward)

        td_group.set("logprobs", old_logprobs)
        td_group.set("reward", reward)
        td_group.set("action", actions)
        td_group.set("group_adv", adv)

        dataset = self.env.dataset_cls(td_group)
        dataloader = DataLoader(
            dataset,
            batch_size=self._resolve_mini_batch_size(actions.shape[0]),
            shuffle=True,
            collate_fn=dataset.collate_fn,
        )

        opt = self.optimizers()
        out = dict(rollout)
        last_loss = last_surrogate = last_entropy = last_kl = None

        for _ in range(self.grpo_cfg["ppo_epochs"]):
            for sub_td in dataloader:
                sub_td = sub_td.to(td_group.device)

                out_new = self.policy(
                    sub_td.clone(),
                    actions=sub_td["action"],
                    env=self.env,
                    return_entropy=True,
                    return_sum_log_likelihood=False,
                )

                ll_per_step = out_new["log_likelihood"]
                entropy = out_new["entropy"]
                new_logprobs = ll_per_step.sum(dim=-1)
                old_logprobs_mb = sub_td["logprobs"].view(-1)
                adv_mb = sub_td["group_adv"].view(-1, 1)

                log_ratio = (new_logprobs - old_logprobs_mb).clamp(-20.0, 20.0)
                ratio = torch.exp(log_ratio).view(-1, 1)

                surrogate_loss = -torch.min(
                    ratio * adv_mb,
                    torch.clamp(ratio, 1 - self.grpo_cfg["clip_range"], 1 + self.grpo_cfg["clip_range"]) * adv_mb,
                ).mean()

                entropy_mean = entropy.mean()
                loss = surrogate_loss - self.grpo_cfg["entropy_lambda"] * entropy_mean
                kl = (old_logprobs_mb - new_logprobs).mean()

                opt.zero_grad()
                self.manual_backward(loss)
                if self.grpo_cfg["max_grad_norm"] is not None:
                    self.clip_gradients(
                        opt,
                        gradient_clip_val=self.grpo_cfg["max_grad_norm"],
                        gradient_clip_algorithm="norm",
                    )
                opt.step()

                last_loss = loss.detach()
                last_surrogate = surrogate_loss.detach()
                last_entropy = entropy_mean.detach()
                last_kl = kl.detach()

        out.update({
            "loss": last_loss if last_loss is not None else torch.tensor(0.0, device=reward.device),
            "surrogate_loss": last_surrogate if last_surrogate is not None else torch.tensor(0.0, device=reward.device),
            "entropy": last_entropy if last_entropy is not None else torch.tensor(0.0, device=reward.device),
            "kl": last_kl if last_kl is not None else torch.tensor(0.0, device=reward.device),
            "temperature": torch.tensor(temperature, device=reward.device),
        })

        metrics = self.log_metrics(out, phase, dataloader_idx=dataloader_idx)
        return {"loss": out.get("loss", None), **metrics}
