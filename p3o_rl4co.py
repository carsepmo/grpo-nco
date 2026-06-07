from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from rl4co.envs.common.base import RL4COEnvBase
from rl4co.models.rl.common.base import RL4COLitModule
from rl4co.utils.ops import batchify
from rl4co.utils.pylogger import get_pylogger

log = get_pylogger(__name__)


def build_step_mask(td_init, env: RL4COEnvBase, actions: torch.Tensor) -> torch.Tensor:
    """Replay fixed actions to mark valid decoding steps until each trajectory becomes done.

    This is trivial (all ones) for fixed-length problems like TSP, but necessary for
    variable-length constructive problems such as CVRP so that trajectory log-probability
    sums only include valid decision steps.
    """
    td = td_init.clone()
    batch_size, seq_len = actions.shape
    mask = torch.zeros(batch_size, seq_len, dtype=torch.bool, device=actions.device)
    for t in range(seq_len):
        done = td["done"].reshape(batch_size, -1).all(dim=-1)
        active = ~done
        mask[:, t] = active
        td.set("action", actions[:, t])
        td = env.step(td)["next"]
    return mask


class P3O(RL4COLitModule):
    """Pairwise Proximal Policy Optimization for RL4CO constructive policies."""

    def __init__(
        self,
        env: RL4COEnvBase,
        policy: nn.Module,
        clip_param: float = 0.2,
        clip_version: str = "v2",
        p3o_epochs: int = 2,
        mini_batch_size: int | float = 0.25,
        entropy_lambda: float = 0.0,
        normalize_adv: bool = True,
        max_grad_norm: float = 0.5,
        rollout_temperature: float = 1.0,
        metrics: dict | None = None,
        **kwargs,
    ):
        metrics = metrics or {
            "train": ["reward", "loss", "pairwise_objective", "entropy", "kl", "temperature"],
            "val": ["reward"],
            "test": ["reward"],
        }
        super().__init__(env, policy, metrics=metrics, **kwargs)
        self.save_hyperparameters(logger=False, ignore=["env", "policy"])
        self.automatic_optimization = False

        if clip_version not in {"v1", "v2"}:
            raise ValueError("clip_version must be either 'v1' or 'v2'")
        if isinstance(mini_batch_size, float) and (mini_batch_size <= 0 or mini_batch_size > 1):
            log.warning("mini_batch_size float must be in (0,1]; defaulting to 0.25")
            mini_batch_size = 0.25
        if isinstance(mini_batch_size, int) and mini_batch_size <= 0:
            log.warning("mini_batch_size int must be positive; defaulting to 128")
            mini_batch_size = 128

        self.p3o_cfg = {
            "clip_param": float(clip_param),
            "clip_version": clip_version,
            "p3o_epochs": int(p3o_epochs),
            "mini_batch_size": mini_batch_size,
            "entropy_lambda": float(entropy_lambda),
            "normalize_adv": bool(normalize_adv),
            "max_grad_norm": float(max_grad_norm),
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

    def _resolve_pair_batch_size(self, pair_count: int) -> int:
        mini_batch_size = self.p3o_cfg["mini_batch_size"]
        if isinstance(mini_batch_size, float):
            mini_batch_size = max(1, int(pair_count * mini_batch_size))
        elif isinstance(mini_batch_size, int):
            mini_batch_size = mini_batch_size
        else:
            raise ValueError("mini_batch_size must be an integer or a float.")
        return min(mini_batch_size, pair_count)

    def shared_step(self, batch: Any, batch_idx: int, phase: str, dataloader_idx: int = None):
        if phase != "train":
            td = self.env.reset(batch)
            out = self.policy(td, self.env, phase=phase)
            metrics = self.log_metrics(out, phase, dataloader_idx=dataloader_idx)
            return {"loss": out.get("loss", None), **metrics}

        temperature = float(getattr(self, "_current_temperature", self.p3o_cfg["rollout_temperature"]))

        with torch.no_grad():
            td = self.env.reset(batch)
            td_pair = batchify(td, 2)
            rollout = self.policy(
                td_pair.clone(),
                env=self.env,
                phase="train",
                temperature=temperature,
                return_entropy=False,
                return_sum_log_likelihood=True,
            )

        reward = rollout["reward"]
        actions = rollout["actions"]
        old_ll_step = rollout["log_likelihood"]
        old_ll_sum = rollout["log_likelihood"].view(-1)

        pair_count = reward.size(0) // 2
        idx0 = torch.arange(pair_count, device=reward.device)
        idx1 = idx0 + pair_count
        reward_diff = reward[idx0] - reward[idx1]
        old_lp0 = old_ll_sum[idx0]
        old_lp1 = old_ll_sum[idx1]
        old_log_ratio = old_lp0 - old_lp1

        opt = self.optimizers()
        pair_batch_size = self._resolve_pair_batch_size(pair_count)
        out = dict(rollout)
        last_loss = last_pair_obj = last_entropy = last_kl = None

        for _ in range(self.p3o_cfg["p3o_epochs"]):
            perm = torch.randperm(pair_count, device=reward.device)
            for start in range(0, pair_count, pair_batch_size):
                mb_pairs = perm[start : start + pair_batch_size]
                if mb_pairs.numel() == 0:
                    continue

                mb_idx0 = idx0[mb_pairs]
                mb_idx1 = idx1[mb_pairs]
                subset_idx = torch.cat([mb_idx0, mb_idx1], dim=0)
                sub_td = td_pair[subset_idx].clone()
                sub_actions = actions[subset_idx]

                out_new = self.policy(
                    sub_td,
                    actions=sub_actions,
                    env=self.env,
                    return_entropy=True,
                    return_sum_log_likelihood=False,
                )

                new_ll_step = out_new["log_likelihood"]
                new_ll_sum = new_ll_step.sum(dim=-1)
                entropy = out_new["entropy"]
                mb_size = mb_pairs.numel()

                new_lp0 = new_ll_sum[:mb_size]
                new_lp1 = new_ll_sum[mb_size:]
                log_ratio0 = (new_lp0 - old_lp0[mb_pairs]).clamp(-20.0, 20.0)
                log_ratio1 = (new_lp1 - old_lp1[mb_pairs]).clamp(-20.0, 20.0)
                ratio0 = torch.exp(log_ratio0)
                ratio1 = torch.exp(log_ratio1)

                pair_adv = reward_diff[mb_pairs]
                if self.p3o_cfg["normalize_adv"]:
                    adv_mean = pair_adv.mean()
                    adv_std = pair_adv.std(unbiased=False).clamp_min(1e-8)
                    pair_adv = (pair_adv - adv_mean) / adv_std

                if self.p3o_cfg["clip_version"] == "v1":
                    adv0 = pair_adv * ratio1.detach()
                    obj0 = adv0 * ratio0
                    obj0_clipped = adv0 * ratio0.clamp(1 - self.p3o_cfg["clip_param"], 1 + self.p3o_cfg["clip_param"])
                    adv1 = -pair_adv * ratio0.detach()
                    obj1 = adv1 * ratio1
                    obj1_clipped = adv1 * ratio1.clamp(1 - self.p3o_cfg["clip_param"], 1 + self.p3o_cfg["clip_param"])
                    pair_objective = (torch.min(obj0, obj0_clipped) + torch.min(obj1, obj1_clipped)).mean() * 0.5
                else:
                    log_r_sum = (log_ratio0 + log_ratio1).clamp(-20.0, 20.0)
                    detached_advantage = pair_adv * torch.exp(log_r_sum.detach())
                    log_ratio_pair = new_lp0 - new_lp1
                    old_log_ratio_pair = old_log_ratio[mb_pairs]
                    obj = detached_advantage * log_ratio_pair
                    clipped_log_ratio = torch.clamp(
                        log_ratio_pair,
                        old_log_ratio_pair - self.p3o_cfg["clip_param"],
                        old_log_ratio_pair + self.p3o_cfg["clip_param"],
                    )
                    obj_clipped = detached_advantage * clipped_log_ratio
                    pair_objective = torch.min(obj, obj_clipped).mean() * 0.5

                entropy_mean = entropy.mean()
                kl = 0.5 * ((old_lp0[mb_pairs] - new_lp0).mean() + (old_lp1[mb_pairs] - new_lp1).mean())
                loss = -pair_objective - self.p3o_cfg["entropy_lambda"] * entropy_mean

                opt.zero_grad()
                self.manual_backward(loss)
                if self.p3o_cfg["max_grad_norm"] is not None:
                    self.clip_gradients(
                        opt,
                        gradient_clip_val=self.p3o_cfg["max_grad_norm"],
                        gradient_clip_algorithm="norm",
                    )
                opt.step()

                last_loss = loss.detach()
                last_pair_obj = pair_objective.detach()
                last_entropy = entropy_mean.detach()
                last_kl = kl.detach()

        out.update({
            "loss": last_loss if last_loss is not None else torch.tensor(0.0, device=reward.device),
            "pairwise_objective": last_pair_obj if last_pair_obj is not None else torch.tensor(0.0, device=reward.device),
            "entropy": last_entropy if last_entropy is not None else torch.tensor(0.0, device=reward.device),
            "kl": last_kl if last_kl is not None else torch.tensor(0.0, device=reward.device),
            "temperature": torch.tensor(temperature, device=reward.device),
        })

        metrics = self.log_metrics(out, phase, dataloader_idx=dataloader_idx)
        return {"loss": out.get("loss", None), **metrics}
