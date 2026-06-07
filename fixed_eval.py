from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import lightning as L
import torch
from torch.utils.data import DataLoader


def save_json(path: str | Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def to_float(x):
    if isinstance(x, torch.Tensor):
        return float(x.detach().cpu().item())
    try:
        return float(x)
    except Exception:
        return x


def flatten_metric_list(items: list[dict[str, Any]] | None) -> dict[str, Any]:
    if not items:
        return {}
    merged = {}
    for d in items:
        merged.update({k: to_float(v) for k, v in d.items()})
    return merged


def _generate_tensordict(env, n_instances: int):
    batch_size = [n_instances]
    gen = env.generator
    if hasattr(gen, "__call__"):
        for kwargs in ({"batch_size": batch_size}, {}):
            try:
                return gen(**kwargs) if kwargs else gen(batch_size)
            except Exception:
                pass
    if hasattr(gen, "_generate"):
        return gen._generate(batch_size)
    raise RuntimeError("Could not generate dataset from env.generator")


def load_or_create_fixed_dataset(env, dataset_path: str | Path, n_instances: int, seed: int):
    dataset_path = Path(dataset_path)
    if dataset_path.exists():
        return torch.load(dataset_path, map_location="cpu", weights_only=False)

    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    L.seed_everything(seed, workers=True)
    td = _generate_tensordict(env, n_instances)
    td = td.cpu()
    torch.save(td, dataset_path)
    return td


def build_loader_from_tensordict(
    env,
    td,
    batch_size: int,
    num_workers: int = 0,
    pin_memory: bool = True,
    persistent_workers: bool = True,
    prefetch_factor: int = 2,
):
    dataset = env.dataset_cls(td)
    num_workers = int(num_workers)

    kwargs = dict(
        batch_size=batch_size,
        shuffle=False,
        collate_fn=dataset.collate_fn,
        num_workers=num_workers,
        pin_memory=bool(pin_memory and torch.cuda.is_available()),
    )

    if num_workers > 0:
        kwargs["persistent_workers"] = bool(persistent_workers)
        kwargs["prefetch_factor"] = int(prefetch_factor)

    return DataLoader(dataset, **kwargs)


def _load_state_dict_from_checkpoint(ckpt_path: str | Path, map_location: str = "cpu") -> dict[str, torch.Tensor]:
    """
    Load only the state_dict from a Lightning checkpoint.

    We intentionally use weights_only=False because these checkpoints are local
    and trusted, and some RL4CO/Lightning checkpoints contain hyperparameters
    with custom classes (env/policy) that break the safer weights-only path.
    """
    ckpt = torch.load(str(ckpt_path), map_location=map_location, weights_only=False)
    if "state_dict" not in ckpt:
        raise KeyError(f"Checkpoint at {ckpt_path} does not contain a 'state_dict' key")
    return ckpt["state_dict"]


def evaluate_checkpoint_on_loader(
    trainer,
    model,
    ckpt_path: str | None,
    loader,
    phase: str = "validate",
):
    """
    Evaluate a checkpoint on a fixed loader without asking Lightning to restore
    the full checkpoint object graph via ckpt_path=..., which can fail when
    hyperparameters include custom nn.Module/env classes.

    Instead, we load only checkpoint['state_dict'] and inject it into the
    already-instantiated model.
    """
    if ckpt_path is None:
        t0 = time.time()
        if phase == "validate":
            metrics = trainer.validate(model=model, dataloaders=loader, ckpt_path=None, verbose=False)
        elif phase == "test":
            metrics = trainer.test(model=model, dataloaders=loader, ckpt_path=None, verbose=False)
        else:
            raise ValueError(f"Unknown phase: {phase}")
        wall = time.time() - t0
        out = metrics[0] if isinstance(metrics, list) and len(metrics) > 0 else {}
        out[f"{phase}::wall_time_s"] = wall
        return out

    # Save current weights so we can restore them after evaluation
    current_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    try:
        state_dict = _load_state_dict_from_checkpoint(ckpt_path, map_location="cpu")
        missing, unexpected = model.load_state_dict(state_dict, strict=False)

        if missing:
            print(f"[WARN] Missing keys while loading {ckpt_path}: {missing}")
        if unexpected:
            print(f"[WARN] Unexpected keys while loading {ckpt_path}: {unexpected}")

        t0 = time.time()
        if phase == "validate":
            metrics = trainer.validate(model=model, dataloaders=loader, ckpt_path=None, verbose=False)
        elif phase == "test":
            metrics = trainer.test(model=model, dataloaders=loader, ckpt_path=None, verbose=False)
        else:
            raise ValueError(f"Unknown phase: {phase}")
        wall = time.time() - t0

        out = metrics[0] if isinstance(metrics, list) and len(metrics) > 0 else {}
        out[f"{phase}::wall_time_s"] = wall
        return out

    finally:
        # Restore original weights into the in-memory model
        model.load_state_dict(current_state, strict=False)


def pick_best_checkpoint_on_fixed_val(trainer, model, checkpoint_paths: list[str], loader) -> tuple[str | None, dict[str, Any]]:
    best_ckpt = None
    best_metrics = {}
    best_reward = None

    unique_paths = []
    seen = set()
    for p in checkpoint_paths:
        if p and p not in seen and Path(p).exists():
            unique_paths.append(str(p))
            seen.add(p)

    if not unique_paths:
        return None, {}

    for ckpt in unique_paths:
        metrics = evaluate_checkpoint_on_loader(trainer, model, ckpt, loader, phase="validate")
        reward = metrics.get("val/reward")
        if reward is None:
            reward = metrics.get("fixed_val/reward")
        if reward is None:
            continue
        if best_reward is None or reward > best_reward:
            best_reward = reward
            best_ckpt = ckpt
            best_metrics = metrics

    return best_ckpt, best_metrics
