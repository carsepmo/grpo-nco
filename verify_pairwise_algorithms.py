from __future__ import annotations

import os

import argparse
import json
import time
from pathlib import Path

import lightning as L
import torch

from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger

from rl4co.envs.routing import TSPEnv, TSPGenerator
from rl4co.models import AttentionModelPolicy
from rl4co.utils import RL4COTrainer

from fixed_eval import (
    build_loader_from_tensordict,
    evaluate_checkpoint_on_loader,
    load_or_create_fixed_dataset,
    pick_best_checkpoint_on_fixed_val,
    save_json,
)
from grpo_rl4co import GRPO
from p3o_rl4co import P3O
from scheduler import TemperatureAnnealingCallback


def make_env(size: int = 20):
    return TSPEnv(generator=TSPGenerator(num_loc=size, loc_distribution="uniform"))

def configure_runtime(args) -> None:
    os.environ.setdefault("OMP_NUM_THREADS", str(args.omp_num_threads))
    os.environ.setdefault("MKL_NUM_THREADS", str(args.omp_num_threads))
    os.environ.setdefault("OPENBLAS_NUM_THREADS", str(args.omp_num_threads))
    os.environ.setdefault("NUMEXPR_NUM_THREADS", str(args.omp_num_threads))

    torch.set_num_threads(args.torch_num_threads)
    torch.set_num_interop_threads(args.torch_interop_threads)

    if args.matmul_precision != "default":
        torch.set_float32_matmul_precision(args.matmul_precision)

def make_policy(env, embed_dim=64, num_encoder_layers=3, num_heads=4):
    return AttentionModelPolicy(
        env_name=env.name,
        embed_dim=embed_dim,
        num_encoder_layers=num_encoder_layers,
        num_heads=num_heads,
    )


def make_model(algo: str, env, args):
    policy = make_policy(env, args.embed_dim, args.num_encoder_layers, args.num_heads)
    common = dict(
        batch_size=args.batch_size,
        train_data_size=args.train_data_size,
        val_data_size=args.val_data_size,
        test_data_size=args.test_data_size,
        optimizer_kwargs={"lr": args.lr},
        dataloader_num_workers=args.num_workers,
    )
    if algo == "grpo_outcome":
        return GRPO(
            env,
            policy,
            group_size=args.group_size,
            clip_range=args.clip_range,
            ppo_epochs=args.inner_epochs,
            mini_batch_size=args.mini_batch_size,
            entropy_lambda=args.entropy_lambda,
            normalize_adv=args.normalize_adv,
            max_grad_norm=args.max_grad_norm,
            adv_std_min=args.adv_std_min,
            rollout_temperature=args.T_init,
            **common,
        )
    if algo == "p3o":
        return P3O(
            env,
            policy,
            clip_param=args.clip_range,
            clip_version=args.p3o_clip_version,
            p3o_epochs=args.inner_epochs,
            mini_batch_size=args.mini_batch_size,
            entropy_lambda=args.entropy_lambda,
            normalize_adv=args.normalize_adv,
            max_grad_norm=args.max_grad_norm,
            rollout_temperature=args.T_init,
            **common,
        )
    raise ValueError(algo)


def list_candidate_checkpoints(run_dir: Path, checkpoint_cb: ModelCheckpoint) -> list[str]:
    ckpt_dir = run_dir / "checkpoints"
    ckpts = sorted(str(p) for p in ckpt_dir.glob("epoch=*.ckpt"))
    if checkpoint_cb.last_model_path:
        ckpts.append(checkpoint_cb.last_model_path)
    # de-duplicate while preserving order
    return list(dict.fromkeys([c for c in ckpts if c and Path(c).exists()]))


def verify_algorithm(algo: str, args):
    run_dir = Path(args.output_dir) / algo
    run_dir.mkdir(parents=True, exist_ok=True)

    L.seed_everything(args.seed, workers=True)
    env = make_env(args.problem_size)
    model = make_model(algo, env, args)

    checkpoint_cb = ModelCheckpoint(
        dirpath=run_dir / "checkpoints",
        monitor="val/reward",
        mode="max",
        save_top_k=-1,          # save all epochs so fixed-val re-ranking is valid
        save_last=True,
        every_n_epochs=1,
        filename="epoch={epoch:03d}-step={step}",
        auto_insert_metric_name=False,
    )

    trainer = RL4COTrainer(
        max_epochs=args.epochs,
        accelerator=args.accelerator,
        devices=args.devices,
        precision=args.precision,
        logger=CSVLogger(save_dir=str(run_dir / "logs"), name="csv"),
        enable_progress_bar=not args.no_progress_bar,
        enable_model_summary=not args.no_model_summary,
        num_sanity_val_steps=args.num_sanity_val_steps,
        callbacks=[
            checkpoint_cb,
            TemperatureAnnealingCallback(
                T_init=args.T_init,
                T_final=args.T_final,
                anneal_epochs=args.anneal_epochs,
                schedule=args.temperature_schedule,
            ),
        ],
        default_root_dir=str(run_dir),
        gradient_clip_val=args.max_grad_norm,
        log_every_n_steps=args.log_every_n_steps,
    )

    t0 = time.time()
    trainer.fit(model)
    fit_wall_time_s = time.time() - t0

    # Keep these only as diagnostic random/generated evaluations
    val_random = trainer.validate(model, verbose=False)
    test_random = trainer.test(model, verbose=False)

    fixed_dir = run_dir / "fixed_eval"
    fixed_val_td = load_or_create_fixed_dataset(env, fixed_dir / f"val_seed{args.fixed_val_seed}.pt", args.fixed_val_size, args.fixed_val_seed)
    fixed_test_td = load_or_create_fixed_dataset(env, fixed_dir / f"test_seed{args.fixed_test_seed}.pt", args.fixed_test_size, args.fixed_test_seed)
    
    eval_workers = args.eval_num_workers if args.eval_num_workers is not None else args.num_workers

    fixed_val_loader = build_loader_from_tensordict(
        env,
        fixed_val_td,
        args.eval_batch_size,
        eval_workers,
        pin_memory=args.pin_memory,
        persistent_workers=args.persistent_workers,
        prefetch_factor=args.prefetch_factor,
    )
    fixed_test_loader = build_loader_from_tensordict(
        env,
        fixed_test_td,
        args.eval_batch_size,
        eval_workers,
        pin_memory=args.pin_memory,
        persistent_workers=args.persistent_workers,
        prefetch_factor=args.prefetch_factor,
    )
    candidate_ckpts = list_candidate_checkpoints(run_dir, checkpoint_cb)
    best_fixed_ckpt, fixed_val_metrics = pick_best_checkpoint_on_fixed_val(trainer, model, candidate_ckpts, fixed_val_loader)
    if best_fixed_ckpt is None:
        best_fixed_ckpt = checkpoint_cb.last_model_path or None
        fixed_val_metrics = evaluate_checkpoint_on_loader(trainer, model, best_fixed_ckpt, fixed_val_loader, phase="validate")
    fixed_test_metrics = evaluate_checkpoint_on_loader(trainer, model, best_fixed_ckpt, fixed_test_loader, phase="test")

    report = {
        "algo": algo,
        "fit_wall_time_s": fit_wall_time_s,
        "random_val": val_random,
        "random_test": test_random,
        "fixed_val": fixed_val_metrics,
        "fixed_test": fixed_test_metrics,
        "best_random_val_ckpt": checkpoint_cb.best_model_path,
        "best_fixed_val_ckpt": best_fixed_ckpt,
        "passed_basic_checks": True,
    }

    try:
        assert isinstance(val_random, list) and len(val_random) >= 1
        assert isinstance(test_random, list) and len(test_random) >= 1
        assert "val/reward" in val_random[0]
        assert "test/reward" in test_random[0]
        assert "val/reward" in fixed_val_metrics
        assert "test/reward" in fixed_test_metrics
        assert torch.isfinite(torch.tensor(float(fixed_val_metrics["val/reward"])))
        assert torch.isfinite(torch.tensor(float(fixed_test_metrics["test/reward"])))
    except Exception as exc:
        report["passed_basic_checks"] = False
        report["failure"] = repr(exc)

    save_json(run_dir / "verification_report.json", report)
    return report


def parse_args():
    p = argparse.ArgumentParser(description="Pre-benchmark verification for GRPO-outcome and P3O on RL4CO")
    p.add_argument("--algos", nargs="+", default=["grpo_outcome", "p3o"], choices=["grpo_outcome", "p3o"])
    p.add_argument("--output_dir", type=str, default="outputs/pairwise_verification")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--problem_size", type=int, default=20)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--train_data_size", type=int, default=256)
    p.add_argument("--val_data_size", type=int, default=64)
    p.add_argument("--test_data_size", type=int, default=64)
    p.add_argument("--fixed_val_size", type=int, default=128)
    p.add_argument("--fixed_test_size", type=int, default=128)
    p.add_argument("--fixed_val_seed", type=int, default=202611)
    p.add_argument("--fixed_test_seed", type=int, default=202612)
    p.add_argument("--eval_batch_size", type=int, default=512)
    p.add_argument("--embed_dim", type=int, default=64)
    p.add_argument("--num_encoder_layers", type=int, default=3)
    p.add_argument("--num_heads", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--group_size", type=int, default=4)
    p.add_argument("--clip_range", type=float, default=0.2)
    p.add_argument("--inner_epochs", type=int, default=2)
    p.add_argument("--mini_batch_size", type=float, default=0.5)
    p.add_argument("--entropy_lambda", type=float, default=0.0)
    p.add_argument("--normalize_adv", action="store_true")
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--adv_std_min", type=float, default=1e-3)
    p.add_argument("--p3o_clip_version", choices=["v1", "v2"], default="v2")
    p.add_argument("--T_init", type=float, default=2.0)
    p.add_argument("--T_final", type=float, default=1.0)
    p.add_argument("--anneal_epochs", type=int, default=3)
    p.add_argument("--temperature_schedule", choices=["linear", "cosine", "exponential"], default="linear")
    p.add_argument("--accelerator", type=str, default="gpu" if torch.cuda.is_available() else "cpu")
    p.add_argument("--devices", type=int, default=1)
    p.add_argument("--precision", type=str, default="16-mixed" if torch.cuda.is_available() else "32-true")
    p.add_argument("--log_every_n_steps", type=int, default=10)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--eval_num_workers", type=int, default=2)
    p.add_argument("--pin_memory", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--persistent_workers", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--prefetch_factor", type=int, default=2)
    p.add_argument("--torch_num_threads", type=int, default=4)
    p.add_argument("--torch_interop_threads", type=int, default=2)
    p.add_argument("--omp_num_threads", type=int, default=1)
    p.add_argument("--matmul_precision", choices=["default", "highest", "high", "medium"], default="high")
    p.add_argument("--no_progress_bar", action="store_true")
    p.add_argument("--no_model_summary", action="store_true")
    p.add_argument("--num_sanity_val_steps", type=int, default=0)
    return p.parse_args()


def main():
    args = parse_args()
    configure_runtime(args)
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    all_reports = []
    for algo in args.algos:
        report = verify_algorithm(algo, args)
        all_reports.append(report)
        print(json.dumps(report, indent=2, sort_keys=True))

    final = {"reports": all_reports, "all_passed": all(r.get("passed_basic_checks", False) for r in all_reports)}
    save_json(Path(args.output_dir) / "verification_summary.json", final)
    print(json.dumps(final, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
