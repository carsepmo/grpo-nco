"""
plot_training_curves.py — Genera las 2 figuras para el paper RA-L
=================================================================
Uso:
    python plot_training_curves.py \
        --runs_dir outputs/pairwise_article_benchmark_tuned/ \
        --compute_dir outputs/compute_matched/ \
        --output_dir outputs/figures/
"""

import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ── Style ──────────────────────────────────────────────
COLORS = {
    "grpo_outcome": "#d62728",
    "p3o":          "#2ca02c",
    "pomo":         "#1f77b4",
    "reinforce":    "#9467bd",
    "ppo":          "#ff7f0e",
}
LABELS = {
    "grpo_outcome": "GRPO",
    "p3o":          "P3O",
    "pomo":         "POMO",
    "reinforce":    "REINFORCE",
    "ppo":          "PPO",
}
ALGO_ORDER = ["grpo_outcome", "pomo", "p3o", "reinforce"]

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 11,
    "legend.fontsize": 8.5,
    "figure.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
})


def find_metrics_csv(run_dir):
    """Find the latest Lightning CSV log file."""
    pattern = os.path.join(run_dir, "logs", "csv", "**", "metrics.csv")
    files = sorted(glob.glob(pattern, recursive=True))
    return files[-1] if files else None


def load_val_curve(csv_path):
    """Extract val/reward per epoch from a Lightning CSV.
    
    Lightning CSVs interleave training and validation rows:
    - Training rows: epoch=N, train/* filled, val/reward=NaN
    - Validation rows: epoch=NaN (or same N), val/reward filled
    - LR rows: epoch=NaN, lr-Adam filled
    
    Fix: forward-fill epoch, then filter for val/reward not null.
    """
    df = pd.read_csv(csv_path)

    if "val/reward" not in df.columns:
        return None

    # Forward-fill epoch (Lightning leaves it NaN on some rows)
    df["epoch"] = df["epoch"].ffill()

    # Keep only rows where val/reward is present
    val = df[df["val/reward"].notna()][["epoch", "val/reward"]].copy()
    val = val.rename(columns={"val/reward": "reward"})
    val["cost"] = -val["reward"]
    val["epoch"] = val["epoch"].astype(int)

    # Deduplicate: keep last val per epoch (in case of multiple logs)
    val = val.drop_duplicates(subset="epoch", keep="last")
    val = val.sort_values("epoch").reset_index(drop=True)

    return val


def collect_curves(runs_dir, problem, size):
    """Collect training curves for all algos matching problem/size."""
    curves = {}
    for entry in sorted(os.listdir(runs_dir)):
        path = os.path.join(runs_dir, entry)
        if not os.path.isdir(path):
            continue
        if f"_{problem}{size}_" not in entry:
            continue

        parts = entry.rsplit("_s", 1)
        if len(parts) != 2:
            continue
        algo = parts[0]
        # Strip problem/size suffix: "grpo_outcome_tsp100" → "grpo_outcome"
        suffix = f"_{problem}{size}"
        if algo.endswith(suffix):
            algo = algo[:-len(suffix)]

        csv_path = find_metrics_csv(path)
        if csv_path is None:
            print(f"    WARN: no CSV for {entry}")
            continue

        curve = load_val_curve(csv_path)
        if curve is None or curve.empty:
            print(f"    WARN: no val/reward data in {entry}")
            continue

        print(f"    OK: {entry} → {len(curve)} epochs, "
              f"cost range [{curve['cost'].min():.2f}, {curve['cost'].max():.2f}]")

        if algo not in curves:
            curves[algo] = []
        curves[algo].append(curve)

    return curves


def plot_mean_std(ax, curves, max_epoch=None):
    """Plot mean ± std across seeds for each algorithm."""
    for algo in ALGO_ORDER:
        if algo not in curves:
            continue

        dfs = curves[algo]
        if not dfs:
            continue

        # Align on common epochs
        if len(dfs) == 1:
            merged = dfs[0][["epoch", "cost"]].copy()
            mean = merged["cost"]
            std = pd.Series(0.0, index=merged.index)
            epochs = merged["epoch"]
        else:
            merged = dfs[0][["epoch", "cost"]].rename(columns={"cost": "c0"})
            for i, df in enumerate(dfs[1:], 1):
                merged = merged.merge(
                    df[["epoch", "cost"]].rename(columns={"cost": f"c{i}"}),
                    on="epoch", how="inner"
                )
            merged = merged.sort_values("epoch")
            cost_cols = [c for c in merged.columns if c.startswith("c")]
            mean = merged[cost_cols].mean(axis=1)
            std = merged[cost_cols].std(axis=1).fillna(0)
            epochs = merged["epoch"]

        if max_epoch is not None:
            mask = epochs <= max_epoch
            epochs = epochs[mask]
            mean = mean[mask]
            std = std[mask]

        color = COLORS.get(algo, "gray")
        label = LABELS.get(algo, algo)

        ax.plot(epochs, mean, color=color, label=label, linewidth=1.5)
        if len(dfs) > 1:
            ax.fill_between(epochs, mean - std, mean + std,
                           alpha=0.15, color=color)


def fig1_training_curves(runs_dir, output_dir):
    """Fig 1: val cost vs epoch for TSP-100 and CVRP-100 (100 epochs)."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))

    for ax, (problem, size) in zip(axes, [("tsp", 100), ("cvrp", 100)]):
        print(f"\n  Collecting {problem.upper()}-{size}...")
        curves = collect_curves(runs_dir, problem, size)

        if not curves:
            print(f"    ERROR: no data found for {problem}-{size}")
            ax.text(0.5, 0.5, "No data", ha="center", va="center",
                   transform=ax.transAxes, fontsize=14, color="red")
        else:
            plot_mean_std(ax, curves, max_epoch=100)

        ax.set_xlabel("Epoch")
        ax.set_ylabel("Tour Cost (greedy)")
        ax.set_title(f"{problem.upper()}-{size}")
        ax.grid(True, alpha=0.3, linewidth=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        if curves:
            ax.legend(loc="upper right")

    fig.tight_layout(w_pad=3)
    for ext in ["pdf", "png"]:
        path = os.path.join(output_dir, f"fig1_training_curves.{ext}")
        fig.savefig(path)
    plt.close(fig)
    print(f"\n  → Saved: fig1_training_curves.pdf/.png")


def fig2_compute_normalized(runs_dir, compute_dir, output_dir):
    """Fig 2: cost vs gradient updates for TSP-100 and CVRP-100."""
    updates_per_batch = {
        "grpo_outcome": 8, "p3o": 8, "ppo": 8,
        "pomo": 1, "reinforce": 1,
    }
    batches_per_epoch = 391

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))

    for ax, (problem, size) in zip(axes, [("tsp", 100), ("cvrp", 100)]):
        print(f"\n  Collecting {problem.upper()}-{size} (compute view)...")

        # Collect from both directories
        curves_100 = collect_curves(runs_dir, problem, size)
        curves_800 = {}
        if compute_dir and os.path.isdir(compute_dir):
            curves_800 = collect_curves(compute_dir, problem, size)

        for algo in ALGO_ORDER:
            color = COLORS.get(algo, "gray")
            label = LABELS.get(algo, algo)
            upb = updates_per_batch.get(algo, 1)

            # Prefer extended run if available
            if algo in curves_800 and curves_800[algo]:
                dfs = curves_800[algo]
                label_suffix = " (800ep)" if algo in ("pomo", "reinforce") else ""
            elif algo in curves_100 and curves_100[algo]:
                dfs = curves_100[algo]
                label_suffix = ""
            else:
                continue

            # Use first seed
            curve = dfs[0].copy()
            curve["updates_k"] = curve["epoch"] * batches_per_epoch * upb / 1000

            ax.plot(curve["updates_k"], curve["cost"],
                   color=color, label=label + label_suffix, linewidth=1.5)

        ax.set_xlabel("Gradient Updates (×1000)")
        ax.set_ylabel("Tour Cost (greedy)")
        ax.set_title(f"{problem.upper()}-{size}")
        ax.grid(True, alpha=0.3, linewidth=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="upper right", fontsize=8)

    fig.tight_layout(w_pad=3)
    for ext in ["pdf", "png"]:
        path = os.path.join(output_dir, f"fig2_compute_normalized.{ext}")
        fig.savefig(path)
    plt.close(fig)
    print(f"\n  → Saved: fig2_compute_normalized.pdf/.png")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs_dir", required=True)
    p.add_argument("--compute_dir", default=None)
    p.add_argument("--output_dir", default="outputs/figures")
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print("="*60)
    print("FIGURE 1: Training curves (cost vs epoch)")
    print("="*60)
    fig1_training_curves(args.runs_dir, args.output_dir)

    print("\n" + "="*60)
    print("FIGURE 2: Compute-normalized (cost vs gradient updates)")
    print("="*60)
    fig2_compute_normalized(args.runs_dir, args.compute_dir, args.output_dir)

    print(f"\nDone. Files in: {args.output_dir}/")


if __name__ == "__main__":
    main()