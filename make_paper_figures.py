"""
make_paper_figures.py — generate the two figures for the revised paper
======================================================================
Figure 1 (fig1_training_curves.pdf): validation cost vs epoch on TSP-100
  and CVRP-100, showing rollout-baseline REINFORCE collapse vs stable
  GRPO/POMO, plus the exponential-baseline REINFORCE that does not collapse.

Figure 2 (fig2_config_sensitivity.pdf): the rollout-baseline failure is a
  configuration sensitivity — REINFORCE cost on TSP-100 as a function of
  (a) baseline type and (b) per-epoch data budget.

Reads TensorBoard event files from the canonical campaign. No GPU needed.

Usage (from project root):
    python make_paper_figures.py \
        --canonical outputs/canonical \
        --ablation  outputs/canonical_ablation \
        --outdir    outputs/figures
"""
import os
import glob
import argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tensorboard.backend.event_processing import event_accumulator


# Colour-blind-friendly palette
C = {
    "GRPO": "#d62728",
    "POMO": "#1f77b4",
    "REINFORCE-rollout": "#9467bd",
    "REINFORCE-exp": "#2ca02c",
}


def val_curve(run_dir):
    """Return (epochs, val_cost) from the largest events file in run_dir."""
    files = sorted(glob.glob(os.path.join(run_dir, "logs", "**", "events*"),
                             recursive=True), key=os.path.getsize, reverse=True)
    if not files:
        return None, None
    try:
        ea = event_accumulator.EventAccumulator(files[0])
        ea.Reload()
        tags = ea.Tags().get("scalars", [])
        tag = "val/cost" if "val/cost" in tags else (
              "val/reward" if "val/reward" in tags else None)
        if tag is None:
            return None, None
        sign = -1.0 if tag == "val/reward" else 1.0
        ev = ea.Scalars(tag)
        # de-duplicate by epoch: keep last value per step
        d = {}
        for e in ev:
            d[e.step] = sign * e.value
        steps = sorted(d)
        # steps are global steps; convert to epoch index (391 steps/epoch @ bs256)
        # but Lightning logs val at epoch boundaries, so use rank order as epoch
        epochs = list(range(len(steps)))
        vals = [d[s] for s in steps]
        return np.array(epochs), np.array(vals)
    except Exception as ex:
        print(f"[warn] {run_dir}: {ex!r}")
        return None, None


def find_run(base, prefix):
    """Find one run dir under base whose name starts with prefix (default cfg)."""
    cands = [d for d in glob.glob(os.path.join(base, prefix + "*"))
             if os.path.isdir(d) and "bpe" not in d]
    return sorted(cands, key=len)[0] if cands else None


# ── FIGURE 1: training curves ───────────────────────────────
def figure1(canonical, ablation, outdir):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    problems = [("tsp", 100, axes[0]), ("cvrp", 100, axes[1])]
    seed = 42

    for prob, size, ax in problems:
        series = [
            ("GRPO", canonical,
             f"grpo_outcome_{prob}{size}_s{seed}_ep100"),
            ("POMO", canonical,
             f"pomo_{prob}{size}_s{seed}_ep100"),
            ("REINFORCE-rollout", canonical,
             f"reinforce_{prob}{size}_s{seed}_ep100_bs256_rollout_w1"),
            ("REINFORCE-exp", ablation,
             f"reinforce_{prob}{size}_s{seed}_ep100_bs256_exponential"),
        ]
        for label, base, prefix in series:
            rd = find_run(base, prefix)
            if rd is None:
                print(f"[fig1] missing {label} {prob}{size}")
                continue
            ep, v = val_curve(rd)
            if ep is None:
                continue
            ax.plot(ep, v, label=label, color=C[label], linewidth=1.8)

        ax.set_title(f"{prob.upper()}-{size}")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Validation cost")
        ax.grid(True, alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        # cap y-axis so the collapse is visible but doesn't dwarf the rest
        ax.set_ylim(bottom=min(ax.get_ylim()[0], 5))

    axes[0].legend(fontsize=8, loc="upper right", framealpha=0.9)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(outdir, f"fig1_training_curves.{ext}"),
                    dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("[fig1] saved fig1_training_curves.pdf/png")


# ── FIGURE 2: configuration sensitivity ─────────────────────
def figure2(canonical, ablation, outdir):
    """REINFORCE TSP-100 cost vs baseline type and data budget.
    Values read from metrics.json (best-checkpoint test cost)."""
    import json

    def cost_of(base, prefix):
        rd = find_run(base, prefix) if "bpe" not in prefix else None
        if rd is None:
            # allow bpe dirs explicitly
            cands = [d for d in glob.glob(os.path.join(base, prefix + "*"))
                     if os.path.isdir(d)]
            rd = sorted(cands, key=len)[0] if cands else None
        if rd is None:
            return None
        mp = os.path.join(rd, "metrics.json")
        if not os.path.exists(mp):
            return None
        return json.load(open(mp)).get("fixed_test_cost_estimate")

    seed = 42
    # Panel A: baseline type
    roll = cost_of(canonical,
                   f"reinforce_tsp100_s{seed}_ep100_bs256_rollout_w1")
    exp = cost_of(ablation,
                  f"reinforce_tsp100_s{seed}_ep100_bs256_exponential")
    # Panel B: data budget (rollout baseline)
    budgets = [391, 1000, 2500]
    bvals = []
    for bpe in budgets:
        c = cost_of(ablation,
                    f"reinforce_tsp100_s{seed}_ep100_bs256_rollout_w1_bpe{bpe}")
        bvals.append(c)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))

    # Panel A
    ax = axes[0]
    labels = ["rollout", "exponential"]
    vals = [roll, exp]
    bars = ax.bar(labels, vals, color=["#9467bd", "#2ca02c"],
                  edgecolor="black", linewidth=0.5, width=0.6)
    ax.set_ylabel("TSP-100 test cost")
    ax.set_title("(a) Baseline type")
    for b, v in zip(bars, vals):
        if v is not None:
            ax.text(b.get_x() + b.get_width()/2, v + 0.05, f"{v:.2f}",
                    ha="center", fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel B
    ax = axes[1]
    xs = [b for b, v in zip(budgets, bvals) if v is not None]
    ys = [v for v in bvals if v is not None]
    ax.plot(xs, ys, "o-", color="#9467bd", linewidth=2, markersize=7)
    for x, y in zip(xs, ys):
        ax.text(x, y + 0.02, f"{y:.2f}", ha="center", fontsize=9)
    ax.set_xlabel("Batches per epoch")
    ax.set_ylabel("TSP-100 test cost")
    ax.set_title("(b) Data budget (rollout)")
    ax.set_xticks(budgets)
    ax.grid(True, alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(outdir, f"fig2_config_sensitivity.{ext}"),
                    dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("[fig2] saved fig2_config_sensitivity.pdf/png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--canonical", default="outputs/canonical")
    ap.add_argument("--ablation", default="outputs/canonical_ablation")
    ap.add_argument("--outdir", default="outputs/figures")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    figure1(args.canonical, args.ablation, args.outdir)
    figure2(args.canonical, args.ablation, args.outdir)
    print(f"\nFigures in {args.outdir}/")
    print("Copy fig1_training_curves.pdf and fig2_config_sensitivity.pdf")
    print("into your Overleaf project.")


if __name__ == "__main__":
    main()