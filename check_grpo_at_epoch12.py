"""
check_grpo_at_epoch12.py — Extrae costo de GRPO en epoch ~12
=============================================================
Revisa los logs CSV de GRPO para ver qué costo alcanza en
epoch 12 (compute-equivalente a REINFORCE 100 epochs).

Uso:
    python check_grpo_at_epoch12.py \
        --runs_dir outputs/pairwise_article_benchmark_tuned/
"""

import argparse
import os
import glob
import pandas as pd
import numpy as np
from pathlib import Path


def find_csv_logs(run_dir):
    """Find Lightning CSV log files."""
    patterns = [
        os.path.join(run_dir, "logs", "csv", "**", "metrics.csv"),
        os.path.join(run_dir, "logs", "**", "metrics.csv"),
        os.path.join(run_dir, "**", "metrics.csv"),
    ]
    for pattern in patterns:
        files = glob.glob(pattern, recursive=True)
        if files:
            return files
    return []


def extract_val_reward_curve(csv_files):
    """Extract val/reward per epoch from CSV logs."""
    all_data = []
    for f in csv_files:
        try:
            df = pd.read_csv(f)
            # Lightning CSV logger stores metrics with step and epoch
            if 'val/reward' in df.columns:
                val_rows = df[df['val/reward'].notna()][['epoch', 'val/reward', 'step']].copy()
                all_data.append(val_rows)
            elif 'val_reward' in df.columns:
                val_rows = df[df['val_reward'].notna()][['epoch', 'val_reward', 'step']].copy()
                val_rows.rename(columns={'val_reward': 'val/reward'}, inplace=True)
                all_data.append(val_rows)
        except Exception as e:
            print(f"  Warning: could not read {f}: {e}")

    if not all_data:
        return None

    combined = pd.concat(all_data, ignore_index=True)
    combined = combined.sort_values('epoch').drop_duplicates(subset='epoch', keep='last')
    return combined


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs_dir", required=True)
    args = p.parse_args()

    target_algos = ["grpo_outcome"]
    target_epoch = 12  # compute-equivalent to REINFORCE at 100 epochs

    print("="*70)
    print(f"GRPO COST AT EPOCH {target_epoch} (compute-equivalent to REINFORCE 100ep)")
    print("="*70)

    for entry in sorted(os.listdir(args.runs_dir)):
        entry_path = os.path.join(args.runs_dir, entry)
        if not os.path.isdir(entry_path):
            continue

        algo = entry.rsplit("_s", 1)[0] if "_s" in entry else entry

        if not any(a in entry for a in target_algos):
            continue

        csv_files = find_csv_logs(entry_path)
        if not csv_files:
            print(f"\n  {entry}: no CSV logs found")
            print(f"    Searched: {entry_path}/logs/")
            continue

        curve = extract_val_reward_curve(csv_files)
        if curve is None or curve.empty:
            print(f"\n  {entry}: no val/reward data in logs")
            continue

        print(f"\n  {entry}:")
        print(f"    CSV files: {[os.path.basename(f) for f in csv_files]}")
        print(f"    Epochs logged: {int(curve['epoch'].min())} to {int(curve['epoch'].max())}")

        # Find closest epoch to target
        target_row = curve.iloc[(curve['epoch'] - target_epoch).abs().argsort()[:1]]
        if not target_row.empty:
            ep = int(target_row['epoch'].iloc[0])
            reward = target_row['val/reward'].iloc[0]
            cost = -reward
            print(f"    At epoch {ep}: val/reward = {reward:.4f} → cost = {cost:.4f}")

        # Also show first, middle, and final
        for label, idx in [("First", 0), ("Epoch 12", None), ("Epoch 50", None), ("Final", -1)]:
            if idx is not None:
                row = curve.iloc[idx]
            elif label == "Epoch 12":
                close = curve.iloc[(curve['epoch'] - 12).abs().argsort()[:1]]
                if close.empty: continue
                row = close.iloc[0]
            elif label == "Epoch 50":
                close = curve.iloc[(curve['epoch'] - 50).abs().argsort()[:1]]
                if close.empty: continue
                row = close.iloc[0]
            else:
                continue

            cost = -row['val/reward']
            print(f"    {label:10s} (epoch {int(row['epoch']):3d}): cost = {cost:.4f}")

    # Also check ALL algorithms at epoch 12 for TSP-100 and CVRP-100
    print("\n" + "="*70)
    print("ALL ALGORITHMS AT EPOCH 12 (TSP-100 and CVRP-100)")
    print("="*70)

    for entry in sorted(os.listdir(args.runs_dir)):
        entry_path = os.path.join(args.runs_dir, entry)
        if not os.path.isdir(entry_path):
            continue

        # Filter to TSP-100 and CVRP-100 only
        if "100" not in entry:
            continue

        csv_files = find_csv_logs(entry_path)
        if not csv_files:
            continue

        curve = extract_val_reward_curve(csv_files)
        if curve is None or curve.empty:
            continue

        close = curve.iloc[(curve['epoch'] - target_epoch).abs().argsort()[:1]]
        if close.empty:
            continue

        ep = int(close['epoch'].iloc[0])
        cost = -close['val/reward'].iloc[0]
        final_cost = -curve.iloc[-1]['val/reward']

        print(f"  {entry:45s} epoch {ep:3d}: {cost:.3f}  (final: {final_cost:.3f})")


if __name__ == "__main__":
    main()
