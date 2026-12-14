"""
analyze_collapse_onset.py — prove the warmup effect on collapse timing
======================================================================
The best-checkpoint metric masks the warmup effect because REINFORCE's
best checkpoint sits at epoch 0 regardless of warmup length. This reads
the FULL per-epoch validation curve and measures:

  - collapse_onset: first epoch where val_cost exceeds 1.5x its minimum
  - min_cost / min_epoch: the best point
  - final_cost: last epoch
  - stable_epochs: how many epochs stayed near-best before collapse

This is what proves (or refutes) that longer warmup delays collapse,
independent of the best-checkpoint number.

Reads from CSVLogger output (logs/csv/.../metrics.csv) which records
val/cost every epoch — the ModelCheckpoint only keeps top-k, but the
CSV keeps everything.

Usage:
    python analyze_collapse_onset.py --dir outputs/canonical_ablation
"""
import os
import csv
import glob
import argparse
from collections import defaultdict

import numpy as np


def find_metrics_csv(run_dir):
    """CSVLogger writes to logs/csv/version_*/metrics.csv."""
    hits = glob.glob(os.path.join(run_dir, "logs", "csv", "**", "metrics.csv"),
                     recursive=True)
    return hits[0] if hits else None


def read_val_curve(csv_path):
    """Return sorted [(epoch, val_cost)] from a Lightning metrics.csv."""
    epochs = {}
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        # Column may be val/cost or val/reward; prefer cost
        cost_col = None
        for c in reader.fieldnames or []:
            if c in ("val/cost", "val/reward"):
                cost_col = c
                break
        if cost_col is None:
            return []
        f.seek(0)
        reader = csv.DictReader(f)
        for row in reader:
            e = row.get("epoch", "")
            v = row.get(cost_col, "")
            if e == "" or v == "":
                continue
            try:
                e = int(float(e))
                v = float(v)
            except ValueError:
                continue
            # reward -> cost
            if cost_col == "val/reward":
                v = -v
            # keep the last value seen for each epoch
            epochs[e] = v
    return sorted(epochs.items())


def analyze_curve(curve, collapse_factor=1.5):
    """Compute collapse-onset diagnostics from a val cost curve."""
    if not curve:
        return None
    epochs = [e for e, _ in curve]
    costs = [c for _, c in curve]
    min_cost = min(costs)
    min_idx = costs.index(min_cost)
    min_epoch = epochs[min_idx]
    final_cost = costs[-1]

    # collapse onset: first epoch AFTER the min where cost exceeds
    # collapse_factor * min_cost
    onset = None
    threshold = collapse_factor * min_cost
    for e, c in curve:
        if e > min_epoch and c > threshold:
            onset = e
            break

    stable_epochs = (onset - min_epoch) if onset is not None else (epochs[-1] - min_epoch)

    return {
        "min_cost": min_cost,
        "min_epoch": min_epoch,
        "final_cost": final_cost,
        "collapse_onset": onset,
        "stable_epochs": stable_epochs,
        "degrade": final_cost - min_cost,
        "n_epochs": len(curve),
    }


def parse_warmup_from_name(run_name):
    """Extract warmup value from run_name like ..._rollout_w20."""
    for part in run_name.split("_"):
        if part.startswith("w") and part[1:].isdigit():
            return int(part[1:])
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="outputs/canonical_ablation")
    ap.add_argument("--collapse_factor", type=float, default=1.5)
    args = ap.parse_args()

    runs = sorted(glob.glob(os.path.join(args.dir, "*")))
    reinforce_runs = [r for r in runs
                      if os.path.isdir(r) and "reinforce" in os.path.basename(r)]

    print("=" * 84)
    print("COLLAPSE-ONSET ANALYSIS (from full per-epoch validation curves)")
    print("=" * 84)
    print("\nProves whether longer warmup delays collapse, independent of the")
    print("best-checkpoint cost (which is masked at epoch 0).\n")

    # Group by problem for readability
    by_problem = defaultdict(list)
    for run_dir in reinforce_runs:
        name = os.path.basename(run_dir)
        csv_path = find_metrics_csv(run_dir)
        if not csv_path:
            print(f"  [no CSV] {name}")
            continue
        curve = read_val_curve(csv_path)
        diag = analyze_curve(curve, args.collapse_factor)
        if diag is None:
            print(f"  [empty curve] {name}")
            continue
        # problem tag
        prob = "?"
        for p in ["tsp100", "cvrp100", "tsp50", "cvrp50", "tsp200"]:
            if p in name:
                prob = p
                break
        by_problem[prob].append((name, diag))

    for prob in sorted(by_problem):
        print(f"\n--- {prob.upper()} ---")
        print(f"{'run':<50}{'warmup':>7}{'min':>8}{'min_ep':>7}"
              f"{'onset':>7}{'stable':>7}{'final':>8}")
        rows = by_problem[prob]
        # sort by warmup value when present
        rows.sort(key=lambda x: (parse_warmup_from_name(x[0]) or 0))
        for name, d in rows:
            w = parse_warmup_from_name(name)
            wtag = str(w) if w is not None else "-"
            onset = str(d["collapse_onset"]) if d["collapse_onset"] else "none"
            short = name[:48]
            print(f"{short:<50}{wtag:>7}{d['min_cost']:>8.3f}"
                  f"{d['min_epoch']:>7}{onset:>7}{d['stable_epochs']:>7}"
                  f"{d['final_cost']:>8.3f}")

        # Interpretation for warmup series
        warmup_rows = [(parse_warmup_from_name(n), d)
                       for n, d in rows if parse_warmup_from_name(n) is not None]
        if len(warmup_rows) >= 2:
            onsets = [(w, d["collapse_onset"]) for w, d in warmup_rows
                      if d["collapse_onset"] is not None]
            if len(onsets) >= 2:
                ws = [w for w, _ in onsets]
                os_ = [o for _, o in onsets]
                corr = np.corrcoef(ws, os_)[0, 1] if len(set(ws)) > 1 else float("nan")
                print(f"\n  Warmup vs collapse-onset correlation: {corr:+.3f}")
                if corr > 0.5:
                    print("  => Longer warmup DELAYS collapse. The parameter has a")
                    print("     real effect; best-checkpoint metric was masking it.")
                elif abs(corr) < 0.3:
                    print("  => Warmup length does NOT affect collapse timing.")
                    print("     The collapse is structural, not a warmup artifact.")
            else:
                stables = [d["stable_epochs"] for _, d in warmup_rows]
                if len(set(stables)) == 1:
                    print(f"\n  All warmups collapse identically (stable={stables[0]}).")
                    print("  => Collapse is independent of warmup length.")


if __name__ == "__main__":
    main()