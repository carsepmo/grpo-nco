"""
audit_canonical.py — corrected audit for the canonical campaign
================================================================
Fixes over audit_all_experiments.py:
  1. Recognizes provenances: canonical, ablation, compute (not the old
     benchmark/orig_paper labels).
  2. Cross-check groups runs by a FULL config signature (bpe, clip, K,
     T, warmup, baseline included), so ablation variants are never
     mistaken for the same config.
  3. Step 5 statistics use only DEFAULT-config runs from the canonical
     campaign: the clean 5-seed comparison with no ablated parameters.

A run is "default config" if it has no ablation modifier: base
batch/epochs, group_size 4 (for group methods), K=2, clip=0.2,
T=2->1 (for GRPO/P3O), rollout w1 (for REINFORCE), and no bpe override.

Usage:
    python audit_canonical.py
    python audit_canonical.py --csv outputs/canonical_clean.csv
"""

import os
import json
import glob
import csv
import argparse
from collections import defaultdict

import numpy as np

try:
    from scipy import stats as sps
    HAVE_SCIPY = True
except ImportError:
    HAVE_SCIPY = False

try:
    from tensorboard.backend.event_processing import event_accumulator
    HAVE_TB = True
except ImportError:
    HAVE_TB = False


SCAN_DIRS = [
    ("canonical/*",           "canonical"),
    ("canonical_ablation/*",  "ablation"),
    ("canonical_compute/*",   "compute"),
    ("rev_tsp100_5seed/*",    "ablation"), #new
]

INNER_LOOP_ALGOS = {"grpo_outcome", "p3o", "ppo", "grpo_pomo"}
LABEL = {"grpo_outcome": "GRPO", "pomo": "POMO", "reinforce": "REINFORCE",
         "p3o": "P3O", "ppo": "PPO", "grpo_pomo": "GRPO-POMO"}


def load_run(run_dir, provenance):
    mp = os.path.join(run_dir, "metrics.json")
    cp = os.path.join(run_dir, "config.json")
    if not os.path.exists(mp):
        return None
    try:
        with open(mp) as f:
            m = json.load(f)
    except Exception:
        return None
    if "fixed_test_cost_estimate" not in m:
        return None
    cfg = {}
    if os.path.exists(cp):
        try:
            with open(cp) as f:
                cfg = json.load(f)
        except Exception:
            pass

    def g(k, d=None):
        return cfg.get(k, m.get(k, d))

    rec = {
        "provenance": provenance, "run_dir": run_dir,
        "algo": m.get("algo"), "problem": m.get("problem"),
        "size": m.get("size"), "seed": m.get("seed"),
        "epochs": m.get("epochs"), "batch_size": m.get("batch_size"),
        "group_size": m.get("group_size"), "lr": m.get("lr"),
        "T_init": m.get("T_init"), "T_final": m.get("T_final"),
        "cost": m.get("fixed_test_cost_estimate"),
        "val_cost": m.get("fixed_val_cost_estimate"),
        "wall_time_s": m.get("train_wall_time_s"),
        "best_ckpt": m.get("best_fixed_val_ckpt", ""),
        "code_version": m.get("code_version", "unknown"),
        "warmup_epochs": g("warmup_epochs"),
        "reinforce_baseline": g("reinforce_baseline"),
        "batches_per_epoch": g("batches_per_epoch"),
        "train_data_size": g("train_data_size", 100000),
        "inner_epochs": g("inner_epochs"),
        "mini_batch_size": g("mini_batch_size"),
        "clip_range": g("clip_range"),
    }
    bc = rec["best_ckpt"] or ""
    rec["best_epoch"] = None
    if "epoch=" in bc:
        try:
            rec["best_epoch"] = int(bc.split("epoch=")[1].split("-")[0])
        except Exception:
            pass
    return rec


def collect():
    runs = []
    for pattern, prov in SCAN_DIRS:
        for d in sorted(glob.glob(os.path.join("outputs", pattern))):
            if os.path.isdir(d):
                r = load_run(d, prov)
                if r:
                    runs.append(r)
    return runs


def full_signature(r):
    """Every behaviour-changing parameter. Two runs with the same
    signature MUST produce the same result."""
    return (
        r["algo"], r["problem"], r["size"], r["seed"],
        r["epochs"], r["batch_size"], r["group_size"],
        r["lr"], r["T_init"], r["T_final"],
        r["warmup_epochs"], r["reinforce_baseline"],
        r["batches_per_epoch"], r["inner_epochs"],
        r["mini_batch_size"], r["clip_range"],
    )


def is_default_config(r):
    """True if the run uses the canonical default settings for its algo
    (no ablated parameter). This is the clean comparison set."""
    if r["epochs"] != 100 or r["batch_size"] != 256:
        return False
    if r["batches_per_epoch"] is not None:
        return False
    algo = r["algo"]
    if algo in ("pomo", "grpo_outcome", "grpo_pomo"):
        if r["group_size"] != 4:
            return False
    if algo in ("grpo_outcome", "p3o", "ppo", "grpo_pomo"):
        if r["inner_epochs"] not in (2, None):
            return False
        if r["clip_range"] not in (0.2, None):
            return False
    if algo in ("grpo_outcome", "p3o", "grpo_pomo"):
        if not (r["T_init"] in (2.0, None) and r["T_final"] in (1.0, None)):
            return False
    if algo == "reinforce":
        if r["reinforce_baseline"] not in ("rollout", None):
            return False
        if r["warmup_epochs"] not in (1, None):
            return False
    return True


# ══════════════════════════════════════════════════════════════
def step1_inventory(runs):
    print("\n" + "=" * 78)
    print("STEP 1 — INVENTORY")
    print("=" * 78)
    print(f"\nTotal runs: {len(runs)}")

    versions = defaultdict(int)
    for r in runs:
        versions[r["code_version"]] += 1
    print("\nBy code_version (should be ONE for a clean campaign):")
    for v, n in sorted(versions.items()):
        print(f"  {v:<25} {n:>4} runs")

    print("\nDefault-config runs (the clean comparison set):")
    defaults = [r for r in runs if is_default_config(r)]
    seedmap = defaultdict(set)
    for r in defaults:
        seedmap[(r["algo"], f"{r['problem']}{r['size']}")].add(r["seed"])
    for k in sorted(seedmap):
        s = sorted(seedmap[k])
        flag = "" if len(s) >= 5 else f"  <-- {len(s)} seeds only"
        print(f"  {LABEL.get(k[0],k[0]):<11} {k[1]:<9} n={len(s)} seeds={s}{flag}")


def step2_integrity(runs):
    print("\n" + "=" * 78)
    print("STEP 2 — INTEGRITY: identical signature must give identical cost")
    print("=" * 78)
    bysig = defaultdict(list)
    for r in runs:
        bysig[full_signature(r)].append(r)

    conflict = 0
    for sig, group in bysig.items():
        costs = [r["cost"] for r in group]
        if len(group) > 1 and (max(costs) - min(costs)) > 1e-5:
            conflict += 1
            print(f"\n  CONFLICT: {LABEL.get(sig[0],sig[0])} "
                  f"{sig[1]}{sig[2]} s{sig[3]} — same config, diff cost:")
            for r in group:
                print(f"    {r['cost']:.6f}  {r['run_dir']}")
    if conflict == 0:
        print("\n  OK — every set of identical-signature runs agrees.")
        print("  (Runs that differ in any parameter are NOT flagged here.)")

    # Warmup diagnostic: is the warmup family truly flat?
    print("\n--- Warmup family (REINFORCE rollout, varying warmup) ---")
    wf = defaultdict(list)
    for r in runs:
        if (r["algo"] == "reinforce" and r["reinforce_baseline"] in ("rollout", None)
                and r["batches_per_epoch"] is None and r["epochs"] == 100):
            wf[(r["problem"], r["size"], r["seed"])].append(r)
    for k, group in sorted(wf.items()):
        ws = sorted(group, key=lambda x: (x["warmup_epochs"] or 1))
        costs = {r["warmup_epochs"]: r["cost"] for r in ws}
        spread = max(costs.values()) - min(costs.values())
        line = " ".join(f"w{w}={c:.3f}" for w, c in sorted(costs.items()))
        note = "FLAT (best-ckpt masks warmup)" if spread < 1e-5 else f"spread={spread:.3f}"
        print(f"  {k[0].upper()}-{k[1]} s{k[2]}: {line}  [{note}]")


def tb_val_curve(run_dir):
    if not HAVE_TB:
        return []
    files = sorted(glob.glob(os.path.join(run_dir, "logs", "**", "events*"),
                             recursive=True), key=os.path.getsize, reverse=True)
    if not files:
        return []
    try:
        ea = event_accumulator.EventAccumulator(files[0]); ea.Reload()
        tags = ea.Tags().get("scalars", [])
        tag = "val/cost" if "val/cost" in tags else (
              "val/reward" if "val/reward" in tags else None)
        if not tag:
            return []
        sign = -1 if tag == "val/reward" else 1
        return [(e.step, sign * e.value) for e in ea.Scalars(tag)]
    except Exception:
        return []


def step3_best_vs_final(runs):
    print("\n" + "=" * 78)
    print("STEP 3 — BEST vs FINAL (collapse detection)")
    print("=" * 78)
    if not HAVE_TB:
        print("[SKIP] tensorboard not available.")
        return
    sel = [r for r in runs if is_default_config(r)
           and r["problem"] in ("tsp", "cvrp") and r["size"] == 100]
    sel.sort(key=lambda r: (r["algo"], r["problem"], r["seed"]))
    print(f"\n{'algo':<11}{'prob':<7}{'seed':>5}{'best_ep':>8}"
          f"{'best':>9}{'final':>9}{'degrade':>9}")
    print("-" * 60)
    for r in sel:
        curve = tb_val_curve(r["run_dir"])
        if not curve:
            continue
        vals = [v for _, v in curve]
        best, final = min(vals), vals[-1]
        bi = vals.index(best)
        deg = final - best
        flag = "  <-- COLLAPSE" if deg > 5 else ""
        print(f"{LABEL.get(r['algo'],r['algo']):<11}{r['problem']:<7}"
              f"{r['seed']:>5}{bi:>8}{best:>9.3f}{final:>9.3f}{deg:>9.3f}{flag}")


def updates_per_batch(r):
    if r["algo"] not in INNER_LOOP_ALGOS:
        return 1
    K = r["inner_epochs"] or 2
    mb = r["mini_batch_size"] or 0.25
    n_mb = int(round(1.0 / mb)) if isinstance(mb, float) and 0 < mb <= 1 else 1
    return K * n_mb


def rollouts_per_instance(r):
    a = r["algo"]
    if a in ("pomo", "grpo_outcome", "grpo_pomo"):
        return r["group_size"] or 1
    if a == "p3o":
        return 2
    if a == "reinforce":
        return 2
    return 1


def budget(r):
    tds = r["train_data_size"] or 100000
    bs = r["batch_size"] or 256
    ep = r["epochs"] or 100
    batches = tds // bs
    return {
        "grad_upd": ep * batches * updates_per_batch(r),
        "instances": ep * tds,
        "trajectories": ep * tds * rollouts_per_instance(r),
        "hours": (r["wall_time_s"] or 0) / 3600.0,
    }


def step4_compute(runs):
    print("\n" + "=" * 78)
    print("STEP 4 — COMPUTE ACCOUNTING")
    print("=" * 78)
    for prob, size in [("tsp", 100), ("cvrp", 100)]:
        print(f"\n{prob.upper()}-{size} (seed 42; default + compute-matched):")
        print(f"{'method':<11}{'ep':>5}{'cost':>8}{'grad_upd':>12}"
              f"{'instances':>13}{'traject.':>13}{'hrs':>7}")
        sel = [r for r in runs if r["problem"] == prob and r["size"] == size
               and r["seed"] == 42
               and (is_default_config(r) or r["epochs"] == 800)]
        sel.sort(key=lambda r: (r["algo"], r["epochs"]))
        for r in sel:
            b = budget(r)
            print(f"{LABEL.get(r['algo'],r['algo']):<11}{r['epochs']:>5}"
                  f"{r['cost']:>8.3f}{b['grad_upd']:>12,}"
                  f"{b['instances']:>13,}{b['trajectories']:>13,}"
                  f"{b['hours']:>7.1f}")


def ci95(vals):
    v = np.asarray(vals, float)
    n = len(v)
    if n < 2:
        return 0.0
    sem = np.std(v, ddof=1) / np.sqrt(n)
    t = sps.t.ppf(0.975, n - 1) if HAVE_SCIPY else 1.96
    return t * sem


def step5_statistics(runs):
    print("\n" + "=" * 78)
    print("STEP 5 — STATISTICS (default-config runs only, 5 seeds)")
    print("=" * 78)
    defaults = [r for r in runs if is_default_config(r)]
    for prob, size in [("tsp", 50), ("tsp", 100), ("cvrp", 50), ("cvrp", 100)]:
        print(f"\n--- {prob.upper()}-{size} ---")
        peralgo = {}
        for algo in ["grpo_outcome", "pomo", "reinforce", "p3o", "ppo"]:
            sel = [r for r in defaults if r["algo"] == algo
                   and r["problem"] == prob and r["size"] == size]
            if not sel:
                continue
            costs = {r["seed"]: r["cost"] for r in sel}
            peralgo[algo] = costs
            vals = list(costs.values())
            seeds = sorted(costs)
            print(f"  {LABEL.get(algo,algo):<11} {np.mean(vals):8.3f} "
                  f"± {ci95(vals):.3f}  n={len(vals)} seeds={seeds}")
            if len(vals) > 1 and (max(vals) - min(vals)) > 0.5:
                detail = ", ".join(f"{s}:{costs[s]:.3f}" for s in seeds)
                print(f"      [!] large spread — per seed: {detail}")
        if HAVE_SCIPY and "grpo_outcome" in peralgo and "pomo" in peralgo:
            shared = sorted(set(peralgo["grpo_outcome"]) & set(peralgo["pomo"]))
            if len(shared) >= 3:
                g = [peralgo["grpo_outcome"][s] for s in shared]
                p = [peralgo["pomo"][s] for s in shared]
                t, pv = sps.ttest_rel(g, p)
                win = "GRPO" if np.mean(g) < np.mean(p) else "POMO"
                sig = "SIGNIFICANT" if pv < 0.05 else "n.s."
                print(f"      GRPO vs POMO (n={len(shared)}): t={t:.3f} "
                      f"p={pv:.4f} -> {win} better, {sig}")


def step6_ablation_tables(runs):
    """Instead of a broken cross-check, print the actual ablation tables."""
    print("\n" + "=" * 78)
    print("STEP 6 — ABLATION TABLES (each varies ONE parameter)")
    print("=" * 78)

    def pick(**kw):
        out = []
        for r in runs:
            ok = True
            for k, v in kw.items():
                if r.get(k) != v:
                    ok = False
                    break
            if ok:
                out.append(r)
        return out

    # Warmup (rollout) — TSP-100 & CVRP-100
    print("\n--- Warmup ablation (REINFORCE rollout, seed 42) ---")
    for prob, size in [("tsp", 100), ("cvrp", 100)]:
        row = []
        for w in [1, 5, 10, 20, 50]:
            hit = [r for r in runs if r["algo"] == "reinforce"
                   and r["problem"] == prob and r["size"] == size
                   and r["seed"] == 42 and r["warmup_epochs"] == w
                   and r["reinforce_baseline"] in ("rollout", None)
                   and r["batches_per_epoch"] is None]
            row.append(f"w{w}={hit[0]['cost']:.3f}" if hit else f"w{w}=--")
        print(f"  {prob.upper()}-{size}: " + "  ".join(row))

    # Exponential vs rollout
    print("\n--- Baseline type (REINFORCE, seed 42) ---")
    for prob, size in [("tsp", 100), ("cvrp", 100)]:
        roll = [r for r in runs if r["algo"] == "reinforce"
                and r["problem"] == prob and r["size"] == size and r["seed"] == 42
                and r["reinforce_baseline"] in ("rollout", None)
                and r["warmup_epochs"] in (1, None) and r["batches_per_epoch"] is None]
        exp = [r for r in runs if r["algo"] == "reinforce"
               and r["problem"] == prob and r["size"] == size and r["seed"] == 42
               and r["reinforce_baseline"] == "exponential"]
        rc = f"{roll[0]['cost']:.3f}" if roll else "--"
        ec = f"{exp[0]['cost']:.3f}" if exp else "--"
        print(f"  {prob.upper()}-{size}: rollout={rc}  exponential={ec}")

    # Data budget
    print("\n--- Data budget (batches per epoch, TSP-100 seed 42) ---")
    for algo in ["reinforce", "grpo_outcome", "pomo"]:
        row = []
        for bpe in [391, 1000, 2500]:
            hit = [r for r in runs if r["algo"] == algo
                   and r["problem"] == "tsp" and r["size"] == 100
                   and r["seed"] == 42 and r["batches_per_epoch"] == bpe]
            row.append(f"bpe{bpe}={hit[0]['cost']:.3f}" if hit else f"bpe{bpe}=--")
        print(f"  {LABEL.get(algo,algo):<10}: " + "  ".join(row))

    # Group size
    print("\n--- Group size G (TSP-100 & CVRP-100, seed 42) ---")
    for prob, size in [("tsp", 100), ("cvrp", 100)]:
        for algo in ["grpo_outcome", "pomo"]:
            row = []
            for G in [4, 8, 16]:
                hit = [r for r in runs if r["algo"] == algo
                       and r["problem"] == prob and r["size"] == size
                       and r["seed"] == 42 and r["group_size"] == G
                       and r["batches_per_epoch"] is None
                       and r["inner_epochs"] in (2, None)
                       and r["clip_range"] in (0.2, None)]
                row.append(f"G{G}={hit[0]['cost']:.3f}" if hit else f"G{G}=--")
            print(f"  {prob.upper()}-{size} {LABEL.get(algo,algo):<6}: "
                  + "  ".join(row))

    # Temperature
    print("\n--- Temperature (GRPO, TSP-100 seed 42) ---")
    row = []
    for ti, tf in [(1.0, 1.0), (2.0, 1.0), (3.0, 1.0)]:
        hit = [r for r in runs if r["algo"] == "grpo_outcome"
               and r["problem"] == "tsp" and r["size"] == 100 and r["seed"] == 42
               and r["T_init"] == ti and r["T_final"] == tf
               and r["group_size"] == 4 and r["batches_per_epoch"] is None
               and r["inner_epochs"] in (2, None) and r["clip_range"] in (0.2, None)]
        row.append(f"T{ti}->{tf}={hit[0]['cost']:.3f}" if hit else f"T{ti}=--")
    print("  " + "  ".join(row))

    # K and clip
    print("\n--- Inner epochs K (GRPO, TSP-100 seed 42) ---")
    row = []
    for K in [1, 2, 4]:
        hit = [r for r in runs if r["algo"] == "grpo_outcome"
               and r["problem"] == "tsp" and r["size"] == 100 and r["seed"] == 42
               and r["inner_epochs"] == K and r["group_size"] == 4
               and r["clip_range"] in (0.2, None) and r["batches_per_epoch"] is None
               and r["T_init"] == 2.0]
        row.append(f"K{K}={hit[0]['cost']:.3f}" if hit else f"K{K}=--")
    print("  " + "  ".join(row))

    print("\n--- Clip range (GRPO, TSP-100 seed 42) ---")
    row = []
    for c in [0.1, 0.2, 0.3]:
        hit = [r for r in runs if r["algo"] == "grpo_outcome"
               and r["problem"] == "tsp" and r["size"] == 100 and r["seed"] == 42
               and r["clip_range"] == c and r["group_size"] == 4
               and r["inner_epochs"] in (2, None) and r["batches_per_epoch"] is None
               and r["T_init"] == 2.0]
        row.append(f"clip{c}={hit[0]['cost']:.3f}" if hit else f"clip{c}=--")
    print("  " + "  ".join(row))


def dump_csv(runs, path):
    keys = ["provenance", "code_version", "run_dir", "algo", "problem", "size",
            "seed", "epochs", "batch_size", "group_size", "lr", "T_init",
            "T_final", "warmup_epochs", "reinforce_baseline", "batches_per_epoch",
            "train_data_size", "inner_epochs", "mini_batch_size", "clip_range",
            "cost", "val_cost", "wall_time_s", "best_epoch", "is_default"]
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in runs:
            row = dict(r)
            row["is_default"] = is_default_config(r)
            w.writerow(row)
    print(f"\n[CSV] {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="outputs/canonical_clean.csv")
    args = ap.parse_args()
    runs = collect()
    if not runs:
        print("No runs found under outputs/canonical*/")
        return
    step1_inventory(runs)
    step2_integrity(runs)
    step3_best_vs_final(runs)
    step4_compute(runs)
    step5_statistics(runs)
    step6_ablation_tables(runs)
    dump_csv(runs, args.csv)
    print("\n" + "=" * 78)
    print("AUDIT COMPLETE — the tables above map directly to paper tables.")
    print("=" * 78)


if __name__ == "__main__":
    main()