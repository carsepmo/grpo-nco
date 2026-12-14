#!/usr/bin/env bash
# ================================================================
# run_canonical_benchmark.sh
# ================================================================
# ONE campaign, ONE code version, full traceability. This regenerates
# the entire GRPO-vs-baselines comparison cleanly so nothing is pooled
# across incompatible code.
#
# Prerequisites (apply PATCH_traceability.py first):
#   - build_run_name() encodes every distinctive parameter
#   - CODE_VERSION stamped into every metrics.json
#   - run_name = build_run_name(args) in train_and_evaluate()
#
# Everything writes to ONE output dir. run_name uniqueness guarantees
# no collisions. DONE flags make it resumable.
#
# GPU budget estimate (single RTX 6000 PRO): ~12-14 days for the full
# set. Split across 2 GPUs with the companion script to halve it.
# ================================================================
set -euo pipefail

OUT="outputs/canonical"
GPU="--accelerator gpu --devices 1 --precision 16-mixed"
BASE="--batch_size 256 --epochs 100 ${GPU} --output_dir ${OUT}"

run() {
    echo ""
    echo "======== [$(date +%H:%M:%S)] $* ========"
    python run_pairwise_benchmark_gpu.py ${BASE} "$@"
}

# ================================================================
# CORE COMPARISON — 5 methods x 4 problems x 5 seeds = 100 runs
# This is the main table. All from the same code version.
# ================================================================
echo "################  CORE: 5 methods x 4 problems x 5 seeds  ################"
for SEED in 42 123 456 789 1011; do
  for PS in tsp:50 tsp:100 cvrp:50 cvrp:100; do
    IFS=: read -r PROB SIZE <<< "$PS"
    # baseline-free / single-update methods
    run --algo reinforce   --problem $PROB --size $SIZE --seed $SEED
    run --algo pomo        --problem $PROB --size $SIZE --seed $SEED --group_size 4
    run --algo grpo_outcome --problem $PROB --size $SIZE --seed $SEED --group_size 4 --T_init 2.0 --T_final 1.0
    run --algo p3o         --problem $PROB --size $SIZE --seed $SEED --T_init 2.0 --T_final 1.0
    run --algo ppo         --problem $PROB --size $SIZE --seed $SEED
  done
done

# ================================================================
# COMPUTE-MATCHED — POMO & REINFORCE at 800 epochs (TSP-100, CVRP-100)
# Matches GRPO's ~312K gradient updates. 3 seeds for significance.
# ================================================================
#echo "################  COMPUTE-MATCHED: 800 epochs  ################"
#for SEED in 42 123 456; do
#  for PS in tsp:100 cvrp:100; do
#    IFS=: read -r PROB SIZE <<< "$PS"
#    run --algo pomo      --problem $PROB --size $SIZE --seed $SEED --group_size 4 --epochs 800
#    run --algo reinforce --problem $PROB --size $SIZE --seed $SEED --epochs 800
#  done
#done

echo ""
echo "################  CANONICAL BENCHMARK COMPLETE  ################"
echo "All runs in ${OUT}/ from code version stamped in metrics.json."
echo "Next: python audit_all_experiments.py  (point SCAN_DIRS at canonical/)"
