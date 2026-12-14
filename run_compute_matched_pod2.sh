#!/usr/bin/env bash
# ================================================================
# run_compute_matched_pod2.sh
# ================================================================
# Runs ONLY the compute-matched block (800 epochs), reduced to a
# single seed. Meant for pod 2, in parallel with the core campaign
# finishing on pod 1.
#
# Rationale: the compute-matched comparison answers a QUALITATIVE
# question (does POMO@800ep beat GRPO@100ep at equal gradient
# updates?). One seed per config is adequate evidence for that;
# statistical significance lives in the 5-seed core comparison, not
# here. This cuts 12 runs -> 4 runs.
#
# Writes to outputs/canonical/ with the SAME run_name scheme, so the
# audit pools them correctly with the core (same code version). No
# collision: 800-epoch runs get distinct run_names (ep800) from the
# 100-epoch core runs.
# ================================================================
set -euo pipefail

OUT="outputs/canonical_compute"
GPU="--accelerator gpu --devices 1 --precision 16-mixed"
BASE="--batch_size 256 --epochs 800 ${GPU} --output_dir ${OUT}"

run() {
    echo ""
    echo "======== [$(date +%H:%M:%S)] $* ========"
    python run_pairwise_benchmark_gpu.py ${BASE} "$@"
}

echo "################  COMPUTE-MATCHED (800ep, seed 42 only)  ################"
for PS in tsp:100 cvrp:100; do
    IFS=: read -r PROB SIZE <<< "$PS"
    run --algo pomo      --problem $PROB --size $SIZE --seed 42 --group_size 4
    run --algo reinforce --problem $PROB --size $SIZE --seed 42
done

echo ""
echo "################  COMPUTE-MATCHED COMPLETE  ################"
echo "4 runs at 800 epochs. Pools with core via run_name (ep800 tag)."
