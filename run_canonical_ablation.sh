#!/usr/bin/env bash
# ================================================================
# run_canonical_ablations.sh
# ================================================================
# Ablations for the revision, all from the SAME code version as
# run_canonical_benchmark.sh. Run AFTER (or in parallel on GPU 2).
#
# These answer specific reviewer points:
#   WARMUP  -> R5#2/R6#2 (is REINFORCE collapse a warmup artifact?)
#   BUDGET  -> R5#2 + data-efficiency narrative
#   G       -> R5#5 (group size)
#   TEMP    -> R5#5 (temperature, and the T-matching confound)
#   K       -> R5#5 (PPO inner epochs)
#   CLIP    -> R5#5 (clip threshold)
#
# CRITICAL for warmup: we now log the FULL validation curve, so the
# analysis compares collapse-onset epoch across warmups, not just the
# best checkpoint (which is masked at epoch 0). See analyze note.
# ================================================================
set -euo pipefail

OUT="outputs/canonical_ablation"
GPU="--accelerator gpu --devices 1 --precision 16-mixed"
BASE="--batch_size 256 --epochs 100 ${GPU} --output_dir ${OUT}"

run() {
    echo ""
    echo "======== [$(date +%H:%M:%S)] $* ========"
    python run_pairwise_benchmark_gpu.py ${BASE} "$@"
}

# ── WARMUP ablation (R5#2/R6#2) — TSP-100 & CVRP-100, 2 seeds ──
# With per-epoch curves logged, we can show WHETHER longer warmup
# delays the collapse, even if best-checkpoint cost is unchanged.
echo "################  WARMUP ablation  ################"
for W in 1 5 10 20 50; do
  for PS in tsp:100 cvrp:100; do
    IFS=: read -r PROB SIZE <<< "$PS"
    for SEED in 42 123; do
      run --algo reinforce --problem $PROB --size $SIZE --seed $SEED \
          --reinforce_baseline rollout --warmup_epochs $W
    done
  done
done

# ── Exponential baseline (no rollout) — isolates rollout as cause ──
echo "################  Exponential baseline  ################"
for PS in tsp:100 cvrp:100; do
  IFS=: read -r PROB SIZE <<< "$PS"
  for SEED in 42 123; do
    run --algo reinforce --problem $PROB --size $SIZE --seed $SEED \
        --reinforce_baseline exponential
  done
done

# ── DATA BUDGET (data-efficiency narrative) — TSP-100, seed 42 ──
echo "################  Data-budget ablation  ################"
for BPE in 391 1000 2500; do
  for ALGO in reinforce grpo_outcome pomo; do
    EXTRA=""
    [ "$ALGO" = "grpo_outcome" ] && EXTRA="--group_size 4 --T_init 2.0 --T_final 1.0"
    [ "$ALGO" = "pomo" ] && EXTRA="--group_size 4"
    run --algo $ALGO --problem tsp --size 100 --seed 42 \
        --batches_per_epoch $BPE $EXTRA
  done
done

# ── GROUP SIZE (R5#5) — GRPO & POMO, TSP-100 & CVRP-100, seed 42 ──
echo "################  Group-size ablation  ################"
for G in 4 8 16; do
  for PS in tsp:100 cvrp:100; do
    IFS=: read -r PROB SIZE <<< "$PS"
    run --algo grpo_outcome --problem $PROB --size $SIZE --seed 42 \
        --group_size $G --T_init 2.0 --T_final 1.0
    run --algo pomo --problem $PROB --size $SIZE --seed 42 --group_size $G
  done
done

# ── TEMPERATURE (R5#5 + confound) — GRPO, TSP-100, seed 42 ──
# T=1.0 constant removes the exploration asymmetry vs POMO.
echo "################  Temperature ablation  ################"
for T in "1.0 1.0" "2.0 1.0" "3.0 1.0"; do
  read TI TF <<< "$T"
  run --algo grpo_outcome --problem tsp --size 100 --seed 42 \
      --group_size 4 --T_init $TI --T_final $TF
done

# ── INNER EPOCHS K (R5#5) — GRPO, TSP-100, seed 42 ──
echo "################  Inner-epochs K ablation  ################"
for K in 1 2 4; do
  run --algo grpo_outcome --problem tsp --size 100 --seed 42 \
      --group_size 4 --inner_epochs $K --T_init 2.0 --T_final 1.0
done

# ── CLIP RANGE (R5#5) — GRPO, TSP-100, seed 42 ──
echo "################  Clip-range ablation  ################"
for C in 0.1 0.2 0.3; do
  run --algo grpo_outcome --problem tsp --size 100 --seed 42 \
      --group_size 4 --clip_range $C --T_init 2.0 --T_final 1.0
done

# ── TSP-200 scale (R5#6) — 3 methods, seed 42 ──
echo "################  TSP-200 scale test  ################"
for ALGO in grpo_outcome pomo reinforce; do
  EXTRA=""
  [ "$ALGO" = "grpo_outcome" ] && EXTRA="--group_size 4 --T_init 2.0 --T_final 1.0"
  [ "$ALGO" = "pomo" ] && EXTRA="--group_size 4"
  run --algo $ALGO --problem tsp --size 200 --seed 42 --batch_size 128 $EXTRA
done

echo ""
echo "################  ABLATIONS COMPLETE  ################"