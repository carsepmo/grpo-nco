#!/usr/bin/env bash
# ================================================================
# run_compute_matched.sh — Experimentos de fairness computacional
# ================================================================
# Ejecuta POMO y REINFORCE con 800 epochs (matcheando gradient
# updates de GRPO a 100 epochs) en TSP-100 y CVRP-100.
#
# Tiempo estimado: ~20h total (4 runs × ~5h cada uno)
# ================================================================

set -euo pipefail

OUTPUT_DIR="outputs/compute_matched"

echo "============================================================"
echo "EXPERIMENTO A: POMO 800 epochs (gradient-matched con GRPO)"
echo "============================================================"

# POMO TSP-100, 800 epochs, seed 42 (~9.6h)
echo "[1/4] POMO TSP-100 s42 (800 epochs)"
python run_pairwise_benchmark_gpu.py \
    --algo pomo \
    --problem tsp \
    --size 100 \
    --seed 42 \
    --accelerator gpu \
    --devices 1 \
    --precision 16-mixed \
    --epochs 800 \
    --batch_size 256 \
    --output_dir "$OUTPUT_DIR"

# POMO CVRP-100, 800 epochs, seed 42 (~9.6h)
echo "[2/4] POMO CVRP-100 s42 (800 epochs)"
python run_pairwise_benchmark_gpu.py \
    --algo pomo \
    --problem cvrp \
    --size 100 \
    --seed 42 \
    --accelerator gpu \
    --devices 1 \
    --precision 16-mixed \
    --epochs 800 \
    --batch_size 256 \
    --output_dir "$OUTPUT_DIR"

echo "============================================================"
echo "EXPERIMENTO B: REINFORCE 800 epochs (gradient-matched)"
echo "============================================================"

# REINFORCE TSP-100, 800 epochs, seed 42
# (Confirma si el degradamiento persiste o se recupera eventualmente)
echo "[3/4] REINFORCE TSP-100 s42 (800 epochs)"
python run_pairwise_benchmark_gpu.py \
    --algo reinforce \
    --problem tsp \
    --size 100 \
    --seed 42 \
    --accelerator gpu \
    --devices 1 \
    --precision 16-mixed \
    --epochs 800 \
    --batch_size 256 \
    --output_dir "$OUTPUT_DIR"

# REINFORCE CVRP-100, 800 epochs, seed 42
echo "[4/4] REINFORCE CVRP-100 s42 (800 epochs)"
python run_pairwise_benchmark_gpu.py \
    --algo reinforce \
    --problem cvrp \
    --size 100 \
    --seed 42 \
    --accelerator gpu \
    --devices 1 \
    --precision 16-mixed \
    --epochs 800 \
    --batch_size 256 \
    --output_dir "$OUTPUT_DIR"

echo ""
echo "============================================================"
echo "TODOS LOS RUNS COMPLETADOS"
echo "============================================================"
echo "Resultados en: $OUTPUT_DIR/"
echo ""
echo "Comparación esperada:"
echo "  GRPO TSP-100 (100ep, 312K updates): 8.20"
echo "  POMO TSP-100 (800ep, 312K updates): ???"
echo "  REINFORCE TSP-100 (800ep, 312K updates): ???"
echo ""
echo "  GRPO CVRP-100 (100ep, 312K updates): 16.78"
echo "  POMO CVRP-100 (800ep, 312K updates): ???"
echo "  REINFORCE CVRP-100 (800ep, 312K updates): ???"
