# Baseline-Free Policy Optimization for Neural Combinatorial Optimization

Implementation of GRPO (Group Relative Policy Optimization) and P3O (Pairwise Proximal Policy Optimization) as training algorithms for neural combinatorial optimization within the [RL4CO](https://github.com/ai4co/rl4co) framework.

## Overview

This repository provides drop-in RL4CO-compatible implementations of two algorithms from the LLM alignment literature, evaluated on standard routing benchmarks (TSP and CVRP).

## Installation

```bash
conda create -n grpo-nco python=3.12 -y
conda activate grpo-nco
pip install -r requirements.txt
git clone https://github.com/carsepmo/grpo-nco.git
cd grpo-nco
```

Tested with: Python 3.12, RL4CO 0.4.x, PyTorch 2.6, Lightning 2.5, CUDA 12.x

## Reproducing Results

### Full benchmark (5 algorithms × 4 problems × 2 seeds)

```bash
python run_pairwise_benchmark_gpu.py \
    --run_all --accelerator gpu --devices 1 \
    --precision 16-mixed --epochs 100 --batch_size 256 \
    --output_dir outputs/benchmark/
```

### Compute-matched experiments (POMO/REINFORCE at 800 epochs)

```bash
bash run_compute_matched.sh
```

### Validate checkpoints and generate figures

```bash
python validate_checkpoints.py \
    --summary_csv outputs/benchmark/summary.csv \
    --test_size 10000 --output_dir outputs/validation/

python plot_training_curves.py \
    --runs_dir outputs/benchmark/ \
    --compute_dir outputs/compute_matched/ \
    --output_dir outputs/figures/
```

## Repository Structure

```
grpo-nco/
├── grpo_rl4co.py                  # GRPO implementation for RL4CO
├── p3o_rl4co.py                   # P3O implementation for RL4CO
├── scheduler.py                   # Temperature annealing callback
├── fixed_eval.py                  # Fixed-dataset evaluation utilities
├── run_pairwise_benchmark_gpu.py  # Main benchmark script
├── run_compute_matched.sh         # Compute-matched experiments
├── validate_checkpoints.py        # Independent checkpoint validation
├── plot_training_curves.py        # Figure generation for paper
├── check_grpo_at_epoch12.py       # GRPO learning curve extraction
├── aggregate_pairwise_results.py  # Results aggregation
├── verify_pairwise_algorithms.py  # Algorithm verification tests
├── launch_pairwise_benchmark.sh   # Launch helper script
├── requirements.txt               # Python dependencies
└── LICENSE                        # MIT License
```

## Algorithms

| Algorithm | File | Reference | Baseline |
|-----------|------|-----------|----------|
| GRPO | `grpo_rl4co.py` | [Shao et al., 2024](https://arxiv.org/abs/2402.03300) | None (group z-score) |
| P3O | `p3o_rl4co.py` | [Wu et al., 2023](https://arxiv.org/abs/2310.00212) | None (pairwise) |
| REINFORCE | RL4CO built-in | [Kool et al., 2019](https://arxiv.org/abs/1803.08475) | Rollout (warmup) |
| POMO | RL4CO built-in | [Kwon et al., 2020](https://arxiv.org/abs/2010.16011) | Shared |
| PPO | RL4CO built-in | [Schulman et al., 2017](https://arxiv.org/abs/1707.06347) | Learned critic |

## License

MIT