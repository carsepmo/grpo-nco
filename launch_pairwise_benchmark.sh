#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

source /opt/rl4co-lab/bin/activate
umask 0002
export PYTHONUNBUFFERED=1

echo "=== Runtime ==="
echo "USER=$(id)"
echo "PYTHON=$(which python)"
python -V
python - <<'PYENV'
import lightning as L
import torch
print("lightning:", L.__version__)
print("torch:", torch.__version__)
print("cuda:", torch.cuda.is_available())
PYENV

mkdir -p logs outputs lightning_logs

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

python verify_pairwise_algorithms.py \
  --accelerator gpu \
  --devices 1 \
  --precision 16-mixed \
  --num_workers 4 \
  --eval_num_workers 2 \
  --batch_size 64 \
  --eval_batch_size 512 \
  --torch_num_threads 4 \
  --torch_interop_threads 2 \
  --omp_num_threads 1 \
  --no-pin_memory \
  --no_model_summary \
  --num_sanity_val_steps 0

python run_pairwise_benchmark_gpu.py \
  --run_all \
  --accelerator gpu \
  --devices 1 \
  --precision 16-mixed \
  --num_workers 8 \
  --eval_num_workers 4 \
  --batch_size 256 \
  --eval_batch_size 1024 \
  --torch_num_threads 4 \
  --torch_interop_threads 2 \
  --omp_num_threads 1 \
  --no-pin_memory \
  --no_model_summary \
  --num_sanity_val_steps 0 \
  --log_every_n_steps 25 \
  --output_dir outputs/pairwise_article_benchmark_tuned

python aggregate_pairwise_results.py \
  --input_dir outputs/pairwise_article_benchmark_tuned
