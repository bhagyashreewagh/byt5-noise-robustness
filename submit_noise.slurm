#!/bin/bash
#SBATCH --job-name=noise_robust
#SBATCH --partition=ckpt-all          # change to your cluster's GPU partition
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=logs/noise_robust_%j.out
#SBATCH --error=logs/noise_robust_%j.err

set -e
cd $SLURM_SUBMIT_DIR

source ~/miniconda3/etc/profile.d/conda.sh
conda activate byt5-noise

export PYTHONUNBUFFERED=1
# export HF_HOME=/path/to/fast/storage/.cache/huggingface

echo "========================================"
echo "Job:     $SLURM_JOB_ID"
echo "Node:    $SLURM_NODELIST"
echo "GPU:     $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "Started: $(date)"
echo "========================================"

mkdir -p ./noise_results

python -u noise_robustness.py \
    --data_dir   ./data \
    --out_dir    ./noise_results \
    --n_samples  300 \
    --chunk_size 256 \
    --models     byt5,t5

echo "========================================"
echo "DONE: $(date)"
echo "========================================"
