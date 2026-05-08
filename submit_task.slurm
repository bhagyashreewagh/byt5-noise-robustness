#!/bin/bash
#SBATCH --job-name=noise_task
#SBATCH --account=stf-ckpt
#SBATCH --partition=ckpt-all
#SBATCH --constraint=a100|a40|l40|l40s|2080ti|rtx6k
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/gscratch/stf/bwagh/span_mamba/logs/noise_task_%j.out
#SBATCH --error=/gscratch/stf/bwagh/span_mamba/logs/noise_task_%j.err

set -e
cd /gscratch/stf/bwagh/span_mamba

source /gscratch/stf/bwagh/miniconda3/etc/profile.d/conda.sh
conda activate span_mamba

pip install transformers sentencepiece datasets -q

export PYTHONUNBUFFERED=1
export HF_HOME=/gscratch/stf/bwagh/.cache/huggingface

echo "========================================"
echo "Job:     $SLURM_JOB_ID"
echo "Node:    $SLURM_NODELIST"
echo "GPU:     $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "Started: $(date)"
echo "========================================"

mkdir -p ./task_results

python -u noise_classification.py \
    --out_dir       ./task_results \
    --models        byt5,t5 \
    --train_steps   2000 \
    --batch_size    16 \
    --lr            3e-4 \
    --max_input_len 256 \
    --eval_samples  500

echo "========================================"
echo "DONE: $(date)"
echo "========================================"
