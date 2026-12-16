#!/bin/bash
# Run any legalai command as a SLURM job, e.g.
#   mkdir -p logs
#   sbatch scripts/slurm/run.sbatch train --model llama
#   sbatch scripts/slurm/run.sbatch infer --model qwen --no-rag
# Adjust the partition/GPU request and the module lines to your cluster.
#SBATCH --job-name=legalai
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

if [ "$#" -eq 0 ]; then
  echo "usage: sbatch scripts/slurm/run.sbatch <legalai command> [args...]" >&2
  exit 2
fi

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"

# Cluster-specific environment (uncomment / adapt):
# module load anaconda3 cuda
# source .venv/bin/activate

export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export TOKENIZERS_PARALLELISM=false

echo "[$(date)] host=$(hostname) gpus=${CUDA_VISIBLE_DEVICES:-none} cmd: legalai $*"
python -m legalai "$@"
echo "[$(date)] done"
