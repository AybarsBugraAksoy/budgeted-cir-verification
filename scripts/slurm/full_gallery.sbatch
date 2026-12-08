#!/bin/bash
#SBATCH --account=AIFAC_S07_109
#SBATCH --partition=boost_usr_prod
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=96000M
#SBATCH --propagate=NONE
#SBATCH --time=02:00:00
#SBATCH --job-name=ee586_full_lincir
#SBATCH --output=/leonardo_work/AIFAC_S07_109/aaksoy/ee586/results/model_pilot/logs/full-lincir-%j.out
#SBATCH --error=/leonardo_work/AIFAC_S07_109/aaksoy/ee586/results/model_pilot/logs/full-lincir-%j.err
set -euo pipefail
cd /leonardo_work/AIFAC_S07_109/aaksoy/ee586
module load python/3.11.7
unset PYTHONPATH
unset TRANSFORMERS_CACHE
export OMP_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export HF_HOME=/leonardo_scratch/large/userexternal/aaksoy00/ee586/hf_cache
INFERENCE_PY=/leonardo_scratch/large/userexternal/aaksoy00/ee586/venv/bin/python
date -u
hostname
echo "Compute-process CPU limit: $(ulimit -t)"
if [ "${1:-full}" = smoke ]; then
  exec "$INFERENCE_PY" -u scripts/run_lincir_full_gallery.py \
    --queries results/model_pilot/queries.jsonl \
    --gallery results/model_pilot/gallery_manifest.jsonl \
    --output results/model_pilot/full_driver_smoke \
    --cache-dir /leonardo_scratch/large/userexternal/aaksoy00/ee586/model_pilot/full_driver_smoke_cache \
    --allow-restricted-smoke --image-workers 8 --batch-size 64 --chunk-size 512
fi
exec "$INFERENCE_PY" -u scripts/run_lincir_full_gallery.py \
  --image-workers 8 --batch-size 64 --chunk-size 4096 --max-vram-gib 16
