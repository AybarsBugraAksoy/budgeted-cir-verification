#!/bin/bash
#SBATCH --account=AIFAC_S07_109
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=96000M
#SBATCH --propagate=NONE
#SBATCH --time=00:30:00
#SBATCH --job-name=ee586_heldout_lincir
#SBATCH --output=/leonardo_work/AIFAC_S07_109/aaksoy/ee586/results/heldout_full/logs/retrieval-%j.out
#SBATCH --error=/leonardo_work/AIFAC_S07_109/aaksoy/ee586/results/heldout_full/logs/retrieval-%j.err
set -euo pipefail
cd /leonardo_work/AIFAC_S07_109/aaksoy/ee586
module load python/3.11.7
unset PYTHONPATH TRANSFORMERS_CACHE
export OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export HF_HOME=/leonardo_scratch/large/userexternal/aaksoy00/ee586/hf_cache
HELDOUT_PY=/leonardo_scratch/large/userexternal/aaksoy00/ee586/venv/bin/python
date -u
hostname
exec "$HELDOUT_PY" -u scripts/run_lincir_heldout.py
