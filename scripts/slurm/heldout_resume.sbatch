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
#SBATCH --job-name=ee586_heldout_resume
#SBATCH --output=/leonardo_work/AIFAC_S07_109/aaksoy/ee586/results/heldout_full/logs/resume-%j.out
#SBATCH --error=/leonardo_work/AIFAC_S07_109/aaksoy/ee586/results/heldout_full/logs/resume-%j.err
set -euo pipefail
cd /leonardo_work/AIFAC_S07_109/aaksoy/ee586
module load python/3.11.7
unset PYTHONPATH TRANSFORMERS_CACHE
export OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export HF_HOME=/leonardo_scratch/large/userexternal/aaksoy00/ee586/hf_cache
HELDOUT_PY=/leonardo_scratch/large/userexternal/aaksoy00/ee586/venv/bin/python
[[ $# -eq 2 ]]
exec "$HELDOUT_PY" -u scripts/resume_heldout_shard.py "$1" --after-job "$2"
