#!/bin/bash
#SBATCH --account=AIFAC_S07_109
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_lprod
#SBATCH --nodes=2
#SBATCH --ntasks=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:4
#SBATCH --mem=384000M
#SBATCH --propagate=NONE
#SBATCH --time=01:00:00
#SBATCH --job-name=ee586_heldout_verifier
#SBATCH --output=/leonardo_work/AIFAC_S07_109/aaksoy/ee586/results/heldout_full/logs/verifier-%j.out
#SBATCH --error=/leonardo_work/AIFAC_S07_109/aaksoy/ee586/results/heldout_full/logs/verifier-%j.err
set -euo pipefail
cd /leonardo_work/AIFAC_S07_109/aaksoy/ee586
module load python/3.11.7
unset PYTHONPATH TRANSFORMERS_CACHE
export OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export HF_HOME=/leonardo_scratch/large/userexternal/aaksoy00/ee586/hf_cache
HELDOUT_PY=/leonardo_scratch/large/userexternal/aaksoy00/ee586/venv/bin/python
HELDOUT_STAGE=${1:-}
[[ "$HELDOUT_STAGE" = generate || "$HELDOUT_STAGE" = score ]]
"$HELDOUT_PY" scripts/prepare_heldout_shards.py
if [[ "$HELDOUT_STAGE" = score ]]; then
  "$HELDOUT_PY" scripts/curate_heldout_rewrites.py --verify-closed
fi
date -u
hostname
srun --nodes=2 --ntasks=2 --ntasks-per-node=1 --cpu-bind=none --kill-on-bad-exit=1 \
  "$HELDOUT_PY" -u scripts/run_heldout_node.py "$HELDOUT_STAGE"
