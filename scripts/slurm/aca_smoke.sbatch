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
#SBATCH --time=00:20:00
#SBATCH --job-name=ee586_aca_smoke
#SBATCH --output=/leonardo_work/AIFAC_S07_109/aaksoy/ee586/results/aca_smoke/logs/allocation-%j.out
#SBATCH --error=/leonardo_work/AIFAC_S07_109/aaksoy/ee586/results/aca_smoke/logs/allocation-%j.err
set -euo pipefail
cd /leonardo_work/AIFAC_S07_109/aaksoy/ee586
module load python/3.11.7
unset PYTHONPATH
unset TRANSFORMERS_CACHE
export OMP_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export HF_HOME=/leonardo_scratch/large/userexternal/aaksoy00/ee586/hf_cache
ACA_PY=/leonardo_scratch/large/userexternal/aaksoy00/ee586/venv/bin/python
[[ $# -eq 1 ]] || { echo 'Supply the frozen ACA pilot protocol SHA256' >&2; exit 2; }
ACA_PROTOCOL_SHA=$1
[[ "$ACA_PROTOCOL_SHA" =~ ^[0-9a-f]{64}$ ]]
date -u
hostname
"$ACA_PY" -u scripts/run_aca_pairwise_pilot.py \
  --manifest results/aca_smoke/manifest.json \
  --inputs results/aca_smoke/inputs.jsonl \
  --prompt prompts/aca_pairwise_v1.json \
  --protocol results/aca_smoke/protocol.json \
  --protocol-sha256 "$ACA_PROTOCOL_SHA" \
  --output results/aca_smoke/comparative_scores.jsonl \
  --model-path /leonardo_scratch/large/userexternal/aaksoy00/ee586/models/qwen2.5-vl-7b \
  --batch-size 2
