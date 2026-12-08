#!/bin/bash
#SBATCH --account=AIFAC_S07_109
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:4
#SBATCH --mem=384000M
#SBATCH --propagate=NONE
#SBATCH --time=00:30:00
#SBATCH --job-name=ee586_gca_dev
#SBATCH --output=/leonardo_work/AIFAC_S07_109/aaksoy/ee586/results/gca_development/logs/allocation-%j.out
#SBATCH --error=/leonardo_work/AIFAC_S07_109/aaksoy/ee586/results/gca_development/logs/allocation-%j.err
set -euo pipefail
cd /leonardo_work/AIFAC_S07_109/aaksoy/ee586
module load python/3.11.7
unset PYTHONPATH
unset TRANSFORMERS_CACHE
export OMP_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export HF_HOME=/leonardo_scratch/large/userexternal/aaksoy00/ee586/hf_cache
GCA_PY=/leonardo_scratch/large/userexternal/aaksoy00/ee586/venv/bin/python
[[ $# -eq 1 ]] || { echo 'Supply the frozen full-development protocol SHA256' >&2; exit 2; }
GCA_PROTOCOL_SHA=$1
[[ "$GCA_PROTOCOL_SHA" =~ ^[0-9a-f]{64}$ ]]
IFS=',' read -r -a GCA_GPU_IDS <<< "${CUDA_VISIBLE_DEVICES:?Slurm must expose exactly four allocated GPU IDs}"
[[ ${#GCA_GPU_IDS[@]} -eq 4 ]]
date -u
hostname
GCA_PIDS=()
for GCA_SHARD_ID in 0 1 2 3; do
  GCA_SHARD_DIR=results/gca_development/shards/shard_${GCA_SHARD_ID}
  CUDA_VISIBLE_DEVICES="${GCA_GPU_IDS[$GCA_SHARD_ID]}" "$GCA_PY" -u scripts/run_gca_development.py \
    --manifest "$GCA_SHARD_DIR/manifest.json" --inputs "$GCA_SHARD_DIR/inputs.jsonl" \
    --protocol results/gca_development/protocol.json --protocol-sha256 "$GCA_PROTOCOL_SHA" \
    --prompt prompts/gca_setwise_v1.json --output "$GCA_SHARD_DIR/setwise_scores.jsonl" \
    --model-path /leonardo_scratch/large/userexternal/aaksoy00/ee586/models/qwen2.5-vl-7b \
    --batch-size 1 --max-input-tokens 8192 \
    > "results/gca_development/logs/shard-${GCA_SHARD_ID}-${SLURM_JOB_ID}.out" \
    2> "results/gca_development/logs/shard-${GCA_SHARD_ID}-${SLURM_JOB_ID}.err" &
  GCA_PIDS+=("$!")
done
GCA_FAILED=0
for GCA_PID in "${GCA_PIDS[@]}"; do
  if ! wait "$GCA_PID"; then GCA_FAILED=1; fi
done
exit "$GCA_FAILED"
