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
#SBATCH --job-name=ee586_change_keep
#SBATCH --output=/leonardo_work/AIFAC_S07_109/aaksoy/ee586/results/change_keep_pilot/logs/allocation-%j.out
#SBATCH --error=/leonardo_work/AIFAC_S07_109/aaksoy/ee586/results/change_keep_pilot/logs/allocation-%j.err
set -euo pipefail
cd /leonardo_work/AIFAC_S07_109/aaksoy/ee586
module load python/3.11.7
unset PYTHONPATH
unset TRANSFORMERS_CACHE
export OMP_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export HF_HOME=/leonardo_scratch/large/userexternal/aaksoy00/ee586/hf_cache
CHANGE_KEEP_PY=/leonardo_scratch/large/userexternal/aaksoy00/ee586/venv/bin/python
[[ $# -eq 1 ]] || { echo 'Supply the frozen semantic pilot protocol SHA256' >&2; exit 2; }
CHANGE_KEEP_PROTOCOL_SHA=$1
[[ "$CHANGE_KEEP_PROTOCOL_SHA" =~ ^[0-9a-f]{64}$ ]]
IFS=',' read -r -a CHANGE_KEEP_GPU_IDS <<< "${CUDA_VISIBLE_DEVICES:?Slurm must expose exactly four GPU IDs}"
[[ ${#CHANGE_KEEP_GPU_IDS[@]} -eq 4 ]]
date -u
hostname
CHANGE_KEEP_PIDS=()
for CHANGE_KEEP_SHARD_ID in 0 1 2 3; do
  CHANGE_KEEP_SHARD_DIR=results/change_keep_pilot/shards/shard_${CHANGE_KEEP_SHARD_ID}
  CUDA_VISIBLE_DEVICES="${CHANGE_KEEP_GPU_IDS[$CHANGE_KEEP_SHARD_ID]}" "$CHANGE_KEEP_PY" -u scripts/run_change_keep_pilot.py \
    --manifest "$CHANGE_KEEP_SHARD_DIR/manifest.json" --inputs "$CHANGE_KEEP_SHARD_DIR/inputs.jsonl" \
    --protocol results/change_keep_pilot/protocol.json --protocol-sha256 "$CHANGE_KEEP_PROTOCOL_SHA" \
    --prompt prompts/change_keep_v1.json --output "$CHANGE_KEEP_SHARD_DIR/semantic_scores.jsonl" \
    --model-path /leonardo_scratch/large/userexternal/aaksoy00/ee586/models/qwen2.5-vl-7b \
    > "results/change_keep_pilot/logs/shard-${CHANGE_KEEP_SHARD_ID}-${SLURM_JOB_ID}.out" \
    2> "results/change_keep_pilot/logs/shard-${CHANGE_KEEP_SHARD_ID}-${SLURM_JOB_ID}.err" &
  CHANGE_KEEP_PIDS+=("$!")
done
CHANGE_KEEP_FAILED=0
for CHANGE_KEEP_PID in "${CHANGE_KEEP_PIDS[@]}"; do
  if ! wait "$CHANGE_KEEP_PID"; then CHANGE_KEEP_FAILED=1; fi
done
exit "$CHANGE_KEEP_FAILED"
