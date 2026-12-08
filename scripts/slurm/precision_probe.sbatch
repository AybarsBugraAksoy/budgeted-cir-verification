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
#SBATCH --job-name=ee586_precision
#SBATCH --output=/leonardo_work/AIFAC_S07_109/aaksoy/ee586/results/precision_probe/logs/allocation-%j.out
#SBATCH --error=/leonardo_work/AIFAC_S07_109/aaksoy/ee586/results/precision_probe/logs/allocation-%j.err
set -euo pipefail
cd /leonardo_work/AIFAC_S07_109/aaksoy/ee586
module load python/3.11.7
unset PYTHONPATH
unset TRANSFORMERS_CACHE
export OMP_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export HF_HOME=/leonardo_scratch/large/userexternal/aaksoy00/ee586/hf_cache
PRECISION_PY=/leonardo_scratch/large/userexternal/aaksoy00/ee586/venv/bin/python
[[ $# -eq 1 ]] || { echo 'Supply the frozen precision protocol SHA256' >&2; exit 2; }
PRECISION_PROTOCOL_SHA=$1
[[ "$PRECISION_PROTOCOL_SHA" =~ ^[0-9a-f]{64}$ ]]
IFS=',' read -r -a PRECISION_GPU_IDS <<< "${CUDA_VISIBLE_DEVICES:?Slurm must expose four GPU IDs}"
[[ ${#PRECISION_GPU_IDS[@]} -eq 4 ]]
date -u
hostname
PRECISION_PIDS=()
for PRECISION_SHARD_ID in 0 1 2 3; do
  PRECISION_SHARD_DIR=results/precision_probe/shards/shard_${PRECISION_SHARD_ID}
  CUDA_VISIBLE_DEVICES="${PRECISION_GPU_IDS[$PRECISION_SHARD_ID]}" "$PRECISION_PY" -u scripts/run_precision_probe.py \
    --manifest "$PRECISION_SHARD_DIR/manifest.json" --inputs "$PRECISION_SHARD_DIR/inputs.jsonl" \
    --protocol results/precision_probe/protocol.json --protocol-sha256 "$PRECISION_PROTOCOL_SHA" \
    --output "$PRECISION_SHARD_DIR/precision_scores.jsonl" \
    --model-path /leonardo_scratch/large/userexternal/aaksoy00/ee586/models/qwen2.5-vl-7b \
    > "results/precision_probe/logs/shard-${PRECISION_SHARD_ID}-${SLURM_JOB_ID}.out" \
    2> "results/precision_probe/logs/shard-${PRECISION_SHARD_ID}-${SLURM_JOB_ID}.err" &
  PRECISION_PIDS+=("$!")
done
PRECISION_FAILED=0
for PRECISION_PID in "${PRECISION_PIDS[@]}"; do
  if ! wait "$PRECISION_PID"; then PRECISION_FAILED=1; fi
done
exit "$PRECISION_FAILED"
