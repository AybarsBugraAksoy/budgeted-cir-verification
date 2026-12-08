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
#SBATCH --job-name=ee586_breadth_fresh
#SBATCH --output=/leonardo_work/AIFAC_S07_109/aaksoy/ee586/results/breadth_fresh/logs/allocation-%j.out
#SBATCH --error=/leonardo_work/AIFAC_S07_109/aaksoy/ee586/results/breadth_fresh/logs/allocation-%j.err
set -euo pipefail
cd /leonardo_work/AIFAC_S07_109/aaksoy/ee586
module load python/3.11.7
unset PYTHONPATH
unset TRANSFORMERS_CACHE
export OMP_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export HF_HOME=/leonardo_scratch/large/userexternal/aaksoy00/ee586/hf_cache
FRESH_PY=/leonardo_scratch/large/userexternal/aaksoy00/ee586/venv/bin/python
FRESH_MODEL=/leonardo_scratch/large/userexternal/aaksoy00/ee586/models/qwen2.5-vl-7b
FRESH_PROTOCOL=results/breadth_fresh/scoring_protocol.json
[[ $# -eq 1 ]] || { echo 'Supply the frozen SCORING protocol SHA256 as the only argument' >&2; exit 2; }
FRESH_PROTOCOL_SHA=$1
[[ "$FRESH_PROTOCOL_SHA" =~ ^[0-9a-f]{64}$ ]]
mkdir -p results/breadth_fresh/logs
IFS=',' read -r -a FRESH_GPUS <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
[[ ${#FRESH_GPUS[@]} -eq 4 ]]
date -u
hostname
echo "Supplemental original-only top50: GPUs ${FRESH_GPUS[*]}; CPU limit $(ulimit -t)"
FRESH_PIDS=()
for FRESH_INDEX in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES="${FRESH_GPUS[$FRESH_INDEX]}" "$FRESH_PY" -u scripts/run_breadth_verifier.py \
    --plan results/breadth_fresh/shards/shards.json \
    --shard-id "$FRESH_INDEX" --model-path "$FRESH_MODEL" \
    --protocol "$FRESH_PROTOCOL" --protocol-sha256 "$FRESH_PROTOCOL_SHA" \
    > "results/breadth_fresh/logs/score-${FRESH_INDEX}-${SLURM_JOB_ID}.out" \
    2> "results/breadth_fresh/logs/score-${FRESH_INDEX}-${SLURM_JOB_ID}.err" &
  FRESH_PIDS+=("$!")
done
FRESH_FAILED=0
for FRESH_PID in "${FRESH_PIDS[@]}"; do
  if ! wait "$FRESH_PID"; then FRESH_FAILED=1; fi
done
exit "$FRESH_FAILED"
