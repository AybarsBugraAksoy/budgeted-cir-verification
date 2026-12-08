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
#SBATCH --job-name=ee586_breadth_dev
#SBATCH --output=/leonardo_work/AIFAC_S07_109/aaksoy/ee586/results/breadth_development/logs/allocation-%j.out
#SBATCH --error=/leonardo_work/AIFAC_S07_109/aaksoy/ee586/results/breadth_development/logs/allocation-%j.err
set -euo pipefail
cd /leonardo_work/AIFAC_S07_109/aaksoy/ee586
module load python/3.11.7
unset PYTHONPATH
unset TRANSFORMERS_CACHE
export OMP_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export HF_HOME=/leonardo_scratch/large/userexternal/aaksoy00/ee586/hf_cache
BREADTH_PY=/leonardo_scratch/large/userexternal/aaksoy00/ee586/venv/bin/python
BREADTH_MODEL=/leonardo_scratch/large/userexternal/aaksoy00/ee586/models/qwen2.5-vl-7b
BREADTH_PROTOCOL=results/breadth_development/protocol.json
[[ $# -eq 1 ]] || { echo 'Supply the frozen protocol SHA256 as the only argument' >&2; exit 2; }
BREADTH_PROTOCOL_SHA=$1
[[ "$BREADTH_PROTOCOL_SHA" =~ ^[0-9a-f]{64}$ ]]
mkdir -p results/breadth_development/logs
IFS=',' read -r -a BREADTH_GPUS <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
[[ ${#BREADTH_GPUS[@]} -eq 4 ]]
date -u
hostname
echo "Development original-only breadth: GPUs ${BREADTH_GPUS[*]}; CPU limit $(ulimit -t)"
BREADTH_PIDS=()
for BREADTH_INDEX in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES="${BREADTH_GPUS[$BREADTH_INDEX]}" "$BREADTH_PY" -u scripts/run_breadth_verifier.py \
    --shard-id "$BREADTH_INDEX" --model-path "$BREADTH_MODEL" \
    --protocol "$BREADTH_PROTOCOL" --protocol-sha256 "$BREADTH_PROTOCOL_SHA" \
    > "results/breadth_development/logs/score-${BREADTH_INDEX}-${SLURM_JOB_ID}.out" \
    2> "results/breadth_development/logs/score-${BREADTH_INDEX}-${SLURM_JOB_ID}.err" &
  BREADTH_PIDS+=("$!")
done
BREADTH_FAILED=0
for BREADTH_PID in "${BREADTH_PIDS[@]}"; do
  if ! wait "$BREADTH_PID"; then BREADTH_FAILED=1; fi
done
exit "$BREADTH_FAILED"
