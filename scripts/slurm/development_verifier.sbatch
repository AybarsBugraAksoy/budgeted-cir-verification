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
#SBATCH --job-name=ee586_dev_verifier
#SBATCH --output=/leonardo_work/AIFAC_S07_109/aaksoy/ee586/results/model_pilot/logs/development-%j.out
#SBATCH --error=/leonardo_work/AIFAC_S07_109/aaksoy/ee586/results/model_pilot/logs/development-%j.err
set -euo pipefail
cd /leonardo_work/AIFAC_S07_109/aaksoy/ee586
module load python/3.11.7
unset PYTHONPATH
unset TRANSFORMERS_CACHE
export OMP_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export HF_HOME=/leonardo_scratch/large/userexternal/aaksoy00/ee586/hf_cache
DEV_PY=/leonardo_scratch/large/userexternal/aaksoy00/ee586/venv/bin/python
DEV_MODEL=/leonardo_scratch/large/userexternal/aaksoy00/ee586/models/qwen2.5-vl-7b
DEV_REV=cc594898137f460bfe9f0759e9844b3ce807cfb5
DEV_STAGE=${1:-}
if [[ "$DEV_STAGE" != generate && "$DEV_STAGE" != score ]]; then
  echo 'Use generate or score' >&2
  exit 2
fi
mkdir -p results/development_full/logs
"$DEV_PY" scripts/prepare_development_shards.py
IFS=',' read -r -a DEV_GPUS <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
[[ ${#DEV_GPUS[@]} -eq 4 ]]
date -u
hostname
echo "Stage: $DEV_STAGE; allocated GPU IDs: ${DEV_GPUS[*]}; CPU limit: $(ulimit -t)"
DEV_PIDS=()
for DEV_INDEX in 0 1 2 3; do
  DEV_DIR="results/development_full/shards/shard_${DEV_INDEX}"
  if [[ "$DEV_STAGE" = generate ]]; then
    CUDA_VISIBLE_DEVICES="${DEV_GPUS[$DEV_INDEX]}" "$DEV_PY" -u scripts/run_local_verifier.py \
      --inputs "$DEV_DIR/inputs.jsonl" --output "$DEV_DIR/generated_rewrites.jsonl" \
      --model-path "$DEV_MODEL" --revision "$DEV_REV" \
      --rewrite-system-file prompts/rewrites_v2.txt --generate-rewrites \
      > "results/development_full/logs/generate-${DEV_INDEX}-${SLURM_JOB_ID}.out" \
      2> "results/development_full/logs/generate-${DEV_INDEX}-${SLURM_JOB_ID}.err" &
  else
    "$DEV_PY" - "$DEV_DIR" <<'PY'
import hashlib,json,sys
from pathlib import Path
p=Path(sys.argv[1]);review=json.loads((p/'rewrite_review.json').read_text())
assert review['passed_for_diagnostic_scoring'] is True
assert review['source_sha256']==hashlib.sha256((p/'reviewed_rewrites.jsonl').read_bytes()).hexdigest()
PY
    CUDA_VISIBLE_DEVICES="${DEV_GPUS[$DEV_INDEX]}" "$DEV_PY" -u scripts/run_local_verifier.py \
      --inputs "$DEV_DIR/reviewed_rewrites.jsonl" --output "$DEV_DIR/model_scores.jsonl" \
      --model-path "$DEV_MODEL" --revision "$DEV_REV" --batch-size 2 \
      > "results/development_full/logs/score-${DEV_INDEX}-${SLURM_JOB_ID}.out" \
      2> "results/development_full/logs/score-${DEV_INDEX}-${SLURM_JOB_ID}.err" &
  fi
  DEV_PIDS+=("$!")
done
DEV_FAILED=0
for DEV_PID in "${DEV_PIDS[@]}"; do
  if ! wait "$DEV_PID"; then DEV_FAILED=1; fi
done
exit "$DEV_FAILED"
