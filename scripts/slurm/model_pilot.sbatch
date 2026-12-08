#!/bin/bash
#SBATCH --account=AIFAC_S07_109
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=96000M
#SBATCH --time=00:30:00
#SBATCH --job-name=ee586_pilot
#SBATCH --output=/leonardo_work/AIFAC_S07_109/aaksoy/ee586/results/model_pilot/logs/pilot-%j.out
#SBATCH --error=/leonardo_work/AIFAC_S07_109/aaksoy/ee586/results/model_pilot/logs/pilot-%j.err
set -euo pipefail
cd /leonardo_work/AIFAC_S07_109/aaksoy/ee586
module load python/3.11.7
# The module's pip overlay must not override this isolated inference environment.
unset PYTHONPATH
unset TRANSFORMERS_CACHE
export OMP_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export HF_HOME=/leonardo_scratch/large/userexternal/aaksoy00/ee586/hf_cache
PILOT_PY=/leonardo_scratch/large/userexternal/aaksoy00/ee586/venv/bin/python
PILOT_MODEL=/leonardo_scratch/large/userexternal/aaksoy00/ee586/models/qwen2.5-vl-7b
PILOT_REV=cc594898137f460bfe9f0759e9844b3ce807cfb5
date -u
hostname
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
case "${1:-}" in
  retrieval)
    exec "$PILOT_PY" -u scripts/run_lincir_pilot.py --batch-size 64
    ;;
  rewrites)
    exec "$PILOT_PY" -u scripts/run_local_verifier.py \
      --inputs results/model_pilot/lincir/retrieval_manifest.jsonl \
      --output results/model_pilot/generated_rewrites.jsonl \
      --model-path "$PILOT_MODEL" --revision "$PILOT_REV" --generate-rewrites
    ;;
  rewrites_v2)
    exec "$PILOT_PY" -u scripts/run_local_verifier.py \
      --inputs results/model_pilot/lincir/retrieval_manifest.jsonl \
      --output results/model_pilot/generated_rewrites_v2.jsonl \
      --model-path "$PILOT_MODEL" --revision "$PILOT_REV" \
      --rewrite-system-file prompts/rewrites_v2.txt --generate-rewrites
    ;;
  rewrites_v3)
    exec "$PILOT_PY" -u scripts/run_local_verifier.py \
      --inputs results/model_pilot/lincir/retrieval_manifest.jsonl \
      --output results/model_pilot/generated_rewrites_v3.jsonl \
      --model-path "$PILOT_MODEL" --revision "$PILOT_REV" \
      --rewrite-system-file prompts/rewrites_v2.txt \
      --enforce-anchor-gate --generate-rewrites
    ;;
  score_unfiltered_v2)
    # Explicit quality ablation: these rewrites failed the main semantic review.
    exec "$PILOT_PY" -u scripts/run_local_verifier.py \
      --inputs results/model_pilot/generated_rewrites_v2.jsonl \
      --output results/model_pilot/model_scores_unfiltered_v2.jsonl \
      --model-path "$PILOT_MODEL" --revision "$PILOT_REV" --batch-size 2
    ;;
  score)
    "$PILOT_PY" - <<'PY'
import hashlib,json
from pathlib import Path
review=json.loads(Path('results/model_pilot/rewrite_review.json').read_text())
source=Path('results/model_pilot/reviewed_rewrites.jsonl')
assert review['passed_for_diagnostic_scoring'] is True
assert review['source_sha256']==hashlib.sha256(source.read_bytes()).hexdigest()
PY
    exec "$PILOT_PY" -u scripts/run_local_verifier.py \
      --inputs results/model_pilot/reviewed_rewrites.jsonl \
      --output results/model_pilot/model_scores.jsonl \
      --model-path "$PILOT_MODEL" --revision "$PILOT_REV" --batch-size 2
    ;;
  score_final)
    "$PILOT_PY" - <<'PY'
import hashlib,json
from pathlib import Path
review=json.loads(Path('results/model_pilot/rewrite_review_final.json').read_text())
source=Path('results/model_pilot/reviewed_rewrites_final.jsonl')
assert review['passed_for_diagnostic_scoring'] is True
assert review['source_sha256']==hashlib.sha256(source.read_bytes()).hexdigest()
PY
    exec "$PILOT_PY" -u scripts/run_local_verifier.py \
      --inputs results/model_pilot/reviewed_rewrites_final.jsonl \
      --output results/model_pilot/model_scores_final.jsonl \
      --model-path "$PILOT_MODEL" --revision "$PILOT_REV" --batch-size 2
    ;;
  *)
    echo 'Usage: sbatch scripts/slurm/model_pilot.sbatch retrieval|rewrites|rewrites_v2|rewrites_v3|score_unfiltered_v2|score' >&2
    exit 2
    ;;
esac
