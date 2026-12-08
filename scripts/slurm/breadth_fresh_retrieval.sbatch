#!/bin/bash
#SBATCH --account=AIFAC_S07_109
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32000M
#SBATCH --propagate=NONE
#SBATCH --time=00:10:00
#SBATCH --job-name=ee586_breadth_retrieval
#SBATCH --output=/leonardo_work/AIFAC_S07_109/aaksoy/ee586/results/breadth_fresh/logs/retrieval-%j.out
#SBATCH --error=/leonardo_work/AIFAC_S07_109/aaksoy/ee586/results/breadth_fresh/logs/retrieval-%j.err
set -euo pipefail
cd /leonardo_work/AIFAC_S07_109/aaksoy/ee586
module load python/3.11.7
unset PYTHONPATH
unset TRANSFORMERS_CACHE
export OMP_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export HF_HOME=/leonardo_scratch/large/userexternal/aaksoy00/ee586/hf_cache
FRESH_RETRIEVAL_PY=/leonardo_scratch/large/userexternal/aaksoy00/ee586/venv/bin/python
[[ $# -eq 1 ]] || { echo 'Supply the parent protocol SHA256' >&2; exit 2; }
"$FRESH_RETRIEVAL_PY" - "$1" <<'PY'
import hashlib,sys
from pathlib import Path
assert hashlib.sha256(Path('results/breadth_fresh/protocol.json').read_bytes()).hexdigest()==sys.argv[1]
PY
"$FRESH_RETRIEVAL_PY" -u scripts/run_lincir_breadth_fresh.py \
  --protocol results/breadth_fresh/protocol.json
