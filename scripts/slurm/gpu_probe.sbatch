#!/bin/bash
#SBATCH --account=AIFAC_S07_109
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=16000M
#SBATCH --time=00:05:00
#SBATCH --job-name=ee586_probe
#SBATCH --output=/leonardo_work/AIFAC_S07_109/aaksoy/ee586/results/model_pilot/logs/probe-%j.out
#SBATCH --error=/leonardo_work/AIFAC_S07_109/aaksoy/ee586/results/model_pilot/logs/probe-%j.err
set -euo pipefail
date -u
hostname
nvidia-smi
module load python/3.11.7
python3 --version
df -h /leonardo_scratch/large/userexternal/aaksoy00
