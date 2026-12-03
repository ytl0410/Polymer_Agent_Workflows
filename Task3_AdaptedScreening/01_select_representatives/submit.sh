#!/usr/bin/env bash
#SBATCH --job-name=representatives
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the representative-selection directory}"
source "${AGENT_SITE_SETUP:?Set the path to your private site setup}" select
export CUDA_VISIBLE_DEVICES=-1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}" OPENBLAS_NUM_THREADS=1
python -u test2.py
