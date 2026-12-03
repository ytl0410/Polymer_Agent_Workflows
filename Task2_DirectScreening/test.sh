#!/bin/bash
#SBATCH --time=120:00:00
#SBATCH --mem=200G
#SBATCH --nodes=1
#SBATCH --error=job.%J.err
#SBATCH --output=job.%J.out
#SBATCH --job-name=poly
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
set -e
source "${AGENT_SITE_SETUP:?Set AGENT_SITE_SETUP to your private site setup script}" parent
cd "${SLURM_SUBMIT_DIR:?Submit from this task directory}"
ulimit -s unlimited

export CUDA_VISIBLE_DEVICES=-1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" OPENBLAS_NUM_THREADS=1
export TF_NUM_INTRAOP_THREADS="$OMP_NUM_THREADS" TF_NUM_INTEROP_THREADS=1
python -u test.py
