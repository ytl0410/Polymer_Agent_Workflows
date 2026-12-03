#!/bin/bash
#SBATCH --time=16-16:00:00
#SBATCH --mem=64G
#SBATCH --nodes=1
#SBATCH --error=job.%J.err
#SBATCH --output=job.%J.out
#SBATCH --job-name=poly
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
set -euo pipefail
project_root="${AGENT_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
exec bash "$project_root/Files/run_agent_cpu.sh"
