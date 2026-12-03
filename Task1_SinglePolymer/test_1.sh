#!/bin/bash
#SBATCH --time=120:00:00
#SBATCH --mem=32G
#SBATCH --nodes=1
#SBATCH --error=job.%J.err
#SBATCH --output=job.%J.out
#SBATCH --job-name=poly
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --no-requeue

set -Eeuo pipefail
project_root="${AGENT_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}}"
exec bash "$project_root/Files/run_agent.sh" test_1.py
