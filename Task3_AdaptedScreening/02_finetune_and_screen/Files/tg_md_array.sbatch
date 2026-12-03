#!/bin/bash
#SBATCH --time=100:00:00
set -e
source "${AGENT_SITE_SETUP:?Set AGENT_SITE_SETUP to your private site setup script}" md
set -euo pipefail

if [[ $# -ne 2 ]]; then
    echo "Usage: tg_md_array.sbatch MANIFEST_JSON WORKFLOW_DIR" >&2
    exit 2
fi

manifest="$1"
workflow_dir="$2"
# shellcheck source=tg_md.env
source "$workflow_dir/Files/tg_md.env"

export LAMMPS_EXEC="${LAMMPS_EXEC:-$(command -v lmp)}"

export PYTHONNOUSERSITE=1
export CUDA_VISIBLE_DEVICES=-1 ML_CPU_THREADS=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1

python "$workflow_dir/tg_md_array_worker.py" "$manifest" "$SLURM_ARRAY_TASK_ID"
