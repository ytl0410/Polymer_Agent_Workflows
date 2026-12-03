#!/bin/bash
set -e
source "${AGENT_SITE_SETUP:?Set AGENT_SITE_SETUP to your private site setup script}" dft
set -euo pipefail

if [[ $# -ne 2 ]]; then
    echo "Usage: vasp_array.sbatch MANIFEST_JSON WORKFLOW_DIR" >&2
    exit 2
fi

export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1

manifest="$1"
workflow_dir="$2"
python "$workflow_dir/vasp_array_worker.py" "$manifest" "$SLURM_ARRAY_TASK_ID"
