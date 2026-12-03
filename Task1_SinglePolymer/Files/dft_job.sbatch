#!/usr/bin/env bash

set -e
source "${AGENT_SITE_SETUP:?Set AGENT_SITE_SETUP to your private site setup script}" dft
set -Eeuo pipefail
trap 'rc=$?; echo "FAILED: line $LINENO: $BASH_COMMAND (exit $rc)" >&2; exit "$rc"' ERR

if [[ $# -ne 2 ]]; then
    echo "Usage: dft_job.sbatch PROJECT_ROOT REQUEST_JSON" >&2
    exit 2
fi
project_root="$(cd "$1" && pwd)"
request_json="$2"
if [[ "${SLURM_NTASKS:-0}" != 32 || "${SLURM_JOB_NUM_NODES:-${SLURM_NNODES:-0}}" != 1 ]]; then
    echo "DFT requires a single Slurm node with exactly 32 MPI ranks" >&2
    exit 2
fi
ulimit -s unlimited

unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=-1 ML_CPU_THREADS=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export SLURM_EXPORT_ENV=ALL
: "${VASP_EXEC:?Configure VASP_EXEC}"
test -x "$VASP_EXEC"
command -v srun
python -c 'from pymatgen.io.vasp.outputs import Vasprun'
echo "[$(date -Is)] Starting VASP job ${SLURM_JOB_ID}, host=$(hostname), ranks=32"
python "$project_root/dft_workflow.py" --worker "$request_json"
