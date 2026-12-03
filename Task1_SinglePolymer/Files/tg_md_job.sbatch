#!/usr/bin/env bash

set -e
source "${AGENT_SITE_SETUP:?Set AGENT_SITE_SETUP to your private site setup script}" md
set -Eeuo pipefail
trap 'rc=$?; echo "FAILED: line $LINENO: $BASH_COMMAND (exit $rc)" >&2; exit "$rc"' ERR

if [[ $# -ne 2 ]]; then
    echo "Usage: tg_md_job.sbatch PROJECT_ROOT REQUEST_JSON" >&2
    exit 2
fi
project_root="$(cd "$1" && pwd)"
request_json="$2"
if [[ "${SLURM_NTASKS:-0}" != 48 || "${SLURM_JOB_NUM_NODES:-${SLURM_NNODES:-0}}" != 1 ]]; then
    echo "MD requires a single Slurm node with exactly 48 MPI ranks" >&2
    exit 2
fi
echo "[$(date -Is)] Starting MSFF Tg job ${SLURM_JOB_ID}, host=$(hostname), ranks=48"
source "$project_root/Files/tg_md.env"

export LAMMPS_EXEC="${LAMMPS_EXEC:-$(command -v lmp)}"
export PYTHONNOUSERSITE=1
export CUDA_VISIBLE_DEVICES=-1 ML_CPU_THREADS=1
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export SLURM_EXPORT_ENV=ALL

for executable in "$EMC_EXEC" "$EMC_SETUP" "$LAMMPS_EXEC"; do
    if [[ ! -x "$executable" ]]; then
        echo "Missing executable: $executable" >&2
        exit 2
    fi
done
for command_name in singularity perl vmd srun; do
    command -v "$command_name"
done
test -s "$MS_CONTAINER"
singularity exec "$MS_CONTAINER" /bin/true
lammps_help="$("$LAMMPS_EXEC" -h 2>&1)"
if [[ "$lammps_help" != *CLASS2* ]]; then
    echo "LAMMPS does not provide the CLASS2 package" >&2
    exit 2
fi
conda run --no-capture-output -n "$POLYPREP_ENV" python -c 'import numpy, scipy, matplotlib, rdkit'
conda run --no-capture-output -n "$POLYPREP_ENV" obabel -V
conda run --no-capture-output -n "$POLYPREP_ENV" \
    python "$project_root/tg_md_workflow.py" --worker "$request_json"
