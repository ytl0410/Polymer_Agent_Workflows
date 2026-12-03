#!/usr/bin/env bash
set -e
source "${AGENT_SITE_SETUP:?Set AGENT_SITE_SETUP to your private site setup script}" parent
set -Eeuo pipefail
trap 'rc=$?; echo "FAILED: line $LINENO (exit $rc)" >&2; exit "$rc"' ERR
project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"
ulimit -s unlimited

unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=-1
export ML_CPU_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export TF_NUM_INTRAOP_THREADS="$ML_CPU_THREADS" TF_NUM_INTEROP_THREADS=1
export OMP_NUM_THREADS="$ML_CPU_THREADS" MKL_NUM_THREADS="$ML_CPU_THREADS"
export OPENBLAS_NUM_THREADS="$ML_CPU_THREADS" NUMEXPR_NUM_THREADS="$ML_CPU_THREADS"
if [[ -z "${EG_CALIBRATION_PYTHON:-}" ]]; then
    EG_CALIBRATION_PYTHON="$(conda run --no-capture-output -n "${EG_CALIBRATION_ENV:-eg_calibration}" \
        python -c 'import sys; print(sys.executable)')"
    export EG_CALIBRATION_PYTHON
fi
"$EG_CALIBRATION_PYTHON" -m eg_calibration.inference --check
python ml_workflow.py --check
command -v sbatch
echo "CPU parent: 1 process / $ML_CPU_THREADS cores; independent DFT=32 ranks, MD=48 ranks"
python -u test.py
