#!/usr/bin/env bash
set -e
source "${AGENT_SITE_SETUP:?Set AGENT_SITE_SETUP to your private site setup script}" parent
set -Eeuo pipefail
trap 'rc=$?; echo "FAILED: line $LINENO: $BASH_COMMAND (exit $rc)" >&2; exit "$rc"' ERR

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
case "${1:-}" in
    test_[1-6].py) entry="$1" ;;
    *) echo "Usage: run_agent.sh test_1.py (through test_6.py)" >&2; exit 2 ;;
esac
cd "$project_root"
ulimit -s unlimited

# VASPkit/PSP preparation runs here; VASP itself runs only in child jobs.

unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export ML_CPU_THREADS="${ML_CPU_THREADS:-${SLURM_CPUS_PER_TASK:-4}}"
export OMP_NUM_THREADS="$ML_CPU_THREADS" OPENBLAS_NUM_THREADS="$ML_CPU_THREADS"
export MKL_NUM_THREADS="$ML_CPU_THREADS" NUMEXPR_NUM_THREADS="$ML_CPU_THREADS"
export TF_NUM_INTRAOP_THREADS="$ML_CPU_THREADS" TF_NUM_INTEROP_THREADS=1
export CUDA_VISIBLE_DEVICES=-1
: "${VASPKIT_EXEC:?Configure VASPKIT_EXEC}"
test -x "$VASPKIT_EXEC"
command -v sbatch
python "$project_root/ml_runtime.py"
python -c 'from ml_runtime import configure_tensorflow; configure_tensorflow(); import psp.ChainBuilder, rdkit, pandas; from pymatgen.io.vasp.outputs import Vasprun; import autogen_agentchat'
# Keep the frozen sklearn model separate from the TensorFlow/AutoGen environment.
if [[ -z "${EG_CALIBRATION_PYTHON:-}" ]]; then
    EG_CALIBRATION_PYTHON="$(conda run --no-capture-output -n "${EG_CALIBRATION_ENV:-eg_calibration}" \
        python -c 'import sys; print(sys.executable)')"
    export EG_CALIBRATION_PYTHON
fi
python "$project_root/bandgap_calibration.py" --check
echo "[$(date -Is)] Agent job ${SLURM_JOB_ID:-none}, entry=$entry"
echo "ML: CPU only, threads=$ML_CPU_THREADS; no local GPU is required"
echo "VASP: independent one-node/32-rank jobs; MSFF MD: independent one-node/48-rank jobs"
echo "The parent must outlive DFT + MD execution and queueing; child jobs have independent time limits."
python -u "$project_root/$entry"
