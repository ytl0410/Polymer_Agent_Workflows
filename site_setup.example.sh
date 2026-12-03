#!/usr/bin/env bash
# Copy outside the release, restrict permissions and edit for your cluster.
# Sourced by Bash as: source "$AGENT_SITE_SETUP" parent|select|dft|md
# Load local modules and activate an environment for EACH role. For example:
# source "$(conda info --base)/etc/profile.d/conda.sh"
# conda activate your-agent-environment
# Use compatible MPI libraries for the dft and md roles. Provide conda in PATH.
case "${1:?Set the job role}" in
  parent|select)
    # Inject credentials from a secret store or a private job environment.
    : "${AZURE_OPENAI_API_KEY:?Supply the Azure key privately}"
    : "${AZURE_OPENAI_ENDPOINT:?Supply the Azure resource endpoint}"
    : "${AZURE_OPENAI_DEPLOYMENT:?Supply the deployment name}"
    : "${AZURE_OPENAI_MODEL:?Supply the model identifier understood by AutoGen}"
    : "${AZURE_OPENAI_API_VERSION:?Supply the API version for that deployment}"
    ;;
  md|dft) unset AZURE_OPENAI_API_KEY ;;
  *) echo "Unknown job role: $1" >&2; return 2 ;;
esac
# export VASP_EXEC="$(command -v vasp_std)"  # absolute path to authorized binary
# export VASPKIT_EXEC="$(command -v vaspkit)"
# export EG_CALIBRATION_PYTHON=...          # interpreter in separate GPR environment
# export MSFF_PROTOCOL_ROOT=...             # authorized, complete protocol directory
# export MS_CONTAINER=...                   # authorized Materials Studio container
# export EMC_HOME=...                       # scripts/emc_setup.pl, bin/emc_linux_x86_64
# export LAMMPS_EXEC="$(command -v lmp)"    # CLASS2/KSPACE build
# export POLYPREP_ENV=polyprep
# export CHILD_PARTITION=...                # omit to use the cluster default
# export DFT_CHILD_ACCOUNT=... MD_CHILD_ACCOUNT=...
# export CHILD_EXCLUDE=...                  # optional Slurm hostlist
