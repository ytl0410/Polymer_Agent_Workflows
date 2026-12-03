#!/usr/bin/env bash
set -Eeuo pipefail

if [[ $# -ne 5 ]]; then
    echo "Usage: run_tg_md_msff.sh PID SMILES TG_PREDICTION_C RUN_DIR MPI_RANKS" >&2
    exit 2
fi

pid="$1"
smiles="$2"
tg_prediction_c="$3"
run_dir="$(mkdir -p "$4" && cd "$4" && pwd)"
mpi_ranks="$5"

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project_root="$(cd "$script_dir/.." && pwd)"
# shellcheck source=tg_md.env
source "$script_dir/tg_md.env"
export CUDA_VISIBLE_DEVICES=-1

protocol_root="${MSFF_PROTOCOL_ROOT:-$project_root/msff-emc-polymer-prep-main}"
prep_script="$protocol_root/bin/prep_polymer.sh"
ms_container="${MS_CONTAINER:-$protocol_root/molspin.sif}"
pcff_system="${TG_PCFF_SYSTEM_INPUT:-$protocol_root/pcff_system.in}"
dt_ramp_input="${TG_DT_RAMP_INPUT:-$protocol_root/in.dt_ramp}"
anneal_input="${TG_ANNEAL_INPUT:-$protocol_root/in.anneal}"
equilibrate_input="${TG_EQUILIBRATE_INPUT:-$protocol_root/in.equilibrate}"
tg_input="${TG_LAMMPS_INPUT:-$protocol_root/in.glass}"
postprocessor="$project_root/3.Analysis/calc_Tg_msff.py"
equilibration_validator="$project_root/3.Analysis/validate_tg_equilibration.py"

for required_file in \
    "$prep_script" "$ms_container" "$pcff_system" "$dt_ramp_input" \
    "$anneal_input" "$equilibrate_input" "$tg_input" "$postprocessor" \
    "$equilibration_validator"; do
    if [[ ! -s "$required_file" ]]; then
        echo "Required Tg MD file is missing or empty: $required_file" >&2
        exit 2
    fi
done
if ! [[ "$tg_prediction_c" =~ ^-?[0-9]+([.][0-9]+)?$ ]]; then
    echo "Tg prediction must be numeric Celsius; received: $tg_prediction_c" >&2
    exit 2
fi
if ! [[ "$mpi_ranks" =~ ^[1-9][0-9]*$ ]]; then
    echo "MPI_RANKS must be a positive integer; received: $mpi_ranks" >&2
    exit 2
fi

tg_prediction_k="$(awk -v value="$tg_prediction_c" 'BEGIN {printf "%.6f", value + 273.15}')"
tg_high_k="$(awk -v value="$tg_prediction_k" -v range="$TG_SCAN_HALF_RANGE_K" 'BEGIN {printf "%.6f", value + range}')"
tg_low_k="$(awk -v value="$tg_prediction_k" -v range="$TG_SCAN_HALF_RANGE_K" 'BEGIN {printf "%.6f", value - range}')"
if ! awk -v high="$tg_high_k" -v low="$TG_ANNEAL_LOW_K" 'BEGIN {exit !(high > low)}'; then
    echo "Tg upper scan temperature ($tg_high_k K) must exceed annealing low temperature ($TG_ANNEAL_LOW_K K)" >&2
    exit 2
fi
prep_dir="$run_dir/POLYMER_DATA/MSFF_PREP/$pid"
simulation_dir="$run_dir/POLYMER_DATA/GLASS_TRANSITION/$pid"
mkdir -p "$prep_dir" "$simulation_dir"

echo "[$(date -Is)] Preparing $pid with EMC + Materials Studio PCFF"
echo "[$(date -Is)] Predicted Tg: $tg_prediction_c C = $tg_prediction_k K; scan: +/-${TG_SCAN_HALF_RANGE_K} K"
prep_command=(bash)
prep_rdkit_python="$RDKIT_PYTHON"
if [[ "${CONDA_DEFAULT_ENV:-}" == "$POLYPREP_ENV" ]]; then
    prep_rdkit_python="python"
elif command -v micromamba >/dev/null 2>&1; then
    # Run the complete preparation in polyprep so both Python/RDKit and the
    # environment-provided obabel executable are available.
    prep_command=(micromamba run -n "$POLYPREP_ENV" bash)
    prep_rdkit_python="python"
elif command -v conda >/dev/null 2>&1; then
    prep_command=(conda run --no-capture-output -n "$POLYPREP_ENV" bash)
    prep_rdkit_python="python"
else
    echo "Neither micromamba nor conda is available to launch $POLYPREP_ENV" >&2
    exit 2
fi
"${prep_command[@]}" "$prep_script" \
    --smiles "$smiles" \
    --work-dir "$prep_dir" \
    --system-id "$pid" \
    --target-atoms "$TG_TARGET_ATOMS" \
    --chains "$TG_CHAINS" \
    --density "$TG_BUILD_DENSITY" \
    --ff pcff \
    --emc-home "$EMC_HOME" \
    --rdkit-python "$prep_rdkit_python" \
    --ms-ntasks "$MS_NTASKS" \
    --ms-container "$ms_container" \
    --clean

data_file="$prep_dir/pcff/Polymer_pack.data"
if [[ ! -s "$data_file" ]]; then
    echo "MSFF preparation did not produce $data_file" >&2
    exit 3
fi

if [[ -z "$LAMMPS_EXEC" ]]; then

    LAMMPS_EXEC="$(command -v lmp)"
fi
if [[ ! -x "$LAMMPS_EXEC" ]]; then
    echo "LAMMPS executable is not available: ${LAMMPS_EXEC:-unset}" >&2
    exit 3
fi

make_seed() {
    printf '%s' "$1" | cksum | awk '{print 100000 + ($1 % 899800000)}'
}
velocity_seed_1="$(make_seed "${pid}:nve")"
velocity_seed_2="$(make_seed "${pid}:langevin")"
velocity_seed_3="$(make_seed "${pid}:nvt")"

dt_ramp_data="$simulation_dir/${pid}_dt_ramp.data"
annealed_data="$simulation_dir/${pid}_annealed.data"
equilibrated_data="$simulation_dir/${pid}_equilibrated.data"
cd "$simulation_dir"
rm -f \
    glass.txt "${pid}_equilibration.txt" \
    "${pid}_Tg_result.dat" "${pid}_tg_estimates.csv" \
    "$dt_ramp_data" "$annealed_data" "$equilibrated_data" \
    "${pid}_Tg_final.data" workflow_stage.txt

current_stage="initializing"
record_failure() {
    local rc=$?
    trap - ERR
    printf 'stage=%s\nstate=failed\nreturncode=%s\nfinished_at=%s\n' \
        "$current_stage" "$rc" "$(date -Is)" > workflow_stage.txt
    exit "$rc"
}
trap record_failure ERR

run_lammps_stage() {
    local stage="$1"
    local input_file="$2"
    shift 2
    current_stage="$stage"
    printf 'stage=%s\nstate=running\nstarted_at=%s\n' \
        "$stage" "$(date -Is)" > workflow_stage.txt
    echo "[$(date -Is)] Starting LAMMPS stage: $stage"
    srun --nodes=1 --exclusive --exact --kill-on-bad-exit=1 --cpu-bind=cores \
        -n "$mpi_ranks" "$LAMMPS_EXEC" -in "$input_file" "$@"
    echo "[$(date -Is)] Completed LAMMPS stage: $stage"
}

echo "[$(date -Is)] Starting staged LAMMPS workflow with $mpi_ranks MPI ranks on one Slurm node"

run_lammps_stage dt_ramp "$dt_ramp_input" \
    -var name "$pid" \
    -var data_file "$data_file" \
    -var output_data "$dt_ramp_data" \
    -var pcff_system "$pcff_system" \
    -var high_t "$tg_high_k" \
    -var timestep_fs "$TG_TIMESTEP_FS" \
    -var min_force_tol "$TG_MIN_FORCE_TOL" \
    -var nve_dlimit "$TG_NVE_LIMIT_DLIMIT" \
    -var nve_steps "$TG_NVE_LIMIT_STEPS" \
    -var ramp_steps "$TG_TIMESTEP_RAMP_STEPS" \
    -var nvt_steps "$TG_RAMP_NVT_STEPS" \
    -var npt_steps "$TG_RAMP_NPT_STEPS" \
    -var thermo_damp "$TG_THERMO_DAMP_FS" \
    -var baro_damp "$TG_BARO_DAMP_FS" \
    -var thermo_freq "$TG_THERMO_FREQ" \
    -var velocity_seed_1 "$velocity_seed_1" \
    -var velocity_seed_2 "$velocity_seed_2" \
    -var velocity_seed_3 "$velocity_seed_3"
test -s "$dt_ramp_data"

run_lammps_stage anneal "$anneal_input" \
    -var name "$pid" \
    -var data_file "$dt_ramp_data" \
    -var output_data "$annealed_data" \
    -var pcff_system "$pcff_system" \
    -var high_t "$tg_high_k" \
    -var low_t "$TG_ANNEAL_LOW_K" \
    -var pressure_1 "$TG_ANNEAL_PRESSURE_1_ATM" \
    -var pressure_2 "$TG_ANNEAL_PRESSURE_2_ATM" \
    -var pressure_3 "$TG_ANNEAL_PRESSURE_3_ATM" \
    -var timestep_fs "$TG_TIMESTEP_FS" \
    -var hold_steps "$TG_ANNEAL_HOLD_STEPS" \
    -var ramp_steps "$TG_ANNEAL_RAMP_STEPS" \
    -var pressure_steps "$TG_ANNEAL_PRESSURE_STEPS" \
    -var thermo_damp "$TG_THERMO_DAMP_FS" \
    -var baro_damp "$TG_BARO_DAMP_FS" \
    -var thermo_freq "$TG_THERMO_FREQ"
test -s "$annealed_data"

run_lammps_stage equilibrate "$equilibrate_input" \
    -var name "$pid" \
    -var data_file "$annealed_data" \
    -var output_data "$equilibrated_data" \
    -var pcff_system "$pcff_system" \
    -var target_t "$TG_EQUIL_T_K" \
    -var target_press "$TG_PRESSURE_ATM" \
    -var timestep_fs "$TG_TIMESTEP_FS" \
    -var equil_steps "$TG_AMBIENT_EQ_STEPS" \
    -var sample_interval "$TG_EQUIL_SAMPLE_INTERVAL" \
    -var thermo_damp "$TG_THERMO_DAMP_FS" \
    -var baro_damp "$TG_BARO_DAMP_FS" \
    -var thermo_freq "$TG_THERMO_FREQ"
test -s "$equilibrated_data"

current_stage="equilibration_validation"
printf 'stage=%s\nstate=running\nstarted_at=%s\n' \
    "$current_stage" "$(date -Is)" > workflow_stage.txt
python "$equilibration_validator" \
    --input "$simulation_dir/${pid}_equilibration.txt" \
    --target-temperature-k "$TG_EQUIL_T_K" \
    --min-density "$TG_EQUIL_MIN_DENSITY" \
    --max-density "$TG_EQUIL_MAX_DENSITY" \
    --max-density-cv "$TG_EQUIL_MAX_DENSITY_CV" \
    --temperature-tolerance-k "$TG_EQUIL_TOLERANCE_K"

run_lammps_stage tg_continuous "$tg_input" \
    -var name "$pid" \
    -var data_file "$equilibrated_data" \
    -var pcff_system "$pcff_system" \
    -var Tg_input "$tg_prediction_k" \
    -var scan_range "$TG_SCAN_HALF_RANGE_K" \
    -var start_t "$TG_EQUIL_T_K" \
    -var target_press "$TG_PRESSURE_ATM" \
    -var timestep_fs "$TG_TIMESTEP_FS" \
    -var reheat_steps "$TG_REHEAT_STEPS" \
    -var hold_steps "$TG_HIGH_HOLD_STEPS" \
    -var cool_steps "$TG_COOL_STEPS" \
    -var thermo_damp "$TG_THERMO_DAMP_FS" \
    -var baro_damp "$TG_BARO_DAMP_FS" \
    -var ave_nevery "$TG_AVE_NEVERY" \
    -var ave_nrepeat "$TG_AVE_NREPEAT" \
    -var ave_nfreq "$TG_AVE_NFREQ" \
    -var thermo_freq "$TG_THERMO_FREQ"

current_stage="tg_postprocessing"
printf 'stage=%s\nstate=running\nstarted_at=%s\n' \
    "$current_stage" "$(date -Is)" > workflow_stage.txt
python "$postprocessor" \
    --pid "$pid" \
    --input "$simulation_dir/glass.txt" \
    --rough-tg-k "$tg_prediction_k" \
    --half-range-k "$TG_SCAN_HALF_RANGE_K" \
    --output "$simulation_dir/${pid}_Tg_result.dat"
trap - ERR
printf 'stage=completed\nstate=completed\nfinished_at=%s\n' "$(date -Is)" > workflow_stage.txt
echo "[$(date -Is)] Tg MD completed for $pid"
