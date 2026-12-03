# Agent workflows for polymer property assessment and discovery

This is a source-only release. Each task has its own agent entry point and working
directory. It contains orchestration, numerical tools, validation and Slurm
adapters, not a database of results or a licensed simulation environment.

| Task and directory | Input and goal | Entry point |
|---|---|---|
| 1. `Task1_SinglePolymer/` | One ID and pSMILES. Predict Tg and Eg, coordinate MD and DFT, calibrate the verified bandgap. Uses the guarded single-polymer implementation, not a replay of an old log. | `sbatch test_1.sh` |
| 2. `Task2_DirectScreening/` | `polyinfo.csv`; direct library screening with the historical task's baseline predictors and raw GGA bandgap. Default request: five candidates, Tg > 200 C and Eg > 5 eV. | `sbatch test.sh` |
| 3a. `Task3_AdaptedScreening/01_select_representatives/` | `polyimide.csv` plus original Eg/Tg structural coverage. Agent invokes representative selection and verifies its outputs. | `sbatch submit.sh` |
| 3b. `Task3_AdaptedScreening/02_finetune_and_screen/` | After researcher-coordinated labeling: CPU fine-tuning (dropout 0.1, constant LR 1e-4), full-library prediction, screening, validated relaxation, bandgap, calibrated Eg, Tg MD and final selection. Default: three candidates, Tg > 250 C and calibrated Eg > 3 eV. | `sbatch test.sh` |

Task 2 retains the historical scientific workflow; do not assume it has Task
3b's stricter relaxation-convergence gate or Eg calibration. The share version
removes cluster-specific launch settings, unused API clients, historical restart
hooks and simulated-success test tools. No prior results are needed for a fresh run.
See the [selection guide](Task3_AdaptedScreening/01_select_representatives/README.md)
for the distinction between selection in fingerprint space and t-SNE visualization.

## Case 3: initial adaptation in the paper configuration

Start stage 3b in a **clean working directory**. Supply the full candidate
library (`polyimide.csv`) for prediction, but only the following two label
tables for initial adaptation:

| Training input (relative to stage 3b) | Records | Target |
|---|---:|---|
| `supplemental_data/Eg.csv` | 611 | `Eg_calibrated_eV`: calibrated bandgap on the reference computational scale (eV) |
| `supplemental_data/Tg.csv` | 831 | `Tg_MD_C`: MD glass-transition temperature (degrees Celsius) |

Do not copy in a prior `simulation_sum.csv`, model cache, iteration directory
or simulation directory. In this initial configuration **no additional simulation
ledger is loaded**. The original weights initialize each predictor; no rows from
the original training sets are replayed. The two properties have separate fit
sets. The 5% internal validation selects the epoch count; the trainer then
reloads the baseline and fits all available rows for that property.

This is a starting-directory condition, not a switch in the loader. `ml_workflow.ensure_models()` checks the stage directory for `simulation_sum.csv`; if present, eligible simulation labels can enter fitting during subsequent screening iterations.

In these workflows, **raw DFT bandgap** means the uncalibrated GGA result.
For Tasks 1 and 3b the frozen GPR uses that value and a structural fingerprint
to estimate Eg directly on the **reference computational scale**. Its output is
neither an experimental measurement nor a correction to add to the raw gap.
Task 2 filters the raw DFT bandgap; do not apply the GPR to that case.

## Software and separately supplied assets

See [Dependency and asset inventory](DEPENDENCIES.md) for the recorded
versions, checkpoint identities, feature mappings and per-role setup. Exact
historical versions that could not be established are identified as unknown.

- Use a Linux Slurm cluster with a shared filesystem, Bash, Python 3.10+ and
  permission to submit child jobs from compute nodes. For the parent environment
  provide compatible AutoGen AgentChat/Core/OpenAI extension packages, TensorFlow/Keras,
  numpy, pandas, scipy, scikit-learn, joblib, matplotlib, RDKit and h5py.
  Simulation tasks also use Polymer Structure Predictor (`psp.ChainBuilder`),
  pymatgen and VASPKIT. Check compatibility against your own models; Task 3b used
  TensorFlow 2.20, numpy 1.26.4 and pandas 1.5.3.
- **DFT:** configure your own licensed VASP executable, MPI runtime and authorized
  pseudopotential library in VASPKIT. No VASP distribution, pseudopotential
  data, generated POTCAR or simulation directories are included.
- **MD:** provide an authorized external MSFF/EMC polymer preparation installation,
  a licensed Materials Studio environment/container, compatible force-field data
  and converters, EMC, VMD with TopoTools, a container runtime, Perl and LAMMPS
  with CLASS2/KSPACE. The separate `polyprep` environment needs Python, RDKit,
  Open Babel (`obabel`), numpy, scipy and matplotlib plus the external protocol's
  dependencies. Its protocol directory must provide `bin/prep_polymer.sh`,
  `pcff_system.in`, `in.dt_ramp`, `in.anneal`, `in.equilibrate` and `in.glass`.
  No part of the restricted upstream preparation distribution is included. A
  software license does not automatically grant access to that protocol.
- **Model files are not distributed.** For Tasks 1 and 2 put trusted `Eg.h5`,
  `Tg.h5`, `Corr_Tg.pickle`, `Columns_Tg.pickle` and `unique_list_Tg.pickle`
  in the task directory. Task 3a needs only the Tg model and the three mappings.
  Task 2 feedback training also uses `Eg_o.h5`, `Tg_o.h5` and original labeled
  `Eg.csv` (`Smiles,band_gap_eV`) and `Tg.csv` (`Smiles,Tg`, Celsius).
- **Calibration (Tasks 1 and 3b):** install the separate environment described
  in `Files/calibration_requirements.txt`. Supply the trusted, matching
  `eg_calibration/model_manifest.json`, its referenced GPR joblib model,
  `eg_calibration/assets/manifest.json` and the three matching feature pickles
  inside `assets/`. Preserve the provided feature script: its hash is checked.
  Do not load pickles or joblib files from untrusted sources.
- **Task 3b:** provide `Eg_o.h5` and `Tg_o.h5` and the above calibration bundle.
  Create `supplemental_data/Eg.csv` with `Smiles,Eg_calibrated_eV` and
  `supplemental_data/Tg.csv` with `Smiles,Tg_MD_C`. Include PID for provenance.
  Each property needs at least five distinct valid structures; raw GGA Eg, ML
  predictions and Kelvin are not substitutes. Configure enough data for meaningful
  training. The software deduplicates by canonical SMILES.

## Submitting

1. Use a new private extraction for each independent run. Provide the relevant
   data and models in the chosen task directory. For batch simulation libraries
   supply unique filesystem-safe `PID` values starting with `PI` (the historical
   directory discovery uses `PI*`) and a `Smiles` column containing pSMILES.
   Do not copy previous ledgers, model caches or prediction directories for an
   independent evaluation: Task 3b incorporates successful historical labels
   from an existing `simulation_sum.csv` into its training data.
2. Copy `site_setup.example.sh` to a private shared location, restrict access
   (`chmod 600`) and configure the appropriate modules, conda activation,
   executables and endpoint for each role. Slurm scripts **source** this file;
   it must be reachable on compute nodes. Inject Azure credentials only for
   parent/selection jobs. Never put the private file in a shared release.
3. Set `AGENT_SITE_SETUP` to its absolute path. For Task 1 also set
   `POLYMER_ID` and `POLYMER_SMILES`. For example, from the unpacked root:

```bash
export AGENT_SITE_SETUP="$HOME/.config/polymer-agents/site_setup.sh"
export POLYMER_ID=PI_EXAMPLE POLYMER_SMILES='*CC*'
(cd Task1_SinglePolymer && sbatch test_1.sh)
# Submit only the task you want. Task 3b follows successful labeling, not just 3a.
(cd Task2_DirectScreening && sbatch test.sh)
(cd Task3_AdaptedScreening/01_select_representatives && sbatch submit.sh)
(cd Task3_AdaptedScreening/02_finetune_and_screen && sbatch test.sh)
```

For the selection-only test without Azure, VASP or Materials Studio:

```bash
python -B -m unittest discover -s tests -v
```

The numerical selection test uses synthetic structures and a fixture Tg value;
it does not load a private model. It runs when RDKit, numpy, pandas and
scikit-learn are installed. The four file-validation tests require only Python.

Review walltimes, memory, MPI ranks and array concurrency against your allocation
before submission. The parent must outlive child queueing and execution. Successful
Slurm exit alone is not a validated property. Inspect the per-structure records
and model provenance. Azure agents send prompts and tool outputs, potentially
including structures and paths, to your configured endpoint: use only approved data.

For differences from the research working copies see [Sharing notes](SHARING_NOTES.md);
[maintenance notes](MAINTENANCE.md) describe proposed changes that are **not**
part of this release.

Do not redistribute an executed working copy. It will have accumulated private
inputs, credentials if configured incorrectly, generated pseudopotentials, paths
and results. Redistribute only the original source-only archive.
