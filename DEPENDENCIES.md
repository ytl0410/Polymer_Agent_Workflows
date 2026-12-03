# Dependency and asset inventory

The package contains adapters, not a simulation environment. No public download
location is assumed for the weights, labels, proprietary inputs or external
preparation protocol. Obtain matching assets and permission from their owner.
The following are recorded versions, not a single environment specification.

| Scope and record | Known software | What is not established |
|---|---|---|
| Task 3 production ML, archived runtime metadata | TensorFlow 2.20.0, NumPy 1.26.4, pandas 1.5.3, RDKit 2025.9.2 | Not a full cluster environment lock. |
| Figure S2 evaluation, archived environment metadata | Python 3.10.19, Keras 3.12.0, h5py 3.15.1; same TF, NumPy, pandas and RDKit versions as above | An evaluation environment, not proof of these Python/Keras/h5py versions for every historical job. |
| Frozen GPR inference, Tasks 1 and 3b | scikit-learn 1.9.0, joblib 1.5.3, NumPy 2.4.6, SciPy 1.18.0, pandas 3.0.5, RDKit 2026.3.3 | Use the task's `Files/calibration_requirements.txt` in a **separate environment**. The adapter checks the sklearn version. |
| Agent and scheduler | AutoGen AgentChat, Core, OpenAI extension, Azure deployment, Slurm and site MPI | Exact versions for the three historical production jobs are unknown. A local replay environment is not a production lock. |
| DFT, representative run banners | PSP (Polymer Structure Predictor) 1.0.0, VASPKIT Standard 1.5.1, VASP 6.4.3; pymatgen for parsing | Historical pymatgen and compiler/MPI builds are not pinned across sites. |
| MD, selected build records | EMC 9.4.4; Materials Studio 19.1; PCFF from the authorized preparation environment; LAMMPS 22 Jul 2025 Update 2 for verified final-candidate jobs, versus 23 Jun 2022 Update 4 for the supplementary Tg set | Do not assume identical binaries for both sets. Exact run-specific versions of VMD/TopoTools, Open Babel, preparation RDKit, Perl and container runtime are not established across all jobs. |

## Asset placement

- **Task 1:** supply `POLYMER_ID` and `POLYMER_SMILES` for the same repeat unit
  (paper case: `PI5056`, `*C1OC(*)(C(F)(F)F)C1(F)F`). Supply prediction
  checkpoints `Eg.h5`, `Tg.h5` and the three Tg mappings in the task root,
  plus the separate calibration bundle below.
- **Task 2:** provide `polyinfo.csv` with `PID,Smiles`, the prediction files
  used by Task 1 (matching the Task 2 run), original update baselines
  `Eg_o.h5` and `Tg_o.h5`, and the original labeled replay tables described in
  the README. The historical first-round `Eg.h5` is not interchangeable with
  `Eg_o.h5`: the matching archive has SHA256
  `2e5df3402af62c0f6442d1558006734689daba12bc98844c977defb11ab7e620`.
  Identification used archived predictions and the loader, not a job-start
  checksum. A checkpoint saved after the feedback update is not a starting asset.
  The audited historical Eg replay sampling pool contained 3,410 rows; the
  3,380-label reference table used for the paper's distribution plot is not
  an interchangeable copy of that pool.
- **Task 3a:** `polyimide.csv`, `Eg.csv`, `Tg.csv`, `Tg.h5` and the Tg
  mappings as described in the selection guide. The mapping pickles are
  `Corr_Tg.pickle`, `Columns_Tg.pickle` and `unique_list_Tg.pickle`; names
  and feature order matter.
- **Task 3b:** provide the complete `polyimide.csv`, the two supplement tables
  in the README, original 12-branch `Eg_o.h5` and `Tg_o.h5`, and the
  calibration bundle. Recorded baseline SHA256: Eg
  `bfa208c14a9a848fa7efef875007c8639c68184689fa94c8952c465f29321a06`;
  Tg `efb0a0291373d2f4c6d87a3ce89eca887d1139b7fe47e9eee7f742f1985d7f29`.
  The Eg FNN uses 1,024 Morgan bits (radius 3); the Tg FNN uses 1,176
  frequency features from `eg_calibration/assets/`. Do not use a GPR file as
  an FNN or use the 1,024-bit Eg representation as the GPR fingerprint.
- **Calibration bundle, relative to Task 1 or Task 3b:** place
  `model_manifest.json` and `best_gpr_eg_calibrator.joblib` under
  `eg_calibration/`, plus `assets/manifest.json` and the three mapping pickles
  under `eg_calibration/assets/`. The frozen direct model is
  `fingerprint_vasp_direct`, SHA256
  `41e6d97321c00231c927733e0bdf954446328c3fecfe2ece1562413fd5286358`.
  Its input is 16 frozen fingerprint components plus one scaled raw DFT
  bandgap. Use the bundled feature script unchanged: the adapter compares
  its digest and each mapping digest to the supplied manifest.

## Private site setup

Use `site_setup.example.sh` as the interface, not as a complete module list.
For the parent/selection role provide the configured Azure environment variables
privately; for DFT preparation make PSP, pymatgen and VASPKIT available.
Configure an authorized pseudopotential library for VASPKIT. In the DFT worker
role resolve `VASP_EXEC` to the site's licensed MPI-compatible executable.
Set `EG_CALIBRATION_PYTHON` to the interpreter of the GPR environment.

For MD configure `MSFF_PROTOCOL_ROOT`, `MS_CONTAINER`, `EMC_HOME`,
`POLYPREP_ENV` and `LAMMPS_EXEC` as used by the task's `Files/` scripts.
Make VMD/TopoTools, Open Babel, Perl, the container runtime, and the licensed
conversion/PCFF data accessible on compute nodes. Point the adapter to the
matching authorized protocol and inputs listed in the README, not merely to
a LAMMPS binary. Scheduler accounts, partitions, module names and paths are
site-specific; none are provided as credentials or as a portable lockfile.
