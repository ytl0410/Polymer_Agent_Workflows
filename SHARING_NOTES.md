# Distribution and validation scope

## Included

Project-authored agent prompts, group-chat routing, tool APIs, ML training and
calibration adapters, Slurm workers, structure identity checks, PSP seed/retry
adapters, DFT validation and Tg postprocessing are included. Task 3 includes the
representative-selection agent, not only the later fine-tuning stage.

Task 1 uses the maintained guarded implementation. Task 2 is based on the archived
direct-screening implementation. Task 3b uses the inspected adapted-screening
implementation. These are related workflows, not three identical copies.
No code was changed on the source cluster. This export is not a verbatim archival
copy: credentials, deployment settings and personal executable paths were replaced
by environment inputs; unused model clients, simulated-success helper tools and
one-off restart hooks were removed. The representative selection tool was extracted
from its mixed tools module without changing its numerical functions. Task 1
uses its own calibration adapter, with the label description updated to the
reference computational scale (not an experimental measurement).

## Publication edits and historical fidelity

The comparison baseline for this edition is the preceding **source-only
release**, not a pristine copy of a compute-node working directory. In that
earlier export, launch settings and Azure configuration were externalized,
Task 1 took its polymer identity from environment variables, and the
selection-only entry point had output validation and a one-call guard. Task 1
already had preparation/identity guards. Those choices, and the removals listed
above, predate this edition. Source-only distribution omits the weights, inputs,
working-directory state and licensed preparation protocol used by actual jobs.

This edition changes agent-facing **wording** in three files. In
`Task1_SinglePolymer/test_1.py`, the planning, calibration and summary prompts
distinguish the raw DFT bandgap from a GPR estimate on the reference
computational scale. In the Task 2 and Task 3b `test.py` files the retraining
prompt and DFT preparation tool description use the appropriate property name;
Task 3b also names the scale of the bounds passed to its result extractor.
These edits are not retroactive changes to the original conversations. They do
not change Python routing or tool signatures. Exact future LLM messages are
not guaranteed to match historical transcripts.

README and dependency notes now distinguish the paper's clean 611-Eg/831-Tg
initial fit from an archive in which ledger records also entered fitting.
No loader switch, model weight, solver setting, reviewer branch, threshold
operator or selection rule was changed for this edition. Proposed behavior
changes are deferred to [maintenance notes](MAINTENANCE.md).

## Excluded

- Azure credentials, resource URLs, deployment names, SSH material, private
  cluster hostnames, account IDs, usernames and private absolute filesystem paths.
- VASP source/binaries, POTCAR/pseudopotentials, Materials Studio containers and
  software, EMC/VMD distributions, PCFF parameter files and converter software.
- The external MSFF/EMC preparation project's source, LAMMPS input templates and
  other files. Its license restricts redistribution, so the entire distribution
  is treated as an independently authorized dependency.
- Model checkpoints, calibration joblib/pickles/manifests, molecular datasets,
  actual simulation results, screenshots, job logs, caches, backups, repository
  metadata and the private export workspace.

This release does not grant a new license to the underlying research code or to
third-party materials. The code owners must choose distribution terms before a
public repository release. Recipients must obtain licenses and authorizations for
each external dependency. Do not treat a filesystem permission bit or a copy
of an executable as evidence of a software license.

## Validation

`python3 scripts/audit_release.py` performs a text-only file inventory, credential
literal scan, private-path scan, Python compilation and Bash syntax checks.
It makes no API calls and submits no jobs. It is a release check, not a complete
secret detector or a scientific validation of a simulation.

`python3 -B -m unittest discover -s tests` checks the output validator and
one-call guard with temporary synthetic files. A synthetic temperature in these
tests is a test fixture, never a simulated Tg. Full DFT/MD and Azure end-to-end
execution cannot be tested from the source-only package without private assets.

The validation findings in `RELEASE_VALIDATION.json` refer to this release's
files, not to future edited/configured copies. The manifest hashes detect
accidental file changes; they are not cryptographic proof of authorship.
