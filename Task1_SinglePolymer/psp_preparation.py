"""Bounded, seeded PSP preparation with per-parent-job deduplication."""

from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import uuid

from psp_seed_adapter import seeded_psp, stable_seed

PROTOCOL = "psp-seeded-retries-v1"
PARAMETERS = dict(NumConf=1, Length=["n", 5], Steps=100, Substeps=20, Method="SA", NCores=1,
                  IntraChainCorr=1, Tol_ChainCorr=50, Inter_Chain_Dis=12,
                  MonomerAng="medium", DimerAng="low")
LOCAL_SCOPE = f"process-{os.getpid()}-{uuid.uuid4().hex}"


def now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def settings():
    result = {"max_attempts": int(os.environ.get("PSP_MAX_ATTEMPTS", "5")),
              "attempt_timeout_s": float(os.environ.get("PSP_ATTEMPT_TIMEOUT_S", "1800")),
              "total_timeout_s": float(os.environ.get("PSP_TOTAL_TIMEOUT_S", "5400")),
              "base_seed": int(os.environ.get("PSP_BASE_SEED", "20261025")),
              "parameters": PARAMETERS, "protocol": PROTOCOL}
    if not 1 <= result["max_attempts"] <= 20 or not 0 <= result["base_seed"] < 2147483647:
        raise ValueError("PSP_MAX_ATTEMPTS must be 1..20 and PSP_BASE_SEED must be 0..2147483646")
    for key in ("attempt_timeout_s", "total_timeout_s"):
        if not math.isfinite(result[key]) or result[key] <= 0:
            raise ValueError(f"{key} must be positive and finite")
    return result


def canonical_smiles(smiles):
    from rdkit import Chem
    if not isinstance(smiles, str) or not smiles.strip():
        raise ValueError("A nonempty pSMILES is required")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or len(Chem.GetMolFrags(mol)) != 1:
        raise ValueError("pSMILES must be one valid connected molecule")
    ends = [atom for atom in mol.GetAtoms() if atom.GetAtomicNum() == 0]
    if len(ends) != 2 or any(atom.GetDegree() != 1 for atom in ends):
        raise ValueError("PSP requires exactly two singly connected polymerization sites")
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


@contextmanager
def claim(path):
    with path.open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"PSP preparation is already running; do not resubmit. Registry: {path.parent}") from exc
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def run_process(command, directory, timeout, stdout, stderr):
    env = os.environ.copy()
    env.update(PYTHONNOUSERSITE="1", PYTHONUNBUFFERED="1", OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", PYTHONHASHSEED="0",
               CUDA_VISIBLE_DEVICES="-1", ML_CPU_THREADS="1")
    with Path(stdout).open("w") as out, Path(stderr).open("w") as err:
        process = subprocess.Popen(command, cwd=directory, stdout=out, stderr=err,
                                   stdin=subprocess.DEVNULL, env=env, start_new_session=True)
        def stop():
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
            # Also kill descendants if the group leader exited before they did.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
        try:
            return {"returncode": process.wait(timeout=timeout), "timed_out": False}
        except subprocess.TimeoutExpired:
            stop()
            return {"returncode": 124, "timed_out": True}
        except BaseException:
            stop()
            raise


def _verified_prepared(request):
    from dft_workflow import _input_hashes
    run_dir = Path(request["run_dir"])
    record = json.loads((run_dir / "prepared.json").read_text())
    if record.get("status") != "PREPARED" or record.get("request_id") != request["request_id"]:
        raise RuntimeError("Missing matching preparation record")
    if _input_hashes(Path(request["opt_dir"])) != record["input_hashes"]:
        raise RuntimeError("Prepared inputs changed; refusing cached success")
    if sha256(record["structure"]) != record["structure_sha256"]:
        raise RuntimeError("Selected PSP structure changed; refusing cached success")
    return {**request, "status": "PREPARED", "returncode": 0,
            "selected_attempt": record["selected_attempt"], "selected_seed": record["selected_seed"],
            "attempt_count": record["attempt_count"],
            "preparation_summary": str(run_dir / "preparation_summary.json")}


def prepare_structure(pid, smiles, *, project_root):
    if not isinstance(pid, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", pid):
        raise ValueError("PID must be a single alphanumeric label, optionally containing _, - or .")
    canonical, config = canonical_smiles(smiles), settings()
    root = Path(project_root).resolve()
    scope = os.environ.get("SLURM_JOB_ID") or os.environ.get("DFT_WORKFLOW_ID") or LOCAL_SCOPE
    key = hashlib.sha256(json.dumps([str(root), scope, canonical, config], sort_keys=True).encode()).hexdigest()
    registry = root / "single_DFT_runs/.preparation_cache" / key
    registry.mkdir(parents=True, exist_ok=True)
    state_path = registry / "state.json"
    with claim(registry / "lock"):
        if state_path.exists():
            previous = json.loads(state_path.read_text())
            if previous["status"] == "PREPARED":
                result = _verified_prepared(previous["request"])
                print(f"[PSP] Reusing this parent job's prepared structure: {result['opt_dir']}", flush=True)
                return result
            raise RuntimeError(f"PSP request already {previous['status']}; attempt budget is not reset. "
                               f"Inspect {previous.get('run_dir', registry)}/preparation_summary.json")
        run_dir = Path(tempfile.mkdtemp(prefix=f"{pid}_vasp_", dir=root / "single_DFT_runs"))
        request = {"request_id": run_dir.name, "PID": pid, "Smiles": smiles, "canonical_smiles": canonical,
                   "project_root": str(root), "run_dir": str(run_dir), "opt_dir": str(run_dir / "opt"),
                   "vaspkit_exec": os.environ["VASPKIT_EXEC"],
                   "psp_policy": config, "workflow_scope": scope, "preparation_key": key}
        state = {"status": "PREPARING", "request": request, "run_dir": str(run_dir)}
        summary = {"request_id": run_dir.name, "status": "PREPARING", "started_at": now(),
                   "policy": config, "attempts": []}
        write_json(run_dir / "request.json", request)
        write_json(state_path, state)
        try:
            result = _attempts(request, summary)
            state["status"] = "PREPARED"
            return result
        except Exception as exc:
            state.update(status="FAILED", error=f"{type(exc).__name__}: {exc}")
            summary.update(status="FAILED", error=state["error"])
            write_json(run_dir / "preparation_failure.json", {**request, "status": "FAILED", "returncode": 1,
                                                            "error": state["error"]})
            raise RuntimeError(f"{exc}. Preparation logs: {run_dir}") from exc
        except BaseException:
            state["status"] = summary["status"] = "INTERRUPTED"
            raise
        finally:
            summary["finished_at"] = now()
            write_json(run_dir / "preparation_summary.json", summary)
            write_json(state_path, state)


def _attempts(request, summary):
    from dft_workflow import _input_hashes
    run_dir, config = Path(request["run_dir"]), request["psp_policy"]
    start = time.monotonic()
    for number in range(1, config["max_attempts"] + 1):
        remaining = config["total_timeout_s"] - (time.monotonic() - start)
        if remaining <= 0:
            break
        seed = stable_seed(config["base_seed"], request["canonical_smiles"], number)
        directory = run_dir / "attempts" / f"attempt_{number:02d}_seed_{seed}"
        work = directory / "psp_work"
        work.mkdir(parents=True)
        attempt = {**request, "attempt_id": directory.name, "attempt_number": number, "seed": seed,
                   "attempt_dir": str(directory), "timeout_s": min(config["attempt_timeout_s"], remaining)}
        write_json(directory / "request.json", attempt)
        record = {"attempt": number, "seed": seed, "directory": str(directory), "status": "RUNNING",
                  "started_at": now(), "timeout_s": attempt["timeout_s"]}
        summary["attempts"].append(record)
        write_json(run_dir / "preparation_summary.json", summary)
        line = f"[PSP] Attempt {number}/{config['max_attempts']}, seed={seed}, directory={directory}"
        print(line, flush=True)
        with (run_dir / "prepare.out").open("a") as out:
            out.write(line + "\n")
        outcome = run_process([sys.executable, str(Path(request["project_root"]) / "dft_workflow.py"),
                               "--prepare-worker", str(directory / "request.json")], work, attempt["timeout_s"],
                              directory / "prepare.out", directory / "prepare.err")
        record.update(outcome, finished_at=now())
        if outcome["timed_out"]:
            progress_path = directory / "worker_progress.json"
            progress = json.loads(progress_path.read_text()) if progress_path.is_file() else {}
            record.update(status="TIMEOUT", stage=progress.get("stage", "precheck"),
                          retryable=progress.get("stage") == "psp_build",
                          error="Attempt process group exceeded its time budget")
        else:
            result_path = directory / "worker_result.json"
            if not result_path.is_file():
                record.update(status="FATAL", retryable=False, error="Worker exited without a structured result")
            else:
                result = json.loads(result_path.read_text())
                for key in ("request_id", "attempt_id", "PID", "Smiles", "seed"):
                    if result.get(key) != attempt[key]:
                        record.update(status="FATAL", retryable=False, error=f"Worker identity mismatch: {key}")
                        write_json(directory / "attempt_result.json", record)
                        raise ValueError(f"PSP worker identity mismatch: {key}")
                record.update(worker=result, status=result["status"], error=result.get("error"), retryable=False)
                if result.get("returncode") != outcome["returncode"]:
                    record.update(status="FATAL", error="Worker exit code differs from its result record")
                    write_json(directory / "attempt_result.json", record)
                    raise ValueError(record["error"])
                if outcome["returncode"] == 0 and result["status"] == "PREPARED":
                    candidate = directory / "opt"
                    structure = directory / "chains" / request["PID"] / f"{request['PID']}.vasp"
                    if result["input_hashes"] != _input_hashes(candidate) or result["structure_sha256"] != sha256(structure):
                        record.update(status="FATAL", retryable=False, error="Worker file hash mismatch")
                        write_json(directory / "attempt_result.json", record)
                        raise ValueError("Worker files do not match their recorded hashes")
                    temporary = run_dir / "opt.ready"
                    shutil.copytree(candidate, temporary)
                    temporary.rename(request["opt_dir"])
                    prepared = {"request_id": request["request_id"], "status": "PREPARED",
                                "structure": str(structure), "structure_sha256": sha256(structure),
                                "input_hashes": _input_hashes(Path(request["opt_dir"])), "attempt_count": number,
                                "selected_attempt": number, "selected_seed": seed}
                    write_json(run_dir / "prepared.json", prepared)
                    summary.update(status="PREPARED", selected_attempt=number, selected_seed=seed)
                    write_json(directory / "attempt_result.json", record)
                    return _verified_prepared(request)
                record["retryable"] = outcome["returncode"] == 40 and result["status"] == "SEARCH_FAILED"
                if not record["retryable"]:
                    record["status"] = "FATAL"
        write_json(directory / "attempt_result.json", record)
        write_json(run_dir / "preparation_summary.json", summary)
        print(f"[PSP] Attempt {number}: {record['status']}; retryable={record['retryable']}", flush=True)
        if not record["retryable"]:
            raise RuntimeError(f"Non-retryable PSP/input-preparation failure: {record.get('error')}; see {directory}")
    raise RuntimeError(f"PSP attempt/time budget exhausted after {len(summary['attempts'])} attempt(s)")


class SearchFailure(RuntimeError):
    pass


def validate_structure(path, smiles):
    import numpy as np
    from rdkit import Chem
    from pymatgen.io.vasp.inputs import Poscar
    structure = Poscar.from_file(path).structure
    if (not len(structure) or not math.isfinite(structure.volume) or structure.volume <= 0
            or not np.isfinite(structure.lattice.matrix).all() or not np.isfinite(structure.cart_coords).all()):
        raise ValueError("Invalid periodic geometry")
    mol = Chem.MolFromSmiles(smiles)
    expected = Counter(atom.GetSymbol() for atom in mol.GetAtoms() if atom.GetAtomicNum() > 1)
    actual = Counter(site.specie.symbol for site in structure if site.specie.symbol != "H")
    multiples = {actual.get(element, 0) / count for element, count in expected.items()}
    if set(actual) != set(expected) or len(multiples) != 1:
        raise ValueError("Periodic structure heavy-element composition does not match the repeat unit")
    multiple = multiples.pop()
    if multiple < 1 or not multiple.is_integer():
        raise ValueError("Periodic structure is not an integer number of repeat units")
    return {"atom_count": len(structure), "repeat_unit_multiple": int(multiple), "volume_A3": structure.volume}


def prepare_worker(path):
    request = json.loads(Path(path).read_text())
    directory = Path(request["attempt_dir"])
    result = {key: request[key] for key in ("request_id", "attempt_id", "PID", "Smiles", "seed")}
    result.update(status="FATAL", returncode=1, stage="precheck", started_at=now())
    def stage(name):
        result["stage"] = name
        write_json(directory / "worker_progress.json", {"stage": name, "updated_at": now()})
    stage("precheck")
    try:
        import pandas as pd
        import numpy as np
        from rdkit import rdBase
        import psp.ChainBuilder as ChB
        import psp.PSP_lib as lib
        from openbabel import openbabel as ob
        from dft_workflow import _input_hashes, prepare_vasp_opt_inputs, VaspInputConfig

        canonical_smiles(request["Smiles"])
        if not lib.ff or not lib.an.ff:
            raise RuntimeError("PSP's Open Babel UFF force field is unavailable")
        if Path.cwd().resolve() != (directory / "psp_work").resolve():
            raise ValueError("PSP worker must run in its own attempt directory")
        versions = {"python": sys.version, "rdkit": rdBase.rdkitVersion, "numpy": np.__version__,
                    "pandas": pd.__version__, "openbabel": ob.OBReleaseVersion(),
                    "python_hash_seed": os.environ.get("PYTHONHASHSEED"),
                    "controller_sha256": sha256(__file__),
                    "seed_adapter_sha256": sha256(Path(__file__).with_name("psp_seed_adapter.py")),
                    "psp_source_hashes": {Path(module.__file__).name: sha256(module.__file__)
                                          for module in (ChB, lib, lib.an)}}
        write_json(directory / "software.json", versions)
        executable = request["vaspkit_exec"]
        if not shutil.which(executable):
            raise FileNotFoundError(f"VASPkit is not executable: {executable}")
        stage("psp_build")
        with seeded_psp(lib, ChB, request["seed"], directory) as adapter:
            builder = ChB.Builder(Dataframe=pd.DataFrame({"PID": [request["PID"]], "Smiles": [request["Smiles"]]}),
                                  ID_col="PID", SMILES_col="Smiles", OutDir=str(directory / "chains"),
                                  **request["psp_policy"]["parameters"])
            built = builder.BuildChain()
            if any(item["kind"] == "EMBEDDING_EXCEPTION" for item in adapter.errors):
                raise RuntimeError(f"RDKit embedding raised an exception: {adapter.errors}")
            if built is None or list(built["ID"].astype(str)) != [request["PID"]]:
                raise ValueError("PSP did not return a matching build-status table")
            status = str(built.iloc[0]["Result"])
            if status == "FAILURE" or (status == "REJECT" and adapter.errors):
                raise SearchFailure(f"PSP returned {status}; inspect prepare.out and preserved psp_work")
            if status != "SUCCESS":
                raise ValueError(f"PSP rejected this input: {status}")
        stage("validate_structure")
        structure = directory / "chains" / request["PID"] / f"{request['PID']}.vasp"
        if not structure.is_file() or not structure.stat().st_size:
            raise ValueError("PSP reported SUCCESS without the requested periodic chain")
        result["geometry"] = validate_structure(structure, request["Smiles"])
        stage("vasp_inputs")
        prepare_vasp_opt_inputs(str(structure), VaspInputConfig(opt_dir=str(directory / "opt"),
                               overwrite=False, quiet_vaspkit=False, vaspkit_cmd=(executable,)))
        result.update(status="PREPARED", returncode=0, structure_sha256=sha256(structure),
                      input_hashes=_input_hashes(directory / "opt"))
    except SearchFailure as exc:
        result.update(status="SEARCH_FAILED", returncode=40, error=str(exc))
    except Exception as exc:
        import traceback
        traceback.print_exc()
        result.update(status="FATAL", returncode=1, error=f"{type(exc).__name__}: {exc}")
    result["finished_at"] = now()
    write_json(directory / "worker_result.json", result)
    print(json.dumps(result, allow_nan=False), flush=True)
    return result["returncode"]
