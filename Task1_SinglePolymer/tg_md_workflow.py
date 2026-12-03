"""Run isolated EMC/Materials Studio/PCFF Tg jobs with Celsius API values."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
import uuid


MPI_RANKS = 48
PROJECT_ROOT = Path(__file__).resolve().parent
LOCAL_WORKFLOW_SCOPE = f"process-{os.getpid()}-{uuid.uuid4().hex}"
MD_REQUEST_PROTOCOL = "md-single-flight-v1"


def _write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _finite(value, label: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite")
    return number


def _result_base(request: dict) -> dict:
    run_dir = Path(request["run_dir"])
    return {
        "request_id": request["request_id"],
        "PID": request["PID"],
        "Smiles": request["Smiles"],
        "Tg_Prediction_ML": request["Tg_Prediction_ML"],
        "scan_half_range_C": request["scan_half_range_C"],
        "Tg_MD_C": None,
        "Tg_MD_std_C": None,
        "status": "FAILED",
        "returncode": 1,
        "backend": "EMC_MaterialsStudio_PCFF_LAMMPS",
        "run_dir": str(run_dir),
        "stdout": str(run_dir / "Tg_MD.out"),
        "stderr": str(run_dir / "Tg_MD.err"),
    }


def _collect_result(request: dict) -> dict:
    directory = Path(request["run_dir"]) / "POLYMER_DATA/GLASS_TRANSITION" / request["PID"]
    stage = dict(line.split("=", 1) for line in
                 (directory / "workflow_stage.txt").read_text().splitlines() if "=" in line)
    if stage.get("stage") != "completed" or stage.get("state") != "completed":
        raise ValueError("MSFF workflow did not finish all stages")
    if not (directory / "glass.txt").is_file() or (directory / "glass.txt").stat().st_size == 0:
        raise ValueError("Completed cooling density data is missing")
    result_file = directory / f"{request['PID']}_Tg_result.dat"
    lines = result_file.read_text().splitlines()
    tg_k, std_c = (_finite(lines[0], "Tg"), _finite(lines[1], "Tg standard deviation"))
    tg_c = tg_k - 273.15
    if std_c < 0:
        raise ValueError("Tg standard deviation cannot be negative")
    with (directory / f"{request['PID']}_tg_estimates.csv").open(newline="") as handle:
        estimates = list(csv.DictReader(handle))
    if sorted(int(row["fit_size"]) for row in estimates) != [5, 6, 7, 8]:
        raise ValueError("Expected the four MSFF fit windows: 5, 6, 7, 8")
    accepted = []
    for row in estimates:
        if row["in_range"].lower() != "true":
            continue
        value_c = _finite(row["Tg_K"], "Accepted Tg estimate") - 273.15
        if abs(value_c - request["Tg_Prediction_ML"]) > request["scan_half_range_C"] + 1e-5:
            raise ValueError("An accepted Tg estimate is outside the requested temperature range")
        accepted.append(value_c)
    if not accepted or abs(sum(accepted) / len(accepted) - tg_c) > 0.011:
        raise ValueError("Tg result does not match the accepted fit estimates")
    mean_c = sum(accepted) / len(accepted)
    expected_std = math.sqrt(sum((value - mean_c) ** 2 for value in accepted) / len(accepted))
    if abs(std_c - expected_std) > 0.011:
        raise ValueError("Tg standard deviation does not match the accepted fit estimates")
    result = _result_base(request)
    result.update(status="SUCCESS", returncode=0, Tg_MD_C=round(tg_c, 2),
                  Tg_MD_std_C=std_c, valid_fit_count=len(accepted), total_fit_count=4,
                  result_file=str(result_file))
    return result


def execute_request(request_path: Path) -> int:
    request = json.loads(request_path.read_text(encoding="utf-8"))
    run_dir = Path(request["run_dir"])
    result = _result_base(request)
    try:
        if not os.environ.get("SLURM_JOB_ID"):
            raise RuntimeError("MD must run inside a Slurm allocation")
        nodes = int(os.environ.get("SLURM_JOB_NUM_NODES", os.environ.get("SLURM_NNODES", "0")))
        if nodes != 1 or int(os.environ.get("SLURM_NTASKS", "0")) != MPI_RANKS:
            raise RuntimeError("MD requires exactly one node and 48 MPI ranks")
        env = os.environ.copy()
        env.update(OMP_NUM_THREADS="1", PYTHONNOUSERSITE="1",
                   CUDA_VISIBLE_DEVICES="-1", ML_CPU_THREADS="1",
                   TG_SCAN_HALF_RANGE_K=str(request["scan_half_range_C"]))
        command = ["bash", str(Path(request["project_root"]) / "Files/run_tg_md_msff.sh"),
                   request["PID"], request["Smiles"], f"{request['Tg_Prediction_ML']:.8f}",
                   str(run_dir), str(MPI_RANKS)]
        with (run_dir / "Tg_MD.out").open("w") as out, (run_dir / "Tg_MD.err").open("w") as err:
            process = subprocess.run(command, cwd=run_dir, env=env, stdout=out, stderr=err,
                                     text=True, check=False)
        if process.returncode:
            result["returncode"] = process.returncode if process.returncode > 0 else 128 - process.returncode
            raise RuntimeError(f"MSFF pipeline exited with code {process.returncode}; see {run_dir / 'Tg_MD.err'}")
        result = _collect_result(request)
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    result["slurm_job_id"] = os.environ.get("SLURM_JOB_ID")
    result["finished_at"] = datetime.now(timezone.utc).isoformat()
    _write_json(run_dir / "result.json", result)
    print(json.dumps(result, allow_nan=False), flush=True)
    return int(result["returncode"])


def _slurm_command(request: dict, request_path: Path) -> list[str]:
    run_dir = Path(request["run_dir"])
    command = ["sbatch", "--wait", "--parsable", "--nodes=1", "--ntasks=48",
               "--ntasks-per-node=48", "--cpus-per-task=1",
               f"--time={os.environ.get('MD_CHILD_TIME', '120:00:00')}",
               f"--mem={os.environ.get('MD_CHILD_MEM', '64G')}", "--no-requeue",
               f"--job-name=tg_{request['PID']}", f"--chdir={request['project_root']}",
               f"--output={run_dir / 'slurm.out'}", f"--error={run_dir / 'slurm.err'}",
               "--export=ALL"]
    if os.environ.get("CHILD_PARTITION"):
        command.append("--partition=" + os.environ["CHILD_PARTITION"])
    if os.environ.get("CHILD_EXCLUDE"):
        command.append("--exclude=" + os.environ["CHILD_EXCLUDE"])
    for key, option in (("MD_CHILD_ACCOUNT", "account"), ("MD_CHILD_QOS", "qos")):
        if os.environ.get(key):
            command.append(f"--{option}={os.environ[key]}")
    command.extend([str(Path(request["project_root"]) / "Files/tg_md_job.sbatch"),
                    request["project_root"], str(request_path)])
    return command


def _launch_job(request: dict, request_path: Path, mode: str) -> tuple[int, str | None]:
    run_dir = Path(request["run_dir"])
    command = _slurm_command(request, request_path) if mode == "submit" else [
        "bash", str(Path(request["project_root"]) / "Files/tg_md_job.sbatch"),
        request["project_root"], str(request_path)]
    # Parent batch settings must not add GPUs or override the child resources.
    env = {key: value for key, value in os.environ.items() if not key.startswith(("SBATCH_", "AZURE_OPENAI_"))}
    env.update(CUDA_VISIBLE_DEVICES="-1", ML_CPU_THREADS="1")
    interval = max(30, int(os.environ.get("MD_ARRAY_STATUS_SECONDS", "7200")))
    stdout_path = run_dir / "submission.out"
    with stdout_path.open("w") as out, (run_dir / "submission.err").open("w") as err:
        with subprocess.Popen(command, cwd=request["project_root"], env=env,
                              stdout=out, stderr=err, text=True) as process:
            next_status = time.monotonic() + interval
            announced_job_id = None
            while True:
                try:
                    returncode = process.wait(timeout=30)
                    break
                except subprocess.TimeoutExpired:
                    first_line = stdout_path.read_text(errors="replace").splitlines()
                    job_id = first_line[0].split(";", 1)[0].strip() if first_line else ""
                    if mode == "submit" and job_id.isdigit() and announced_job_id is None:
                        print(f"[Tg MD] Submitted Slurm job {job_id}; logs={run_dir}", flush=True)
                        (run_dir / "slurm_job_id.txt").write_text(job_id + "\n")
                        announced_job_id = job_id
                    if time.monotonic() < next_status:
                        continue
                    summary = "waiting for Slurm job completion"
                    if mode == "submit" and job_id.isdigit():
                        try:
                            status = subprocess.run(["squeue", "-h", "-j", job_id, "-o", "%i|%T|%M|%R"],
                                                    capture_output=True, text=True, timeout=15)
                            summary = status.stdout.strip() or summary
                        except (OSError, subprocess.TimeoutExpired):
                            pass
                    print(f"[Tg MD] {request['PID']}: {summary}; run_dir={run_dir}", flush=True)
                    next_status = time.monotonic() + interval
    first_line = stdout_path.read_text(errors="replace").splitlines()
    job_id = first_line[0].split(";", 1)[0].strip() if first_line and mode == "submit" else ""
    return returncode, job_id if job_id.isdigit() else None


def _reuse_md_result(state: dict, root: Path) -> dict:
    request = state["request"]
    run_dir = Path(request["run_dir"]).resolve()
    if run_dir.parent != (root / "single_Tg_MD_runs").resolve():
        raise ValueError("Recorded MD run is outside this project's run directory")
    saved_request = json.loads((run_dir / "request.json").read_text())
    if saved_request != request:
        raise ValueError("Recorded MD request changed; refusing duplicate result reuse")
    result = json.loads((run_dir / "result.json").read_text())
    if result != state["result"]:
        raise ValueError("Recorded MD result changed; refusing duplicate result reuse")
    for key in ("request_id", "PID", "Smiles", "Tg_Prediction_ML"):
        if result.get(key) != request[key]:
            raise ValueError(f"Recorded MD result does not match its request: {key}")
    verified = _collect_result(request)
    for key in ("status", "returncode", "Tg_MD_C", "Tg_MD_std_C",
                "valid_fit_count", "total_fit_count"):
        if result.get(key) != verified[key]:
            raise ValueError(f"Recorded MD result disagrees with current artifacts: {key}")
    print(f"[Tg MD] Duplicate call: reusing this workflow's verified result; "
          f"job={result.get('slurm_job_id')}, run_dir={run_dir}", flush=True)
    return result


def run_tg_md(pid: str, smiles: str, prediction_c: float, *, mode: str = "submit",
              project_root: Path | None = None) -> dict:
    """Submit at most once per workflow/PID; join matching concurrent calls."""
    if not isinstance(pid, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", pid):
        raise ValueError("PID must be a single alphanumeric label, optionally containing _, - or .")
    if not isinstance(smiles, str) or not smiles.strip():
        raise ValueError("A nonempty pSMILES is required")
    prediction_c = _finite(prediction_c, "Tg_Prediction_ML (Celsius)")
    half_range = _finite(os.environ.get("TG_SCAN_HALF_RANGE_K", "100"), "Scan half range")
    if half_range <= 0 or prediction_c - half_range <= -273.15:
        raise ValueError("The temperature window must remain above absolute zero")
    if mode not in {"submit", "allocation"}:
        raise ValueError("mode must be submit or allocation")
    root = Path(project_root or PROJECT_ROOT).resolve()
    for relative in ("Files/tg_md_job.sbatch", "Files/run_tg_md_msff.sh"):
        if not (root / relative).is_file():
            raise FileNotFoundError(root / relative)
    from rdkit import Chem

    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError("Invalid pSMILES for MD request identity")
    canonical = Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)
    scope = os.environ.get("SLURM_JOB_ID") or os.environ.get("MD_WORKFLOW_ID") or LOCAL_WORKFLOW_SCOPE
    identity = {"project_root": str(root), "workflow_scope": scope, "PID": pid,
                "canonical_smiles": canonical, "Tg_Prediction_ML": prediction_c,
                "scan_half_range_C": half_range, "mode": mode, "mpi_ranks": MPI_RANKS}
    # A PID-level claim also rejects attempts to relabel a different structure
    # or change simulation settings under an already submitted task.
    key = hashlib.sha256(json.dumps([str(root), scope, pid]).encode()).hexdigest()
    registry = root / "single_Tg_MD_runs/.request_registry" / key
    registry.mkdir(parents=True, exist_ok=True)
    state_path = registry / "state.json"
    with (registry / "lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"[Tg MD] Duplicate/in-flight call for {pid}: waiting for the "
                  f"existing request; no new job will be submitted. Registry={registry}", flush=True)
            fcntl.flock(lock, fcntl.LOCK_EX)
        if state_path.exists():
            state = json.loads(state_path.read_text())
            if state.get("protocol") != MD_REQUEST_PROTOCOL:
                raise RuntimeError(f"Unknown MD request record; refusing resubmission: {state_path}")
            previous = state["identity"]
            for field, value in identity.items():
                # Permit display rounding only; never change the first run's
                # actual temperature window or round temperatures for LAMMPS.
                matches = (math.isclose(float(previous[field]), value, rel_tol=0, abs_tol=1e-3)
                           if field == "Tg_Prediction_ML" else previous[field] == value)
                if not matches:
                    raise ValueError(f"MD task {pid} already claimed with different {field}; "
                                     f"no new job submitted. Registry={state_path}")
            if state.get("status") == "SUCCESS":
                return _reuse_md_result(state, root)
            # An unlocked RUNNING record means its controller stopped. The
            # child may still exist, so never turn this into a fresh submission.
            request = state.get("request", {})
            raise RuntimeError(f"MD task {pid} already {state.get('status')}; "
                               f"no automatic resubmission. {state.get('error', '')} "
                               f"Run={request.get('run_dir')}; registry={state_path}")
        state = {"protocol": MD_REQUEST_PROTOCOL, "identity": identity, "status": "RUNNING",
                 "started_at": datetime.now(timezone.utc).isoformat()}
        _write_json(state_path, state)

        def record_request(request):
            state["request"] = request
            _write_json(state_path, state)

        try:
            result = _run_tg_md_once(pid, smiles, prediction_c, mode, root, half_range, record_request)
        except BaseException as exc:
            state.update(status="FAILED" if isinstance(exc, Exception) else "INTERRUPTED",
                         error=f"{type(exc).__name__}: {exc}",
                         finished_at=datetime.now(timezone.utc).isoformat())
            _write_json(state_path, state)
            raise
        state.update(status="SUCCESS", result=result, finished_at=datetime.now(timezone.utc).isoformat())
        _write_json(state_path, state)
        return result


def _run_tg_md_once(pid, smiles, prediction_c, mode, root, half_range, record_request):
    parent = root / "single_Tg_MD_runs"
    parent.mkdir(parents=True, exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix=f"{pid}_msff_", dir=parent))
    request = {"request_id": run_dir.name, "PID": pid, "Smiles": smiles,
               "Tg_Prediction_ML": prediction_c, "scan_half_range_C": half_range,
               "project_root": str(root), "run_dir": str(run_dir), "mode": mode,
               "created_at": datetime.now(timezone.utc).isoformat()}
    request_path = run_dir / "request.json"
    _write_json(request_path, request)
    with (run_dir / "input.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["PID", "SMILES", "Tg_Prediction_ML"])
        writer.writerow([pid, smiles, prediction_c])
    record_request(request)
    print(f"[Tg MD] {pid}: EMC/MS-PCFF, {prediction_c:.2f} C +/- {half_range:g} C, "
          f"one node/{MPI_RANKS} ranks, mode={mode}; run_dir={run_dir}", flush=True)
    returncode, job_id = 1, None
    try:
        returncode, job_id = _launch_job(request, request_path, mode)
        if returncode:
            raise RuntimeError(f"Tg MD job/submission exited with code {returncode}")
        result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
        for key in ("request_id", "PID", "Smiles", "Tg_Prediction_ML"):
            if result.get(key) != request[key]:
                raise ValueError(f"MD result does not match this request: {key}")
        if result.get("returncode") != 0 or result.get("status") != "SUCCESS":
            raise RuntimeError(result.get("error", "MD worker did not report success"))
        verified = _collect_result(request)
        if result.get("Tg_MD_C") != verified["Tg_MD_C"]:
            raise ValueError("Worker result disagrees with the current simulation artifacts")
        if job_id:
            result["slurm_job_id"] = job_id
        _write_json(run_dir / "result.json", result)
        return result
    except Exception as exc:
        failure = _result_base(request)
        failure.update(error=str(exc), returncode=returncode if returncode > 0 else 1,
                       slurm_job_id=job_id, finished_at=datetime.now(timezone.utc).isoformat())
        # Keep the worker's detailed failure record when it already exists.
        existing = run_dir / "result.json"
        if existing.is_file():
            try:
                worker_result = json.loads(existing.read_text())
                if worker_result.get("status") == "FAILED":
                    failure["worker_error"] = worker_result.get("error")
                    failure["returncode"] = worker_result.get("returncode", 1)
            except (ValueError, OSError):
                pass
        _write_json(existing, failure)
        raise RuntimeError(f"{exc}. Logs and result.json: {run_dir}") from exc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", required=True, type=Path)
    raise SystemExit(execute_request(parser.parse_args().worker))
