"""PSP/VASP single-structure jobs using the screening workflow's Slurm layout."""

from __future__ import annotations

import argparse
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
import subprocess
import sys
import tempfile
import time

from vasp_tools import VaspInputConfig, prepare_vasp_opt_inputs, _adjust_kpoints_min_mesh

PROJECT_ROOT = Path(__file__).resolve().parent
MPI_RANKS = 32
INPUTS = ("POSCAR", "INCAR", "KPOINTS", "POTCAR")
GGA_INCAR = """KPAR       =  1
NCORE      =  16
ALGO       =  Normal
PREC       =  Accurate
ENCUT      =  500
EDIFF      =  1.d-6
NELM       =  300
ISMEAR     =  0
SIGMA      =  0.05
EDIFFG     = -1.0E-01
IBRION     = -1
NSW        =  0
IVDW       =  12
NEDOS      =  2000
LORBIT     =  11
LWAVE      = .FALSE.
LCHARG     = .TRUE.
"""


def _write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _input_hashes(directory: Path) -> dict:
    missing = [name for name in INPUTS if not (directory / name).is_file()
               or (directory / name).stat().st_size == 0]
    if missing:
        raise ValueError(f"Missing or empty VASP inputs in {directory}: {missing}")
    return {name: _sha256(directory / name) for name in INPUTS}


def _vaspkit() -> str:
    return os.environ["VASPKIT_EXEC"]


def prepare_structure(pid: str, smiles: str, *, project_root: Path | None = None) -> dict:
    from psp_preparation import prepare_structure as prepare
    return prepare(pid, smiles, project_root=project_root or PROJECT_ROOT)


def prepare_worker(path: Path) -> int:
    from psp_preparation import prepare_worker as prepare
    return prepare(path)


def _read_request(opt_dir: str | Path) -> dict:
    directory = Path(opt_dir).expanduser().resolve()
    request = json.loads((directory.parent / "request.json").read_text())
    if directory != Path(request["opt_dir"]) or directory.parent != Path(request["run_dir"]):
        raise ValueError("opt_dir does not belong to this generated DFT request")
    return request


def _validate_outputs(directory: Path, stage: str) -> dict:
    from pymatgen.io.vasp.outputs import Vasprun
    from pymatgen.io.vasp.inputs import Poscar

    if stage not in {"relaxation", "bandgap"}:
        raise ValueError(f"Unsupported DFT stage: {stage}")
    # An electronic EDIFF message alone does not prove ionic relaxation converged.
    for name in ("OUTCAR", "vasprun.xml"):
        if not (directory / name).is_file() or not (directory / name).stat().st_size:
            raise ValueError(f"Missing or empty {name} in {directory}")
    ionic_marker = False
    normal_end = False
    with (directory / "OUTCAR").open(errors="replace") as handle:
        for line in handle:
            ionic_marker |= "reached required accuracy - stopping structural energy minimisation" in line.lower()
            normal_end |= "general timing and accounting" in line.lower()
    if not normal_end:
        raise ValueError("VASP OUTCAR has no normal completion footer")
    run = Vasprun(str(directory / "vasprun.xml"), parse_eigen=stage == "bandgap",
                  parse_dos=stage == "bandgap", parse_projected_eigen=False, parse_potcar_file=False,
                  exception_on_bad_xml=True)
    if not run.converged_electronic:
        raise ValueError("VASP electronic iterations did not converge")
    energy = float(run.final_energy)
    if not math.isfinite(energy):
        raise ValueError("VASP final energy is not finite")
    result = {"converged_electronic": True, "final_energy_eV": energy}
    if stage == "relaxation":
        if not ionic_marker or not run.converged_ionic:
            raise ValueError("VASP ionic relaxation did not converge; bandgap is blocked")
        contcar = directory / "CONTCAR"
        structure = Poscar.from_file(str(contcar)).structure
        original = Poscar.from_file(str(directory / "POSCAR")).structure
        if (len(structure) != len(original) or structure.composition != original.composition
                or not math.isfinite(structure.volume) or structure.volume <= 0):
            raise ValueError("CONTCAR is inconsistent with the submitted structure")
        result.update(converged_ionic=True, contcar_sha256=_sha256(contcar))
    else:
        gap = float(run.get_band_structure().get_band_gap()["energy"])
        if not math.isfinite(gap) or gap < 0:
            raise ValueError("Band gap must be a finite, nonnegative value in eV")
        result["band_gap_eV"] = gap
    return result


def execute_worker(path: Path) -> int:
    task = json.loads(path.read_text())
    directory = Path(task["calc_dir"])
    result = {**task, "status": "FAILED", "returncode": 1,
              "slurm_job_id": os.environ.get("SLURM_JOB_ID")}
    try:
        nodes = int(os.environ.get("SLURM_JOB_NUM_NODES", os.environ.get("SLURM_NNODES", "0")))
        if not os.environ.get("SLURM_JOB_ID") or nodes != 1 or int(os.environ.get("SLURM_NTASKS", "0")) != MPI_RANKS:
            raise ValueError("VASP requires exactly one Slurm node and 32 MPI ranks")
        if _input_hashes(directory) != task["input_hashes"]:
            raise ValueError("VASP inputs changed after submission")
        # Never rerun over a prior attempt or let its XML masquerade as new output.
        with (directory / ".execution_started").open("x") as handle:
            handle.write(str(result["slurm_job_id"]) + "\n")
        for name in ("OUTCAR", "vasprun.xml", "CONTCAR", "OSZICAR"):
            if (directory / name).exists():
                raise ValueError(f"Refusing stale output before execution: {directory / name}")
        solver = os.environ["VASP_EXEC"]
        if not os.access(solver, os.X_OK):
            raise ValueError(f"VASP executable not available: {solver}")
        command = ["srun", "--nodes=1", "--ntasks=32", "--ntasks-per-node=32",
                   "--cpus-per-task=1", "--exclusive", "--exact", solver]
        env = os.environ.copy()
        env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                   CUDA_VISIBLE_DEVICES="-1", ML_CPU_THREADS="1")
        with (directory / "vasp.out").open("w") as out, (directory / "vasp.err").open("w") as err:
            completed = subprocess.run(command, cwd=directory, env=env, stdout=out,
                                       stderr=err, text=True, check=False)
        result["vasp_returncode"] = completed.returncode
        if completed.returncode:
            result["returncode"] = completed.returncode if completed.returncode > 0 else 128 - completed.returncode
            raise RuntimeError(f"VASP exited with code {completed.returncode}; see {directory / 'vasp.err'}")
        result.update(_validate_outputs(directory, task["stage"]))
        result.update(status="SUCCESS", returncode=0)
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    result["finished_at"] = datetime.now(timezone.utc).isoformat()
    _write_json(directory / "worker_result.json", result)
    print(json.dumps(result), flush=True)
    return result["returncode"]


def _slurm_command(task: dict, path: Path) -> list[str]:
    directory = Path(task["calc_dir"])
    command = ["sbatch", "--wait", "--parsable", "--nodes=1", "--ntasks=32",
               "--ntasks-per-node=32", "--cpus-per-task=1",
               f"--time={os.environ.get('DFT_CHILD_TIME', '48:00:00')}",
               f"--mem={os.environ.get('DFT_CHILD_MEM', '128G')}", "--no-requeue", "--export=ALL",
               f"--job-name=vasp_{task['stage']}_{task['PID']}", f"--chdir={directory}",
               f"--output={directory / 'slurm.out'}", f"--error={directory / 'slurm.err'}"]
    if os.environ.get("CHILD_PARTITION"):
        command.append("--partition=" + os.environ["CHILD_PARTITION"])
    if os.environ.get("CHILD_EXCLUDE"):
        command.append("--exclude=" + os.environ["CHILD_EXCLUDE"])
    for key, option in (("DFT_CHILD_ACCOUNT", "account"), ("DFT_CHILD_QOS", "qos")):
        if os.environ.get(key):
            command.append(f"--{option}={os.environ[key]}")
    command.extend([str(Path(task["project_root"]) / "Files/dft_job.sbatch"),
                    task["project_root"], str(path)])
    return command


def _launch_job(task: dict, path: Path) -> tuple[int, str | None]:
    directory = Path(task["calc_dir"])
    env = {key: value for key, value in os.environ.items() if not key.startswith(("SBATCH_", "AZURE_OPENAI_"))}
    env.update(CUDA_VISIBLE_DEVICES="-1", ML_CPU_THREADS="1")
    interval = max(30, int(os.environ.get("DFT_STATUS_SECONDS", "7200")))
    stdout = directory / "submission.out"
    job_id = None
    with stdout.open("w") as out, (directory / "submission.err").open("w") as err:
        with subprocess.Popen(_slurm_command(task, path), cwd=directory, env=env,
                              stdout=out, stderr=err, text=True) as process:
            next_status = time.monotonic() + interval
            while True:
                try:
                    returncode = process.wait(timeout=30)
                    done = True
                except subprocess.TimeoutExpired:
                    done = False
                lines = stdout.read_text(errors="replace").splitlines()
                value = lines[0].split(";", 1)[0].strip() if lines else ""
                if job_id is None and value.isdigit():
                    job_id = value
                    (directory / "slurm_job_id.txt").write_text(job_id + "\n")
                    print(f"[DFT] {task['PID']} {task['stage']}: submitted job {job_id}; logs={directory}", flush=True)
                if done:
                    return returncode, job_id
                if time.monotonic() >= next_status:
                    summary = "waiting for Slurm job completion"
                    if job_id:
                        try:
                            status = subprocess.run(["squeue", "-h", "-j", job_id, "-o", "%i|%T|%M|%R"],
                                                    capture_output=True, text=True, timeout=15)
                            summary = status.stdout.strip() or summary
                        except (OSError, subprocess.TimeoutExpired):
                            pass
                    print(f"[DFT] {task['PID']} {task['stage']}: {summary}", flush=True)
                    next_status = time.monotonic() + interval


@contextmanager
def _stage_lock(directory: Path):
    with (directory / ".coordinator.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"This DFT stage is already being coordinated: {directory}") from exc
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _verified_result(task: dict, result: dict) -> dict:
    for key in ("request_id", "PID", "Smiles", "stage", "calc_dir", "input_hashes"):
        if result.get(key) != task[key]:
            raise ValueError(f"DFT result does not match this request: {key}")
    if result.get("status") != "SUCCESS" or result.get("returncode") != 0:
        raise RuntimeError(result.get("error", "DFT worker did not report success"))
    directory = Path(task["calc_dir"])
    if task["input_hashes"] != _input_hashes(directory):
        raise ValueError("VASP inputs no longer match the completed job")
    verified = _validate_outputs(directory, task["stage"])
    for key, value in verified.items():
        if result.get(key) != value:
            raise ValueError(f"DFT artifacts disagree with the result: {key}")
    return result


def _run_stage(request: dict, directory: Path, stage: str) -> dict:
    task = {**request, "stage": stage, "calc_dir": str(directory),
            "input_hashes": _input_hashes(directory)}
    result_path = directory / "result.json"
    if result_path.is_file():
        result = json.loads(result_path.read_text())
        if not result.get("scheduler_confirmed"):
            raise RuntimeError(f"Prior DFT attempt was not successful; inspect {result_path}")
        return _verified_result(task, result)
    path = directory / "stage_request.json"
    if path.exists():
        raise RuntimeError(f"DFT was already submitted or interrupted; inspect {directory} before retrying")
    _write_json(path, task)
    code, job_id = 1, None
    try:
        code, job_id = _launch_job(task, path)
        if code:
            raise RuntimeError(f"DFT job/submission exited with code {code}")
        result = json.loads((directory / "worker_result.json").read_text())
        result = _verified_result(task, result)
        if not job_id or str(result.get("slurm_job_id")) != job_id:
            raise ValueError("Worker result does not match the submitted Slurm job ID")
        result.update(scheduler_confirmed=True, slurm_job_id=job_id)
        _write_json(result_path, result)
        return result
    except Exception as exc:
        failure = {**task, "status": "FAILED", "returncode": code if code > 0 else 1,
                   "error": str(exc), "slurm_job_id": job_id, "scheduler_confirmed": False}
        worker = directory / "worker_result.json"
        if worker.is_file():
            try:
                detail = json.loads(worker.read_text())
                failure["worker_error"] = detail.get("error")
                failure["vasp_returncode"] = detail.get("vasp_returncode")
            except (ValueError, OSError):
                pass
        _write_json(result_path, failure)
        raise RuntimeError(f"{exc}. DFT logs and result.json: {directory}") from exc


def read_verified_bandgap(opt_dir: str) -> dict:
    """Read-only validation for downstream tools; never launch or prepare VASP."""
    request = _read_request(opt_dir)
    directory = Path(request["run_dir"]) / "gga_band"
    result = json.loads((directory / "result.json").read_text())
    if result.get("scheduler_confirmed") is not True or not result.get("slurm_job_id"):
        raise RuntimeError("A scheduler-confirmed successful GGA result is required")
    return _verified_result({**request, "stage": "bandgap", "calc_dir": str(directory),
                             "input_hashes": _input_hashes(directory)}, result)


def run_relaxation(opt_dir: str) -> dict:
    request = _read_request(opt_dir)
    directory = Path(request["opt_dir"])
    with _stage_lock(directory):
        prepared = json.loads((directory.parent / "prepared.json").read_text())
        if prepared.get("request_id") != request["request_id"] or prepared.get("input_hashes") != _input_hashes(directory):
            raise ValueError("Optimization inputs do not match the prepared structure")
        return _run_stage(request, directory, "relaxation")


def run_bandgap(opt_dir: str) -> dict:
    request = _read_request(opt_dir)
    opt = Path(request["opt_dir"])
    relaxation_path = opt / "result.json"
    if not relaxation_path.is_file():
        raise RuntimeError("A scheduler-confirmed, converged relaxation is required before bandgap")
    relaxation = json.loads(relaxation_path.read_text())
    if not relaxation.get("scheduler_confirmed"):
        raise RuntimeError("Relaxation did not complete successfully; bandgap is blocked")
    _verified_result({**request, "stage": "relaxation", "calc_dir": str(opt),
                      "input_hashes": _input_hashes(opt)}, relaxation)
    directory = opt.parent / "gga_band"
    directory.mkdir(exist_ok=True)
    with _stage_lock(directory):
        if not (directory / "stage_request.json").exists():
            shutil.copyfile(opt / "CONTCAR", directory / "POSCAR")
            shutil.copyfile(opt / "POTCAR", directory / "POTCAR")
            (directory / "INCAR").write_text(GGA_INCAR)
            with (directory / "prepare.out").open("w") as out, (directory / "prepare.err").open("w") as err:
                subprocess.run([request["vaspkit_exec"]], input="102\n2\n0.032\n", cwd=directory,
                               text=True, stdout=out, stderr=err, check=True)
            _adjust_kpoints_min_mesh(directory / "KPOINTS", 3)
        if _sha256(directory / "POSCAR") != relaxation["contcar_sha256"]:
            raise ValueError("Bandgap POSCAR is not the verified relaxed structure")
        if _sha256(directory / "POTCAR") != _sha256(opt / "POTCAR"):
            raise ValueError("Bandgap POTCAR differs from relaxation POTCAR")
        return _run_stage(request, directory, "bandgap")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--prepare-worker", type=Path)
    group.add_argument("--worker", type=Path)
    args = parser.parse_args()
    if args.prepare_worker:
        raise SystemExit(prepare_worker(args.prepare_worker))
    else:
        raise SystemExit(execute_worker(args.worker))
