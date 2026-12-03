#!/usr/bin/env python3
"""Run one prepared VASP calculation in a standalone Slurm allocation."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import traceback
from dft_validation import (
    QUALITY_FAILURE, begin_run, checked_returncode, finish_run, read_bandgap,
    require_bandgap_inputs, validate_vasp,
)


VASP_EXEC = os.environ["VASP_EXEC"]


def _atomic_write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, default=str)
    os.replace(temporary, path)


def _best_ncore(ranks: int, preferred: int) -> int:
    for candidate in range(min(ranks, preferred), 0, -1):
        if ranks % candidate == 0:
            return candidate
    return 1


def _adjust_incar_ncore(incar_path: Path, ranks: int, preferred: int) -> None:
    ncore = _best_ncore(ranks, preferred)
    lines = incar_path.read_text(errors="ignore").splitlines()
    replacement = f"NCORE      =  {ncore}"
    updated = []
    replaced = False
    for line in lines:
        if re.match(r"^\s*NCORE\s*=", line, flags=re.IGNORECASE):
            updated.append(replacement)
            replaced = True
        else:
            updated.append(line)
    if not replaced:
        updated.append(replacement)
    incar_path.write_text("\n".join(updated) + "\n")


def _parse_vasp_outputs(calc_dir: Path) -> dict:
    return validate_vasp(calc_dir)


def _run_vasp(calc_dir: Path, ranks: int, preferred_ncore: int, calculation="relaxation") -> dict:
    if calculation == "bandgap":
        require_bandgap_inputs(calc_dir)
    required = ("INCAR", "KPOINTS", "POSCAR", "POTCAR")
    missing = [name for name in required if not (calc_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing VASP inputs in {calc_dir}: {', '.join(missing)}"
        )
    if not Path(VASP_EXEC).is_file():
        raise FileNotFoundError(f"VASP executable not found: {VASP_EXEC}")

    _adjust_incar_ncore(calc_dir / "INCAR", ranks, preferred_ncore)
    receipt = begin_run(calc_dir)
    stdout_path = calc_dir / "vasp.out"
    stderr_path = calc_dir / "vasp.err"
    command = [
        "srun", "--exclusive", "--exact", "-n", str(ranks), VASP_EXEC,
    ]
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    with stdout_path.open("w") as stdout, stderr_path.open("w") as stderr:
        completed = subprocess.run(
            command,
            cwd=str(calc_dir),
            env=env,
            stdout=stdout,
            stderr=stderr,
            text=True,
            check=False,
        )

    parsed = finish_run(calc_dir, receipt, completed.returncode, calculation)
    result = {
        "opt_dir": str(calc_dir),
        "returncode": checked_returncode(completed.returncode, parsed),
        "vasp_returncode": completed.returncode,
        "vasp_cmd": command,
        "stdout": str(stdout_path),
        "stderr": str(stderr_path),
        "parsed": parsed,
    }
    if not parsed["converged"]:
        result["error"] = "; ".join(parsed["rejection_reasons"])
    return result


def _run_bandgap(calc_dir: Path, ranks: int) -> dict:
    result = _run_vasp(calc_dir, ranks, preferred_ncore=16, calculation="bandgap")
    result["PID"] = calc_dir.parent.name
    result["band_gap_eV"] = None
    if result["returncode"] == 0:
        try:
            result["band_gap_eV"] = read_bandgap(calc_dir)
        except Exception as exc:
            result["bandgap_error"] = f"{type(exc).__name__}: {exc}"
            result["error"] = result["bandgap_error"]
            result["returncode"] = QUALITY_FAILURE
    return result


def main() -> int:
    if len(sys.argv) != 3:
        raise SystemExit("Usage: vasp_array_worker.py MANIFEST_JSON TASK_INDEX")

    manifest_path = Path(sys.argv[1]).expanduser().resolve()
    task_index = int(sys.argv[2])
    with manifest_path.open(encoding="utf-8") as handle:
        manifest = json.load(handle)

    task = manifest["tasks"][task_index]
    result_path = Path(task["result_path"])
    calc_dir = Path(task["calc_dir"])

    try:
        if task["calculation"] == "relaxation":
            result = _run_vasp(
                calc_dir, task["ranks_per_job"], preferred_ncore=8
            )
            result["PID"] = task["PID"]
        elif task["calculation"] == "bandgap":
            result = _run_bandgap(calc_dir, task["ranks_per_job"])
        else:
            raise ValueError(f"Unknown calculation type: {task['calculation']}")
    except Exception as exc:
        result = {
            "PID": task["PID"],
            "opt_dir": str(calc_dir),
            "returncode": 4,
            "stdout": str(calc_dir / "vasp.out"),
            "stderr": str(calc_dir / "vasp.err"),
            "parsed": None,
            "band_gap_eV": None,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }

    result["slurm_array_job_id"] = os.environ.get("SLURM_ARRAY_JOB_ID")
    result["slurm_array_task_id"] = task_index
    if result.get("returncode") != 0:
        print(f"[DFT REJECTED] {task['PID']}: {result.get('error', 'calculation failed')}", flush=True)
    _atomic_write_json(result_path, result)
    return 0 if int(result.get("returncode", 1)) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
