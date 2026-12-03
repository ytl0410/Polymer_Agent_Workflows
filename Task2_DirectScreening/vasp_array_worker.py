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
    outcar = calc_dir / "OUTCAR"
    oszicar = calc_dir / "OSZICAR"
    contcar = calc_dir / "CONTCAR"
    last_energy = None
    ionic_steps = 0
    converged = None

    if oszicar.is_file():
        for line in oszicar.read_text(errors="ignore").splitlines():
            match = re.search(r"\bF=\s*([-\d.Ee+]+)", line)
            if match:
                ionic_steps += 1
                try:
                    last_energy = float(match.group(1))
                except ValueError:
                    pass

    if outcar.is_file():
        tail = "\n".join(outcar.read_text(errors="ignore").splitlines()[-4000:]).lower()
        if any(marker in tail for marker in (
            "reached required accuracy",
            "stopping structural energy minimisation",
            "ediff is reached",
        )):
            converged = True
        elif any(marker in tail for marker in (
            "fatal error", "zbrent", "internal error"
        )):
            converged = False

    return {
        "last_free_energy_F_eV": last_energy,
        "ionic_steps": ionic_steps or None,
        "converged": converged,
        "CONTCAR_exists": contcar.is_file(),
        "OUTCAR_exists": outcar.is_file(),
        "OSZICAR_exists": oszicar.is_file(),
    }


def _run_vasp(calc_dir: Path, ranks: int, preferred_ncore: int) -> dict:
    required = ("INCAR", "KPOINTS", "POSCAR", "POTCAR")
    missing = [name for name in required if not (calc_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing VASP inputs in {calc_dir}: {', '.join(missing)}"
        )
    if not Path(VASP_EXEC).is_file():
        raise FileNotFoundError(f"VASP executable not found: {VASP_EXEC}")

    _adjust_incar_ncore(calc_dir / "INCAR", ranks, preferred_ncore)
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

    return {
        "opt_dir": str(calc_dir),
        "returncode": completed.returncode,
        "vasp_cmd": command,
        "stdout": str(stdout_path),
        "stderr": str(stderr_path),
        "parsed": _parse_vasp_outputs(calc_dir),
    }


def _run_bandgap(calc_dir: Path, ranks: int) -> dict:
    result = _run_vasp(calc_dir, ranks, preferred_ncore=16)
    result["PID"] = calc_dir.parent.name
    result["band_gap_eV"] = None
    vasprun_xml = calc_dir / "vasprun.xml"
    if result["returncode"] == 0 and vasprun_xml.is_file():
        try:
            from pymatgen.io.vasp.outputs import Vasprun

            vasprun = Vasprun(str(vasprun_xml), parse_eigen=True)
            result["band_gap_eV"] = float(
                vasprun.get_band_structure().get_band_gap()["energy"]
            )
        except Exception as exc:
            result["bandgap_error"] = f"{type(exc).__name__}: {exc}"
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
    _atomic_write_json(result_path, result)
    return 0 if int(result.get("returncode", 1)) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
