from __future__ import annotations

import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Union, Tuple


DEFAULT_INCAR = """\
ALGO       =  Normal
LREAL      =  Auto
PREC       =  Accurate
ENCUT      =  500
EDIFF      =  1.d-6
NELM       =  100
ISMEAR     =  0
SIGMA      =  0.05
EDIFFG     = -1.0E-01
IBRION     =  2
ADDGRID = .TRUE.
ISIF       =  3
NSW        =  1000
LCHARG     = .FALSE.
LWAVE      = .FALSE.
IVDW       =  12
# vdw-DF2
#GGA        =  ML
#LUSE_VDW   = .TRUE.
#Zab_vdW    = -1.8867
#AGGAC      =  0.0000
KPAR        =  1
NCORE       =  8
"""


@dataclass
class VaspInputConfig:
    opt_dir: Optional[Union[str, Path]] = None
    incar_text: str = DEFAULT_INCAR

    # vaspkit (same as your bash)
    vaspkit_cmd: Sequence[str] = ("vaspkit",)
    vaspkit_potcar_input: str = "1\n103\n"
    vaspkit_kpoints_input: str = "102\n1\n0.040\n"
    quiet_vaspkit: bool = True

    # KPOINTS fix: set minimum mesh on line 4
    kmesh_min: int = 3

    overwrite: bool = False


@dataclass
class VaspRunConfig:
    # How to run VASP in the directory
    # Examples:
    #   ("vasp_std",)
    #   ("mpirun", "-np", "16", "vasp_std")
    vasp_cmd: Sequence[str] = ("vasp_std",)

    # Environment variables for run (e.g., OMP_NUM_THREADS)
    env: Optional[Dict[str, str]] = None

    # Output log files (inside opt_dir)
    stdout_name: str = "vasp.out"
    stderr_name: str = "vasp.err"

    # If True, fail if return code != 0
    check: bool = False


def _ensure_cmd_exists(cmd0: str) -> None:
    if shutil.which(cmd0) is None:
        raise FileNotFoundError(
            f"Command not found in PATH: {cmd0}\n"
            f"Tip: run `which {cmd0}`. If using modules, ensure they are loaded in this shell."
        )


def _run(
    cmd: Sequence[str],
    *,
    cwd: Path,
    stdin_text: Optional[str] = None,
    quiet: bool = False,
    check: bool = True,
    env: Optional[Dict[str, str]] = None,
    stdout_path: Optional[Path] = None,
    stderr_path: Optional[Path] = None,
) -> subprocess.CompletedProcess:
    kwargs = {
        "cwd": str(cwd),
        "text": True,
        "check": check,
        "env": env,
    }
    if stdin_text is not None:
        kwargs["input"] = stdin_text

    # Route outputs
    if stdout_path is not None:
        kwargs["stdout"] = open(stdout_path, "w")
    elif quiet:
        kwargs["stdout"] = subprocess.DEVNULL

    if stderr_path is not None:
        kwargs["stderr"] = open(stderr_path, "w")
    elif quiet:
        kwargs["stderr"] = subprocess.DEVNULL

    try:
        return subprocess.run(list(cmd), **kwargs)
    finally:
        for k in ("stdout", "stderr"):
            h = kwargs.get(k)
            if hasattr(h, "close"):
                h.close()


def _write_poscar_from_structure(structure: Any, poscar_path: Path) -> None:
    """
    Accept:
      - str/Path: copy file
      - pymatgen Structure
      - ASE Atoms
    """
    if isinstance(structure, (str, Path)):
        src = Path(structure).expanduser().resolve()
        if not src.exists():
            raise FileNotFoundError(f"Structure file not found: {src}")
        shutil.copyfile(src, poscar_path)
        return

    # pymatgen
    try:
        from pymatgen.io.vasp import Poscar  # type: ignore
        if hasattr(structure, "lattice") and hasattr(structure, "sites"):
            Poscar(structure).write_file(str(poscar_path))
            return
    except Exception:
        pass

    # ASE
    try:
        from ase.io import write  # type: ignore
        if hasattr(structure, "get_positions") and hasattr(structure, "get_chemical_symbols"):
            write(str(poscar_path), structure, format="vasp")
            return
    except Exception:
        pass

    raise TypeError(
        "Unsupported structure type. Provide a path to a .vasp/.POSCAR file, "
        "a pymatgen Structure, or an ASE Atoms object."
    )


def _write_file(path: Path, content: str, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        return
    path.write_text(content)


def _adjust_kpoints_min_mesh(kpoints_path: Path, kmin: int) -> None:
    if not kpoints_path.exists():
        return
    lines = kpoints_path.read_text().splitlines()
    if len(lines) < 4:
        return
    tokens = lines[3].split()
    print("Before adjust:", lines[3])
    new_tokens = []
    for t in tokens:
        if re.fullmatch(r"-?\d+", t):
            v = int(t)
            if v < kmin:
                v = kmin
            new_tokens.append(str(v))
        else:
            new_tokens.append(t)
    lines[3] = " ".join(new_tokens)
    kpoints_path.write_text("\n".join(lines) + "\n")


# ----------------------------
# Tool 1: prepare inputs
# ----------------------------

def prepare_vasp_opt_inputs(structure: Any, cfg: Optional[VaspInputConfig] = None) -> Dict[str, str]:
    """
    Tool: prepare_vasp_opt_inputs(structure) -> opt_dir + file paths

    Creates opt directory, writes POSCAR/INCAR, runs vaspkit to produce POTCAR/KPOINTS,
    and adjusts KPOINTS mesh minimum.

    Returns paths as strings (agent-friendly JSON-able).
    """
    cfg = cfg or VaspInputConfig()

    # Determine opt_dir
    if cfg.opt_dir is not None:
        opt_dir = Path(cfg.opt_dir).expanduser().resolve()
    else:
        if isinstance(structure, (str, Path)):
            src = Path(structure).expanduser().resolve()
            opt_dir = (src.parent / "opt").resolve()
        else:
            opt_dir = (Path.cwd() / "opt").resolve()

    opt_dir.mkdir(parents=True, exist_ok=True)

    poscar = opt_dir / "POSCAR"
    incar = opt_dir / "INCAR"
    potcar = opt_dir / "POTCAR"
    kpoints = opt_dir / "KPOINTS"

    if cfg.overwrite or not poscar.exists():
        _write_poscar_from_structure(structure, poscar)
    _write_file(incar, cfg.incar_text, overwrite=cfg.overwrite)

    # vaspkit to generate POTCAR + KPOINTS
    _ensure_cmd_exists(cfg.vaspkit_cmd[0])
    _run(cfg.vaspkit_cmd, cwd=opt_dir, stdin_text=cfg.vaspkit_potcar_input,
         quiet=cfg.quiet_vaspkit, check=True)
    _run(cfg.vaspkit_cmd, cwd=opt_dir, stdin_text=cfg.vaspkit_kpoints_input,
         quiet=cfg.quiet_vaspkit, check=True)

    _adjust_kpoints_min_mesh(kpoints, cfg.kmesh_min)

    return {
        "opt_dir": str(opt_dir),
        "POSCAR": str(poscar),
        "INCAR": str(incar),
        "POTCAR": str(potcar),
        "KPOINTS": str(kpoints),
    }


# ----------------------------
# Parsing helpers (minimal, robust)
# ----------------------------

def _tail_text(path: Path, n_lines: int = 2000) -> str:
    if not path.exists():
        return ""
    # Efficient tail for moderately sized files; good enough for typical OUTCAR/OSZICAR
    lines = path.read_text(errors="ignore").splitlines()
    return "\n".join(lines[-n_lines:])


def _parse_last_energy_from_oszicar(oszicar: Path) -> Optional[float]:
    """
    Parse last "F=" free energy from OSZICAR lines like:
      1 F= -10.12345 E0= ...
    Returns last F value if found.
    """
    if not oszicar.exists():
        return None
    last_f = None
    for line in oszicar.read_text(errors="ignore").splitlines():
        m = re.search(r"\bF=\s*([-\d\.Ee+]+)", line)
        if m:
            try:
                last_f = float(m.group(1))
            except ValueError:
                pass
    return last_f


def _parse_converged_from_outcar(outcar: Path) -> Optional[bool]:
    """
    Heuristic:
      - If OUTCAR contains "reached required accuracy" => converged True
      - If it contains "EDIFF is reached" or similar => True
      - If it contains "stopping structural energy minimisation" => True
      - If it contains "ZBRENT" fatal or "VERY BAD" etc => False (weak)
    """
    if not outcar.exists():
        return None
    tail = _tail_text(outcar, 4000).lower()

    positive_markers = [
        "reached required accuracy",
        "stopping structural energy minimisation",
        "ediff is reached",
        "accuracy reached",
    ]
    negative_markers = [
        "fatal error",
        "zbrent",
        "very bad",
        "error",
        "internal error",
    ]

    if any(p in tail for p in positive_markers):
        return True
    if any(n in tail for n in negative_markers):
        # Not definitive, but helpful
        return False
    return None


def _parse_nsw_steps_from_oszicar(oszicar: Path) -> Optional[int]:
    """
    Count ionic steps by counting lines starting with an integer step id.
    """
    if not oszicar.exists():
        return None
    n = 0
    for line in oszicar.read_text(errors="ignore").splitlines():
        if re.match(r"^\s*\d+\s+F=", line):
            n += 1
    return n if n > 0 else None


# ----------------------------
# Tool 2: run vasp + parse results
# ----------------------------

def run_vasp_in_dir(opt_dir: Union[str, Path], cfg: Optional[VaspRunConfig] = None) -> Dict[str, Any]:
    """
    Tool: run_vasp_in_dir(opt_dir) -> returncode + parsed results

    Runs VASP inside opt_dir and parses minimal results from OSZICAR/OUTCAR/CONTCAR.

    Returns JSON-able dict.
    """
    cfg = cfg or VaspRunConfig()
    opt_dir = Path(opt_dir).expanduser().resolve()
    if not opt_dir.exists():
        raise FileNotFoundError(f"opt_dir not found: {opt_dir}")

    # Basic input presence checks
    required = ["POSCAR", "INCAR", "POTCAR", "KPOINTS"]
    missing = [f for f in required if not (opt_dir / f).exists()]
    if missing:
        raise FileNotFoundError(f"Missing required VASP input files in {opt_dir}: {missing}")

    # Ensure command exists (first token might be mpirun/mpiexec/vasp_std)
    _ensure_cmd_exists(cfg.vasp_cmd[0])

    env = os.environ.copy()
    if cfg.env:
        env.update(cfg.env)

    stdout_path = opt_dir / cfg.stdout_name
    stderr_path = opt_dir / cfg.stderr_name

    cp = _run(
        cfg.vasp_cmd,
        cwd=opt_dir,
        stdin_text=None,
        quiet=False,
        check=cfg.check,
        env=env,
        stdout_path=stdout_path,
        stderr_path=stderr_path,
    )

    # Parse results
    outcar = opt_dir / "OUTCAR"
    oszicar = opt_dir / "OSZICAR"
    contcar = opt_dir / "CONTCAR"

    last_energy = _parse_last_energy_from_oszicar(oszicar)
    nsw_steps = _parse_nsw_steps_from_oszicar(oszicar)
    converged = _parse_converged_from_outcar(outcar)

    return {
        "opt_dir": str(opt_dir),
        "returncode": cp.returncode,
        "vasp_cmd": list(cfg.vasp_cmd),
        "stdout": str(stdout_path),
        "stderr": str(stderr_path),
        "parsed": {
            "last_free_energy_F_eV": last_energy,
            "ionic_steps": nsw_steps,
            "converged": converged,
            "CONTCAR_exists": contcar.exists(),
            "CONTCAR_path": str(contcar) if contcar.exists() else None,
            "OUTCAR_exists": outcar.exists(),
            "OSZICAR_exists": oszicar.exists(),
        },
    }
