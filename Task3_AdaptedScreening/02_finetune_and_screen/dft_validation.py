"""Fail-closed validation shared by local runners and Slurm array workers."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
import uuid
import warnings

QUALITY_FAILURE = 5
RUN_STATUS = ".dft_run_status.json"
INPUTS = ("INCAR", "POSCAR", "KPOINTS", "POTCAR")
OUTPUTS = ("OUTCAR", "vasprun.xml", "CONTCAR")


def _atomic_json(path, data):
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _input_hashes(directory):
    return {name: _sha256(directory / name) for name in INPUTS}


def _output_signatures(directory):
    result = {}
    for name in OUTPUTS:
        path = directory / name
        stat = path.stat() if path.is_file() else None
        result[name] = [stat.st_size, stat.st_mtime_ns] if stat else None
    return result


def _tail(path, size=2 * 1024 * 1024):
    if not path.is_file():
        return ""
    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size - size))
        return stream.read().decode(errors="replace")


def _load_vasprun(path, eigen=False):
    from pymatgen.io.vasp.outputs import Vasprun

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # pymatgen reads efermi from the DOS block for band-structure extraction.
        return Vasprun(str(path), parse_dos=eigen, parse_eigen=eigen,
                       parse_projected_eigen=False, parse_potcar_file=False,
                       exception_on_bad_xml=True)


def _read_structure(path):
    import numpy as np
    from pymatgen.io.vasp.inputs import Poscar

    poscar = Poscar.from_file(str(path), check_for_potcar=False)
    structure = poscar.structure
    if (not len(structure) or not np.isfinite(structure.lattice.matrix).all()
            or not np.isfinite(structure.frac_coords).all()
            or not math.isfinite(structure.volume) or structure.volume <= 1e-8
            or np.linalg.det(structure.lattice.matrix) <= 1e-8):
        raise ValueError(f"Invalid geometry: {path}")
    if poscar.selective_dynamics is not None and not np.all(poscar.selective_dynamics):
        raise ValueError("Constrained geometry requires a separate convergence policy")
    return structure


def _same_species(first, second):
    return len(first) == len(second) and list(first.species) == list(second.species)


def _same_structure(first, second):
    import numpy as np

    if not _same_species(first, second):
        return False
    delta = np.asarray(first.frac_coords) - np.asarray(second.frac_coords)
    delta -= np.rint(delta)
    return bool(np.allclose(first.lattice.matrix, second.lattice.matrix,
                            rtol=0, atol=2e-5)
                and np.max(np.abs(delta)) <= 2e-5)


def validate_vasp(directory, calculation=None, *, returncode=None, check_receipt=True):
    """Require a complete final step, not an EDIFF marker from an earlier step.

    Legacy runs without receipts still need a normal OUTCAR footer, complete XML,
    final-step convergence and matching valid structures. New runs also bind
    the inputs and outputs to a recorded successful process exit.
    """
    directory = Path(directory)
    result = {"converged": False, "normal_end": False,
              "electronic_converged": False, "ionic_converged": False,
              "valid_contcar": False, "mode": calculation,
              "last_free_energy_F_eV": None, "ionic_steps": None,
              "max_force_eV_A": None, "rejection_reasons": [],
              "CONTCAR_exists": (directory / "CONTCAR").is_file(),
              "OUTCAR_exists": (directory / "OUTCAR").is_file(),
              "OSZICAR_exists": (directory / "OSZICAR").is_file()}
    reasons = result["rejection_reasons"]
    if returncode is not None and returncode != 0:
        reasons.append(f"VASP process exit code {returncode}")
    try:
        text = _tail(directory / "OUTCAR")
        result["normal_end"] = "General timing and accounting" in text
        if not result["normal_end"]:
            reasons.append("OUTCAR has no normal completion footer")
        if re.search(r"fatal error|internal error|VERY BAD NEWS", text, re.I):
            reasons.append("OUTCAR reports a fatal/internal error")
        # Restrict markers to the final electronic step of the final ionic step.
        iterations = list(re.finditer(r"Iteration\s+\d+\(\s*\d+\)", text))
        final_text = text[iterations[-1].start():] if iterations else ""
        v = _load_vasprun(directory / "vasprun.xml")
        nsw = int(v.parameters.get("NSW", 0))
        ibrion = int(v.parameters.get("IBRION", -1))
        mode = "relaxation" if nsw > 0 and ibrion in (1, 2, 3) else "bandgap"
        result["mode"] = mode
        if calculation is not None and mode != calculation:
            reasons.append(f"Expected {calculation}, but XML describes {mode}")
        if mode == "bandgap" and not (nsw == 0 and ibrion == -1):
            reasons.append("Unsupported VASP calculation mode")
        result["electronic_converged"] = bool(
            v.converged_electronic and "ediff is reached" in final_text.lower())
        result["ionic_converged"] = bool(mode == "relaxation" and v.converged_ionic
            and "reached required accuracy - stopping structural energy minimisation"
            in final_text.lower())
        if not result["electronic_converged"]:
            reasons.append("Final electronic step did not demonstrably reach EDIFF")
        if mode == "relaxation" and not result["ionic_converged"]:
            reasons.append("Ionic optimization did not reach its stopping criterion")
        initial = _read_structure(directory / "POSCAR")
        final = _read_structure(directory / "CONTCAR")
        result["valid_contcar"] = True
        if not _same_species(initial, final):
            reasons.append("POSCAR/CONTCAR atom count or species mismatch")
        if not _same_structure(initial, v.initial_structure):
            reasons.append("POSCAR differs from XML initial structure (stale outputs)")
        if not _same_structure(final, v.final_structure):
            reasons.append("CONTCAR differs from XML final structure")
        result["ionic_steps"] = len(v.ionic_steps)
        if not v.ionic_steps:
            reasons.append("XML contains no complete calculation step")
        else:
            energy = float(v.ionic_steps[-1]["e_fr_energy"])
            if not math.isfinite(energy):
                reasons.append("Non-finite final energy")
            else:
                result["last_free_energy_F_eV"] = energy
            if mode == "relaxation":
                import numpy as np

                ediffg = float(v.parameters["EDIFFG"])
                forces = np.asarray(v.ionic_steps[-1]["forces"], dtype=float)
                if forces.shape != (len(final), 3) or not np.isfinite(forces).all():
                    reasons.append("Invalid final forces")
                else:
                    maximum = float(np.linalg.norm(forces, axis=1).max())
                    result["max_force_eV_A"] = maximum
                    if ediffg < 0 and maximum > abs(ediffg) + 1e-6:
                        reasons.append("Final forces exceed abs(EDIFFG)")
                if not math.isfinite(ediffg) or ediffg == 0:
                    reasons.append("EDIFFG does not define a convergence criterion")
        receipt_path = directory / RUN_STATUS
        if check_receipt and receipt_path.is_file():
            receipt = json.loads(receipt_path.read_text())
            if receipt.get("state") != "finished" or receipt.get("vasp_returncode") != 0:
                reasons.append("Latest recorded VASP attempt did not finish successfully")
            if not receipt.get("accepted"):
                reasons.append("Latest VASP attempt failed quality validation")
            if "slurm_state" in receipt and not _scheduler_ok(receipt):
                reasons.append("Slurm did not confirm COMPLETED with exit 0:0")
            if receipt.get("inputs") != _input_hashes(directory):
                reasons.append("VASP inputs changed since the recorded attempt")
            if receipt.get("outputs") != _output_signatures(directory):
                reasons.append("VASP outputs changed since the recorded attempt")
    except Exception as exc:
        reasons.append(f"Validation failed: {type(exc).__name__}: {exc}")
    result["converged"] = not reasons
    return result


def require_relaxed(opt_dir):
    result = validate_vasp(opt_dir, "relaxation")
    if not result["converged"]:
        raise RuntimeError(f"Band-gap blocked for {Path(opt_dir).parent.name}: "
                           + "; ".join(result["rejection_reasons"]))
    return result


def require_bandgap_inputs(calc_dir):
    """Recheck at worker launch, including arrays submitted before this update."""
    calc_dir = Path(calc_dir)
    opt_dir = calc_dir.parent / "opt"
    result = require_relaxed(opt_dir)
    if not _same_structure(_read_structure(opt_dir / "CONTCAR"),
                           _read_structure(calc_dir / "POSCAR")):
        raise RuntimeError("Band-gap POSCAR does not match the validated CONTCAR")
    if _sha256(opt_dir / "POTCAR") != _sha256(calc_dir / "POTCAR"):
        raise RuntimeError("Band-gap POTCAR differs from the relaxation POTCAR")
    return result


def begin_run(directory):
    directory = Path(directory)
    receipt = {"state": "running", "inputs": _input_hashes(directory),
               "previous_outputs": _output_signatures(directory),
               "run_id": uuid.uuid4().hex}
    _atomic_json(directory / RUN_STATUS, receipt)
    return receipt


def finish_run(directory, receipt, returncode, calculation=None):
    directory = Path(directory)
    parsed = validate_vasp(directory, calculation, returncode=returncode, check_receipt=False)
    outputs = _output_signatures(directory)
    for name in OUTPUTS:
        if outputs[name] is None or outputs[name] == receipt["previous_outputs"][name]:
            parsed["rejection_reasons"].append(f"Missing or stale output: {name}")
    if receipt["inputs"] != _input_hashes(directory):
        parsed["rejection_reasons"].append("Inputs changed while VASP was running")
    parsed["converged"] = not parsed["rejection_reasons"]
    receipt.update(state="finished", outputs=outputs, vasp_returncode=returncode,
                   accepted=parsed["converged"], quality=parsed)
    _atomic_json(directory / RUN_STATUS, receipt)
    return parsed


def checked_returncode(returncode, parsed):
    return returncode if returncode != 0 else (0 if parsed["converged"] else QUALITY_FAILURE)


def _scheduler_ok(result):
    state = result.get("slurm_state")
    return bool(state and state.split()[0].rstrip("+") == "COMPLETED"
                and result.get("slurm_exit_code") == "0:0")


def record_array_outcome(directory, result):
    """Persist timeout/cancellation evidence so directory discovery cannot bypass it."""
    directory = Path(directory)
    path = directory / RUN_STATUS
    receipt = json.loads(path.read_text()) if path.is_file() else {}
    receipt.update(slurm_state=result.get("slurm_state"),
                   slurm_exit_code=result.get("slurm_exit_code"),
                   slurm_job_id=result.get("slurm_job_id"))
    if not successful_result(result):
        receipt["accepted"] = False
    _atomic_json(path, receipt)


def read_bandgap(directory):
    v = _load_vasprun(Path(directory) / "vasprun.xml", eigen=True)
    if not v.converged_electronic:
        raise RuntimeError("Band-gap electronic calculation is unconverged")
    if v.efermi is None or not math.isfinite(float(v.efermi)):
        raise ValueError("Missing or nonfinite Fermi energy in band-gap XML")
    gap = float(v.get_band_structure().get_band_gap()["energy"])
    if not math.isfinite(gap) or gap < 0:
        raise ValueError("Band gap is non-finite or negative")
    return gap


def successful_result(result, bandgap=False):
    if result.get("returncode") != 0 or (result.get("parsed") or {}).get("converged") is not True:
        return False
    if "slurm_state" in result and not _scheduler_ok(result):
        return False
    if bandgap:
        try:
            gap = float(result["band_gap_eV"])
            return math.isfinite(gap) and gap >= 0
        except (TypeError, ValueError, KeyError):
            return False
    return True
