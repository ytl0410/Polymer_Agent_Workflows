"""Read a verified GGA result and persist a separate GPR calibration record."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from dft_workflow import _stage_lock, _write_json, read_verified_bandgap
from eg_calibration.inference import bundle_identity, sha256

ROOT = Path(__file__).resolve().parent


def _worker_command() -> list[str]:
    return [os.environ.get("EG_CALIBRATION_PYTHON") or sys.executable,
            "-m", "eg_calibration.inference"]


def _worker_env() -> dict:
    environment = os.environ.copy()
    for key in ("PYTHONPATH", "PYTHONHOME"):
        environment.pop(key, None)
    environment.update(PYTHONNOUSERSITE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                       MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="-1")
    return environment


def _validate_prediction(result: dict, request: dict) -> None:
    if result.get("status") != "SUCCESS" or result.get("returncode") != 0:
        raise ValueError("Calibration worker did not return success")
    for key in ("request_id", "PID", "Smiles", "cache_key", "Eg_DFT_eV"):
        if result.get(key) != request[key]:
            raise ValueError(f"Calibration result does not match its source: {key}")
    for key, value in request["model_identity"].items():
        if result.get(key) != value:
            raise ValueError(f"Calibration result does not match its model: {key}")
    for key in ("Eg_calibrated_eV", "Eg_correction_eV", "Eg_calibrated_std_eV"):
        if isinstance(result.get(key), bool) or not isinstance(result.get(key), (int, float)) or not math.isfinite(result[key]):
            raise ValueError(f"Invalid calibration output: {key}")
    if result["Eg_calibrated_eV"] < 0 or result["Eg_calibrated_std_eV"] < 0:
        raise ValueError("Calibrated Eg and its standard deviation must be nonnegative")
    if not math.isclose(result["Eg_correction_eV"], result["Eg_calibrated_eV"] - request["Eg_DFT_eV"], abs_tol=1e-10):
        raise ValueError("Calibration correction does not match raw and corrected values")


def calibrate_bandgap(opt_dir: str) -> dict:
    opt = Path(opt_dir).expanduser().resolve()
    directory = opt.parent / "gga_band"
    if not directory.is_dir():
        raise RuntimeError("GGA directory is absent; calibration requires a successful DFT bandgap")
    result_path = directory / "calibration.json"
    # Share the DFT stage lock so inputs cannot be regenerated during calibration.
    with _stage_lock(directory):
        context = {"opt_dir": str(opt), "calibration_file": str(result_path)}
        try:
            source = read_verified_bandgap(str(opt))
            raw = float(source["band_gap_eV"])
            if not math.isfinite(raw) or raw < 0:
                raise ValueError("Source DFT band gap must be finite and nonnegative")
            source_path = directory / "result.json"
            source_hash = sha256(source_path)
            model = bundle_identity()
            request = {"request_id": source["request_id"], "PID": source["PID"],
                       "Smiles": source["Smiles"], "Eg_DFT_eV": raw,
                       "source_result": str(source_path), "source_sha256": source_hash,
                       "model_identity": model, "adapter_sha256": sha256(Path(__file__))}
            request["cache_key"] = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
            context.update(request)
            if result_path.is_file():
                try:
                    cached = json.loads(result_path.read_text())
                    _validate_prediction(cached, request)
                except (ValueError, KeyError, TypeError):
                    pass
                else:
                    return cached
            attempts = directory / "calibration_attempts"
            attempts.mkdir(exist_ok=True)
            attempt = Path(tempfile.mkdtemp(prefix="attempt_", dir=attempts))
            context["attempt_dir"] = str(attempt)
            request_path, output = attempt / "request.json", attempt / "prediction.json"
            _write_json(request_path, request)
            command = [*_worker_command(), "--request", str(request_path), "--output", str(output)]
            with (attempt / "stdout.log").open("w") as out, (attempt / "stderr.log").open("w") as err:
                completed = subprocess.run(command, cwd=ROOT, env=_worker_env(), stdout=out, stderr=err,
                                           text=True, check=False, timeout=300)
            if completed.returncode:
                raise RuntimeError(f"Calibration worker exited with code {completed.returncode}; see {attempt / 'stderr.log'}")
            predicted = json.loads(output.read_text())
            _validate_prediction(predicted, request)
            if sha256(source_path) != source_hash or bundle_identity() != model:
                raise ValueError("DFT result or calibration model changed during inference")
            result = {**context, **predicted, "finished_at": datetime.now(timezone.utc).isoformat()}
            _write_json(result_path, result)
            return result
        except Exception as exc:
            failure = {**context, "status": "FAILED", "returncode": 1, "error": str(exc),
                       "finished_at": datetime.now(timezone.utc).isoformat()}
            # Never modify result.json, worker_result.json or any VASP output.
            _write_json(result_path, failure)
            raise RuntimeError(f"{exc}. Calibration failed; original DFT result is unchanged. "
                               f"See {result_path}") from exc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true")
    group.add_argument("--opt-dir")
    args = parser.parse_args()
    if args.check:
        raise SystemExit(subprocess.run([*_worker_command(), "--check"], cwd=ROOT,
                                       env=_worker_env(), timeout=300).returncode)
    print(json.dumps(calibrate_bandgap(args.opt_dir), indent=2, allow_nan=False))
