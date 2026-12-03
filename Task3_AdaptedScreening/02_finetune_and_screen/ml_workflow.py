"""Deterministic supplemental-data fine-tuning gate for the screening workflow."""

from ml_runtime import cpu_environment

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import uuid
from importlib.metadata import version, PackageNotFoundError

import numpy as np
import pandas as pd
from rdkit import Chem

ROOT = Path(__file__).resolve().parent
READY = None


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")
    temp.replace(path)


def configuration(root=ROOT):
    config = json.loads((root / "Files/ml_finetune.json").read_text())
    if config["dropout"] != 0.1 or config["learning_rate"] != 1e-4:
        raise ValueError("This workflow requires Dropout=0.1 and constant LR=1e-4")
    for key in ("max_epochs", "patience", "batch_size"):
        if not isinstance(config[key], int) or config[key] < 1:
            raise ValueError(f"Invalid {key}")
    if not 0 < config["validation_fraction"] < 0.5 or config["min_delta"] < 0:
        raise ValueError("Invalid validation or early-stopping configuration")
    return config


def read_supplement(path, prop):
    frame = pd.read_csv(path)
    smiles_col = "Smiles" if "Smiles" in frame else "SMILES"
    target = "Eg_calibrated_eV" if prop == "Eg" else "Tg_MD_C"
    if smiles_col not in frame or target not in frame:
        raise ValueError(f"{path}: requires Smiles/SMILES and {target}; raw Eg and Kelvin are not accepted")
    rows = pd.DataFrame({"Smiles": frame[smiles_col], "label": pd.to_numeric(frame[target], errors="coerce")})
    if "PID" in frame:
        rows["PID"] = frame.PID
    rows["source"] = str(path)
    if rows.empty or not np.isfinite(rows.label).all():
        raise ValueError(f"{path}: empty or nonfinite supplemental labels")
    if (prop == "Eg" and (rows.label < 0).any()) or (prop == "Tg" and (rows.label <= -273.15).any()):
        raise ValueError(f"{path}: invalid {prop} label range")
    rows["canonical_smiles"] = rows.Smiles.map(canonical)
    return rows


def canonical(smiles):
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        raise ValueError(f"Invalid supplemental SMILES: {smiles!r}")
    return Chem.MolToSmiles(mol, canonical=True)


def merge_rows(base, extra):
    frame = pd.concat([base, extra], ignore_index=True)
    # Repeated identities must not overweight the loss. Inconsistent labels need review.
    groups = frame.groupby("canonical_smiles").label
    conflicts = (groups.max() - groups.min()) > 1e-6
    if conflicts.any():
        raise ValueError(f"Conflicting labels for {int(conflicts.sum())} duplicate structures; review input data")
    return frame.drop_duplicates("canonical_smiles", keep="first").reset_index(drop=True)


def valid_dft(frame):
    gap = pd.to_numeric(frame.get("band_gap_eV", pd.Series(index=frame.index, dtype=float)), errors="coerce")
    code = pd.to_numeric(frame.get("returncode", pd.Series(index=frame.index, dtype=float)), errors="coerce")
    converged = frame.get("converged", pd.Series(False, index=frame.index)).astype(str).str.lower().isin(["true", "1", "1.0"])
    return np.isfinite(gap) & gap.ge(0) & code.eq(0) & converged


def calibrate_ledger(csv_path, root=ROOT):
    """Cache the frozen correction per verified raw gap, preserving raw/MD columns."""
    path = Path(csv_path)
    frame = pd.read_csv(path)
    from eg_calibration.inference import bundle_identity
    identity = bundle_identity(root / "eg_calibration")
    valid = valid_dft(frame)
    keys = {}
    for ix in frame.index[valid]:
        payload = [str(frame.at[ix, "Smiles"]), float(frame.at[ix, "band_gap_eV"]), identity]
        keys[ix] = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    if "Eg_calibration_key" not in frame:
        frame["Eg_calibration_key"] = ""
    if "Eg_calibrated_eV" not in frame:
        frame["Eg_calibrated_eV"] = np.nan
    pending = [ix for ix, key in keys.items()
               if frame.at[ix, "Eg_calibration_key"] != key
               or not np.isfinite(pd.to_numeric(frame.at[ix, "Eg_calibrated_eV"], errors="coerce"))]
    if pending:
        python = os.environ.get("EG_CALIBRATION_PYTHON")
        if not python or not Path(python).is_file():
            raise RuntimeError("Set EG_CALIBRATION_PYTHON to the dedicated scikit-learn 1.9.0 environment")
        with tempfile.TemporaryDirectory(prefix="eg_calibrate_", dir=root) as directory:
            request, output = Path(directory) / "request.csv", Path(directory) / "output.csv"
            frame.loc[pending, ["Smiles", "band_gap_eV"]].assign(row_id=pending).to_csv(request, index=False)
            env = os.environ.copy()
            env.pop("PYTHONPATH", None)
            env.pop("PYTHONHOME", None)
            subprocess.run([python, str(root / "calibrate_ledger_worker.py"), str(request), str(output)],
                           cwd=root, env=env, check=True)
            results = pd.read_csv(output, keep_default_na=False)
            if results.row_id.tolist() != pending or not np.isfinite(results.Eg_calibrated_eV).all():
                raise RuntimeError("Calibration returned mismatched or invalid rows")
            for record in results.to_dict("records"):
                ix = record.pop("row_id")
                for key, value in record.items():
                    if key not in frame:
                        frame[key] = "" if isinstance(value, str) else np.nan
                    frame.at[ix, key] = value
                frame.at[ix, "Eg_calibration_key"] = keys[ix]
        # The entire ledger, including every historical MD field, is retained.
        with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            frame.to_csv(handle, index=False)
        temporary.replace(path)
    # Invalid DFT records must not become eligible through stale calibrated fields.
    frame.loc[~valid, "Eg_calibrated_eV"] = np.nan
    return frame


def datasets(root, config, ledger=None):
    tables = {prop: read_supplement(root / config["supplemental"][prop], prop) for prop in ("Eg", "Tg")}
    if ledger is not None and Path(ledger).is_file():
        frame = calibrate_ledger(ledger, root)
        for prop, col, code in (("Eg", "Eg_calibrated_eV", "returncode"), ("Tg", "Tg_MD_C", "MD_returncode")):
            if col not in frame:
                continue
            label = pd.to_numeric(frame[col], errors="coerce")
            rc = pd.to_numeric(frame.get(code, pd.Series(index=frame.index, dtype=float)), errors="coerce")
            valid = np.isfinite(label) & rc.eq(0)
            valid &= label.ge(0) if prop == "Eg" else label.gt(-273.15)
            extra = frame.loc[valid, ["Smiles"]].copy()
            extra["label"] = label.loc[valid]
            extra["source"] = str(ledger)
            extra["canonical_smiles"] = extra.Smiles.map(canonical)
            tables[prop] = merge_rows(tables[prop], extra)
    for prop, rows in tables.items():
        tables[prop] = merge_rows(rows, rows.iloc[0:0])
        if len(tables[prop]) < 5:
            raise ValueError(f"{prop}: fewer than five unique valid supplemental samples")
    return tables


def request_identity(root, config, tables):
    sources = ["ml_workflow.py", "ml_training.py", "ml_runtime.py",
               "calibrate_ledger_worker.py", "eg_calibration/inference.py", "eg_calibration/model_manifest.json",
               "eg_calibration/scripts/featurize_morgan_frequency.py"]
    sources += [f"eg_calibration/assets/{name}" for name in
                ("Corr_Tg.pickle", "Columns_Tg.pickle", "unique_list_Tg.pickle", "manifest.json")]
    identity = dict(config=config, code={name: sha(root / name) for name in sources},
                    runtime=runtime_versions(),
                    cpu_threads=cpu_environment(),
                    baselines={prop: sha(root / f"{prop}_o.h5") for prop in tables},
                    datasets={prop: hashlib.sha256(rows[["canonical_smiles", "label"]].to_csv(index=False).encode()).hexdigest()
                              for prop, rows in tables.items()})
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return key, identity


def runtime_versions():
    versions = {name: version(name) for name in ("numpy", "pandas", "rdkit")}
    for name in ("tensorflow", "tensorflow-cpu", "tensorflow-intel", "tensorflow-macos"):
        try:
            versions["tensorflow"] = version(name)
            versions["tensorflow_distribution"] = name
            return versions
        except PackageNotFoundError:
            continue
    raise RuntimeError("TensorFlow is missing from the agent Python environment")


@contextmanager
def training_lock(root):
    directory = root / "ml_models"
    directory.mkdir(exist_ok=True)
    with (directory / ".training.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another workflow is training models in this project") from exc
        try:
            yield directory
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def verify_active(root, active):
    if set(active["models"]) != {"Eg", "Tg"}:
        raise RuntimeError("Active manifest must contain both Eg and Tg models")
    for info in active["models"].values():
        if sha(root / info["path"]) != info["sha256"]:
            raise RuntimeError("Active model checksum mismatch")
    return active


def ensure_models(root=ROOT, ledger=None):
    """Block prediction until both full-data fits have completed and passed reload checks."""
    global READY
    READY = None
    root = Path(root).resolve()
    ledger = root / "simulation_sum.csv" if ledger is None else Path(ledger)
    cpu_environment()
    config = configuration(root)
    with training_lock(root) as directory:
        tables = datasets(root, config, ledger)
        key, identity = request_identity(root, config, tables)
        pointer = directory / "active.json"
        if pointer.is_file():
            current = json.loads(pointer.read_text())
            if current["request_key"] == key:
                READY = verify_active(root, current)
                return dict(status="MODELS_READY", reused=True, **current)
        run = directory / f"run_{key[:12]}_{uuid.uuid4().hex[:8]}"
        run.mkdir()
        atomic_json(run / "request.json", identity)
        atomic_json(run / "config.json", config)
        models = {}
        for prop, table in tables.items():
            rows_path = run / f"{prop}_rows.csv"
            table.to_csv(rows_path, index=False)
            log = run / f"{prop}.log"
            print(f"[ML] {prop}: {len(table)} rows, CPU, dropout=0.1, LR=1e-4; log={log}", flush=True)
            command = [sys.executable, "-u", str(root / "ml_training.py"), "--property", prop,
                       "--rows", str(rows_path), "--baseline", str(root / f"{prop}_o.h5"),
                       "--output", str(run / prop), "--config", str(run / "config.json")]
            with log.open("w") as handle:
                result = subprocess.run(command, cwd=root, stdout=handle, stderr=subprocess.STDOUT)
            if result.returncode:
                raise RuntimeError(f"{prop} fine-tuning failed (exit {result.returncode}); inspect {log}")
            info = json.loads((run / prop / "training.json").read_text())
            if info["status"] != "COMPLETED" or info["final_fit_samples"] != len(table):
                raise RuntimeError(f"{prop} worker did not complete its full-data fit")
            path = run / prop / f"{prop}.h5"
            models[prop] = dict(path=str(path.relative_to(root)), sha256=sha(path), samples=len(table),
                                selected_epochs=info["selected_epochs"])
        # Publish the pair only after both models succeed. Failed runs never replace it.
        active = dict(request_key=key, models=models, run=str(run.relative_to(root)))
        atomic_json(run / "completed.json", active)
        atomic_json(pointer, active)
        READY = active
        return dict(status="MODELS_READY", reused=False, **active)


def model_path(prop, root=ROOT):
    global READY
    if READY is None:
        ensure_models(root)
    path = Path(root) / READY["models"][prop]["path"]
    if sha(path) != READY["models"][prop]["sha256"]:
        raise RuntimeError("Model changed after activation")
    return path


def preflight(root=ROOT):
    config = configuration(root)
    tables = datasets(root, config)
    _, identity = request_identity(root, config, tables)
    from eg_calibration.scripts.featurize_morgan_frequency import MorganFrequencyFeaturizer
    MorganFrequencyFeaturizer(root / "eg_calibration/assets").validate_assets()
    return dict(status="ML_PREFLIGHT_PASSED", counts={k: len(v) for k, v in tables.items()},
                device="CPU", baselines=identity["baselines"], **config)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--ledger", type=Path)
    args = parser.parse_args()
    result = preflight() if args.check else ensure_models(ledger=args.ledger)
    print(json.dumps(result, indent=2))
