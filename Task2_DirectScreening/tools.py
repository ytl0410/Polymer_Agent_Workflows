# tools.py
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor, as_completed
import gc
import glob
import hashlib
import json
from joblib import Parallel, delayed
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import os, subprocess
import pandas as pd
from pathlib import Path
import pickle
import psp.ChainBuilder as ChB
from pymatgen.io.vasp.outputs import Vasprun
import re
from rdkit import Chem
from rdkit.Chem import AllChem
import shutil
from sklearn.model_selection import train_test_split
import subprocess
import tensorflow as tf
import tempfile
import time
import uuid
from tensorflow.keras.models import load_model
from typing import Any, Dict, Optional, Tuple, Union, List  
from vasp_tools import prepare_vasp_opt_inputs, VaspInputConfig, run_vasp_in_dir, VaspRunConfig 

TOOLS_DIR = Path(__file__).resolve().parent
PREDICTION_LIBRARY_CSV = TOOLS_DIR / "polyinfo.csv"
LATEST_PREDICTION_STATE = TOOLS_DIR / ".latest_prediction.json"
EXTERNAL_TG_COLUMN = "Tg_MD_C"
DFT_RANKS_PER_JOB = 32
MD_RANKS_PER_JOB = 48
DFT_LEDGER_COLUMNS = [
    "PID",
    "band_gap_eV",
    "Smiles",
    "Tg_Prediction_ML",
    EXTERNAL_TG_COLUMN,
    "returncode",
    "converged",
    "ionic_steps",
    "last_free_energy_F_eV",
    "gga_band_dir",
    "MD_returncode",
    "MD_run_dir",
    "MD_stdout",
    "MD_stderr",
]

def _normalize_external_tg_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Keep Kelvin values inside the MD worker; CSV-facing Tg is Celsius only."""
    df = df.copy()
    if EXTERNAL_TG_COLUMN not in df.columns:
        df[EXTERNAL_TG_COLUMN] = None

    # Migrate legacy V1 files once. Their Tg_MD column was Kelvin.
    if "Tg_MD" in df.columns:
        legacy_kelvin = pd.to_numeric(df["Tg_MD"], errors="coerce")
        current_celsius = pd.to_numeric(df[EXTERNAL_TG_COLUMN], errors="coerce")
        fill_from_legacy = current_celsius.isna() & legacy_kelvin.notna()
        df.loc[fill_from_legacy, EXTERNAL_TG_COLUMN] = (
            legacy_kelvin.loc[fill_from_legacy] - 273.15
        )
        df = df.drop(columns=["Tg_MD"])
    return df

def _ensure_dft_ledger_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = _normalize_external_tg_columns(df)
    for col in DFT_LEDGER_COLUMNS:
        if col not in df.columns:
            df[col] = None
    return df

def _write_dft_ledger(df: pd.DataFrame, csv_path: str) -> None:
    df = _ensure_dft_ledger_columns(df)
    if "PID" in df.columns:
        df["PID"] = df["PID"].astype(str)
        # Existing PID values are authoritative. New DFT output must never erase
        # a completed MD result merely because it lacks MD columns.
        df = df.drop_duplicates(subset=["PID"], keep="first")
    ordered_cols = DFT_LEDGER_COLUMNS + [
        col for col in df.columns if col not in DFT_LEDGER_COLUMNS
    ]
    df.to_csv(csv_path, columns=ordered_cols, index=False)

def _read_dft_ledger(csv_path: str) -> pd.DataFrame:
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
    else:
        df = pd.DataFrame(columns=DFT_LEDGER_COLUMNS)
    df = _ensure_dft_ledger_columns(df)
    if "PID" in df.columns:
        df["PID"] = df["PID"].astype(str)
    return df

def _md_value_missing(value: Any) -> bool:
    if pd.isna(value):
        return True
    return str(value).strip().lower() in {"", "wrong", "failed", "nan", "none", "null"}

def _append_new_dft_records(
    existing: pd.DataFrame, incoming: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Append only PIDs that have never entered the DFT/MD ledger."""
    if incoming.empty:
        return existing, incoming, []

    incoming = incoming.copy()
    incoming["PID"] = incoming["PID"].astype(str)
    known_pids = set(existing["PID"].astype(str)) if "PID" in existing.columns else set()
    skipped = sorted(set(incoming.loc[incoming["PID"].isin(known_pids), "PID"]))
    new_records = incoming.loc[~incoming["PID"].isin(known_pids)]
    new_records = new_records.drop_duplicates(subset=["PID"], keep="first")
    return pd.concat([existing, new_records], ignore_index=True), new_records, skipped

def _update_dft_ledger_with_md_results(
    results: List[Dict[str, Any]],
    dft_csv_path: str = str(TOOLS_DIR / "simulation_sum.csv"),
) -> None:
    ledger = _read_dft_ledger(dft_csv_path)

    for result in results:
        pid = str(result.get("PID", "")).strip()
        if not pid:
            continue

        matched = ledger["PID"] == pid
        if not matched.any():
            ledger = pd.concat(
                [ledger, pd.DataFrame([{"PID": pid, "Smiles": result.get("Smiles")}])],
                ignore_index=True,
            )
            matched = ledger["PID"] == pid

        tg_md_c = result.get(EXTERNAL_TG_COLUMN)
        md_failed = result.get("returncode") != 0 or _md_value_missing(tg_md_c)
        if md_failed:
            tg_md_c = "wrong"

        if _md_value_missing(ledger.loc[matched, "Smiles"].iloc[-1]):
            ledger.loc[matched, "Smiles"] = result.get("Smiles")
        ledger.loc[matched, EXTERNAL_TG_COLUMN] = tg_md_c
        ledger.loc[matched, "MD_returncode"] = result.get("returncode")
        ledger.loc[matched, "MD_run_dir"] = result.get("run_dir")
        ledger.loc[matched, "MD_stdout"] = result.get("stdout")
        ledger.loc[matched, "MD_stderr"] = result.get("stderr")

    _write_dft_ledger(ledger, dft_csv_path)

def smiles_to_row(smiles, vec_len, allowed_keys, key2idx, radius=3):
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return [0] * vec_len
    fp = AllChem.GetMorganFingerprint(m, radius=radius)
    nz = fp.GetNonzeroElements()
    row = [0] * vec_len
    for k, v in nz.items():
        if k in allowed_keys:
            row[key2idx[k]] = v
    return row

def _build_tg_features(smiles_values) -> pd.DataFrame:
    """Build the exact feature matrix expected by the Tg neural network."""
    with open(TOOLS_DIR / "Corr_Tg.pickle", "rb") as handle:
        corr_df = pickle.load(handle)
    with open(TOOLS_DIR / "unique_list_Tg.pickle", "rb") as handle:
        unique_list = pickle.load(handle)
    with open(TOOLS_DIR / "Columns_Tg.pickle", "rb") as handle:
        columns = pickle.load(handle)

    key2idx = dict(zip(corr_df[0].values.tolist(), corr_df["index"].values.tolist()))
    allowed_keys = set(key2idx)
    vec_len = len(unique_list)
    n_jobs = max(1, int(os.getenv("PREDICT_N_JOBS", "4")))
    backend = os.getenv("PREDICT_PARALLEL_BACKEND", "threading")
    rows = Parallel(n_jobs=n_jobs, backend=backend, batch_size=256)(
        delayed(smiles_to_row)(smiles, vec_len, allowed_keys, key2idx)
        for smiles in list(smiles_values)
    )
    return pd.DataFrame(rows, columns=range(vec_len))[list(columns)]

def calculator(a: float, b: float, operator: str) -> str:
    if operator == "+":
        return str(a + b)
    elif operator == "-":
        return str(a - b)
    elif operator == "*":
        return str(a * b)
    elif operator == "/":
        if b == 0:
            return "Error: Division by zero"
        return str(a / b)
    else:
        return "Error: Invalid operator"

def plot_points(a: float, b: float) -> str:

    plt.figure()
    plt.scatter(a, b)
    plt.xlabel("x")
    plt.ylabel("y")
    plt.grid(True)
    plt.savefig("points.png")
    plt.close()

    return "Saved plot to points.png"

def screen_dft_results(
    eg_min: Optional[float] = None,
    eg_max: Optional[float] = None,
    *,
    dft_csv_path: str = str(TOOLS_DIR / "simulation_sum.csv"),
    output_csv_path: str = str(TOOLS_DIR / "md_candidates.csv"),
) -> dict:
    """
    Select candidates whose DFT band gap satisfies the requested bounds and
    whose Tg MD result is still missing.

    The output CSV contains PID, Smiles, Bandgap_DFT, and Tg_Prediction_ML (C)
    for use by Tg MD simulation and downstream reporting.
    """

    if not os.path.exists(dft_csv_path):
        raise FileNotFoundError(f"simulation_sum.csv not found at {dft_csv_path}")

    df = pd.read_csv(dft_csv_path)

    required_cols = ["PID", "Smiles", "band_gap_eV", "Tg_Prediction_ML"]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Missing required column '{col}' in simulation_sum.csv")

    df["band_gap_eV"] = pd.to_numeric(df["band_gap_eV"], errors="coerce")
    df["Tg_Prediction_ML"] = pd.to_numeric(df["Tg_Prediction_ML"], errors="coerce")
    df = df.dropna(subset=["PID", "Smiles", "band_gap_eV", "Tg_Prediction_ML"])

    if eg_min is not None:
        df = df[df["band_gap_eV"] >= float(eg_min)]
    if eg_max is not None:
        df = df[df["band_gap_eV"] <= float(eg_max)]

    if EXTERNAL_TG_COLUMN in df.columns:
        df = df[df[EXTERNAL_TG_COLUMN].apply(_md_value_missing)]

    df = df.sort_values(by="band_gap_eV", ascending=False)
    md_candidates = df[["PID", "Smiles", "band_gap_eV", "Tg_Prediction_ML"]].drop_duplicates(
        subset=["PID"], keep="last"
    ).rename(columns={"band_gap_eV": "Bandgap_DFT"})

    output_path = Path(output_csv_path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    md_candidates.to_csv(output_path, index=False)

    dft_summary_lines = []
    for _, row in md_candidates.iterrows():
        dft_summary_lines.append(
            f"PID: {row['PID']}, Smiles: {row['Smiles']}, "
            f"Bandgap_DFT: {row['Bandgap_DFT']:.2f} eV, "
            f"Tg_Prediction_ML: {row['Tg_Prediction_ML']:.2f} C"
        )

    return {
        "md_input_csv": str(output_path),
        "num_candidates": len(md_candidates),
        "dft_summary": "\n".join(dft_summary_lines),
    }

def screen_md_results(
    tg_min: Optional[float] = None,
    tg_max: Optional[float] = None,
    eg_min: Optional[float] = None,
    eg_max: Optional[float] = None,
    top_k: int = 5,
    *,
    dft_csv_path: str = "simulation_sum.csv",
) -> dict:
    """
    Filter candidates by MD Tg and DFT band gap, then return an authoritative
    candidate count for downstream review.

    Reviewer must only check ``count_requirement_met``. Property filtering is
    completed entirely in this function.
    """

    if not os.path.exists(dft_csv_path):
        return {
            "filtering_completed": False,
            "count_requirement_met": False,
            "error": f"simulation_sum.csv not found at {dft_csv_path}",
        }

    df = pd.read_csv(dft_csv_path)

    required_cols = ["PID", "band_gap_eV", EXTERNAL_TG_COLUMN]
    for col in required_cols:
        if col not in df.columns:
            return {
                "filtering_completed": False,
                "count_requirement_met": False,
                "error": f"Missing required column '{col}' in simulation_sum.csv",
            }

    df["band_gap_eV"] = pd.to_numeric(df["band_gap_eV"], errors="coerce")
    df[EXTERNAL_TG_COLUMN] = pd.to_numeric(df[EXTERNAL_TG_COLUMN], errors="coerce")
    df = df.dropna(subset=["band_gap_eV", EXTERNAL_TG_COLUMN])

    if tg_min is not None:
        df = df[df[EXTERNAL_TG_COLUMN] >= float(tg_min)]
    if tg_max is not None:
        df = df[df[EXTERNAL_TG_COLUMN] <= float(tg_max)]

    if eg_min is not None:
        df = df[df["band_gap_eV"] >= float(eg_min)]
    if eg_max is not None:
        df = df[df["band_gap_eV"] <= float(eg_max)]

    df = (
        df.sort_values(by="band_gap_eV", ascending=False)
        .drop_duplicates(subset=["PID"], keep="first")
    )

    requested_count = int(top_k) if isinstance(top_k, int) and top_k > 0 else 0
    matching_count = len(df)
    selected = df.head(requested_count) if requested_count else df
    candidates = []
    for _, row in selected.iterrows():
        candidate = {
            "PID": str(row["PID"]),
            "band_gap_eV": round(float(row["band_gap_eV"]), 3),
            "Tg_MD_C": round(float(row[EXTERNAL_TG_COLUMN]), 1),
        }
        candidates.append(candidate)

    return {
        "filtering_completed": True,
        "count_requirement_met": (
            matching_count >= requested_count if requested_count else matching_count > 0
        ),
        "requested_candidate_count": requested_count,
        "matching_candidate_count": matching_count,
        "returned_candidate_count": len(candidates),
        "applied_filters": {
            "tg_min_C": tg_min,
            "tg_max_C": tg_max,
            "eg_min": eg_min,
            "eg_max": eg_max,
        },
        "candidates": candidates,
    }


def _prepare_prediction(csv_dir: str) -> tuple[pd.DataFrame, str]:
    csv_path = Path(csv_dir).expanduser().resolve()
    if not csv_path.is_file():
        raise FileNotFoundError(f"Prediction input CSV not found: {csv_path}")

    base_dir = csv_path.parent
    existing = []
    for name in os.listdir(str(base_dir)):
        m = re.match(r"iteration_(\d+)$", name)
        if m and os.path.isdir(os.path.join(str(base_dir), name)):
            existing.append(int(m.group(1)))
    if len(existing) == 0:
        new_iter = 1
    else:
        new_iter = max(existing) + 1
    iter_dir = os.path.join(str(base_dir), f"iteration_{new_iter}")
    os.makedirs(iter_dir, exist_ok=True)
    csv_name = csv_path.name
    copied_csv = os.path.join(iter_dir, csv_name)
    shutil.copy(str(csv_path), copied_csv)
    df = pd.read_csv(csv_path)
    if "Smiles" not in df.columns:
        raise ValueError("CSV must contain a 'Smiles' column.")
    max_rows = int(os.getenv("PREDICT_MAX_ROWS", "0"))
    if max_rows > 0:
        df = df.head(max_rows).copy()
    return df, iter_dir


def _predict_eg(df: pd.DataFrame) -> None:
    model_eg = load_model(str(TOOLS_DIR / "Eg.h5"), compile=False)
    fn = df.Smiles.apply(Chem.MolFromSmiles).apply(lambda m: AllChem.GetMorganFingerprintAsBitVect(m, radius=3, nBits=1024))
    X_fingerprint = np.array(fn.tolist())
    batch_size = max(1, int(os.getenv("PREDICT_BATCH_SIZE", "1024")))
    prediction = model_eg.predict(X_fingerprint, batch_size=batch_size, verbose=0)
    df["Eg_Prediction_ML"] = prediction.mean(axis=1)
    del model_eg
    tf.keras.backend.clear_session()
    gc.collect()


def _predict_tg(df: pd.DataFrame) -> None:
    model_tg = load_model(str(TOOLS_DIR / "Tg.h5"), compile=False)
    batch_size = max(1, int(os.getenv("PREDICT_BATCH_SIZE", "1024")))
    X_MD = _build_tg_features(df["Smiles"])
    prediction = model_tg.predict(X_MD, batch_size=batch_size, verbose=0)
    df["Tg_Prediction_ML"] = prediction.mean(axis=1)
    del model_tg
    tf.keras.backend.clear_session()
    gc.collect()


def _save_prediction(df: pd.DataFrame, iter_dir: str) -> dict:
    pre_dir = os.path.join(iter_dir, "pred.csv")
    df.to_csv(pre_dir, index=False)
    prediction_path = Path(pre_dir).resolve()
    try:
        stored_path = str(prediction_path.relative_to(TOOLS_DIR.resolve()))
    except ValueError:
        stored_path = str(prediction_path)
    state_tmp = LATEST_PREDICTION_STATE.with_suffix(".json.tmp")
    state_tmp.write_text(
        json.dumps({"pre_dir": stored_path}, indent=2),
        encoding="utf-8",
    )
    os.replace(state_tmp, LATEST_PREDICTION_STATE)
    return {"pre_dir": pre_dir}


def _latest_prediction_csv() -> Path:
    """Return the most recent successfully written prediction artifact."""
    if LATEST_PREDICTION_STATE.is_file():
        try:
            state = json.loads(
                LATEST_PREDICTION_STATE.read_text(encoding="utf-8")
            )
            recorded = Path(str(state["pre_dir"])).expanduser()
            if not recorded.is_absolute():
                recorded = TOOLS_DIR / recorded
            recorded = recorded.resolve()
            if recorded.is_file() and recorded.name == "pred.csv":
                return recorded
        except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError):
            pass

    candidates: list[tuple[int, Path]] = []
    for path in TOOLS_DIR.glob("iteration_*/pred.csv"):
        match = re.fullmatch(r"iteration_(\d+)", path.parent.name)
        if match and path.is_file():
            candidates.append((int(match.group(1)), path.resolve()))
    if not candidates:
        raise FileNotFoundError(
            f"No successful prediction artifact was found under {TOOLS_DIR}/iteration_*"
        )
    return max(candidates, key=lambda item: item[0])[1]


def _resolve_prediction_handoff(pre_dir: str, consumer: str) -> Path:
    """Make the predictor's latest output authoritative across LLM handoffs."""
    requested = Path(pre_dir).expanduser()
    if not requested.is_absolute():
        requested = (TOOLS_DIR / requested).resolve()
    else:
        requested = requested.resolve()
    authoritative = _latest_prediction_csv()
    if requested != authoritative:
        print(
            f"[WARN] {consumer} received non-current pre_dir={requested}; "
            f"using predictor output {authoritative}"
        )
    return authoritative


def predict_Eg_FNN(csv_dir: str) -> dict:
    """Predict only band gap (Eg) for a polymer candidate CSV."""
    df, iter_dir = _prepare_prediction(csv_dir)
    _predict_eg(df)
    return _save_prediction(df, iter_dir)


def predict_Tg_FNN(csv_dir: str) -> dict:
    """Predict only glass-transition temperature (Tg) for a candidate CSV."""
    df, iter_dir = _prepare_prediction(csv_dir)
    _predict_tg(df)
    return _save_prediction(df, iter_dir)


def predict_FNN(csv_dir: str) -> dict:
    """Predict both properties from the canonical full candidate library.

    The agent conversation also contains intermediate screened/MD CSV paths. Those
    must never become the input for a new prediction iteration after retraining.
    ``csv_dir`` remains in the tool schema for compatibility, but is intentionally
    ignored in favor of the project-level ``polyinfo.csv`` library.
    """
    if not PREDICTION_LIBRARY_CSV.is_file():
        raise FileNotFoundError(
            f"Canonical prediction library not found: {PREDICTION_LIBRARY_CSV}"
        )

    requested_csv = str(Path(csv_dir).expanduser())
    canonical_csv = str(PREDICTION_LIBRARY_CSV)
    df, iter_dir = _prepare_prediction(canonical_csv)
    _predict_eg(df)
    _predict_tg(df)
    result = _save_prediction(df, iter_dir)
    result["input_csv"] = canonical_csv
    if Path(requested_csv).name != PREDICTION_LIBRARY_CSV.name:
        result["ignored_csv_dir"] = requested_csv
    return result

def screen_candidate(
    pre_dir: str,
    tg_min: Optional[float] = None,
    tg_max: Optional[float] = None,
    eg_min: Optional[float] = None,
    eg_max: Optional[float] = None,
    top_k: int = 10,
    *,
    tg_pred_col: str = "Tg_Prediction_ML",
    eg_pred_col: str = "Eg_Prediction_ML",
) -> dict:
    """
    Deterministically screen candidates in `pre_dir` using numeric bounds.

    Inputs
    ------
    pre_dir : str
        Path to the prediction CSV.
    tg_min, tg_max : float | None
        Lower/upper bound for Tg. If None, that bound is not applied.
    eg_min, eg_max : float | None
        Lower/upper bound for Eg prediction (from `eg_pred_col`). If None, that bound is not applied.
    top_k : int
        Number of candidates to keep after filtering. If <=0, keep all matched candidates.

    CSV Requirements
    ---------------
    - Must contain `eg_pred_col` only if an Eg bound is applied.
    - Must contain `tg_pred_col` only if a Tg bound is applied.

    Output
    ------
    Returns a single string: the path to the screened CSV file.
    The screened CSV contains only the filtered candidates, sorted by the
    requested property (Eg first when both properties are requested).

    Notes
    -----
    - This tool does NOT parse natural language. Parsing is the agent's job.
    - This tool does NOT run ML inference; it only filters an existing prediction file.
    """

    pre_dir = str(_resolve_prediction_handoff(pre_dir, "screen_candidate"))

    if top_k is None:
        top_k = 10

    df = pd.read_csv(pre_dir)
    dft_csv_path = str(TOOLS_DIR / "simulation_sum.csv")
    if os.path.exists(dft_csv_path):
        dft_df = pd.read_csv(dft_csv_path)

        if "PID" not in df.columns:
            raise ValueError(f"'PID' column not found in {pre_dir}")
        if "PID" not in dft_df.columns:
            raise ValueError(f"'PID' column not found in {dft_csv_path}")

        before = len(df)

        df = df[~df["PID"].isin(dft_df["PID"])]

        after = len(df)
        print(f"[INFO] Removed {before - after} candidates already in DFT results")

    else:
        print(f"[INFO] No existing DFT file found at {dft_csv_path}, skipping exclusion")


    need_eg = (eg_min is not None) or (eg_max is not None)
    need_tg = (tg_min is not None) or (tg_max is not None)
    if not need_eg and not need_tg:
        raise ValueError("At least one Eg or Tg screening bound must be provided.")
    if need_eg:
        if eg_pred_col not in df.columns:
            raise ValueError(f"Missing required Eg column '{eg_pred_col}' in {pre_dir}")
        df[eg_pred_col] = pd.to_numeric(df[eg_pred_col], errors="coerce")
    if need_tg:
        if tg_pred_col not in df.columns:
            raise ValueError(f"Missing required Tg column '{tg_pred_col}' in {pre_dir}")
        df[tg_pred_col] = pd.to_numeric(df[tg_pred_col], errors="coerce")
    # Drop rows with missing values needed for filtering
    subset_cols = ([eg_pred_col] if need_eg else []) + ([tg_pred_col] if need_tg else [])
    df = df.dropna(subset=subset_cols)

    # Apply Tg bounds
    if tg_min is not None:
        df = df[df[tg_pred_col] >= float(tg_min)]
    if tg_max is not None:
        df = df[df[tg_pred_col] <= float(tg_max)]

    # Apply Eg bounds
    if eg_min is not None:
        df = df[df[eg_pred_col] >= float(eg_min)]
    if eg_max is not None:
        df = df[df[eg_pred_col] <= float(eg_max)]

    # For one-property requests, rank using the property that was requested.
    sort_col = eg_pred_col if need_eg else tg_pred_col
    df = df.sort_values(by=sort_col, ascending=False)

    # Top-k
    if isinstance(top_k, int) and top_k > 0:
        df = df.head(top_k)

    # Output file path
    root, ext = os.path.splitext(pre_dir)
    out_path = f"{root}_screened{ext}"

    df.to_csv(out_path, index=False)

    return {"out_path": out_path}

def simulate_bandgap_DFT_script(csv_dir: str) -> dict:
    """
    Tool: simulate_bandgap_DFT_script(csv_dir) -> {"opt_dirs": [...], "chains_dir": "..."}
    - Read screened CSV (or any candidate CSV) containing PID + Smiles
    - Build chain structures into a chains directory
    - For each generated structure, prepare VASP optimization inputs (POSCAR/INCAR/POTCAR/KPOINTS)
    """

    csv_path = Path(csv_dir).expanduser().resolve()
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    df_smiles = pd.read_csv(csv_path)
    if "PID" not in df_smiles.columns or "Smiles" not in df_smiles.columns:
        raise ValueError("CSV must contain columns: 'PID' and 'Smiles'")

    # Put chains under the same folder as the CSV (e.g., iteration_k/chains)
    base_dir = csv_path.parent
    chains_dir = (base_dir / "chains").resolve()
    chains_dir.mkdir(parents=True, exist_ok=True)

    # PSP uses a fixed relative work_dir internally. Run each invocation from a
    # unique temporary directory so concurrent Agent jobs cannot share it.
    psp_temp_dir = Path(tempfile.mkdtemp(prefix=".psp_work_", dir=base_dir))
    original_cwd = Path.cwd()
    try:
        os.chdir(psp_temp_dir)
        chain_builder = ChB.Builder(
            Dataframe=df_smiles,
            ID_col="PID",
            SMILES_col="Smiles",
            NumConf=1,
            Length=["n", 5],
            Steps=100,
            Substeps=20,
            Method="SA",
            NCores=1,
            OutDir=str(chains_dir),
            Tol_ChainCorr=50,
            Inter_Chain_Dis=12,
        )
        chain_builder.BuildChain()
    finally:
        os.chdir(original_cwd)
        shutil.rmtree(psp_temp_dir, ignore_errors=True)

    # --- Determine generated .vasp paths ---
    # Robust approach: search for *.vasp under chains_dir
    # (Because different versions of ChainBuilder return different result schemas.)
    vasp_files = sorted(chains_dir.rglob("*.vasp"))
    if len(vasp_files) == 0:
        raise RuntimeError(f"No .vasp structures found under {chains_dir}. "
                           "Check ChainBuilder output or OutDir setting.")

    # --- Prepare VASP opt inputs for each structure ---
    opt_dirs: List[str] = []
    for vasp_path in vasp_files:
        # Put opt folder next to each structure, e.g., chains/<PID>/opt/
        res_inputs = prepare_vasp_opt_inputs(
            str(vasp_path),
            VaspInputConfig(
                overwrite=False,
                vaspkit_cmd=(
                    os.environ["VASPKIT_EXEC"],
                ),
            ),
        )
        opt_dirs.append(res_inputs["opt_dir"])

    # Deduplicate (in case multiple hits)
    opt_dirs = sorted(list(dict.fromkeys(opt_dirs)))

    return {
        "chains_dir": str(chains_dir),
    }


def _find_all_opt_dirs(chains_dir: Path) -> List[Path]:
    """Find all PI*/opt directories that contain required VASP input files."""
    required = {"INCAR", "KPOINTS", "SYMMETRY", "POTCAR", "POSCAR"}
    opt_dirs = []

    for pi_dir in sorted(chains_dir.glob("PI*")):
        opt_dir = pi_dir / "opt"
        if not opt_dir.is_dir():
            continue

        existing = {p.name for p in opt_dir.iterdir() if p.is_file()}
        if required.issubset(existing):
            opt_dirs.append(opt_dir)

    return opt_dirs

def _parse_simple_vasp_result(opt_dir: Path) -> Dict[str, Any]:
    """Minimal post-run parsing."""
    outcar = opt_dir / "OUTCAR"
    oszicar = opt_dir / "OSZICAR"
    contcar = opt_dir / "CONTCAR"

    last_energy = None
    ionic_steps = 0
    converged = None

    if oszicar.exists():
        for line in oszicar.read_text(errors="ignore").splitlines():
            if " F=" in line:
                ionic_steps += 1
                import re
                m = re.search(r"\bF=\s*([-\d\.Ee+]+)", line)
                if m:
                    try:
                        last_energy = float(m.group(1))
                    except ValueError:
                        pass

    if outcar.exists():
        tail = "\n".join(outcar.read_text(errors="ignore").splitlines()[-4000:]).lower()
        if (
            "reached required accuracy" in tail
            or "stopping structural energy minimisation" in tail
            or "ediff is reached" in tail
        ):
            converged = True
        elif "fatal error" in tail or "zbrent" in tail or "internal error" in tail:
            converged = False

    return {
        "last_free_energy_F_eV": last_energy,
        "ionic_steps": ionic_steps if ionic_steps > 0 else None,
        "converged": converged,
        "CONTCAR_exists": contcar.exists(),
        "OUTCAR_exists": outcar.exists(),
        "OSZICAR_exists": oszicar.exists(),
    }

def _run_one_vasp(
    opt_dir: Path,
    ranks_per_job: int,
    solver_path: str,
    use_srun: bool = True,
) -> Dict[str, Any]:
    """Run one VASP job inside one opt directory."""
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"

    stdout_path = opt_dir / "vasp.out"
    stderr_path = opt_dir / "vasp.err"
    _adjust_incar_ncore(opt_dir / "INCAR", ranks_per_job, preferred_ncore=8)

    if use_srun:
        cmd = [
            "srun",
            "--exclusive",
            "--exact",
            "-n", str(ranks_per_job),
            solver_path,
        ]
    else:
        cmd = [
            "mpirun",
            "-np", str(ranks_per_job),
            solver_path,
        ]

    with open(stdout_path, "w") as fout, open(stderr_path, "w") as ferr:
        cp = subprocess.run(
            cmd,
            cwd=str(opt_dir),
            env=env,
            stdout=fout,
            stderr=ferr,
            text=True,
            check=False,
        )

    parsed = _parse_simple_vasp_result(opt_dir)

    return {
        "opt_dir": str(opt_dir),
        "returncode": cp.returncode,
        "stdout": str(stdout_path),
        "stderr": str(stderr_path),
        "parsed": parsed,
    }


def _should_use_slurm_dft_array() -> bool:
    """Use independent VASP child jobs inside Slurm, with a local test override."""
    mode = os.environ.get("DFT_EXECUTION_MODE", "auto").strip().lower()
    if mode not in {"auto", "array", "local"}:
        raise ValueError("DFT_EXECUTION_MODE must be one of: auto, array, local")
    if mode == "local":
        return False
    if shutil.which("sbatch") is None:
        if mode == "array":
            raise RuntimeError("DFT_EXECUTION_MODE=array but sbatch is unavailable")
        return False
    return mode == "array" or bool(os.environ.get("SLURM_JOB_ID"))


def _run_vasp_as_slurm_array(
    calc_dirs: List[Path],
    calculation: str,
) -> tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Submit one fixed-size, independent VASP allocation per calculation."""
    if calculation not in {"relaxation", "bandgap"}:
        raise ValueError(f"Unsupported VASP calculation type: {calculation}")

    array_root = TOOLS_DIR / "batch_DFT_runs" / "_slurm_arrays"
    array_dir = array_root / f"{calculation}_{uuid.uuid4().hex[:12]}"
    array_dir.mkdir(parents=True, exist_ok=False)

    manifest_tasks = []
    for task_index, calc_dir in enumerate(calc_dirs):
        calc_dir = calc_dir.expanduser().resolve()
        manifest_tasks.append({
            "task_index": task_index,
            "PID": calc_dir.parent.name,
            "calculation": calculation,
            "calc_dir": str(calc_dir),
            "ranks_per_job": DFT_RANKS_PER_JOB,
            "result_path": str(array_dir / f"result_{task_index:05d}.json"),
        })

    manifest_path = array_dir / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(
            {"workflow_dir": str(TOOLS_DIR), "tasks": manifest_tasks},
            handle,
            indent=2,
        )

    worker_script = TOOLS_DIR / "Files" / "vasp_array.sbatch"
    if not worker_script.is_file():
        raise FileNotFoundError(f"VASP array worker script not found: {worker_script}")

    array_spec = f"0-{len(calc_dirs) - 1}%{len(calc_dirs)}"
    command = [
        "sbatch",
        "--parsable",
        f"--array={array_spec}",
        "--nodes=1",
        f"--ntasks={DFT_RANKS_PER_JOB}",
        f"--ntasks-per-node={DFT_RANKS_PER_JOB}",
        "--cpus-per-task=1",
        f"--time={os.environ.get('DFT_CHILD_TIME', '48:00:00')}",
        f"--mem={os.environ.get('DFT_CHILD_MEM', '32G')}",
        f"--job-name=vasp_{calculation}",
        f"--chdir={array_dir}",
        f"--output={array_dir}/slurm-%A_%a.out",
        f"--error={array_dir}/slurm-%A_%a.err",
    ]
    if os.environ.get("CHILD_PARTITION"):
        command.append("--partition=" + os.environ["CHILD_PARTITION"])
    if os.environ.get("CHILD_EXCLUDE"):
        command.append("--exclude=" + os.environ["CHILD_EXCLUDE"])
    if os.environ.get("DFT_CHILD_ACCOUNT"):
        command.append(f"--account={os.environ['DFT_CHILD_ACCOUNT']}")
    if os.environ.get("DFT_CHILD_QOS"):
        command.append(f"--qos={os.environ['DFT_CHILD_QOS']}")
    command.extend([str(worker_script), str(manifest_path), str(TOOLS_DIR)])

    submitted = subprocess.run(
        command,
        env={k: v for k, v in os.environ.items() if not k.startswith("AZURE_OPENAI_")},
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if submitted.returncode != 0:
        raise RuntimeError(
            f"Failed to submit {calculation} VASP array: {submitted.stderr.strip()}"
        )
    job_id = submitted.stdout.strip().split(";", 1)[0]
    if not job_id:
        raise RuntimeError("sbatch returned an empty VASP array job ID")

    print(
        f"Submitted VASP {calculation} array {job_id}: {len(calc_dirs)} "
        f"independent jobs, {DFT_RANKS_PER_JOB} ranks each"
    )
    states = _wait_for_slurm_array(job_id, len(calc_dirs), prefix="DFT")

    results: List[Dict[str, Any]] = []
    for task in manifest_tasks:
        task_index = task["task_index"]
        result_path = Path(task["result_path"])
        state = states.get(task_index, {})
        result, result_error = _read_array_result_json(result_path)
        if result is None:
            result = {
                "PID": task["PID"],
                "opt_dir": task["calc_dir"],
                "returncode": 3,
                "stdout": str(array_dir / f"slurm-{job_id}_{task_index}.out"),
                "stderr": str(array_dir / f"slurm-{job_id}_{task_index}.err"),
                "parsed": None,
                "band_gap_eV": None,
                "error": (
                    "Slurm VASP array element produced no usable result JSON: "
                    f"{result_error}"
                ),
            }
        result["slurm_job_id"] = f"{job_id}_{task_index}"
        result["slurm_state"] = state.get("state")
        result["slurm_exit_code"] = state.get("exit_code")
        results.append(result)

    return results, {
        "execution_mode": "slurm_array",
        "slurm_array_job_id": job_id,
        "slurm_array_spec": array_spec,
        "slurm_manifest": str(manifest_path),
        "slurm_array_dir": str(array_dir),
        "slurm_states": states,
    }

def simulate_relaxation_DFT_run(chains_dir: str) -> Dict[str, Any]:
    """
    Submit each fully prepared PI*/opt calculation as an independent Slurm job.
    """
    chains_dir = Path(chains_dir).expanduser().resolve()
    if not chains_dir.is_dir():
        raise FileNotFoundError(f"chains_dir not found: {chains_dir}")

    opt_dirs = _find_all_opt_dirs(chains_dir)
    if not opt_dirs:
        return {
            "chains_dir": str(chains_dir),
            "n_found": 0,
            "results": [],
            "message": "No valid PI*/opt directories with full VASP inputs were found."
        }

    results: List[Dict[str, Any]] = []
    execution_metadata: Dict[str, Any] = {"execution_mode": "local_thread_pool"}
    if _should_use_slurm_dft_array():
        results, execution_metadata = _run_vasp_as_slurm_array(
            opt_dirs, "relaxation"
        )
    else:
        with ThreadPoolExecutor(max_workers=len(opt_dirs)) as executor:
            future_map = {
                executor.submit(
                    _run_one_vasp,
                    opt_dir,
                    DFT_RANKS_PER_JOB,
                    os.environ["VASP_EXEC"],
                    True,
                ): opt_dir
                for opt_dir in opt_dirs
            }
            for future in as_completed(future_map):
                opt_dir = future_map[future]
                try:
                    res = future.result()
                except Exception as e:
                    res = {
                        "PID": opt_dir.parent.name,
                        "opt_dir": str(opt_dir),
                        "returncode": None,
                        "stdout": str(opt_dir / "vasp.out"),
                        "stderr": str(opt_dir / "vasp.err"),
                        "parsed": None,
                        "error": str(e),
                    }
                results.append(res)

    n_success = sum(r.get("returncode") == 0 for r in results)
    n_failed = len(results) - n_success

    if n_success == 0:
        failure_details = "; ".join(
            f"{result.get('PID', 'unknown')}: "
            f"{result.get('error') or result.get('stderr') or 'VASP failed'}"
            for result in results
        )
        raise RuntimeError(
            f"All {n_failed} VASP relaxation jobs failed. {failure_details}"
        )

    return {
        "chains_dir": str(chains_dir),
        "n_found": len(opt_dirs),
        "n_success": n_success,
        "n_failed": n_failed,
        "max_parallel": len(opt_dirs),
        "ranks_per_job": DFT_RANKS_PER_JOB,
        "total_requested_ranks": len(opt_dirs) * DFT_RANKS_PER_JOB,
        "results": results,
        **execution_metadata,
    }


def _best_ncore_for_ranks(ranks_per_job: int, preferred_ncore: int) -> int:
    ranks_per_job = max(1, int(ranks_per_job))
    preferred_ncore = max(1, int(preferred_ncore))
    upper = min(ranks_per_job, preferred_ncore)
    for candidate in range(upper, 0, -1):
        if ranks_per_job % candidate == 0:
            return candidate
    return 1


def _adjust_incar_ncore(incar_path: Path, ranks_per_job: int, preferred_ncore: int) -> int:
    """Set NCORE to a divisor of ranks_per_job before launching VASP."""
    ncore = _best_ncore_for_ranks(ranks_per_job, preferred_ncore)
    if not incar_path.exists():
        return ncore

    lines = incar_path.read_text(errors="ignore").splitlines()
    replaced = False
    new_lines = []
    for line in lines:
        if re.match(r"^\s*NCORE\s*=", line, flags=re.IGNORECASE):
            new_lines.append(f"NCORE      =  {ncore}")
            replaced = True
        else:
            new_lines.append(line)

    if not replaced:
        new_lines.append(f"NCORE      =  {ncore}")

    incar_path.write_text("\n".join(new_lines) + "\n")
    return ncore


def _adjust_kpoints_min_mesh(kpoints_path: Path, kmin: int = 3) -> None:
    if not kpoints_path.exists():
        return

    lines = kpoints_path.read_text().splitlines()
    if len(lines) < 4:
        return

    parts = lines[3].split()
    new_parts = []
    for p in parts:
        try:
            val = int(float(p))
            new_parts.append(str(max(val, kmin)))
        except Exception:
            new_parts.append(p)

    lines[3] = " ".join(new_parts)
    kpoints_path.write_text("\n".join(lines) + "\n")


def _find_all_opt_dirs_for_bandgap(chains_dir: Path) -> List[Path]:
    opt_dirs: List[Path] = []

    for pi_dir in sorted(chains_dir.glob("PI*")):
        opt_dir = pi_dir / "opt"
        if not opt_dir.is_dir():
            continue

        if (opt_dir / "CONTCAR").exists() and (opt_dir / "POTCAR").exists():
            opt_dirs.append(opt_dir)

    return opt_dirs


def _prepare_one_gga_band(opt_dir: Path) -> Path:
    opt_dir = opt_dir.expanduser().resolve()
    pi_dir = opt_dir.parent
    gga_band_dir = pi_dir / "gga_band"
    gga_band_dir.mkdir(parents=True, exist_ok=True)

    contcar = opt_dir / "CONTCAR"
    potcar = opt_dir / "POTCAR"

    if not contcar.exists():
        raise FileNotFoundError(f"Missing CONTCAR: {contcar}")
    if not potcar.exists():
        raise FileNotFoundError(f"Missing POTCAR: {potcar}")

    shutil.copyfile(contcar, gga_band_dir / "POSCAR")
    shutil.copyfile(potcar, gga_band_dir / "POTCAR")

    incar_text = """KPAR       =  1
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
# vdw-DF2
#GGA        =  ML
#LUSE_VDW   = .TRUE.
#Zab_vdW    = -1.8867
#AGGAC      =  0.0000
# ---------- DOS / Band Gap ----------
NEDOS      =  2000
LORBIT     =  11
LWAVE      = .FALSE.
LCHARG     = .TRUE.
"""
    (gga_band_dir / "INCAR").write_text(incar_text)

    subprocess.run(
        [os.environ["VASPKIT_EXEC"]],
        input="102\n2\n0.032\n",
        text=True,
        cwd=str(gga_band_dir),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
    )

    _adjust_kpoints_min_mesh(gga_band_dir / "KPOINTS", kmin=3)

    return gga_band_dir


def _run_one_gga_band(gga_band_dir: Path, ranks_per_job: int) -> Dict[str, Any]:
    gga_band_dir = gga_band_dir.expanduser().resolve()
    _adjust_incar_ncore(gga_band_dir / "INCAR", ranks_per_job, preferred_ncore=16)

    cmd = f"""
set -e
cd "{gga_band_dir}"
export OMP_NUM_THREADS=1
srun --exclusive --exact -n {ranks_per_job} "$VASP_EXEC"
"""

    res_run = run_vasp_in_dir(
        str(gga_band_dir),
        VaspRunConfig(
            vasp_cmd=("bash", "-lc", cmd),
            env=os.environ.copy(),
            check=False
        )
    )

    band_gap = None
    vasprun_xml = gga_band_dir / "vasprun.xml"

    if vasprun_xml.exists():
        try:
            v = Vasprun(str(vasprun_xml), parse_eigen=True)
            bg = v.get_band_structure().get_band_gap()
            band_gap = float(bg["energy"])
        except Exception as e:
            res_run["bandgap_error"] = str(e)

    res_run["band_gap_eV"] = band_gap
    res_run["PID"] = gga_band_dir.parent.name
    return res_run


def simulate_bandgap_DFT_run(chains_dir: str, pre_dir: str) -> dict:
    """
    批量为 chains_dir 下所有 PI*/opt:
      1. 准备 PI*/gga_band 输入
      2. 并行运行 bandgap DFT
      3. 解析 band gap
      4. 按测试代码的方式整理结果并更新 simulation_sum.csv
    """
    chains_dir = Path(chains_dir).expanduser().resolve()
    if not chains_dir.is_dir():
        raise FileNotFoundError(f"chains_dir not found: {chains_dir}")

    csv_dft_path = str(TOOLS_DIR / "simulation_sum.csv")
    csv_pred_path = str(
        _resolve_prediction_handoff(pre_dir, "simulate_bandgap_DFT_run")
    )

    opt_dirs = _find_all_opt_dirs_for_bandgap(chains_dir)
    n_found = len(opt_dirs)
    df_existing = _read_dft_ledger(csv_dft_path)
    processed_pids = set(df_existing["PID"].astype(str))
    skipped_existing_pids = [
        opt_dir.parent.name for opt_dir in opt_dirs if opt_dir.parent.name in processed_pids
    ]
    opt_dirs = [
        opt_dir for opt_dir in opt_dirs if opt_dir.parent.name not in processed_pids
    ]
    if n_found == 0:
        raise RuntimeError(
            f"No relaxed VASP structure with CONTCAR was found under {chains_dir}. "
            "Band-gap DFT cannot start."
        )
    if not opt_dirs:
        return {
            "dft_dir": csv_dft_path,
            "matched_df": [],
            "n_found": n_found,
            "n_skipped_existing": len(skipped_existing_pids),
            "skipped_existing_pids": skipped_existing_pids,
            "message": "No new PID requires DFT; existing ledger entries were skipped."
        }

    # 1) prepare gga_band inputs
    gga_band_dirs: List[Path] = []
    prepare_errors: List[Dict[str, str]] = []

    for opt_dir in opt_dirs:
        try:
            gga_band_dir = _prepare_one_gga_band(opt_dir)
            gga_band_dirs.append(gga_band_dir)
        except Exception as e:
            prepare_errors.append({
                "opt_dir": str(opt_dir),
                "error": str(e),
            })

    if not gga_band_dirs:
        return {
            "dft_dir": csv_dft_path,
            "matched_df": [],
            "prepare_errors": prepare_errors,
            "n_found": len(opt_dirs),
            "n_prepared": 0,
            "n_finished": 0,
            "message": "No gga_band directories were prepared successfully.",
        }

    # 2) submit each prepared directory as an independent fixed-size VASP job
    results: List[Dict[str, Any]] = []
    execution_metadata: Dict[str, Any] = {"execution_mode": "local_thread_pool"}
    if _should_use_slurm_dft_array():
        results, execution_metadata = _run_vasp_as_slurm_array(
            gga_band_dirs, "bandgap"
        )
    else:
        with ThreadPoolExecutor(max_workers=len(gga_band_dirs)) as executor:
            future_map = {
                executor.submit(
                    _run_one_gga_band, gga_band_dir, DFT_RANKS_PER_JOB
                ): gga_band_dir
                for gga_band_dir in gga_band_dirs
            }
            for future in as_completed(future_map):
                gga_band_dir = future_map[future]
                try:
                    res = future.result()
                except Exception as e:
                    res = {
                        "PID": gga_band_dir.parent.name,
                        "opt_dir": str(gga_band_dir),
                        "returncode": None,
                        "stdout": str(gga_band_dir / "vasp.out"),
                        "stderr": str(gga_band_dir / "vasp.err"),
                        "parsed": None,
                        "band_gap_eV": None,
                        "error": str(e),
                    }
                results.append(res)

    # 3) convert DFT results to DataFrame
    df_band = pd.DataFrame([
        {
            "PID": str(r["PID"]),
            "band_gap_eV": r.get("band_gap_eV"),
            "returncode": r.get("returncode"),
            "converged": (r.get("parsed") or {}).get("converged") if r.get("parsed") else None,
            "ionic_steps": (r.get("parsed") or {}).get("ionic_steps") if r.get("parsed") else None,
            "last_free_energy_F_eV": (r.get("parsed") or {}).get("last_free_energy_F_eV") if r.get("parsed") else None,
            "gga_band_dir": r.get("opt_dir"),
        }
        for r in results
    ])

    # 4) read prediction csv and merge like your test logic
    df_pred = pd.read_csv(csv_pred_path)
    df_pred["PID"] = df_pred["PID"].astype(str)

    df_band["PID"] = df_band["PID"].astype(str)

    prediction_cols = ["PID", "Smiles"]
    prediction_cols.extend(
        col
        for col in ["Eg_Prediction_ML", "Tg_Prediction_ML"]
        if col in df_pred.columns
    )
    matched_df = df_band.merge(
        df_pred[prediction_cols],
        on="PID",
        how="left"
    )

    # 5) Only append new PIDs. Existing ledger rows are immutable DFT records.
    df_combined, new_matched_df, skipped_at_write = _append_new_dft_records(
        df_existing, matched_df
    )
    _write_dft_ledger(df_combined, csv_dft_path)

    return {
        "dft_dir": csv_dft_path,
        "matched_df": new_matched_df.to_dict(orient="records"),
        "prepare_errors": prepare_errors,
        "n_found": n_found,
        "n_prepared": len(gga_band_dirs),
        "n_finished": len(results),
        "n_skipped_existing": len(set(skipped_existing_pids + skipped_at_write)),
        "skipped_existing_pids": sorted(set(skipped_existing_pids + skipped_at_write)),
        "max_parallel": len(gga_band_dirs),
        "ranks_per_job": DFT_RANKS_PER_JOB,
        "total_requested_ranks": len(gga_band_dirs) * DFT_RANKS_PER_JOB,
        **execution_metadata,
    }


def retrain_bandgap_FNN(dft_dir: str)  -> str:
    csv_dft_path = str(TOOLS_DIR / "simulation_sum.csv")
    df_new = pd.read_csv(csv_dft_path)
    df_new = df_new.dropna(subset=["Smiles", "band_gap_eV"]).drop_duplicates(subset=["Smiles"], keep="last")
    csv_original_path = str(TOOLS_DIR / "Eg.csv")
    df_old = pd.read_csv(csv_original_path)
    df_old = df_old.dropna(subset=["Smiles", "band_gap_eV"])
    n_new = len(df_new)
    if n_new == 0:
        raise ValueError("No valid new DFT-labeled samples found in simulation_sum.csv / dft_dir.")
    n_old_sample = min(len(df_old), min(5 * n_new, 5000))
    df_old_sample = df_old.sample(n=n_old_sample) if n_old_sample < len(df_old) else df_old
    df_replay = pd.concat([df_old_sample, df_new], ignore_index=True)
    df_replay = df_replay.drop_duplicates(subset=["Smiles"], keep="last").reset_index(drop=True)
    fn = df_replay.Smiles.apply(Chem.MolFromSmiles).apply(lambda m: AllChem.GetMorganFingerprintAsBitVect(m, radius=3, nBits=1024))
    X_fingerprint = np.array(fn.tolist())
    X = pd.DataFrame(X_fingerprint)
    col = 'band_gap_eV'
    Y = df_replay[[col]]
    xtrain, xtest, ytrain, ytest=train_test_split(X.iloc[Y[col].dropna().index].values, Y[col].dropna(), test_size=0.05)
    model_Eg = load_model(str(TOOLS_DIR / "Eg_o.h5"), compile=False)
    opt = tf.keras.optimizers.Adam(learning_rate=5e-5)
    model_Eg.compile(optimizer=opt, loss="mse", metrics=[tf.keras.metrics.MeanSquaredError(name="mae")])
    out_model_path = str(TOOLS_DIR / "Eg.h5")
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_mae", patience=10, mode="min", restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_mae", factor=0.5, patience=5, mode="min", min_lr=1e-6),
        tf.keras.callbacks.ModelCheckpoint(out_model_path, monitor="val_mae", mode="min", save_best_only=True),
    ]
    model_Eg.fit(
        xtrain, ytrain,
        validation_data=(xtest, ytest),
        epochs=200,
        batch_size=16,
        shuffle=True,
        verbose=0,
        callbacks=callbacks,
    )
    del model_Eg
    tf.keras.backend.clear_session()
    gc.collect()
    return 'RETRAIN_DONE: model updated successfully. NEXT_AGENT: predictor'

def retrain_Tg_FNN(dft_dir: str) -> dict:
    """
    Fine-tune Tg from the immutable Tg_o.h5 baseline using cumulative MD labels.

    Tg_MD_C is used because the Tg model predicts Celsius. If Tg.csv is present,
    historical rows are replayed at the same 5:1 ratio used by Eg retraining.
    """
    csv_path = Path(dft_dir).expanduser().resolve()
    if not csv_path.is_file():
        csv_path = TOOLS_DIR / "simulation_sum.csv"

    df_new = pd.read_csv(csv_path)
    required_cols = ["Smiles", "Tg_MD_C"]
    missing_cols = [col for col in required_cols if col not in df_new.columns]
    if missing_cols:
        raise ValueError(
            f"Missing required Tg retraining columns in {csv_path}: {missing_cols}"
        )

    df_new["Tg"] = pd.to_numeric(df_new["Tg_MD_C"], errors="coerce")
    df_new = (
        df_new.dropna(subset=["Smiles", "Tg"])
        .drop_duplicates(subset=["Smiles"], keep="last")[["Smiles", "Tg"]]
    )
    if df_new.empty:
        return {
            "status": "SKIPPED",
            "reason": "No valid MD Tg_MD_C labels found for Tg retraining.",
            "updated_model": str(TOOLS_DIR / "Tg.h5"),
        }

    tg_csv_path = TOOLS_DIR / "Tg.csv"
    df_old = pd.DataFrame(columns=["Smiles", "Tg"])
    if tg_csv_path.is_file():
        df_old = pd.read_csv(tg_csv_path)
        if not {"Smiles", "Tg"}.issubset(df_old.columns):
            raise ValueError("Tg.csv must contain 'Smiles' and 'Tg' columns.")
        df_old["Tg"] = pd.to_numeric(df_old["Tg"], errors="coerce")
        df_old = df_old.dropna(subset=["Smiles", "Tg"])

    n_new = len(df_new)
    n_old_sample = min(len(df_old), min(5 * n_new, 5000))
    if n_old_sample and n_old_sample < len(df_old):
        df_old = df_old.sample(n=n_old_sample)
    elif not n_old_sample:
        df_old = df_old.iloc[0:0]

    df_replay = (
        pd.concat([df_old, df_new], ignore_index=True)
        .drop_duplicates(subset=["Smiles"], keep="last")
        .reset_index(drop=True)
    )
    X = _build_tg_features(df_replay["Smiles"])
    y = df_replay[["Tg"]].astype(np.float32)

    baseline_path = TOOLS_DIR / "Tg_o.h5"
    if not baseline_path.is_file():
        raise FileNotFoundError(
            f"Tg baseline model not found: {baseline_path}. "
            "Create Tg_o.h5 from the original pretrained Tg model."
        )

    model_tg = load_model(str(baseline_path), compile=False)
    model_tg.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=5e-5),
        loss="mse",
        metrics=[tf.keras.metrics.MeanSquaredError(name="mse")],
    )

    temp_model_path = TOOLS_DIR / "Tg.next.h5"
    temp_model_path.unlink(missing_ok=True)
    use_validation = len(df_replay) >= 5
    monitor = "val_loss" if use_validation else "loss"
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor=monitor, patience=10, mode="min", restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor=monitor, factor=0.5, patience=5, mode="min", min_lr=1e-6
        ),
        tf.keras.callbacks.ModelCheckpoint(
            str(temp_model_path), monitor=monitor, mode="min", save_best_only=True
        ),
    ]

    fit_kwargs = {
        "epochs": 200,
        "batch_size": min(16, len(df_replay)),
        "shuffle": True,
        "verbose": 0,
        "callbacks": callbacks,
    }
    if use_validation:
        xtrain, xtest, ytrain, ytest = train_test_split(
            X.values, y, test_size=0.2, random_state=42
        )
        model_tg.fit(xtrain, ytrain, validation_data=(xtest, ytest), **fit_kwargs)
    else:
        model_tg.fit(X.values, y, **fit_kwargs)

    if not temp_model_path.is_file():
        raise RuntimeError("Tg fine-tuning finished without producing Tg.next.h5.")
    os.replace(temp_model_path, TOOLS_DIR / "Tg.h5")

    del model_tg, X, y
    tf.keras.backend.clear_session()
    gc.collect()
    return {
        "status": "RETRAIN_DONE",
        "baseline_model": str(baseline_path),
        "updated_model": str(TOOLS_DIR / "Tg.h5"),
        "new_md_samples": n_new,
        "historical_replay_samples": n_old_sample,
        "total_training_samples": len(df_replay),
        "target": "Tg_MD_C",
    }

def retrain_models_FNN(dft_dir: str) -> dict:
    """Sequentially retrain Eg and Tg to limit peak TensorFlow memory use."""
    eg_result = retrain_bandgap_FNN(dft_dir)
    tf.keras.backend.clear_session()
    gc.collect()
    tg_result = retrain_Tg_FNN(dft_dir)
    return {
        "status": "RETRAIN_DONE",
        "Eg": eg_result,
        "Tg": tg_result,
        "next_agent": "predictor",
    }

def run_one_Tg_MD(args):
    import os
    import subprocess
    import pandas as pd
    from pathlib import Path

    row_index, pid, smiles, tg_prediction_ml, workflow_dir, nslots_per_worker = args

    workflow_dir = Path(workflow_dir).resolve()

    # Each polymer has an independent MSFF preparation and Tg simulation tree.
    run_dir = workflow_dir / "batch_Tg_MD_runs" / str(pid)
    run_dir.mkdir(parents=True, exist_ok=True)

    # Keep a human-readable copy of the exact external input. Tg is Celsius here.
    local_input_csv = run_dir / "SMILES.csv"

    pd.DataFrame({
        "PID": [pid],
        "SMILES": [smiles],
        "Tg_Prediction_ML": [tg_prediction_ml],
    }).to_csv(local_input_csv, index=False)

    local_workflow_script = workflow_dir / "Files" / "run_tg_md_msff.sh"

    if not local_workflow_script.exists():
        raise FileNotFoundError(f"Workflow script not found: {local_workflow_script}")

    log_out = run_dir / "Tg_MD.out"
    log_err = run_dir / "Tg_MD.err"

    simulation_dir = (
        run_dir / "POLYMER_DATA" / "GLASS_TRANSITION" / str(pid)
    )
    result_file = simulation_dir / f"{pid}_Tg_result.dat"

    # A retry must never accept a Tg artifact left by an older attempt.
    stale_result_files = [
        result_file,
        simulation_dir / "glass.txt",
        simulation_dir / f"{pid}_tg_estimates.csv",
    ]
    for stale_result in stale_result_files:
        stale_result.unlink(missing_ok=True)

    env = os.environ.copy()
    env.update({"PYTHONNOUSERSITE": "1", "OMP_NUM_THREADS": "1"})

    with open(log_out, "w") as fout, open(log_err, "w") as ferr:
        cp = subprocess.run(
            [
                "bash",
                str(local_workflow_script),
                str(pid),
                str(smiles),
                str(float(tg_prediction_ml)),
                str(run_dir),
                str(nslots_per_worker),
            ],
            cwd=str(run_dir),
            env=env,
            stdout=fout,
            stderr=ferr,
            text=True,
            check=False,
        )

    # The MSFF/LAMMPS result is internal Kelvin. Only Celsius leaves this worker.
    tg_value_k = None
    tg_value_c = None
    if result_file.is_file():
        try:
            first_line = result_file.read_text(encoding="utf-8").splitlines()[0]
            tg_value_k = float(first_line.strip())
            if np.isfinite(tg_value_k):
                tg_value_c = tg_value_k - 273.15
        except (IndexError, TypeError, ValueError):
            tg_value_k = None
            tg_value_c = None

    # A completed shell script without a usable Tg is a failed MD result.
    returncode = cp.returncode
    error = None if returncode == 0 else (
        f"MSFF Tg MD workflow exited with code {returncode}; see {log_err}"
    )
    if returncode == 0 and _md_value_missing(tg_value_c):
        returncode = 2
        error = "MD workflow completed without a valid Tg result"

    return {
        "row_index": row_index,
        "PID": pid,
        "Smiles": smiles,
        "Tg_Prediction_ML": tg_prediction_ml,
        "Tg_MD_C": tg_value_c,
        "Tg_MD_internal_K": tg_value_k,
        "returncode": returncode,
        "error": error,
        "run_dir": str(run_dir),
        "stdout": str(log_out),
        "stderr": str(log_err),
    }


def _should_use_slurm_md_array() -> bool:
    """Select child-job execution inside Slurm, with an explicit local override."""
    mode = os.environ.get("MD_EXECUTION_MODE", "auto").strip().lower()
    if mode not in {"auto", "array", "local"}:
        raise ValueError("MD_EXECUTION_MODE must be one of: auto, array, local")
    if mode == "local":
        return False
    if shutil.which("sbatch") is None:
        if mode == "array":
            raise RuntimeError("MD_EXECUTION_MODE=array but sbatch is unavailable")
        return False
    return mode == "array" or bool(os.environ.get("SLURM_JOB_ID"))


def _slurm_array_states(job_id: str) -> Dict[int, Dict[str, str]]:
    """Return final state and exit code for each array element when sacct exists."""
    if shutil.which("sacct") is None:
        return {}
    completed = subprocess.run(
        [
            "sacct", "-n", "-P", "-j", job_id,
            "--format=JobIDRaw,State,ExitCode",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if completed.returncode != 0:
        return {}

    states: Dict[int, Dict[str, str]] = {}
    prefix = f"{job_id}_"
    for line in completed.stdout.splitlines():
        parts = line.strip().split("|")
        if len(parts) < 3 or not parts[0].startswith(prefix) or "." in parts[0]:
            continue
        index_text = parts[0][len(prefix):]
        if index_text.isdigit():
            states[int(index_text)] = {"state": parts[1], "exit_code": parts[2]}
    return states


def _read_array_result_json(
    result_path: Path, attempts: int = 3, retry_seconds: float = 1.0
) -> tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Read one array result without allowing a bad file to abort the batch."""
    result_path = Path(result_path)
    if not result_path.is_file():
        return None, f"missing file: {result_path}"

    last_error: Optional[Exception] = None
    for attempt in range(max(1, attempts)):
        try:
            with result_path.open(encoding="utf-8") as handle:
                result = json.load(handle)
            if not isinstance(result, dict):
                raise TypeError(
                    f"expected a JSON object, got {type(result).__name__}"
                )
            return result, None
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, TypeError) as exc:
            last_error = exc
            if attempt + 1 < max(1, attempts):
                time.sleep(max(0.0, retry_seconds))

    return (
        None,
        f"{type(last_error).__name__}: {last_error}"
        if last_error is not None
        else "unknown JSON read error",
    )


def _wait_for_slurm_array(
    job_id: str, expected_tasks: int, prefix: str = "MD"
) -> Dict[int, Dict[str, str]]:
    """Wait until the child array leaves squeue, then obtain accounting states."""
    prefix = prefix.strip().upper()
    poll_seconds = max(
        5, int(os.environ.get(f"{prefix}_ARRAY_POLL_SECONDS", "30"))
    )
    timeout_seconds = max(
        0, int(os.environ.get(f"{prefix}_ARRAY_WAIT_TIMEOUT", "0"))
    )
    status_seconds = max(
        30, int(os.environ.get(f"{prefix}_ARRAY_STATUS_SECONDS", "7200"))
    )
    started = time.monotonic()
    last_status = 0.0

    while True:
        queued = subprocess.run(
            ["squeue", "-h", "-j", job_id, "-o", "%i|%T|%M|%R"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if queued.returncode != 0:
            raise RuntimeError(
                f"Unable to query {prefix} array job {job_id}: "
                f"{queued.stderr.strip()}"
            )
        if not queued.stdout.strip():
            # Do not return on the first empty squeue response: sacct may still be
            # ingesting some array elements immediately after job completion.
            for _ in range(12):
                states = _slurm_array_states(job_id)
                terminal_states = {
                    "BOOT_FAIL", "CANCELLED", "COMPLETED", "DEADLINE", "FAILED",
                    "NODE_FAIL", "OUT_OF_MEMORY", "PREEMPTED", "REVOKED",
                    "SPECIAL_EXIT", "TIMEOUT",
                }
                all_terminal = len(states) >= expected_tasks and all(
                    value.get("state", "").split()[0].split("+")[0]
                    in terminal_states
                    for value in states.values()
                )
                if all_terminal:
                    return states
                time.sleep(5)
            return _slurm_array_states(job_id)
        now = time.monotonic()
        if now - last_status >= status_seconds:
            entries = [
                line.strip() for line in queued.stdout.splitlines() if line.strip()
            ]
            summary = "; ".join(entries[:10])
            if len(entries) > 10:
                summary += f"; ... ({len(entries)} squeue entries)"
            print(
                f"Waiting for {prefix} array {job_id}: {summary}",
                flush=True,
            )
            last_status = now
        if timeout_seconds and time.monotonic() - started > timeout_seconds:
            raise TimeoutError(
                f"Timed out waiting for {prefix} array job {job_id} after "
                f"{timeout_seconds} seconds"
            )
        time.sleep(poll_seconds)

def _run_tg_md_as_slurm_array(
    tasks: List[tuple],
    workflow_dir: Path,
    max_parallel: int,
    nslots_per_worker: int,
) -> tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Submit one independent Slurm array element per PID and collect JSON results."""
    array_root = workflow_dir / "batch_Tg_MD_runs" / "_slurm_arrays"
    array_dir = array_root / f"submission_{uuid.uuid4().hex[:12]}"
    array_dir.mkdir(parents=True, exist_ok=False)

    manifest_tasks = []
    for task_index, task in enumerate(tasks):
        row_index, pid, smiles, tg_prediction_ml, _, _ = task
        result_path = array_dir / f"result_{task_index:05d}.json"
        manifest_tasks.append({
            "task_index": task_index,
            "row_index": int(row_index),
            "PID": str(pid),
            "Smiles": str(smiles),
            "Tg_Prediction_ML": float(tg_prediction_ml),
            "nslots_per_worker": int(nslots_per_worker),
            "result_path": str(result_path),
        })

    manifest_path = array_dir / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(
            {"workflow_dir": str(workflow_dir), "tasks": manifest_tasks},
            handle,
            indent=2,
        )

    worker_script = workflow_dir / "Files" / "tg_md_array.sbatch"
    if not worker_script.is_file():
        raise FileNotFoundError(f"MD array worker script not found: {worker_script}")

    array_spec = f"0-{len(tasks) - 1}%{max_parallel}"
    command = [
        "sbatch",
        "--parsable",
        f"--array={array_spec}",
        "--nodes=1",
        f"--ntasks={nslots_per_worker}",
        f"--ntasks-per-node={nslots_per_worker}",
        "--cpus-per-task=1",
        f"--time={os.environ.get('MD_CHILD_TIME', '120:00:00')}",
        f"--mem={os.environ.get('MD_CHILD_MEM', '64G')}",
        "--job-name=tg_md",
        f"--chdir={array_dir}",
        f"--output={array_dir}/slurm-%A_%a.out",
        f"--error={array_dir}/slurm-%A_%a.err",
    ]
    if os.environ.get("CHILD_PARTITION"):
        command.append("--partition=" + os.environ["CHILD_PARTITION"])
    if os.environ.get("CHILD_EXCLUDE"):
        command.append("--exclude=" + os.environ["CHILD_EXCLUDE"])
    if os.environ.get("MD_CHILD_ACCOUNT"):
        command.append(f"--account={os.environ['MD_CHILD_ACCOUNT']}")
    if os.environ.get("MD_CHILD_QOS"):
        command.append(f"--qos={os.environ['MD_CHILD_QOS']}")
    command.extend([str(worker_script), str(manifest_path), str(workflow_dir)])

    submitted = subprocess.run(
        command,
        env={k: v for k, v in os.environ.items() if not k.startswith("AZURE_OPENAI_")},
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if submitted.returncode != 0:
        raise RuntimeError(f"Failed to submit MD array: {submitted.stderr.strip()}")
    job_id = submitted.stdout.strip().split(";", 1)[0]
    if not job_id:
        raise RuntimeError("sbatch returned an empty MD array job ID")

    print(
        f"Submitted MD array job {job_id}: {len(tasks)} elements, "
        f"up to {max_parallel} concurrent, {nslots_per_worker} ranks each"
    )
    states = _wait_for_slurm_array(job_id, len(tasks))

    results: List[Dict[str, Any]] = []
    for task in manifest_tasks:
        task_index = task["task_index"]
        result_path = Path(task["result_path"])
        state = states.get(task_index, {})
        result, result_error = _read_array_result_json(result_path)
        if result is None:
            result = {
                "row_index": task["row_index"],
                "PID": task["PID"],
                "Smiles": task["Smiles"],
                "Tg_Prediction_ML": task["Tg_Prediction_ML"],
                EXTERNAL_TG_COLUMN: None,
                "returncode": 3,
                "error": (
                    "Slurm array element produced no usable result JSON: "
                    f"{result_error}"
                ),
                "run_dir": str(workflow_dir / "batch_Tg_MD_runs" / task["PID"]),
                "stdout": str(array_dir / f"slurm-{job_id}_{task_index}.out"),
                "stderr": str(array_dir / f"slurm-{job_id}_{task_index}.err"),
            }
        result["slurm_job_id"] = f"{job_id}_{task_index}"
        result["slurm_state"] = state.get("state")
        result["slurm_exit_code"] = state.get("exit_code")
        results.append(result)

    return results, {
        "execution_mode": "slurm_array",
        "slurm_array_job_id": job_id,
        "slurm_array_spec": array_spec,
        "slurm_manifest": str(manifest_path),
        "slurm_array_dir": str(array_dir),
        "slurm_states": states,
    }


def simulate_Tg_MD_batch(csv_path: str,
                         max_workers: int | None = None,
                         nslots_per_worker: int | None = None,
                         total_slots: int | None = None) -> dict:
    """Submit every pending PID independently with exactly 48 MPI ranks."""
    import os
    import pandas as pd
    from pathlib import Path
    from concurrent.futures import ProcessPoolExecutor, as_completed

    workflow_dir = TOOLS_DIR

    if not workflow_dir.exists():
        raise FileNotFoundError(f"Workflow directory not found: {workflow_dir}")

    csv_path = Path(csv_path).resolve()

    if not csv_path.exists():
        raise FileNotFoundError(f"Input CSV not found: {csv_path}")

    df = _normalize_external_tg_columns(pd.read_csv(csv_path))

    if "Smiles" not in df.columns:
        raise ValueError("Input CSV must contain a 'Smiles' column.")

    if "PID" not in df.columns:
        df["PID"] = [f"polymer_{i}" for i in range(len(df))]

    if "Tg_Prediction_ML" not in df.columns:
        raise ValueError("Input CSV must contain a 'Tg_Prediction_ML' column.")

    df["Tg_Prediction_ML"] = pd.to_numeric(df["Tg_Prediction_ML"], errors="coerce")
    missing_tg_pred = df[df["Tg_Prediction_ML"].isna()]
    if not missing_tg_pred.empty:
        missing_pids = ", ".join(missing_tg_pred["PID"].astype(str).head(10))
        raise ValueError(
            "Input CSV has missing or non-numeric Tg_Prediction_ML values "
            f"for PID(s): {missing_pids}"
        )

    tasks = []

    for idx, row in df.iterrows():
        if not _md_value_missing(row.get(EXTERNAL_TG_COLUMN)):
            continue

        pid = str(row["PID"])

        tasks.append((
            idx,
            pid,
            str(row["Smiles"]),
            row["Tg_Prediction_ML"],
            str(workflow_dir),
            0,
        ))

    results = []

    if total_slots is None:
        total_slots = int(os.environ.get("MD_TOTAL_SLOTS", os.environ.get("SLURM_NTASKS", "128")))
    total_slots = max(1, int(total_slots))
    nslots_per_worker = MD_RANKS_PER_JOB

    if df.empty:
        df.to_csv(csv_path, index=False)
        return {
            "input_csv": str(csv_path),
            "updated_csv": str(csv_path),
            "num_candidates": 0,
            "num_submitted": 0,
            "max_workers": 0,
            "nslots_per_worker": MD_RANKS_PER_JOB,
            "total_slots": total_slots,
            "total_requested_slots": 0,
            "results": [],
        }

    if not tasks:
        df.to_csv(csv_path, index=False)
        return {
            "input_csv": str(csv_path),
            "updated_csv": str(csv_path),
            "num_candidates": len(df),
            "num_submitted": 0,
            "max_workers": 0,
            "nslots_per_worker": MD_RANKS_PER_JOB,
            "total_slots": total_slots,
            "total_requested_slots": 0,
            "results": results,
        }

    # Every PID is eligible to run at once. Slurm decides when resources exist.
    max_workers = len(tasks)
    total_requested_slots = max_workers * nslots_per_worker

    tasks = [
        (row_index, pid, smiles, tg_prediction_ml, workflow_dir, nslots_per_worker)
        for row_index, pid, smiles, tg_prediction_ml, workflow_dir, _ in tasks
    ]

    execution_metadata: Dict[str, Any] = {"execution_mode": "local_process_pool"}
    if _should_use_slurm_md_array():
        results, execution_metadata = _run_tg_md_as_slurm_array(
            tasks,
            workflow_dir,
            max_workers,
            nslots_per_worker,
        )
    else:
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = [executor.submit(run_one_Tg_MD, task) for task in tasks]
            for future in as_completed(futures):
                results.append(future.result())

    for result in results:
        idx = result["row_index"]
        md_failed = (
            result.get("returncode") != 0
            or _md_value_missing(result.get(EXTERNAL_TG_COLUMN))
        )
        df.loc[idx, EXTERNAL_TG_COLUMN] = (
            "wrong" if md_failed else result[EXTERNAL_TG_COLUMN]
        )
        df.to_csv(csv_path, index=False)

    _update_dft_ledger_with_md_results(results)

    return {
        "input_csv": str(csv_path),
        "updated_csv": str(csv_path),
        "num_candidates": len(df),
        "num_submitted": len(tasks),
        "max_workers": max_workers,
        "nslots_per_worker": nslots_per_worker,
        "total_slots": total_slots,
        "total_requested_slots": total_requested_slots,
        "results": results,
        **execution_metadata,
    }    

