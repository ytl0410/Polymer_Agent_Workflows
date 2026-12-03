# tools.py
from __future__ import annotations
from pathlib import Path
from typing import Optional
from ml_runtime import configure_tensorflow

tf, _ML_CPU_THREADS = configure_tensorflow()

import matplotlib
import gc
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from rdkit import Chem
from rdkit.Chem import AllChem
import numpy as np
import pandas as pd
import pickle

_PROJECT_ROOT = Path(__file__).resolve().parent
_TG_PREDICTIONS_C = {}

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

def predict_bandgap_FNN(Smiles: str) -> str:
    mol = Chem.MolFromSmiles(Smiles)
    if mol is None:
        raise ValueError("Invalid pSMILES for Eg prediction")
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=3, nBits=1024)
    X = np.array(fp)
    X = X.astype(np.float32).reshape(1, -1)
    model_B = None
    try:
        with tf.device("/CPU:0"):
            model_B = load_model(str(_PROJECT_ROOT / 'Eg.h5'), compile=False)
            Eg = model_B.predict(X, verbose=0)
        score_float = float(Eg.mean(axis=1)[0])
    finally:
        del model_B
        tf.keras.backend.clear_session()
        gc.collect()
    if not np.isfinite(score_float):
        raise ValueError("Eg FNN returned a non-finite prediction")
    return f"The band gap prediction result is {score_float}"

def _predict_Tg_C(Smiles: str) -> float:
    mol = Chem.MolFromSmiles(Smiles)
    if mol is None:
        raise ValueError("Invalid pSMILES for Tg prediction")
    cache_key = Chem.MolToSmiles(mol)
    if cache_key in _TG_PREDICTIONS_C:
        return _TG_PREDICTIONS_C[cache_key]
    with (_PROJECT_ROOT / "Corr_Tg.pickle").open("rb") as handle:
        Corr_df = pickle.load(handle)
    with (_PROJECT_ROOT / "unique_list_Tg.pickle").open("rb") as handle:
        unique_list = pickle.load(handle)
    with (_PROJECT_ROOT / "Columns_Tg.pickle").open("rb") as handle:
        Columns = pickle.load(handle)
    fp = AllChem.GetMorganFingerprint(mol, radius=3)
    fp_n = fp.GetNonzeroElements()
    my_finger = [0] * len(unique_list)
    for key in fp_n.keys():
        if key in list(Corr_df[0]):
            index = Corr_df[Corr_df[0] == key]['index'].values[0]
            my_finger[index] = fp_n[key]
    X_MD = pd.DataFrame([my_finger])
    X_MD = X_MD[Columns]
    model_Tg = None
    try:
        with tf.device("/CPU:0"):
            model_Tg = load_model(str(_PROJECT_ROOT / 'Tg.h5'), compile=False)
            prediction = model_Tg.predict(X_MD, verbose=0)
        score_float = float(prediction.mean(axis=1)[0])
    finally:
        del model_Tg
        tf.keras.backend.clear_session()
        gc.collect()
    if not np.isfinite(score_float):
        raise ValueError("Tg FNN returned a non-finite prediction")
    _TG_PREDICTIONS_C[cache_key] = score_float
    return score_float


def predict_Tg_FNN(Smiles: str) -> str:
    score_float = _predict_Tg_C(Smiles)
    return f"The Tg prediction result is {score_float} ℃"


def simulate_bandgap_DFT_script(Name: str, Smiles: str) -> dict:
    """Build an isolated PSP chain and complete VASP relaxation inputs."""
    from dft_workflow import prepare_structure
    return prepare_structure(Name, Smiles, project_root=_PROJECT_ROOT)


def simulate_relaxation_DFT_run(opt_dir: str) -> dict:
    """Submit one 32-rank VASP relaxation and return only verified convergence."""
    from dft_workflow import run_relaxation
    return run_relaxation(opt_dir)


def simulate_bandgap_DFT_run(opt_dir: str) -> dict:
    """Require verified relaxation, then submit 32-rank static GGA; return band_gap_eV."""
    from dft_workflow import run_bandgap
    return run_bandgap(opt_dir)


def calibrate_bandgap_DFT(opt_dir: str) -> dict:
    """Calibrate verified GGA Eg using the frozen fingerprint GPR; retain raw Eg."""
    from bandgap_calibration import calibrate_bandgap
    return calibrate_bandgap(opt_dir)


def simulate_Tg_MD_run(Name: str, Smiles: str, Tg_Prediction_ML: Optional[float] = None) -> dict:
    """Submit an isolated 48-rank MSFF Tg job and wait for its verified result.

    Tg_Prediction_ML is the existing FNN prediction in Celsius. If omitted,
    reuse this process's Tg FNN prediction or evaluate the same Tg.h5 model.
    The returned Tg_MD_C and Tg_MD_std_C are Celsius. Failures raise an error.
    """
    from tg_md_workflow import run_tg_md

    prediction_c = _predict_Tg_C(Smiles) if Tg_Prediction_ML is None else float(Tg_Prediction_ML)
    return run_tg_md(Name, Smiles, prediction_c, project_root=_PROJECT_ROOT)
