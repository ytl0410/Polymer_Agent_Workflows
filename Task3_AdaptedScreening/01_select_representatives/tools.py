from __future__ import annotations
import gc
import os
import pickle
from pathlib import Path
from typing import List, Optional
import numpy as np
import pandas as pd
import tensorflow as tf
from joblib import Parallel, delayed
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem
from sklearn.cluster import MiniBatchKMeans
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors
from tensorflow.keras.models import load_model

TOOLS_DIR = Path(__file__).resolve().parent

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

def _morgan_bit_vectors(smiles_values: List[str], n_bits: int = 1024) -> tuple[np.ndarray, List[bool]]:
    vectors = []
    valid_mask = []
    for smiles in smiles_values:
        mol = Chem.MolFromSmiles(str(smiles))
        if mol is None:
            vectors.append(np.zeros(n_bits, dtype=np.float32))
            valid_mask.append(False)
            continue
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=3, nBits=n_bits)
        arr = np.zeros((n_bits,), dtype=np.float32)
        DataStructs.ConvertToNumpyArray(fp, arr)
        vectors.append(arr)
        valid_mask.append(True)
    return np.vstack(vectors), valid_mask

def analyze_candidate_library_tsne(
    csv_dir: str,
    training_csv_dir: Optional[str] = None,
    n_representatives: int = 500,
    max_tsne_points: int = 5000,
    random_state: int = 42,
) -> dict:
    """
    Analyze a candidate library with Morgan fingerprints plus t-SNE and select
    representative polymer structures for manual DFT+MD labeling. The selected
    structures are intended as a supplemental fine-tuning dataset, not as a
    replacement for the main candidate library used by predictor. If a training
    CSV is provided, selection is biased toward candidate-library regions that
    are farther from the current training set.
    """
    csv_path = Path(csv_dir).expanduser().resolve()
    if not csv_path.is_file():
        raise FileNotFoundError(f"Candidate library CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    if "Smiles" not in df.columns:
        raise ValueError("CSV must contain a 'Smiles' column.")
    if "PID" not in df.columns:
        df["PID"] = [f"candidate_{i}" for i in range(len(df))]

    if df.empty:
        raise ValueError(f"Candidate library is empty: {csv_path}")

    n_representatives = max(1, min(int(n_representatives), len(df)))
    max_tsne_points = max(1, min(int(max_tsne_points), len(df)))

    fingerprints, valid_mask = _morgan_bit_vectors(df["Smiles"].tolist())
    valid_indices = np.flatnonzero(np.array(valid_mask, dtype=bool))
    if len(valid_indices) == 0:
        raise ValueError("No valid SMILES were found in the candidate library.")

    valid_fingerprints = fingerprints[valid_indices]
    n_clusters = min(n_representatives, len(valid_indices))
    coverage_distances = None
    if training_csv_dir is not None:
        training_path = Path(training_csv_dir).expanduser().resolve()
        if not training_path.is_file():
            raise FileNotFoundError(f"Training CSV not found: {training_path}")
        training_df = pd.read_csv(training_path)
        if "Smiles" not in training_df.columns:
            raise ValueError("Training CSV must contain a 'Smiles' column.")
        training_fingerprints, training_valid_mask = _morgan_bit_vectors(
            training_df["Smiles"].tolist()
        )
        training_valid_indices = np.flatnonzero(np.array(training_valid_mask, dtype=bool))
        if len(training_valid_indices) == 0:
            raise ValueError("No valid SMILES were found in the training CSV.")
        nearest_training = NearestNeighbors(n_neighbors=1, metric="euclidean")
        nearest_training.fit(training_fingerprints[training_valid_indices])
        coverage_distances = nearest_training.kneighbors(
            valid_fingerprints, return_distance=True
        )[0].ravel()

    if n_clusters == len(valid_indices):
        representative_valid_positions = np.arange(len(valid_indices))
    else:
        kmeans = MiniBatchKMeans(
            n_clusters=n_clusters,
            random_state=random_state,
            batch_size=min(2048, max(256, len(valid_indices))),
            n_init=10,
        )
        labels = kmeans.fit_predict(valid_fingerprints)
        representative_valid_positions = []
        for cluster_id in range(n_clusters):
            member_positions = np.flatnonzero(labels == cluster_id)
            if len(member_positions) == 0:
                continue
            center = kmeans.cluster_centers_[cluster_id]
            selection_pool = member_positions
            if coverage_distances is not None and len(member_positions) > 1:
                novelty_values = coverage_distances[member_positions]
                novelty_cutoff = np.quantile(novelty_values, 0.8)
                high_novelty_positions = member_positions[novelty_values >= novelty_cutoff]
                if len(high_novelty_positions) > 0:
                    selection_pool = high_novelty_positions
            distances = np.linalg.norm(valid_fingerprints[selection_pool] - center, axis=1)
            representative_valid_positions.append(selection_pool[int(np.argmin(distances))])
        representative_valid_positions = np.array(representative_valid_positions, dtype=int)

    representative_indices = valid_indices[representative_valid_positions]

    rng = np.random.default_rng(random_state)
    tsne_pool = np.array(representative_indices, dtype=int)
    if len(tsne_pool) < max_tsne_points:
        remaining = np.setdiff1d(valid_indices, tsne_pool, assume_unique=False)
        extra_count = min(max_tsne_points - len(tsne_pool), len(remaining))
        if extra_count > 0:
            tsne_pool = np.concatenate([
                tsne_pool,
                rng.choice(remaining, size=extra_count, replace=False),
            ])

    tsne_coords = np.zeros((len(tsne_pool), 2), dtype=float)
    if len(tsne_pool) >= 3:
        perplexity = min(30, max(2, (len(tsne_pool) - 1) // 3))
        tsne = TSNE(
            n_components=2,
            perplexity=perplexity,
            init="pca",
            learning_rate="auto",
            random_state=random_state,
        )
        tsne_coords = tsne.fit_transform(fingerprints[tsne_pool])

    analysis_dir = csv_path.parent / "tsne_analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)

    selected_set = set(int(i) for i in representative_indices)
    df_tsne = df.iloc[tsne_pool].copy()
    df_tsne["tsne_1"] = tsne_coords[:, 0]
    df_tsne["tsne_2"] = tsne_coords[:, 1]
    df_tsne["selected_representative"] = [
        int(idx) in selected_set for idx in tsne_pool
    ]
    if coverage_distances is not None:
        coverage_lookup = {
            int(valid_idx): float(distance)
            for valid_idx, distance in zip(valid_indices, coverage_distances)
        }
        df_tsne["training_coverage_distance"] = [
            coverage_lookup.get(int(idx)) for idx in tsne_pool
        ]

    representative_df = df.iloc[representative_indices].copy()
    coord_lookup = {
        int(idx): (float(x), float(y))
        for idx, x, y in zip(tsne_pool, tsne_coords[:, 0], tsne_coords[:, 1])
    }
    representative_df["tsne_1"] = [
        coord_lookup.get(int(idx), (None, None))[0] for idx in representative_indices
    ]
    representative_df["tsne_2"] = [
        coord_lookup.get(int(idx), (None, None))[1] for idx in representative_indices
    ]
    if coverage_distances is not None:
        coverage_lookup = {
            int(valid_idx): float(distance)
            for valid_idx, distance in zip(valid_indices, coverage_distances)
        }
        representative_df["training_coverage_distance"] = [
            coverage_lookup.get(int(idx)) for idx in representative_indices
        ]

    # The new Tg MD workflow needs the predicted Celsius value to define its
    # internal Kelvin scan window. Predict by SMILES here; representative PIDs
    # are not safe join keys because external libraries can reuse them.
    _predict_tg(representative_df)

    tsne_csv = analysis_dir / "candidate_library_tsne.csv"
    representative_csv = analysis_dir / "representative_candidates.csv"
    df_tsne.to_csv(tsne_csv, index=False)
    representative_df.to_csv(representative_csv, index=False)

    return {
        "representative_csv": str(representative_csv),
        "supplemental_representative_csv": str(representative_csv),
        "tsne_csv": str(tsne_csv),
        "num_input_candidates": len(df),
        "num_valid_smiles": int(len(valid_indices)),
        "num_representatives": int(len(representative_df)),
        "training_csv": str(Path(training_csv_dir).expanduser().resolve()) if training_csv_dir else None,
        "uses_training_coverage": coverage_distances is not None,
        "note": (
            "Use supplemental_representative_csv for manual DFT+MD simulations "
            "and later fine-tuning. Do not use it to replace the main prediction "
            "candidate library unless the user explicitly asks for that."
        ),
    }

def _predict_tg(df: pd.DataFrame) -> None:
    model_tg = load_model(str(TOOLS_DIR / "Tg.h5"), compile=False)
    with open(TOOLS_DIR / "Corr_Tg.pickle", "rb") as handle:
        Corr_df = pickle.load(handle)
    with open(TOOLS_DIR / "unique_list_Tg.pickle", "rb") as handle:
        unique_list = pickle.load(handle)
    with open(TOOLS_DIR / "Columns_Tg.pickle", "rb") as handle:
        Columns = pickle.load(handle)
    key2idx = dict(zip(Corr_df[0].values.tolist(), Corr_df['index'].values.tolist()))
    allowed_keys = set(key2idx.keys())
    vec_len = len(unique_list)
    columns_final = list(Columns)
    smiles_list = df['Smiles'].tolist()
    n_jobs = max(1, int(os.getenv("PREDICT_N_JOBS", "4")))
    backend = os.getenv("PREDICT_PARALLEL_BACKEND", "threading")
    batch_size = max(1, int(os.getenv("PREDICT_BATCH_SIZE", "1024")))
    rows = Parallel(n_jobs=n_jobs, backend=backend, batch_size=256)(
        delayed(smiles_to_row)(s, vec_len, allowed_keys, key2idx) for s in smiles_list
    )
    X_MD = pd.DataFrame(rows, columns=range(vec_len))
    X_MD = X_MD[columns_final]
    prediction = model_tg.predict(X_MD, batch_size=batch_size, verbose=0)
    df["Tg_Prediction_ML"] = prediction.mean(axis=1)
    del model_tg
    tf.keras.backend.clear_session()
    gc.collect()
