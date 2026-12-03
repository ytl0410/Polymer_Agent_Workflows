#!/usr/bin/env python3
"""Reproduce the frozen 1176-dimensional Tg Morgan-frequency features."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import pickle
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem


SKILL_DIR = Path(__file__).resolve().parent.parent
DEFAULT_ASSET_DIR = SKILL_DIR / "assets"
MANIFEST_NAME = "manifest.json"


class _PandasCompatUnpickler(pickle.Unpickler):
    """Load legacy pandas Int64Index pickles with pandas 2.x."""

    def find_class(self, module: str, name: str):
        if module == "pandas.core.indexes.numeric" and name == "Int64Index":
            return pd.Index
        return super().find_class(module, name)


def _load_pickle(path: Path):
    with path.open("rb") as handle:
        return _PandasCompatUnpickler(handle).load()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class MorganFrequencyFeaturizer:
    """Frozen radius-3 count-based Morgan featurizer used by the Tg pipeline."""

    def __init__(self, asset_dir: str | Path | None = None, verify: bool = True):
        self.asset_dir = Path(asset_dir or DEFAULT_ASSET_DIR).expanduser().resolve()
        manifest_path = self.asset_dir / MANIFEST_NAME
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Missing feature manifest: {manifest_path}")
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if verify:
            self.validate_assets()

        corr = _load_pickle(self.asset_dir / "Corr_Tg.pickle")
        unique_list = _load_pickle(self.asset_dir / "unique_list_Tg.pickle")
        columns = np.asarray(
            _load_pickle(self.asset_dir / "Columns_Tg.pickle"), dtype=np.int64
        )

        required_corr_columns = {"index", 0}
        if not required_corr_columns.issubset(set(corr.columns)):
            raise ValueError(
                "Corr_Tg.pickle must contain columns named 'index' and integer 0."
            )

        vocabulary_size = int(self.manifest["vocabulary_size"])
        output_size = int(self.manifest["output_size"])
        if len(corr) != vocabulary_size or len(unique_list) != vocabulary_size:
            raise ValueError("Tg vocabulary size does not match manifest.json.")
        if columns.shape != (output_size,):
            raise ValueError("Selected Tg column count does not match manifest.json.")
        if np.any(columns < 0) or np.any(columns >= vocabulary_size):
            raise ValueError("Columns_Tg.pickle contains an out-of-range index.")
        if len(np.unique(columns)) != output_size:
            raise ValueError("Columns_Tg.pickle contains duplicate positions.")

        feature_ids = np.asarray(corr[0], dtype=np.uint64)
        full_indices = np.asarray(corr["index"], dtype=np.int64)
        unique_ids = np.asarray(unique_list, dtype=np.uint64)
        if not np.array_equal(feature_ids, unique_ids):
            raise ValueError("Corr_Tg and unique_list_Tg feature IDs are inconsistent.")
        if not np.array_equal(np.sort(full_indices), np.arange(vocabulary_size)):
            raise ValueError("Corr_Tg indices are not a complete vocabulary permutation.")

        full_to_output = {int(full): out for out, full in enumerate(columns.tolist())}
        self._feature_to_output = {
            int(feature_id): full_to_output[int(full_index)]
            for feature_id, full_index in zip(feature_ids, full_indices)
            if int(full_index) in full_to_output
        }
        self.radius = int(self.manifest["radius"])
        self.output_size = output_size

    def validate_assets(self) -> dict[str, str]:
        expected = self.manifest.get("files", {})
        if not expected:
            raise ValueError("manifest.json does not contain asset hashes.")
        actual: dict[str, str] = {}
        for filename, expected_hash in expected.items():
            path = self.asset_dir / filename
            if not path.is_file():
                raise FileNotFoundError(f"Missing feature asset: {path}")
            actual_hash = _sha256(path)
            if actual_hash != expected_hash:
                raise ValueError(
                    f"Checksum mismatch for {filename}: "
                    f"expected {expected_hash}, got {actual_hash}"
                )
            actual[filename] = actual_hash
        return actual

    def featurize_one(self, smiles: str) -> np.ndarray:
        if not isinstance(smiles, str) or not smiles.strip():
            raise ValueError("SMILES must be a non-empty string.")
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"RDKit could not parse SMILES: {smiles}")

        fingerprint = AllChem.GetMorganFingerprint(mol, radius=self.radius)
        row = np.zeros(self.output_size, dtype=np.float32)
        for feature_id, count in fingerprint.GetNonzeroElements().items():
            output_index = self._feature_to_output.get(int(feature_id))
            if output_index is not None:
                row[output_index] = float(count)
        return row

    def transform(self, smiles_values: Iterable[str]) -> np.ndarray:
        rows = [self.featurize_one(smiles) for smiles in smiles_values]
        if not rows:
            return np.empty((0, self.output_size), dtype=np.float32)
        return np.stack(rows).astype(np.float32, copy=False)

    def transform_copolymer(
        self, components: Sequence[str], fractions: Sequence[float]
    ) -> np.ndarray:
        if len(components) == 0 or len(components) != len(fractions):
            raise ValueError("Components and fractions must have the same nonzero length.")
        weights = np.asarray(fractions, dtype=np.float64)
        if not np.all(np.isfinite(weights)) or np.any(weights < 0):
            raise ValueError("Copolymer fractions must be finite and nonnegative.")
        if not math.isclose(float(weights.sum()), 1.0, rel_tol=1e-7, abs_tol=1e-7):
            raise ValueError("Copolymer fractions must sum to 1.")
        component_matrix = self.transform(components)
        return np.asarray(weights @ component_matrix, dtype=np.float32)


def _read_csv_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")
        return list(reader.fieldnames), list(reader)


def _write_matrix(path: Path, matrix: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".npy":
        np.save(path, matrix)
        return
    if path.suffix.lower() == ".csv":
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow([f"mff_{i:04d}" for i in range(matrix.shape[1])])
            writer.writerows(matrix.tolist())
        return
    raise ValueError("Output filename must end with .npy or .csv.")


def _parse_csv_list(value: str | None) -> list[str]:
    if value is None:
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate frozen 1176-dimensional Tg Morgan-frequency features."
    )
    parser.add_argument("--asset-dir", type=Path, default=DEFAULT_ASSET_DIR)
    parser.add_argument("--validate-assets", action="store_true")
    parser.add_argument("--smiles", action="append", default=[])
    parser.add_argument("--input-csv", type=Path)
    parser.add_argument("--smiles-column", default="Smiles")
    parser.add_argument(
        "--component-columns",
        help="Comma-separated repeat-unit SMILES columns for copolymers.",
    )
    parser.add_argument(
        "--fraction-columns",
        help="Comma-separated composition columns matching --component-columns.",
    )
    parser.add_argument("--output", type=Path)
    return parser


def main() -> int:
    args = _build_parser().parse_args()
    featurizer = MorganFrequencyFeaturizer(args.asset_dir, verify=True)

    if args.validate_assets and not args.smiles and args.input_csv is None:
        print(
            json.dumps(
                {
                    "status": "ok",
                    "radius": featurizer.radius,
                    "output_size": featurizer.output_size,
                    "asset_dir": str(featurizer.asset_dir),
                },
                indent=2,
            )
        )
        return 0

    if args.smiles and args.input_csv is not None:
        raise ValueError("Use either --smiles or --input-csv, not both.")

    if args.smiles:
        matrix = featurizer.transform(args.smiles)
    elif args.input_csv is not None:
        fieldnames, rows = _read_csv_rows(args.input_csv)
        component_columns = _parse_csv_list(args.component_columns)
        fraction_columns = _parse_csv_list(args.fraction_columns)
        if component_columns or fraction_columns:
            if not component_columns or len(component_columns) != len(fraction_columns):
                raise ValueError(
                    "--component-columns and --fraction-columns must have equal lengths."
                )
            missing = [
                column
                for column in component_columns + fraction_columns
                if column not in fieldnames
            ]
            if missing:
                raise ValueError(f"Missing CSV columns: {missing}")
            matrix = np.stack(
                [
                    featurizer.transform_copolymer(
                        [row[column] for column in component_columns],
                        [float(row[column]) for column in fraction_columns],
                    )
                    for row in rows
                ]
            ) if rows else np.empty((0, featurizer.output_size), dtype=np.float32)
        else:
            if args.smiles_column not in fieldnames:
                raise ValueError(f"Missing CSV column: {args.smiles_column}")
            matrix = featurizer.transform(row[args.smiles_column] for row in rows)
    else:
        raise ValueError("Provide --smiles, --input-csv, or --validate-assets.")

    if args.output is None:
        raise ValueError("--output is required when generating features.")
    _write_matrix(args.output, matrix)
    print(
        json.dumps(
            {
                "status": "ok",
                "rows": int(matrix.shape[0]),
                "columns": int(matrix.shape[1]),
                "dtype": str(matrix.dtype),
                "output": str(args.output.resolve()),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
