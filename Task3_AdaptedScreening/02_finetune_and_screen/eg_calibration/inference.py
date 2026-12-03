"""Run the frozen direct Eg calibrator without TensorFlow, AutoGen or VASP."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import warnings

BUNDLE = Path(__file__).resolve().parent


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def bundle_identity(bundle: Path = BUNDLE) -> dict:
    manifest = json.loads((bundle / "model_manifest.json").read_text())
    if (manifest["format_version"] != 1 or manifest["model_key"] != "fingerprint_vasp_direct"
            or manifest["target_kind"] != "direct"):
        raise ValueError("This integration requires the frozen fingerprint-plus-VASP direct model")
    hashes = {manifest["model_file"]: manifest["model_sha256"],
              "scripts/featurize_morgan_frequency.py": manifest["feature_script_sha256"],
              **{f"assets/{name}": value for name, value in manifest["feature_files"].items()}}
    for name, expected in hashes.items():
        if sha256(bundle / name) != expected:
            raise ValueError(f"Calibration asset checksum mismatch: {name}")
    feature_manifest = json.loads((bundle / "assets/manifest.json").read_text())
    if (feature_manifest["files"] != manifest["feature_files"]
            or feature_manifest["radius"] != 3 or feature_manifest["output_size"] != 1176):
        raise ValueError("Calibration feature manifest does not match the training contract")
    return {"model_id": f"{manifest['model_key']}:{manifest['model_sha256']}",
            "model_sha256": manifest["model_sha256"], "target_kind": "direct",
            "manifest_sha256": sha256(bundle / "model_manifest.json"),
            "inference_sha256": sha256(Path(__file__)),
            "feature_script_sha256": manifest["feature_script_sha256"],
            "feature_files": manifest["feature_files"]}


def load_model(bundle: Path = BUNDLE):
    import joblib
    import sklearn
    from sklearn.exceptions import InconsistentVersionWarning
    from eg_calibration.scripts.featurize_morgan_frequency import MorganFrequencyFeaturizer

    bundle = Path(bundle).resolve()
    identity = bundle_identity(bundle)
    manifest = json.loads((bundle / "model_manifest.json").read_text())
    if sklearn.__version__ != manifest["sklearn_version"]:
        raise RuntimeError(f"Calibration requires scikit-learn {manifest['sklearn_version']}; "
                           f"found {sklearn.__version__}. Set EG_CALIBRATION_PYTHON to the "
                           "Python in the dedicated calibration environment.")
    # Only the checksummed, project-owned model is loaded; never accept an LLM path.
    with warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentVersionWarning)
        payload = joblib.load(bundle / manifest["model_file"])
    if (payload.get("format_version") != 1
            or payload.get("model_type") != "gpr_eg_calibration_comparison"
            or payload.get("target_kind") != "direct" or payload.get("use_fingerprint") is not True
            or payload["comparison"]["best_model_key"] != manifest["model_key"]
            or payload["comparison"]["featurizer_assets"] != manifest["feature_files"]):
        raise ValueError("Unexpected calibration model format or feature mapping")
    featurizer = MorganFrequencyFeaturizer(bundle / "assets")
    return payload, featurizer, identity


def predict(smiles: str, raw_eg: float, loaded=None) -> dict:
    import numpy as np

    raw_eg = float(raw_eg)
    if not math.isfinite(raw_eg) or raw_eg < 0:
        raise ValueError("VASP Eg must be finite, nonnegative and in eV")
    payload, featurizer, identity = loaded or load_model()
    fingerprints = featurizer.transform([smiles])
    if fingerprints.shape != (1, 1176):
        raise ValueError("Expected one 1176-dimensional Morgan-frequency fingerprint")
    # Use only fitted preprocessing. The direct target must not be added to raw Eg.
    fingerprint_features = payload["fingerprint_transformer"].transform(fingerprints)
    simulation_feature = payload["simulation_scaler"].transform(np.array([[raw_eg]]))
    features = np.column_stack((fingerprint_features, simulation_feature))
    if features.shape != (1, 17) or not np.isfinite(features).all():
        raise ValueError("Expected 16 frozen PCA components plus one scaled VASP Eg")
    mean, std = payload["model"].predict(features, return_std=True)
    corrected, deviation = float(mean[0]), float(std[0])
    if not math.isfinite(corrected) or not math.isfinite(deviation) or deviation < 0:
        raise ValueError("Calibrator returned a non-finite estimate or invalid standard deviation")
    if corrected < 0:
        raise ValueError("Calibrator predicted a negative band gap; refusing an unphysical result")
    training = payload["training_simulation_range_eV"]
    in_range = training["min"] <= raw_eg <= training["max"]
    return {**identity, "Eg_DFT_eV": raw_eg, "Eg_calibrated_eV": corrected,
            "Eg_correction_eV": corrected - raw_eg, "Eg_calibrated_std_eV": deviation,
            "in_training_simulation_range": in_range, "training_simulation_range_eV": training,
            "warnings": [] if in_range else ["VASP Eg is outside the calibrator's training range; extrapolation."],
            "interpretation": "Model-predicted reference-computational-scale Eg, not an experimental measurement. "
                              "GPR standard deviation is not a guaranteed error bound. "
                              "Being in the VASP Eg range does not establish chemical-domain coverage."}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--request", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.check:
        loaded = load_model()
        result = predict("*CC*", 5.0, loaded)
        # A hypothetical regression input, not a new simulation result.
        if (not math.isclose(result["Eg_calibrated_eV"], 6.317758369242184, rel_tol=0, abs_tol=1e-6)
                or not math.isclose(result["Eg_calibrated_std_eV"], 0.4858608814644671, rel_tol=0, abs_tol=1e-6)):
            raise RuntimeError("Frozen-model regression check failed; verify the inference environment and assets")
        print(json.dumps({"status": "CALIBRATION_PRECHECK_PASSED", "model_id": result["model_id"],
                          "feature_count": 1176, "model_input_count": 17}))
        return 0
    if args.request is None or args.output is None:
        parser.error("Provide --check or both --request and --output")
    request = json.loads(args.request.read_text())
    result = predict(request["Smiles"], request["Eg_DFT_eV"])
    if request["model_identity"] != {key: result[key] for key in bundle_identity()}:
        raise ValueError("Model assets changed after the calibration request was prepared")
    result.update(status="SUCCESS", returncode=0, request_id=request["request_id"],
                  PID=request["PID"], Smiles=request["Smiles"], cache_key=request["cache_key"])
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temporary.replace(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
