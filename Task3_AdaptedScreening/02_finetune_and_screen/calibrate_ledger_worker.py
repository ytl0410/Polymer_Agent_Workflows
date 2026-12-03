"""Batch calibration in the isolated scikit-learn environment (no TensorFlow)."""

from ml_runtime import cpu_environment

import sys
import pandas as pd
from eg_calibration.inference import load_model, predict


def main():
    cpu_environment()
    loaded = load_model()
    frame = pd.read_csv(sys.argv[1])
    records = []
    for row in frame.to_dict("records"):
        result = predict(row["Smiles"], row["band_gap_eV"], loaded)
        records.append(dict(row_id=row["row_id"], Eg_calibrated_eV=result["Eg_calibrated_eV"],
            Eg_calibrated_std_eV=result["Eg_calibrated_std_eV"], Eg_correction_eV=result["Eg_correction_eV"],
            Eg_calibration_model_id=result["model_id"], Eg_calibration_warning="; ".join(result["warnings"])))
    pd.DataFrame(records).to_csv(sys.argv[2], index=False)


if __name__ == "__main__":
    main()
