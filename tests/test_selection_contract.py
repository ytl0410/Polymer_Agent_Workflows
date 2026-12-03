import csv
import importlib.util
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "Task3_AdaptedScreening/01_select_representatives/supplement_completion.py"
spec = importlib.util.spec_from_file_location("selection_contract", PATH)
contract = importlib.util.module_from_spec(spec)
spec.loader.exec_module(contract)

def write(path, fields, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.input = self.base / "candidates.csv"
        self.row = dict(PID="PI_EXAMPLE", Smiles="*CC*")
        write(self.input, ["PID", "Smiles"], [self.row])
        self.directory = self.base / "tsne_analysis"
        self.directory.mkdir()
        self.reps = self.directory / "representative_candidates.csv"
        self.tsne = self.directory / "candidate_library_tsne.csv"

    def generate(self):
        point = dict(self.row, tsne_1=0, tsne_2=0, training_coverage_distance=0)
        representative = dict(point, Tg_Prediction_ML=100)
        embedding = dict(point, selected_representative=True)
        write(self.reps, list(representative), [representative])
        write(self.tsne, list(embedding), [embedding])
        return dict(supplemental_representative_csv=str(self.reps),
                    tsne_csv=str(self.tsne), uses_training_coverage=True,
                    num_valid_smiles=1, num_input_candidates=1, num_representatives=1)

    def test_success_and_no_second_call(self):
        guard = contract.SupplementCompletion()
        result = guard.run(self.input, 1, 1, self.generate)
        self.assertEqual(result["num_representatives"], 1)
        self.assertEqual(result["status"], "SUPPLEMENT_DATASET_VALIDATED")
        with self.assertRaises(RuntimeError):
            guard.run(self.input, 1, 1, self.generate)

    def test_identity_rejected(self):
        result = self.generate()
        self.reps.write_text(self.reps.read_text().replace("*CC*", "*CO*"))
        with self.assertRaises(ValueError):
            contract.validate_outputs(result, self.input, 1, 1,
                                      {key: None for key in ("supplemental_representative_csv", "tsne_csv")})

    def test_stale_files_rejected(self):
        result = self.generate()
        before = {key: contract._signature(Path(result[key]))
                  for key in ("supplemental_representative_csv", "tsne_csv")}
        with self.assertRaises(ValueError):
            contract.validate_outputs(result, self.input, 1, 1, before)

    def test_failed_call_stays_consumed(self):
        guard = contract.SupplementCompletion()
        def fail():
            raise ValueError("fixture failure")
        with self.assertRaises(ValueError):
            guard.run(self.input, 1, 1, fail)
        with self.assertRaises(RuntimeError):
            guard.run(self.input, 1, 1, self.generate)
