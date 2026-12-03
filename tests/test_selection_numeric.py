"""Exercise the real selection algorithm; only the Tg prediction is a fixture."""
import ast
import importlib.util
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "Task3_AdaptedScreening/01_select_representatives"
READY = all(importlib.util.find_spec(name) for name in ("numpy", "pandas", "rdkit", "sklearn"))

@unittest.skipUnless(READY, "Requires numpy, pandas, rdkit and scikit-learn")
class NumericalSelectionTests(unittest.TestCase):
    def test_fingerprint_selection_and_validated_handoff(self):
        import numpy as np
        import pandas as pd
        from rdkit import Chem, DataStructs
        from rdkit.Chem import AllChem
        from sklearn.cluster import MiniBatchKMeans
        from sklearn.manifold import TSNE
        from sklearn.neighbors import NearestNeighbors
        from typing import List, Optional
        # Compile the exact exported functions without importing TensorFlow.
        nodes = [node for node in ast.parse((SOURCE / "tools.py").read_text()).body
                 if isinstance(node, ast.FunctionDef) and node.name in
                 {"_morgan_bit_vectors", "analyze_candidate_library_tsne"}]
        namespace = dict(np=np, pd=pd, Chem=Chem, DataStructs=DataStructs,
                         AllChem=AllChem, MiniBatchKMeans=MiniBatchKMeans, TSNE=TSNE,
                         NearestNeighbors=NearestNeighbors, List=List,
                         Optional=Optional, Path=Path)
        namespace["_predict_tg"] = lambda frame: frame.__setitem__("Tg_Prediction_ML", 100.0)
        exec(compile(ast.Module(body=nodes, type_ignores=[]), "selection_functions", "exec"), namespace)
        spec = importlib.util.spec_from_file_location("completion", SOURCE / "supplement_completion.py")
        completion = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(completion)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            candidate = path / "candidate.csv"
            training = path / "training.csv"
            smiles = ["*CC*", "*CCC*", "*CCCC*", "*CO*", "*CCO*", "*CCN*",
                      "*CNC*", "*CS*", "*CCS*", "*C(F)C*", "*C(Cl)C*", "*c1ccc(*)cc1"]
            pd.DataFrame({"PID": [f"PI_TEST_{i}" for i in range(len(smiles))],
                          "Smiles": smiles}).to_csv(candidate, index=False)
            pd.DataFrame({"Smiles": smiles[:2]}).to_csv(training, index=False)
            guard = completion.SupplementCompletion()
            result = guard.run(candidate, 3, 10, lambda:
                namespace["analyze_candidate_library_tsne"](str(candidate), str(training), 3, 10, 42))
            self.assertGreaterEqual(result["num_representatives"], 1)
            self.assertLessEqual(result["num_representatives"], 3)
            self.assertEqual(result["num_tsne_rows"], 10)
            self.assertTrue(result["uses_training_coverage"])
