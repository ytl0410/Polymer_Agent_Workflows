"""Validate generated selection artifacts before accepting workflow success."""

from collections import Counter
import csv
import hashlib
import math
from pathlib import Path
import threading

TOOL_NAME = "generate-supplement-dataset"


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _signature(path):
    if not path.exists():
        return None
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def _read_csv(path, required):
    if not path.is_file() or not path.stat().st_size:
        raise ValueError(f"Missing or empty output CSV: {path}")
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        columns = reader.fieldnames or []
        if len(set(columns)) != len(columns) or not set(required).issubset(columns):
            raise ValueError(f"Invalid columns in {path.name}; required: {sorted(required)}")
        rows = list(reader)
    if not rows or any(None in row or any(value is None for value in row.values()) for row in rows):
        raise ValueError(f"Empty or malformed rows in {path.name}")
    return rows, columns


def _identity(row):
    if not row["PID"].strip() or not row["Smiles"].strip():
        raise ValueError("PID and Smiles must not be empty")
    return row["PID"], row["Smiles"]


def _number(row, column, nonnegative=False):
    value = float(row[column])
    if not math.isfinite(value) or (nonnegative and value < 0):
        raise ValueError(f"Invalid {column} for {row.get('PID')}")
    return value


def _positive_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def validate_outputs(result, candidate_path, requested_count, max_tsne_points, before):
    if not isinstance(result, dict) or result.get("uses_training_coverage") is not True:
        raise ValueError("The tool must return a result using the fixed training coverage references")
    candidate_path = Path(candidate_path).resolve()
    directory = candidate_path.parent / "tsne_analysis"
    expected = {"supplemental_representative_csv": directory / "representative_candidates.csv",
                "tsne_csv": directory / "candidate_library_tsne.csv"}
    for key, path in expected.items():
        returned = Path(result[key]).expanduser().resolve()
        if returned != path.resolve():
            raise ValueError(f"Unexpected {key}: {returned}")
        if _signature(path) == before[key]:
            raise ValueError(f"Output was not refreshed by this invocation: {path}")

    candidates, columns = _read_csv(candidate_path, {"Smiles"})
    if "PID" not in columns:
        for index, row in enumerate(candidates):
            row["PID"] = f"candidate_{index}"
    candidate_pairs = Counter((row["PID"], row["Smiles"]) for row in candidates)
    required = {"PID", "Smiles", "tsne_1", "tsne_2", "training_coverage_distance"}
    representatives, _ = _read_csv(expected["supplemental_representative_csv"], required | {"Tg_Prediction_ML"})
    embedding, _ = _read_csv(expected["tsne_csv"], required | {"selected_representative"})
    valid_count = _positive_integer(result["num_valid_smiles"], "num_valid_smiles")
    actual_count = _positive_integer(result["num_representatives"], "num_representatives")
    if result.get("num_input_candidates") != len(candidates) or valid_count > len(candidates):
        raise ValueError("Returned candidate counts do not match the input library")
    limit = min(requested_count, valid_count)
    if len(representatives) != actual_count or actual_count > limit:
        raise ValueError(f"Representative count {len(representatives)} disagrees with metadata or exceeds {limit}")
    if len(embedding) != max(actual_count, min(max_tsne_points, valid_count)):
        raise ValueError("t-SNE row count does not match the requested sampling settings")

    for rows in (representatives, embedding):
        pairs = Counter(_identity(row) for row in rows)
        if pairs - candidate_pairs:
            raise ValueError("Output contains structures absent from the input candidate library")
        for row in rows:
            _number(row, "tsne_1")
            _number(row, "tsne_2")
            _number(row, "training_coverage_distance", nonnegative=True)
    for row in representatives:
        _number(row, "Tg_Prediction_ML")
    selected = []
    for row in embedding:
        flag = row["selected_representative"].lower()
        if flag not in {"true", "false", "1", "0"}:
            raise ValueError("Invalid selected_representative flag")
        if flag in {"true", "1"}:
            selected.append(row)
    def point(row):
        return (*_identity(row), float(row["tsne_1"]), float(row["tsne_2"]),
                float(row["training_coverage_distance"]))
    selected_points = sorted(map(point, selected))
    representative_points = sorted(map(point, representatives))
    # pandas serializes float32 t-SNE columns with less precision than Python floats.
    if len(selected_points) != len(representative_points) or any(
        first[:2] != second[:2] or not all(
            math.isclose(x, y, rel_tol=1e-6, abs_tol=1e-6)
            for x, y in zip(first[2:], second[2:])
        )
        for first, second in zip(selected_points, representative_points)
    ):
        raise ValueError("Representative rows and marked t-SNE rows do not match")

    return {"status": "SUPPLEMENT_DATASET_VALIDATED",
            **{key: str(path.resolve()) for key, path in expected.items()},
            "uses_training_coverage": True, "num_representatives": actual_count,
            "requested_representatives": requested_count,
            "num_tsne_rows": len(embedding),
            "output_sha256": {key: _sha256(path) for key, path in expected.items()}}


class SupplementCompletion:
    """One generation attempt per workflow; success is never inferred from prose."""

    def __init__(self):
        self._lock = threading.Lock()
        self.started = False
        self.result = None
        self.error = None

    def run(self, candidate_path, requested_count, max_tsne_points, operation):
        with self._lock:
            if self.started:
                raise RuntimeError("The selection tool has already been called; automatic reruns are blocked")
            self.started = True
        try:
            _positive_integer(requested_count, "n_representatives")
            _positive_integer(max_tsne_points, "max_tsne_points")
            candidate_path = Path(candidate_path).resolve()
            input_sha = _sha256(candidate_path)
            directory = candidate_path.parent / "tsne_analysis"
            before = {"supplemental_representative_csv": _signature(directory / "representative_candidates.csv"),
                      "tsne_csv": _signature(directory / "candidate_library_tsne.csv")}
            raw = operation()
            if _sha256(candidate_path) != input_sha:
                raise ValueError("Input candidate library changed during generation")
            self.result = validate_outputs(raw, candidate_path, requested_count, max_tsne_points, before)
            return dict(self.result)
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            raise

    def require_success(self, task_result):
        from autogen_agentchat.messages import ToolCallExecutionEvent
        executions = [item for message in task_result.messages if isinstance(message, ToolCallExecutionEvent)
                      for item in message.content if item.name == TOOL_NAME]
        if len(executions) != 1 or executions[0].is_error:
            raise RuntimeError("Supplement dataset FAILED: expected one successful tool execution; "
                               f"stop_reason={task_result.stop_reason}; error={self.error or 'see tool execution event'}")
        if self.result is None:
            raise RuntimeError(f"Supplement dataset FAILED: no validated tool result; error={self.error}")
        for key, checksum in self.result["output_sha256"].items():
            if _sha256(Path(self.result[key])) != checksum:
                raise RuntimeError("Supplement dataset FAILED: validated output changed before completion")
        return dict(self.result)
