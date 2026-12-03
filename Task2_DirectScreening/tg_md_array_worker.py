#!/usr/bin/env python3
"""Run one Tg MD manifest entry inside an independent Slurm array allocation."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import traceback


def _atomic_write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, default=str)
    os.replace(temporary, path)


def main() -> int:
    if len(sys.argv) != 3:
        raise SystemExit("Usage: tg_md_array_worker.py MANIFEST_JSON TASK_INDEX")

    manifest_path = Path(sys.argv[1]).expanduser().resolve()
    task_index = int(sys.argv[2])
    with manifest_path.open(encoding="utf-8") as handle:
        manifest = json.load(handle)

    workflow_dir = Path(manifest["workflow_dir"]).resolve()
    task = manifest["tasks"][task_index]
    result_path = Path(task["result_path"])
    sys.path.insert(0, str(workflow_dir))

    try:
        from tools import run_one_Tg_MD

        result = run_one_Tg_MD((
            task["row_index"],
            task["PID"],
            task["Smiles"],
            task["Tg_Prediction_ML"],
            str(workflow_dir),
            task["nslots_per_worker"],
        ))
    except Exception as exc:
        run_dir = workflow_dir / "batch_Tg_MD_runs" / task["PID"]
        result = {
            "row_index": task["row_index"],
            "PID": task["PID"],
            "Smiles": task["Smiles"],
            "Tg_Prediction_ML": task["Tg_Prediction_ML"],
            "Tg_MD_C": None,
            "returncode": 4,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
            "run_dir": str(run_dir),
            "stdout": str(run_dir / "Tg_MD.out"),
            "stderr": str(run_dir / "Tg_MD.err"),
        }

    result["slurm_array_job_id"] = os.environ.get("SLURM_ARRAY_JOB_ID")
    result["slurm_array_task_id"] = task_index
    _atomic_write_json(result_path, result)
    return 0 if int(result.get("returncode", 1)) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
