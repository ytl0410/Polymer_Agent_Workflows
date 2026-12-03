from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pandas as pd
from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.conditions import FunctionCallTermination, MaxMessageTermination
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.ui import Console
from autogen_core.tools import FunctionTool
from autogen_ext.models.openai import AzureOpenAIChatCompletionClient

from tools import analyze_candidate_library_tsne
from supplement_completion import SupplementCompletion


BASE_DIR = Path(__file__).resolve().parent
TG_TRAINING_CSV = BASE_DIR / "Tg.csv"
EG_TRAINING_CSV = BASE_DIR / "Eg.csv"
completion = SupplementCompletion()


import os
model_client = AzureOpenAIChatCompletionClient(
    model=os.environ["AZURE_OPENAI_MODEL"],
    api_key=os.environ["AZURE_OPENAI_API_KEY"],
    azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
    azure_deployment=os.environ["AZURE_OPENAI_DEPLOYMENT"],
    api_version=os.environ["AZURE_OPENAI_API_VERSION"],
)


def _combine_training_csvs(output_dir: Path) -> Path:
    frames = []
    for label, csv_path in [("Tg", TG_TRAINING_CSV), ("Eg", EG_TRAINING_CSV)]:
        if not csv_path.is_file():
            raise FileNotFoundError(f"{label} training CSV not found: {csv_path}")
        df = pd.read_csv(csv_path)
        if "Smiles" not in df.columns:
            raise ValueError(f"{label} training CSV must contain a 'Smiles' column: {csv_path}")
        df = df.copy()
        df["training_source"] = label
        frames.append(df)

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.drop_duplicates(subset=["Smiles"], keep="first")

    output_dir.mkdir(parents=True, exist_ok=True)
    combined_path = output_dir / "combined_training_Tg_Eg.csv"
    combined.to_csv(combined_path, index=False)
    return combined_path


def generate_supplement_dataset(
    csv_dir: str,
    n_representatives: int = 1000,
    max_tsne_points: int = 50000,
    random_state: int = 42,
) -> dict:
    """Generate a representative supplemental dataset using Tg.csv and Eg.csv as coverage references."""
    candidate_path = Path(csv_dir).expanduser()
    if not candidate_path.is_absolute():
        candidate_path = BASE_DIR / candidate_path
    candidate_path = candidate_path.resolve()

    def generate():
        analysis_dir = candidate_path.parent / "tsne_analysis"
        combined_training_csv = _combine_training_csvs(analysis_dir)
        return analyze_candidate_library_tsne(
            csv_dir=str(candidate_path),
            training_csv_dir=str(combined_training_csv),
            n_representatives=n_representatives,
            max_tsne_points=max_tsne_points,
            random_state=random_state,
        )

    return completion.run(candidate_path, n_representatives, max_tsne_points, generate)


TSNEAnalyzerAgent = AssistantAgent(
    name="TSNEAnalyzerAgent",
    model_client=model_client,
    description="Generate representative supplemental polymer structures for manual DFT+MD labeling.",
    system_message="""
You are TSNEAnalyzerAgent.

Your only task is to generate a supplemental representative polymer dataset for
manual DFT+MD simulations and future model fine-tuning.

You MUST call `generate-supplement-dataset` exactly once.

Use the candidate dataset path from the user as `csv_dir`.
The training coverage references are fixed:
- Tg training dataset: Tg.csv
- Eg training dataset: Eg.csv

The tool validates its output files. The application ends this workflow after
the tool returns; do not send further completion messages or repeat the call.
""",
    tools=[
        FunctionTool(
            generate_supplement_dataset,
            name="generate-supplement-dataset",
            description=(
                "Generate a representative supplemental polymer dataset using "
                "candidate-library t-SNE analysis and combined Tg.csv/Eg.csv "
                "training coverage."
            ),
        ),
    ],
    reflect_on_tool_use=False,
)


termination = FunctionCallTermination("generate-supplement-dataset") | MaxMessageTermination(max_messages=8)
team = RoundRobinGroupChat(
    [TSNEAnalyzerAgent],
    termination_condition=termination,
)


async def main() -> None:
    try:
        task_result = await Console(
            team.run_stream(
                task="Check the dataset polyimide.csv and generate supplement dataset"
            )
        )
        print("[STOP_REASON] " + str(task_result.stop_reason), flush=True)
        result = completion.require_success(task_result)
        print("[SUPPLEMENT_SUCCESS] " + json.dumps(result, allow_nan=False), flush=True)
    except Exception as exc:
        print(f"[SUPPLEMENT_FAILED] {type(exc).__name__}: {exc}", flush=True)
        raise
    finally:
        await model_client.close()


if __name__ == "__main__":
    asyncio.run(main())
