from ml_runtime import cpu_environment
cpu_environment()
from ml_workflow import ensure_models
from typing import Sequence
import re
from autogen_agentchat.messages import BaseAgentEvent, BaseChatMessage
from autogen_agentchat.teams import SelectorGroupChat

def _get_source(msg):
    # 兼容不同消息对象；大多数消息都有 source
    return getattr(msg, "source", None)

def _get_content(msg):
    content = getattr(msg, "content", "")
    if content is None:
        return ""
    return str(content)

def _latest_count_review(messages: Sequence[BaseAgentEvent | BaseChatMessage]) -> bool | None:
    """Return the tool's authoritative candidate-count decision."""
    for msg in reversed(messages):
        if _get_source(msg) != "MDResultExtractor":
            continue
        match = re.search(
            r"['\"]count_requirement_met['\"]\s*:\s*(true|false)",
            _get_content(msg),
            re.I,
        )
        if match:
            return match.group(1).lower() == "true"
    return None

def _latest_predictor_has_tool_result(
    messages: Sequence[BaseAgentEvent | BaseChatMessage],
) -> bool:
    """Only advance after predictor has supplied the predict-FNN output path."""
    for msg in reversed(messages):
        if _get_source(msg) != "predictor":
            continue
        content = _get_content(msg)
        return bool(
            re.search(r"['\"]pre_dir['\"]\s*[:=]", content, re.I)
            or "pred.csv" in content.lower()
        )
    return False


def _latest_agent_tool_failed(
    messages: Sequence[BaseAgentEvent | BaseChatMessage], source: str
) -> bool:
    """Inspect the latest contiguous agent turn for a failed tool result."""
    found_source = False
    for msg in reversed(messages):
        if _get_source(msg) != source:
            if found_source:
                break
            continue
        found_source = True
        content = getattr(msg, "content", None)
        items = content if isinstance(content, list) else [content]
        for item in items:
            if getattr(item, "is_error", False):
                return True
            text = str(item)
            if re.search(r"\bis_error\s*[=:]\s*True\b", text, re.I):
                return True
    return False


def selector_func(messages: Sequence[BaseAgentEvent | BaseChatMessage]) -> str | None:
    """
    严格控制发言顺序：
    user -> predictor
    predictor -> ScreenerAgent
    ScreenerAgent -> DFTgenerator
    DFTgenerator -> DFTRelaxationRunner
    DFTRelaxationRunner -> DFTBandgapRunner
    DFTBandgapRunner -> DFTResultExtractor
    DFTResultExtractor -> MDRunnerAgent
    MDRunnerAgent -> MDResultExtractor
    MDResultExtractor -> deterministic count review -> SummarizeAgent or RetrainAgent
    Reviewer -> SummarizeAgent or RetrainAgent  # legacy-output fallback
    RetrainAgent -> predictor
    SummarizeAgent -> None  # 交给 termination 结束
    """

    if not messages:
        return "PlanningAgent"

    last_msg = messages[-1]
    last_source = _get_source(last_msg)
    last_content = _get_content(last_msg)

    # 用户一开始提任务后，先让 PlanningAgent 出计划
    if last_source == "user":
#        return "PlanningAgent"
        return "predictor"
    # 固定主流程
#    if last_source == "PlanningAgent":
#        return "predictor"

    if last_source == "predictor":
        # A prose-only predictor response must not skip the required tool call.
        if not _latest_predictor_has_tool_result(messages):
            return "predictor"
        return "ScreenerAgent"

    if last_source == "ScreenerAgent":
        return "DFTgenerator"

    if last_source == "DFTgenerator":
        if _latest_agent_tool_failed(messages, last_source):
            return "SummarizeAgent"
        return "DFTRelaxationRunner"

    if last_source == "DFTRelaxationRunner":
        if _latest_agent_tool_failed(messages, last_source):
            return "SummarizeAgent"
        return "DFTBandgapRunner"

    if last_source == "DFTBandgapRunner":
        if _latest_agent_tool_failed(messages, last_source):
            return "SummarizeAgent"
        return "DFTResultExtractor"

    if last_source == "DFTResultExtractor":
        if _latest_agent_tool_failed(messages, last_source):
            return "SummarizeAgent"
        return "MDRunnerAgent"

    if last_source == "MDRunnerAgent":
        if _latest_agent_tool_failed(messages, last_source):
            return "SummarizeAgent"
        return "MDResultExtractor"

    if last_source == "MDResultExtractor":
        count_requirement_met = _latest_count_review(messages)
        if count_requirement_met is True:
            return "SummarizeAgent"
        if count_requirement_met is False:
            return "RetrainAgent"
        return "Reviewer"

    # Reviewer 决定分支
    if last_source == "Reviewer":
        count_requirement_met = _latest_count_review(messages)
        if count_requirement_met is True:
            return "SummarizeAgent"
        if count_requirement_met is False:
            return "RetrainAgent"

        text = last_content.lower()

        # 你现在 reviewer 的 prompt 约定：
        # satisfied -> "1. <SummarizeAgent>: summarize the final result"
        # not satisfied -> 包含 RetrainAgent 和 PlanningAgent
        if "summarizeagent" in text:
            return "SummarizeAgent"
        
        return "RetrainAgent"

        # 如果 reviewer 输出不规范，保守回到 PlanningAgent
        # return "PlanningAgent"

    # 重训练完成后，强制回 PlanningAgent 开新一轮
    if last_source == "RetrainAgent":
        if _latest_agent_tool_failed(messages, last_source):
            return "SummarizeAgent"
        return "predictor"

    # summarize 后交给 termination 停止
    if last_source == "SummarizeAgent":
        return None

    # 兜底：交给模型选，或者你也可以直接 return "PlanningAgent"
    return None

from typing import List, Sequence
import asyncio
from autogen_agentchat.agents import AssistantAgent, UserProxyAgent
from autogen_agentchat.conditions import MaxMessageTermination, TextMentionTermination
from autogen_agentchat.messages import BaseAgentEvent, BaseChatMessage
from autogen_agentchat.teams import SelectorGroupChat
from autogen_agentchat.ui import Console
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_ext.models.openai import AzureOpenAIChatCompletionClient
from autogen_core.tools import FunctionTool

from tools import calculator, plot_points, predict_FNN, simulate_bandgap_DFT_script, simulate_relaxation_DFT_run, simulate_bandgap_DFT_run, retrain_models_FNN, screen_candidate, screen_dft_results, simulate_Tg_MD_batch, screen_md_results

import os
model_client = AzureOpenAIChatCompletionClient(
    model=os.environ["AZURE_OPENAI_MODEL"],
    api_key=os.environ["AZURE_OPENAI_API_KEY"],
    azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
    azure_deployment=os.environ["AZURE_OPENAI_DEPLOYMENT"],
    api_version=os.environ["AZURE_OPENAI_API_VERSION"],
)




DFTResultExtractor = AssistantAgent(
    name="DFTResultExtractor",
    model_client=model_client,
    description="Extract and structure DFT results using tool",
    system_message="""
You are DFTResultExtractor.

You MUST use the tool `screen-dft-results` to create the input CSV for Tg MD simulation.

========================
HOW TO USE THE TOOL
========================

When calling the tool:
- Extract only the band gap constraints from the user's requirements
- Map them to tool inputs:

  - eg_min: minimum band gap
  - eg_max: maximum band gap

- If a constraint is not specified, leave it as None

Example:
If user requires:
- Tg > 300
- band gap > 2.0 eV

Call:
screen-dft-results(eg_min=2.0)

The tool selects rows whose DFT band gap satisfies the user's band gap
requirements and whose Tg_MD_C result is empty. It writes a CSV containing PID,
Smiles, DFT band gap, and Tg_Prediction_ML in Celsius. Pass the returned
`md_input_csv` path to MDRunnerAgent.

========================
STRICT RULES
========================

- You MUST call the tool
""",
    tools=[
        FunctionTool(
            screen_dft_results,
            name="screen-dft-results",
            description=(
                "Create the Tg MD input CSV from DFT results.\n\n"
                "Parameters:\n"
                "- eg_min (float): minimum band gap (eV)\n"
                "- eg_max (float): maximum band gap (eV)\n"
                "The tool calibrates valid raw DFT gaps, then filters Eg_calibrated_eV. "
                "The output CSV retains raw Bandgap_DFT, Eg_calibrated_eV, and predicted "
                "Tg in Celsius for candidates with an acceptable calibrated band gap "
                "and no Tg_MD_C result.\n"
            ),
        ),
    ],
)

MDRunnerAgent = AssistantAgent(
    name="MDRunnerAgent",
    model_client=model_client,
    description="Run Tg MD simulations for candidates that passed DFT band gap screening.",
    system_message="""
You are MDRunnerAgent.

You MUST call `simulate-Tg-MD-batch` exactly once using the `md_input_csv`
returned by DFTResultExtractor as the `csv_path` argument.

Do not use simulation_sum.csv directly. Do not rerun DFT screening. After the MD batch
finishes, pass the returned MD simulation results to MDResultExtractor.
""",
    tools=[
        FunctionTool(
            simulate_Tg_MD_batch,
            name="simulate-Tg-MD-batch",
            description=(
                "Run Tg MD simulations in batch. The required `csv_path` must be "
                "the PID/Smiles CSV returned by DFTResultExtractor. Inside Slurm, "
                "the tool submits one independent child job-array element per PID, "
                "using exactly 48 MPI ranks on one node per PID. Each element "
                "runs EMC + Materials Studio PCFF preparation and LAMMPS cooling "
                "around the CSV Tg prediction, waits for all elements, and then "
                "returns Tg_MD_C results in Celsius."
            ),
        ),
    ],
)

MDResultExtractor = AssistantAgent(
    name="MDResultExtractor",
    model_client=model_client,
    description="Extract and summarize Tg MD candidates that satisfy the user's criteria.",
    system_message="""
You are MDResultExtractor.

You MUST use the tool `screen-md-results` to extract candidates that satisfy the user's criteria after MD simulation.

========================
HOW TO USE THE TOOL
========================

When calling the tool:
- Extract constraints from the user's requirements
- Map them to tool inputs:

  - tg_min: minimum Tg in Celsius, compared with Tg_MD_C
  - tg_max: maximum Tg in Celsius, compared with Tg_MD_C
  - eg_min: minimum calibrated bandgap on the reference computational scale in eV
  - eg_max: maximum calibrated bandgap on the reference computational scale in eV
  - top_k: number of candidates requested by the user

- If a constraint is not specified, leave it as None.
- You MUST pass top_k explicitly. For "find 5", pass top_k=5.

Example:
If user requires:
- Tg > 100 C
- band gap > 2.0 eV

Pass Celsius values exactly as supplied by the user. For example, "Tg > 220 C"
means tg_min=220. The tool compares this value with Tg_MD_C. The tool, not
Reviewer, is solely responsible for applying those thresholds.

========================
STRICT RULES
========================

- You MUST call the tool.
- Return the complete tool output unchanged.
- The tool output's `count_requirement_met` field is authoritative.
""",
    tools=[
        FunctionTool(
            screen_md_results,
            name="screen-md-results",
            description=(
                "Filter MD Tg results and DFT Eg results from the simulation sumission CSV (simulation_sum.csv).\n\n"
                "Parameters:\n"
                "- tg_min (float): minimum Tg in Celsius, compared with Tg_MD_C\n"
                "- tg_max (float): maximum Tg in Celsius, compared with Tg_MD_C\n"
                "- eg_min (float): minimum band gap (eV)\n"
                "- eg_max (float): maximum band gap (eV)\n"
                "- top_k (int): number of candidates to return\n"
            ),
        ),
    ],
)

reviewer = AssistantAgent(
    name="Reviewer",
    model_client=model_client,
    description="A gatekeeper agent that decides whether to re-plan or finalize.",
    system_message="""
You are Reviewer.
The overall workflow is iterative, so you may be invoked multiple times. The simulation results produced by previous agents may differ at each iteration. Therefore, each time you are called, you only need to review the most recent results.
You receive:
- A structured result produced by MDResultExtractor. Its candidates have already
  passed all requested Tg and band-gap filters.
- The user's acceptance criteria

Your only job is to review whether enough filtered candidates were returned.

CRITICAL REQUIREMENTS:
- Never compare, reinterpret, convert, or filter Tg or band-gap values.
- Never reason about units.
- Never remove any candidate returned by MDResultExtractor.
- Use only `count_requirement_met`, which was computed from
  `matching_candidate_count >= requested_candidate_count`.

Decision logic:
- If `count_requirement_met` is true, output exactly:
  1. <SummarizeAgent>: summarize the final result
- If `count_requirement_met` is false, output exactly:
  1. <RetrainAgent>: Update the prediction models with the DFT simulation results

Never output your own candidate count. Never run tools. Never generate new plans.
""",
)

RetrainAgent = AssistantAgent(
    "RetrainAgent",
    description="Fine-tune both models on complete supplemental and cumulative successful simulation data using CPU, Dropout=0.1 and constant LR=1e-4.",
    model_client=model_client,
    system_message="""
You are RetrainAgent, a specialist agent responsible for improving the Eg and Tg
ML prediction models using calibrated bandgap and MD Tg results.
The overall workflow is iterative, so you may be invoked multiple times. The input path remains the same across iterations, but the file contents will be updated by other agents. Therefore, each time you are called, you only need to perform the same retraining procedure on the files located in the given path.
Your responsibility:
Use the full supplemental datasets plus new successful simulation labels to
fine-tune both original models on CPU. Eg labels are calibrated estimates on the
reference computational scale, and Tg labels are Tg_MD_C. Use Dropout=0.1 and constant learning rate 1e-4.
The tool selects an epoch count with internal validation, then refits all rows.
It does not sample historical Eg.csv or Tg.csv data. Identical inputs reuse the
completed models. Startup fine-tuning is enforced before the first prediction.

You have access to the following tool:
- retrain-models-FNN: sequentially retrain Eg and Tg using simulation_sum.csv.

========================
RULES
========================
1. When retraining is required, call `retrain-models-FNN` exactly once.
2. Do not call separate Eg or Tg retraining tools.
3. After the retraining process is completed, you MUST hand control back to predictor.
4. Do NOT continue planning or executing further tasks yourself.
5. Do NOT delegate tasks to other agents except returning control to predictor.

========================
OUTPUT FORMAT
========================
After the retraining is finished, your final message MUST end with:

Next step: <predictor> should update the prediction results based on the improved model for the user's input candidate library.
    """,
    tools=[
        FunctionTool(
            retrain_models_FNN,
            name="retrain-models-FNN",
            description=(
                "Sequentially fine-tune Eg_o.h5 and Tg_o.h5 on all supplemental "
                "and cumulative valid simulation rows, CPU only, dropout=0.1, "
                "constant LR=1e-4; activate the pair only after both succeed."
            ),
        ),
    ],
)

FINAL_DESIGN_COUNT = 3
SIMULATION_POOL_PER_TARGET = 8
SIMULATION_POOL_SIZE = FINAL_DESIGN_COUNT * SIMULATION_POOL_PER_TARGET


def screen_simulation_pool(
    pre_dir: str, tg_min: float | None = None, tg_max: float | None = None,
    eg_min: float | None = None, eg_max: float | None = None,
    top_k: int = SIMULATION_POOL_SIZE, *, tg_pred_col: str = "Tg_Prediction_ML",
    eg_pred_col: str = "Eg_Prediction_ML",
) -> dict:
    # A planning error must not silently shrink or expand this experiment's pool.
    if top_k != SIMULATION_POOL_SIZE:
        print(f"[SCREEN] Using configured simulation limit {SIMULATION_POOL_SIZE} (agent supplied {top_k})", flush=True)
    return screen_candidate(pre_dir, tg_min, tg_max, eg_min, eg_max, SIMULATION_POOL_SIZE,
                            tg_pred_col=tg_pred_col, eg_pred_col=eg_pred_col)


ScreenerAgent = AssistantAgent(
    "ScreenerAgent",
    description="Screen candidates based on ML predictions saved in pre_dir and the user's criteria.",
    model_client=model_client,
    system_message=f"""
    You are ScreenerAgent, a specialist agent for screening polymer candidates using ML prediction results.
    The overall workflow is iterative, so you may be invoked multiple times. Each invocation may use a different input path, where the number following 'iteration_' indicates the current cycle or round of the loop. The prediction results may also come from different models, so each time you are called, you only need to perform the same screening procedure on the files located in the provided path.
    You can use tool `screen-candidate` to deal with the prediction results (in a .csv file) and identify promising candidates based on the user's criteria.

    You MUST call `screen-candidate` exactly once on every invocation. Do not
    respond with prose before the call, and never repeat the call with the same
    or different arguments.

IMPORTANT STRATEGY:
- The user may request N final candidates.
- You MUST NOT set top_k = N directly.
- Instead, you MUST set:
      top_k = {SIMULATION_POOL_PER_TARGET} times N
  For this run, N = {FINAL_DESIGN_COUNT}; pass top_k={SIMULATION_POOL_SIZE}.
- This is to ensure enough candidates pass to DFT, increasing the chance that the final DFT results contain at least N valid candidates.

Tool you must use
-----------------
Name: screen-candidate

Signature (inputs):
- pre_dir: str
- tg_min: float | None
- tg_max: float | None
- eg_min: float | None
- eg_max: float | None
- top_k: int

    Meaning:
- pre_dir MUST be copied exactly from the latest predictor tool result's
  `pre_dir` field. Never use the user's original input datasset and never use
  the predictor result's `input_csv` field. `input_csv` is the model input;
  `pre_dir` is the prediction output that this tool must screen.
- tg_min/tg_max are bounds on `Tg_Prediction_ML` in the CSV.
- eg_min/eg_max are bounds on `Eg_Prediction_ML` in the CSV.
- If a bound is None, that bound is not applied.
- top_k is how many candidates to keep after filtering (sorted by predicted Eg descending by default).

Output:
- The tool returns exactly ONE string: the path to a screened CSV file containing only the selected candidates.
    """,
    tools=[
        FunctionTool(
            screen_simulation_pool,
            name="screen-candidate",
            description="""
You are ScreenerAgent. Screen candidates in the latest predictor output CSV using numeric bounds. Copy `pre_dir` exactly from the latest predict-FNN result; never pass its `input_csv` and never pass user's input dataset. Inputs: pre_dir, tg_min/tg_max, eg_min/eg_max, top_k. Uses `Tg_Prediction_ML` and `Eg_Prediction_ML`.
Your only responsibility is to screen prediction results and output the filtered candidate file.
You MUST call this tool exactly once per ScreenerAgent invocation. Never issue a duplicate tool call.
After finishing your task, you MUST hand off control to DFTgenerator.
Do NOT call predictor again.
Do NOT re-run prediction on screened files.
Do NOT plan next steps yourself.

Your final response must end with:
Next step: <DFTgenerator> should generate DFT simulation scripts based on the filtered polymer structures.
            
            """
        ),
    ],
)

summarize_agent = AssistantAgent(
    "SummarizeAgent",
    description="An agent for summarizing tasks, this agent should be the last to engage when given a new task.",
    model_client=model_client,
    system_message="""
    After all tasks are complete, summarize the findings and end with "TERMINATE".
    If the latest simulation or extraction tool failed, report the failed stage
    and its actual error, do not claim that screening completed, and then end
    with "TERMINATE".
    Treat the latest MDResultExtractor candidate list as authoritative. Report
    every returned candidate exactly once; never reapply property filters or
    change the candidate count. Report MD Tg in Celsius using Tg_MD_C when that
    field is available, and label units explicitly.
    Report raw band_gap_eV separately from Eg_calibrated_eV and its standard
    deviation. Screening uses Eg_calibrated_eV. It is a model estimate on the
    reference computational scale, not an experimental measurement. Include
    any calibration warnings and never add the raw value to calibrated Eg.
    """,
)

plotor = AssistantAgent(
    name="plotor",
    model_client=model_client,
    system_message=(
        "You are a plot assistant. "
        "You can use tools to calculate or plot points. "
    ),
    tools=[
        FunctionTool(
            calculator,
            name="calculator",
            description="Perform basic arithmetic operations."
        ),
        FunctionTool(
            plot_points,
            name="plot",
            description="Plot 2D Cartesian points and save the figure."
        ),
    ],
)

predictor = AssistantAgent(
    name="predictor",
    model_client=model_client,
    system_message="""
You are PredictorAgent (predictor). You predict Tg and band gap from the
original polymer-library CSV supplied by the user.

You MUST call `predict-FNN` exactly once on every invocation, including after
retraining. Its input is always the project-level user's input dataset; never choose
an intermediate screened, DFT, or MD CSV from the conversation. Do not write a
prose response before the tool call. After the tool returns, respond only with
its returned `pre_dir` path; do not report candidate properties, values, or
units yourself.
""",
    tools=[
        FunctionTool(
            predict_FNN,
            name="predict-FNN",
            description=(
                "Required once per predictor invocation. Predict Tg and band gap from "
                "the project-level user's input dataset. The csv_dir argument is "
                "accepted for compatibility but the tool always uses the input dataset; "
                "return the newly created pre_dir."
            )
        ),
    ],
)

DFTgenerator = AssistantAgent(
    name="DFTgenerator",
    model_client=model_client,
    system_message=(
        "You are an DFT script generation Agent (“DFTgenerater”), a specialist agent for generating DFT simulation script based on polymer material structured inputs p-SMILES."
        "The overall workflow is iterative, so you may be invoked multiple times. Each time, you will receive a different input path. Therefore, for every invocation, you only need to repeat the same procedure on the given path, and then pass the output file path returned by the tool to the next agent in the workflow."
        "You can use a tool to generate DFT simulation script for structure relax and bandgap simulation based on given polymer molecular structures."
    ),
    tools=[
        FunctionTool(
            simulate_bandgap_DFT_script,
            name="simulate_bandgap_DFT_script",
            description="Generate a simulation script to calculate the raw DFT bandgap for the given pSMILES."
        ),
    ],
)

DFTRelaxationRunner = AssistantAgent(
    name="DFTRelaxationRunner",
    model_client=model_client,
    system_message=(
        "You are an DFT script running Agent (“DFTRelaxationRunner”), a specialist agent for running DFT simulation script using the well-generated DFT scripts for structure relaxation."
        "The overall workflow is iterative, so you may be invoked multiple times. Each time, you will receive a different input path. Therefore, for every invocation, you only need to repeat the same procedure on the given path, and then pass the output file path returned by the tool to the next agent in the workflow."
        "You can use the tool (simulate_relaxation_DFT_run) to run DFT simulation script for structure relaxation."
    ),
    tools=[
        FunctionTool(
            simulate_relaxation_DFT_run,
            name="simulate_relaxation_DFT_run",
            description=(
                "Submit every prepared VASP relaxation as an independent Slurm "
                "array element using exactly 32 MPI ranks, wait for completion, "
                "and return the collected results."
            )
        ),
    ],
)

DFTBandgapRunner = AssistantAgent(
    name="DFTBandgapRunner",
    model_client=model_client,
    system_message=(
        "You are an DFT script running Agent (“DFTBandgapRunner”), a specialist agent for running DFT simulation script using the well-generated DFT scripts for bandgap simulation."
        "The overall workflow is iterative, so you may be invoked multiple times. For each invocation, retrieve both required inputs from the current iteration's conversation history: "
        "`chains_dir` from DFTRelaxationRunner and `pre_dir` from predictor. "
        "You MUST call `simulate_bandgap_DFT_run` with both arguments: "
        "`simulate_bandgap_DFT_run(chains_dir=<current chains directory>, pre_dir=<current prediction CSV>)`. "
        "Do not omit either argument or use paths from an earlier iteration. "
        "After the tool completes, pass its simulation output to DFTResultExtractor."
    ),
    tools=[
        FunctionTool(
            simulate_bandgap_DFT_run,
            name="simulate_bandgap_DFT_run",
            description=(
                "Prepare and submit every VASP band-gap calculation as an independent "
                "Slurm array element using exactly 32 MPI ranks, then wait for all results. "
                "Both inputs are required: `chains_dir` is the current iteration's directory returned by "
                "DFTRelaxationRunner, and `pre_dir` is the current iteration's prediction CSV returned by predictor."
            )
        ),
    ],
)

text_mention_termination = TextMentionTermination("TERMINATE")
max_messages_termination = MaxMessageTermination(max_messages=400)
termination = text_mention_termination | max_messages_termination

selector_prompt = """Select an agent to perform task.

{roles}

Current conversation context:
{history}

RULES (must follow):
- If the conversation does NOT yet contain an assignment list starting with "1." (e.g., "1. agent : task"),
  you MUST select PlanningAgent.
- Otherwise, select the single most appropriate agent to execute the next assigned task.
- Never select an executor before PlanningAgent has produced the assignment list.

Choose ONE from {participants}.
Only select one agent.
"""
team = SelectorGroupChat(
    [predictor,summarize_agent, DFTgenerator, DFTRelaxationRunner, DFTBandgapRunner, MDRunnerAgent, MDResultExtractor, RetrainAgent, reviewer, ScreenerAgent, DFTResultExtractor],
    model_client=model_client,
    termination_condition=termination,
    selector_func=selector_func,
    allow_repeated_speaker=True,  # Lets the selector retry a prose-only predictor response.
)

async def main():
    print(ensure_models(), flush=True)
    await Console(team.run_stream(task=f"Check the candidate library polyimide.csv and find {FINAL_DESIGN_COUNT} promising structures with Tg>250 C and Eg>3.0 eV"))

if __name__ == "__main__":
    asyncio.run(main())
