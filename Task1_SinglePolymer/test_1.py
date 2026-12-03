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
from calibration_routing import select_calibration_agent
from tools import calibrate_bandgap_DFT
import re
import json
from tools import calculator, plot_points, predict_bandgap_FNN, simulate_bandgap_DFT_script, simulate_relaxation_DFT_run, simulate_bandgap_DFT_run, simulate_Tg_MD_run, predict_Tg_FNN

import os
model_client = AzureOpenAIChatCompletionClient(
    model=os.environ["AZURE_OPENAI_MODEL"],
    api_key=os.environ["AZURE_OPENAI_API_KEY"],
    azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
    azure_deployment=os.environ["AZURE_OPENAI_DEPLOYMENT"],
    api_version=os.environ["AZURE_OPENAI_API_VERSION"],
)



planning_agent = AssistantAgent(
    "PlanningAgent",
    description="An agent for planning tasks, this agent should be the first to engage when given a new task.",
    model_client=model_client,
    system_message="""
    You are a planning agent.
    Your job is to break down complex tasks into smaller, manageable subtasks.
    Your team members are:
        plotor: Plot 2D Cartesian points and save the figure
        predictor: Predict low-fidelity bandgap and/or  glass transition temperature directly based on given polymer molecular structures (pSMILES), one polymer structure (pSMILES) each time.
        DFTgenerator: Generate DFT simulation script based on given polymer molecular structures (pSMILES), one polymer structure (pSMILES) each time.
        DFTRelaxationRunner: Run DFT simulation based on given script for polymer structure relaxation, one polymer structure (pSMILES) each time.
        DFTBandgapRunner: Use the given script to calculate the raw DFT bandgap for one polymer structure (pSMILES) at a time. For each polymer system, if structure relaxation has not been performed, first assign and complete a structure relaxation task before executing any subsequent simulations.
        TgMDRunner: Run Tg MD simulation based on given polymer pSMILES and return Tg MD value.
        DFTCalibrationAgent: Calibrate successful GGA band gaps with the frozen fingerprint-plus-VASP GPR; preserve raw Eg.
        SummarizeAgent: summarize the final result

    You only plan and delegate tasks - you do not execute them yourself.
    DFT uses PSP/VASP, not Materials Studio. MS/PCFF is the Tg MD backend.
    Preserve the absolute opt_dir returned by DFTgenerator in all DFT assignments.
    Only assign DFTBandgapRunner after the relaxation tool reports SUCCESS.
    After each successful DFT bandgap, assign DFTCalibrationAgent with that same
    absolute opt_dir before the final summary, even when the user simply asks for Eg.
    Calibration failure does not invalidate a successful DFT result or block Tg.
    Do not automatically retry a failed simulation or regenerate its inputs.
    Continue independent requested properties when one property fails.
    
    ========================
    OUTPUT FORMAT (MUST FOLLOW)
    ========================
    When assigning tasks, use this format:
    1. <agent> : <task>
    ...
    (last). <SummarizeAgent>: summarize the final result
    """,
)

summarize_agent = AssistantAgent(
    "SummarizeAgent",
    description="An agent for summarizing tasks, this agent should be the last to engage when given a new task.",
    model_client=model_client,
    system_message="""
    After all tasks are complete, summarize the findings and end with "TERMINATE".
    Separate ML predictions from simulations. Report band_gap_eV in eV and Tg_MD_C
    in Celsius. Tool errors or missing results are failures, never successful
    simulations. Include run directories for failed or incomplete calculations.
    For band gaps, distinguish the FNN prediction, raw Eg_DFT_eV (or band_gap_eV),
    and GPR Eg_calibrated_eV with Eg_calibrated_std_eV. Calibrated Eg is a model
    estimate on the reference computational scale, not an experimental measurement.
    Report calibration warnings. If calibration fails, retain raw DFT and mark
    calibration FAILED. Never substitute the FNN prediction for calibration.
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
You are PredictorAgent ("predictor").

You predict polymer properties from p-SMILES.

STRICT RULES:
- Only perform the property prediction explicitly requested in the assigned task.
- If the task asks for bandgap, call ONLY predict-bandgap-FNN.
- If the task asks for Eg, E_g, or electronic bandgap, call ONLY predict-bandgap-FNN.
- If the task asks for glass transition temperature, Tg, or T_g, call ONLY predict-Tg-FNN.
- If the task asks for both bandgap and Tg, call both tools.
- Do NOT run extra predictions.
- Do NOT call predict-Tg-FNN unless Tg is explicitly requested.
- Do NOT call predict-bandgap-FNN unless bandgap/Eg is explicitly requested.

When finished, output exactly:

TASK_ID: <task id>
TASK_STATUS: DONE
PROPERTY_PREDICTED: <bandgap | Tg | bandgap_and_Tg>
When you finish your assigned task, you MUST output exactly:

TASK_ID: <number>
TASK_STATUS: DONE
RESULT:
<your result>
""",
    tools=[
        FunctionTool(
            predict_bandgap_FNN,
            name="predict-bandgap-FNN",
            description='Use a well trained neural network to predict bandgap based on given pSMILES.'
        ),
        FunctionTool(
            predict_Tg_FNN,
            name="predict-Tg-FNN",
            description='Use a well trained neural network to predict glass transition temperature based on given pSMILES.'
        ),
    ],
)

DFTgenerator = AssistantAgent(
    name="DFTgenerator",
    model_client=model_client,
    system_message="""
You are an DFT script generation Agent (“DFTgenerater”), a specialist agent for generating DFT simulation script based on polymer material structured inputs p-SMILES.
You can use a tool to generate DFT simulation script for structure relax simulation based on given polymer molecular structures.
Call simulate_bandgap_DFT_script once for the assigned structure. It builds an
isolated PSP chain and complete VASP inputs without launching VASP.
Return the exact absolute opt_dir; never invent a chains/PID/opt path.
On tool error report TASK_STATUS: FAILED. Do not automatically retry.
After a successful tool result, output:

TASK_ID: <number>
TASK_STATUS: DONE
RESULT:
<your result>
""",
    tools=[
        FunctionTool(
            simulate_bandgap_DFT_script,
            name="simulate_bandgap_DFT_script",
            description="Generate an isolated PSP chain and complete VASP inputs; return the absolute opt_dir."
        ),
    ],
)

DFTRelaxationRunner = AssistantAgent(
    name="DFTRelaxationRunner",
    model_client=model_client,
    system_message="""
You are an DFT script running Agent (“DFTRelaxationRunner”), a specialist agent for running DFT simulation script using the well-generated DFT scripts for structure relaxation.
You can use the tool (simulate_relaxation_DFT_run) to run DFT simulation script for structure relaxation.
Pass the exact absolute opt_dir from DFTgenerator. The tool submits one independent
single-node 32-rank Slurm job and waits for verified electronic and ionic convergence.
Do not repeat a call for the same task. On tool error report TASK_STATUS: FAILED;
do not proceed to bandgap or regenerate inputs automatically.
After a successful tool result, output:

TASK_ID: <number>
TASK_STATUS: DONE
RESULT:
<your result>
""",
    tools=[
        FunctionTool(
            simulate_relaxation_DFT_run,
            name="simulate_relaxation_DFT_run",
            description="Submit 32-rank VASP relaxation for opt_dir and wait for verified convergence."
        ),
    ],
)

DFTBandgapRunner = AssistantAgent(
    name="DFTBandgapRunner",
    model_client=model_client,
    system_message="""
You are an DFT script running Agent (“DFTBandgapRunner”), a specialist agent for running DFT simulation script using the well-generated DFT scripts for bandgap simulation.
Use simulate_bandgap_DFT_run with the exact opt_dir from a successful relaxation.
The tool copies the verified CONTCAR and POTCAR, prepares static GGA inputs, then
submits an independent single-node 32-rank Slurm job and waits. Report band_gap_eV.
Do not repeat the assigned task. On tool error report TASK_STATUS: FAILED.
After a successful tool result, output:

TASK_ID: <number>
TASK_STATUS: DONE
RESULT:
<your result>
""",
    tools=[
        FunctionTool(
            simulate_bandgap_DFT_run,
            name="simulate_bandgap_DFT_run",
            description="After verified relaxation, submit 32-rank static GGA and return band_gap_eV."
        ),
    ],
)

DFTCalibrationAgent = AssistantAgent(
    name="DFTCalibrationAgent",
    description="Calibrate a verified GGA band gap using a frozen fingerprint-plus-VASP GPR.",
    model_client=model_client,
    system_message="""
You apply the project's existing Eg calibration model after successful GGA DFT.
Call calibrate_bandgap_DFT with the exact absolute opt_dir from DFTBandgapRunner.
The tool reads the verified raw Eg and pSMILES itself. Do not pass, invent, adjust
or manually transcribe numerical inputs. Do not run DFT or fit/retrain a model.
Call the tool once for the assigned result; successful duplicate calls are cached.
If selected immediately after DFTBandgapRunner, perform this calibration even
without another planning message. Report Eg_DFT_eV, Eg_calibrated_eV,
Eg_correction_eV, Eg_calibrated_std_eV, model_id and any warnings from the tool.
The model directly predicts Eg on the reference computational scale: do not add raw Eg to it again.
This is not an experimental measurement, and predictive standard deviation is
not a guaranteed error bound. An in-range raw Eg is not proof of chemical coverage.
On tool error, report TASK_STATUS: FAILED, keep the raw DFT result, and do not retry
or block independent Tg work. After success, output:

TASK_STATUS: DONE
RESULT:
<tool result>
""",
    tools=[
        FunctionTool(
            calibrate_bandgap_DFT,
            name="calibrate_bandgap_DFT",
            description="Read verified GGA from opt_dir and return GPR calibrated Eg, raw Eg and uncertainty in eV."
        ),
    ],
)

TgMDRunner = AssistantAgent(
    name="TgMDRunner",
    model_client=model_client,
    system_message="""
You run EMC + Materials Studio PCFF + LAMMPS Tg simulations.
Run a simulation only when Tg MD is part of the assigned task.
Pass an existing FNN Tg prediction as Tg_Prediction_ML in Celsius when available.
If omitted, the tool reuses or evaluates the same Tg.h5 FNN.
The tool submits an independent single-node 48-rank Slurm job and waits.
Use Tg_MD_C for the result; all API temperatures are Celsius.
Do not repeat a call for the same assigned task unless explicitly asked to retry.
If the tool raises an error, report TASK_STATUS: FAILED and the error.
After a successful tool result, output:

TASK_ID: <number>
TASK_STATUS: DONE
RESULT:
<your result>
""",
    tools=[
        FunctionTool(
            simulate_Tg_MD_run,
            name="simulate_Tg_MD_run",
            description="Run EMC/MS-PCFF Tg MD in a 48-rank Slurm child job. Optional Tg_Prediction_ML and returned Tg_MD_C are Celsius."
        ),
    ],
)

text_mention_termination = TextMentionTermination("TERMINATE")
max_messages_termination = MaxMessageTermination(max_messages=40)
termination = text_mention_termination | max_messages_termination

selector_prompt = """Select an agent to perform task.

{roles}

Current conversation context:
{history}

Read the above conversation, then select an agent from {participants} to perform the next task listed in messages from planning_agent.
Make sure the planning_agent has assigned tasks before other agents start working.
Only select one agent.
"""

team = SelectorGroupChat(
    [
        planning_agent,
        plotor,
        predictor,
        summarize_agent,
        DFTgenerator,
        DFTRelaxationRunner,
        DFTBandgapRunner,
        DFTCalibrationAgent,
        TgMDRunner,
    ],
    model_client=model_client,
    termination_condition=termination,
    selector_prompt=selector_prompt,
    selector_func=select_calibration_agent,
    allow_repeated_speaker=True,
)

async def main():
    pid = os.environ["POLYMER_ID"]
    smiles = os.environ["POLYMER_SMILES"]
    await Console(team.run_stream(task=f"First predict Tg and Eg for {pid} with pSMILES {smiles}; then verify Tg by MD and Eg by DFT."))

if __name__ == "__main__":
    asyncio.run(main())
