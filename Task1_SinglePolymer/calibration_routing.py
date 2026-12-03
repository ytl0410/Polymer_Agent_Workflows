"""Prioritize calibration after a successful DFT tool, not an LLM success claim."""

import ast
import json


def select_calibration_agent(messages):
    if not messages or messages[-1].source != "DFTBandgapRunner":
        return None
    for message in reversed(messages):
        if message.source != "DFTBandgapRunner":
            break
        if getattr(message, "type", type(message).__name__) != "ToolCallExecutionEvent":
            continue
        for call in message.content:
            if call.name != "simulate_bandgap_DFT_run" or call.is_error:
                continue
            try:
                try:
                    result = json.loads(call.content)
                except ValueError:
                    result = ast.literal_eval(call.content)
            except (ValueError, SyntaxError, TypeError):
                continue
            if (isinstance(result, dict) and result.get("status") == "SUCCESS"
                    and result.get("returncode") == 0 and result.get("stage") == "bandgap"
                    and result.get("scheduler_confirmed") is True):
                return "DFTCalibrationAgent"
        return None
    return None
