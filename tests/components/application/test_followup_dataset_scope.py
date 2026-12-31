"""Test contract: a follow-up preserves selected datasets after large tool output.

How: compact a seeded conversation, run the real model with the production
instructions, and inspect its scientific-tool arguments. Tool results are canned;
this tests scope selection, not computation, provider execution, or scientific quality.
"""

import json
from pathlib import Path

import pytest

from evals.session_runner import _bounded_completed_history
from opal.core_utils import agent_loop, llm_credentials_configured
from opal.tool_executors import TOOL_DEFINITIONS

pytestmark = [pytest.mark.regression, pytest.mark.eval_core,
              pytest.mark.skipif(not llm_credentials_configured(),
                                 reason="LLM credentials required")]


def _record_scientific_selection(calls):
    def execute(name, arguments):
        calls.append(dict(name=name, arguments=arguments))
        return json.dumps({"status": "completed", "scope": arguments,
                           "content": "The requested comparison is complete."})
    return execute


def test_followup_uses_selected_pair_after_large_tool_transcript():
    """The real model requests comparisons for alpha and beta without adding the available gamma dataset."""
    history = [
        {"role": "user", "content": "For this analysis use alpha.csv and beta.csv. First run QC on those two."},
        {"role": "assistant", "tool_calls": [{"name": "workspace_files", "arguments": {"op": "list"},
          "result": "alpha.csv beta.csv gamma.csv " + "inventory detail " * 6000}]},
        {"role": "assistant", "content": "QC is complete for alpha.csv and beta.csv. Both have Control and Treatment conditions with three replicates each, validated schemas and confirmed read profiles. gamma.csv is also available in the workspace."},
    ]
    messages = _bounded_completed_history(history)
    messages.append({"role": "user", "content": "Now run differential abundance for both, comparing Treatment against Control."})
    instructions = Path(__file__).resolve().parents[3] / "src/project_instructions.md"
    prompt = instructions.read_text().replace("FILL_IN_YOUR_WORKSPACE_ID", "scope-check").replace("FILL_IN_YOUR_USER_ID", "alice")
    tools = [tool for tool in TOOL_DEFINITIONS
             if tool["function"]["name"] in {"run_investigation", "run_differential"}]
    calls = []

    agent_loop(system_prompt=prompt, messages=messages, tools=tools,
               tool_executor=_record_scientific_selection(calls), max_iterations=4,
               reasoning_effort="low", verbose=False)
    requested = json.dumps(calls)
    print(requested)

    assert calls
    assert "alpha.csv" in requested and "beta.csv" in requested
    assert "gamma.csv" not in requested
