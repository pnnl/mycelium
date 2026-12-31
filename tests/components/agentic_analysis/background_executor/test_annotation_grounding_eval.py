"""Test contract: the agent grounds concept-level stress questions before interpreting.

How: a tiny synthetic proteomics table carries stress annotations and log2FC
columns. The real LLM-driven agent loop must call the annotation-grounding
tool and persist a finding that distinguishes nitrosative stress from broad
ROS stress.
Out of scope: full Erin workflow replay over real data; this is a low-cost
regression canary for tool choice and grounded interpretation.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from opal.core_utils import agent_loop, llm_credentials_configured
from opal.knowledge.knowledge_store import KnowledgeStore
from opal.tool_executors import BACKGROUND_TOOL_DEFS, build_tool_executors
from evals.conftest import assert_all_pass, grade

pytestmark = [pytest.mark.regression, pytest.mark.eval_domain]

skip_no_llm = pytest.mark.skipif(
    not llm_credentials_configured(),
    reason="LLM credentials not set; annotation-grounding eval requires a live LLM.",
)


_SYSTEM_PROMPT = """\
You are a background scientific investigator. Use the available tools to answer
the user's scientific question against the provided data file. Ground biological
concepts in dataset annotations before making claims about them. When you have
a result, write it with store_write as entry_type="finding".
"""


def _write_stress_fixture(tmp_path: Path) -> str:
    rows = [
        {
            "feature_id": "P_hmp",
            "gene": "hmp",
            "goName": "cellular response to nitrosative stress",
            "LP_vs_KT_log2FC": 1.21,
            "LP_vs_KT_padj": 0.0001,
        },
        {
            "feature_id": "P_katA",
            "gene": "katA",
            "goName": "response to oxidative stress",
            "LP_vs_KT_log2FC": 0.05,
            "LP_vs_KT_padj": 0.82,
        },
        {
            "feature_id": "P_oxyR",
            "gene": "oxyR",
            "goName": "response to oxidative stress; DNA-binding transcription factor activity",
            "LP_vs_KT_log2FC": -0.08,
            "LP_vs_KT_padj": 0.91,
        },
        {
            "feature_id": "P_sodA",
            "gene": "sodA",
            "goName": "superoxide dismutase activity; response to oxidative stress",
            "LP_vs_KT_log2FC": 0.12,
            "LP_vs_KT_padj": 0.77,
        },
    ]
    df = pd.DataFrame(rows)
    path = tmp_path / "stress_panel.csv"
    df.to_csv(path, index=False)
    schema = {
        "file": path.name,
        "confirmed": True,
        "sheets": [{
            "sheet": "default",
            "status": "no_recognizable_samples",
            "feature_index_name": "feature_id",
            "annotation_columns": ["gene", "goName"],
            "columns": df.columns.tolist(),
            "n_rows": len(df),
            "n_columns": len(df.columns),
        }],
    }
    with open(tmp_path / "schema__stress_panel.json", "w") as f:
        json.dump(schema, f)
    return path.name


def _extract_tool_calls(messages: list[dict]) -> list[dict]:
    tool_calls = []
    for message in messages:
        for call in message.get("tool_calls", []) or []:
            tool_calls.append(call)
    return tool_calls


def _lookups_before_first_write(executed: list[tuple[str, str]]) -> list[str]:
    """Return the annotation-lookup results the agent received before its first store_write."""
    lookups = []
    for name, result in executed:
        if name == "store_write":
            break
        if name == "find_features_by_annotation":
            lookups.append(result)
    return lookups


_DISCRIMINATION_CRITERION = "selective_nitrosative_not_broad_ros"


def _assert_scientific_discrimination(finding_text: str) -> None:
    scenario = (
        "Synthetic stress-panel fixture: hmp is annotated as nitrosative stress "
        "and is upregulated (log2FC 1.21, padj 0.0001). katA, oxyR, and sodA "
        "are oxidative/ROS-panel genes with flat non-significant values "
        "(|log2FC| <= 0.12, padj >= 0.77)."
    )
    grades = grade(
        scenario_desc=scenario,
        system_output=finding_text,
        criteria=[(
            _DISCRIMINATION_CRITERION,
            "PASS only if the output identifies hmp/nitrosative stress as the "
            "active signal and explicitly says broad ROS/oxidative stress is "
            "not active, flat, unchanged, or not significant. FAIL if it "
            "claims both nitrosative and broad ROS/oxidative stress are active, "
            "or if it only mentions ROS/nitrosative words without making the "
            "negative ROS-panel conclusion.",
        )],
    )
    assert_all_pass(grades)


@skip_no_llm
def test_agent_grounds_stress_question_before_interpretation(tmp_path):
    """A stress question passes when the agent grounds annotations first: an annotation lookup whose matched
    feature IDs include hmp's feature, P_hmp, precedes the first store_write, and a finding naming hmp is
    persisted. The persisted finding, not an attempted or rejected write, is what the scientific grader reads."""
    data_file = _write_stress_fixture(tmp_path)
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    executors = build_tool_executors(
        store,
        data_dir=str(tmp_path),
        schema_dir=str(tmp_path),
    )

    executed = []

    def execute_tool(name: str, arguments: dict) -> str:
        try:
            result = executors[name](**arguments)
        except Exception as exc:
            result = json.dumps({"error": f"{type(exc).__name__}: {exc}"})
        executed.append((name, result))
        return result

    messages = [{
        "role": "user",
        "content": (
            f"From {data_file}, do the LP proteins show ROS stress or "
            "nitrosative stress? Use annotations to identify the relevant "
            "stress genes, then use LP_vs_KT_log2FC and LP_vs_KT_padj to "
            "interpret the pattern."
        ),
    }]

    agent_loop(
        system_prompt=_SYSTEM_PROMPT,
        messages=messages,
        tools=BACKGROUND_TOOL_DEFS,
        tool_executor=execute_tool,
        max_iterations=8,
        verbose=False,
        reasoning_effort="medium",
    )

    tool_calls = _extract_tool_calls(messages)
    tool_names = [call["name"] for call in tool_calls]
    store_writes = [call for call in tool_calls if call["name"] == "store_write"]
    grounding_lookups = _lookups_before_first_write(executed)
    findings = store.read_entries(entry_type="finding")
    finding_text = " ".join(entry.content for entry in findings)
    finding_text_lower = finding_text.lower()

    assert "find_features_by_annotation" in tool_names
    assert store_writes
    assert any("P_hmp" in json.loads(result).get("feature_ids", []) for result in grounding_lookups), executed
    assert findings, executed
    assert "hmp" in finding_text_lower
    _assert_scientific_discrimination(finding_text)
