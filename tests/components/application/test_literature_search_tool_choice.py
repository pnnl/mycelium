"""Test contract: Claude routes an ordinary literature question to PubMed.

How: run the real Bedrock agent loop with the generated project instructions
and several plausible public tools, then inspect the first scientific tool
call and require a structured query after the user asks for papers in prose.
Out of scope: browser automation against claude.ai and live NCBI retrieval;
component tests cover the provider boundary and this is the closest server-side
surrogate for the external Claude client's routing behavior.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from opal.core_utils import agent_loop, llm_credentials_configured
from opal.tool_executors import SESSION_LIFECYCLE_TOOL_NAMES, TOOL_DEFINITIONS

pytestmark = [pytest.mark.regression, pytest.mark.eval_domain]

skip_no_llm = pytest.mark.skipif(
    not llm_credentials_configured(),
    reason="LLM credentials not set; literature routing requires a live LLM.",
)

REPO_ROOT = Path(__file__).resolve().parents[3]
PROJECT_INSTRUCTIONS = REPO_ROOT / "src" / "project_instructions.md"


@pytest.mark.parametrize(
    "question",
    [
        (
            "Find papers about how copper availability changes methane oxidation "
            "in Methylotuvimicrobium buryatense, and cite the relevant publications."
        ),
        (
            "What has the published literature reported about copper regulation "
            "in Methylotuvimicrobium buryatense?"
        ),
        (
            "Are there peer-reviewed publications on methane oxidation by "
            "Methylotuvimicrobium buryatense? Give me the relevant citations."
        ),
    ],
)
@skip_no_llm
def test_claude_routes_unnamed_literature_request_to_literature_search(question):
    """Ordinary paper requests route directly with a Boolean PubMed expression."""
    tool_calls: list[dict] = []

    agent_loop(
        system_prompt=_project_system_prompt(),
        messages=[{"role": "user", "content": question}],
        tools=_routing_tool_definitions(),
        tool_executor=_recording_executor(tool_calls),
        max_iterations=5,
        verbose=False,
        reasoning_effort="low",
    )

    scientific_calls = [
        call
        for call in tool_calls
        if call["name"] not in SESSION_LIFECYCLE_TOOL_NAMES
    ]
    assert scientific_calls, _format_failure(
        "Claude made no scientific tool call",
        tool_calls,
    )
    first_call = scientific_calls[0]
    assert first_call["name"] == "literature_search", _format_failure(
        "Claude did not route the literature intent to literature_search",
        tool_calls,
    )
    search_query = first_call["arguments"]["question"]
    normalized_query = search_query.lower()
    assert "methylotuvimicrobium" in normalized_query
    assert "buryatense" in normalized_query
    assert " AND " in search_query or " OR " in search_query
    assert "literature" not in normalized_query
    assert "publication" not in normalized_query


def _project_system_prompt() -> str:
    return PROJECT_INSTRUCTIONS.read_text().replace(
        "FILL_IN_YOUR_WORKSPACE_ID", "literature-routing-test"
    ).replace(
        "FILL_IN_YOUR_USER_ID", "lummy"
    )


def _routing_tool_definitions() -> list[dict]:
    names = {
        "literature_search",
        "get_project_memory",
        "search_findings",
        "run_investigation",
        "analyze_schema",
    } | SESSION_LIFECYCLE_TOOL_NAMES
    return [
        definition
        for definition in TOOL_DEFINITIONS
        if definition["function"]["name"] in names
    ]


def _recording_executor(tool_calls: list[dict]):
    def execute(name: str, arguments: dict) -> str:
        tool_calls.append({"name": name, "arguments": dict(arguments)})
        if name == "session_start":
            return json.dumps({"greeting": "Session started."})
        if name == "session_record_turn":
            return json.dumps({"status": "recorded"})
        if name in {"session_mark_idle", "session_end"}:
            return json.dumps({"status": "ok"})
        if name == "literature_search":
            return json.dumps({
                "status": "ok",
                "provider": "pubmed",
                "query": arguments["question"],
                "returned_results": 1,
                "records": [{
                    "title": "Copper regulation in a methanotroph.",
                    "authors": ["Example A"],
                    "year": 2025,
                    "journal": "Example Journal",
                    "doi": "10.0000/example",
                    "pmid": "42297250",
                    "canonical_url": "https://pubmed.ncbi.nlm.nih.gov/42297250/",
                }],
            })
        return json.dumps({"records": [], "status": "no_results"})

    return execute


def _format_failure(reason: str, tool_calls: list[dict]) -> str:
    return f"{reason}\nTool trace:\n{json.dumps(tool_calls, indent=2)}"
