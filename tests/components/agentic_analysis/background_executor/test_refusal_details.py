"""Test contract: a refused model response keeps its stop_details category, explanation and request id.

How: scripted provider responses and a stand-in SDK stream drive refusal_details,
the streamed-message helper, llm_call, and a whole adaptive investigation, and the
assertions read the recorded refusal from the error, the outcome, the notebook and
the log.
Out of scope: why a real model refuses, and any retry or fallback after a refusal;
no real model is called.
"""

from __future__ import annotations

import json
import logging
from types import SimpleNamespace as NS

import pytest

from opal import core_utils as core
from opal.agentic_analysis.background_investigator import TaskScope
from opal.agentic_analysis.investigation_factory import make_investigator
from opal.knowledge.knowledge_store import KnowledgeStore
from opal.tool_executors import BACKGROUND_TOOL_DEFS, build_tool_executors

pytestmark = pytest.mark.gate

PROMPT_TEXT = "secret prompt text that must not reach the log"
WHY = NS(type="refusal", category="reasoning_extraction", explanation="Asked to reproduce reasoning.")


def _refused(stop_details=WHY, request_id="req_123"):
    return NS(content=[], stop_reason="refusal", stop_details=stop_details, _request_id=request_id,
              usage=NS(input_tokens=10, output_tokens=0))


def test_refusal_details_reads_category_explanation_and_request_id():
    """A refusal yields its category, explanation and request id; stop_details given
    as a plain dict reads the same; a refusal without stop_details says none came
    back; any other stop reason yields None."""
    assert core.refusal_details(_refused()) == {
        "category": "reasoning_extraction", "explanation": "Asked to reproduce reasoning.",
        "request_id": "req_123", "stop_details_returned": True,
    }
    assert core.refusal_details(_refused({"category": "bio", "explanation": None}))["category"] == "bio"
    assert core.refusal_details(_refused(stop_details=None, request_id=None)) == {
        "category": None, "explanation": None, "request_id": None, "stop_details_returned": False,
    }
    assert core.refusal_details(NS(stop_reason="end_turn", content=[])) is None


class _OldSdkStream:
    """Like SDK 0.96's stream: the delta event carries stop_details, the accumulated message doesn't."""

    def __init__(self, message):
        self._message = message
        self.response = NS(headers={"x-amzn-requestid": "bedrock-req-9"})

    def __iter__(self):
        yield NS(type="message_start")
        yield NS(type="message_delta", delta=NS(stop_reason="refusal", stop_details={"category": "cyber", "explanation": "x"}))
        yield NS(type="message_stop")

    def get_final_message(self):
        return self._message


def test_streamed_message_gets_stop_details_and_bedrock_request_id():
    """When the accumulated message lacks stop_details and a request id, both are
    taken from the stream: the delta event's stop_details and Bedrock's
    x-amzn-requestid header."""
    message = NS(content=[], stop_reason="refusal", stop_details=None, _request_id=None)
    stream = _OldSdkStream(message)

    class Messages:
        def stream(self, **_request):
            class Context:
                def __enter__(self): return stream
                def __exit__(self, *exc): return False
            return Context()

    result = core._send_message(NS(messages=Messages()), {"model": "m"})

    assert core.refusal_details(result) == {
        "category": "cyber", "explanation": "x", "request_id": "bedrock-req-9", "stop_details_returned": True,
    }


def test_llm_call_refusal_error_and_log_carry_the_category(monkeypatch, tmp_path, caplog):
    """A refused llm_call raises LLMRefusalError carrying the refusal details, its
    message names the category, and exactly one log line records the category,
    request id and explanation. No record at the server's INFO level, from any
    logger, holds text from the user or system prompt."""
    monkeypatch.setattr(core, "_get_client", lambda: object())
    monkeypatch.setattr(core, "_create_unbudgeted_message", lambda client, **request: _refused())
    monkeypatch.setattr(core, "_usage_ledger_path_cache", tmp_path / "usage.jsonl")

    with caplog.at_level(logging.INFO):
        with pytest.raises(core.LLMRefusalError) as raised:
            core.llm_call(PROMPT_TEXT, sys_prompt=PROMPT_TEXT)

    refusal_lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("model_refusal")]
    assert raised.value.refusal["category"] == "reasoning_extraction"
    assert "category: reasoning_extraction" in str(raised.value)
    assert len(refusal_lines) == 1 and "request_id=req_123" in refusal_lines[0]
    assert WHY.category in refusal_lines[0]
    assert WHY.explanation in refusal_lines[0]
    assert "secret prompt" not in caplog.text


def test_refused_investigation_records_the_refusal_in_outcome_and_notebook(monkeypatch, tmp_path):
    """An investigation whose first turn is refused ends with stop_reason
    model_refusal, and its outcome and notebook both carry the category,
    explanation and request id."""
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    tools = build_tool_executors(store, data_dir=str(tmp_path), schema_dir=str(tmp_path / "schemas"))
    definitions = [tool for tool in BACKGROUND_TOOL_DEFS if tool["function"]["name"] in {"run_python", "store_write"}]
    investigator = make_investigator("adaptive", tool_executors=tools, tool_definitions=definitions,
                                     knowledge_store=store, context_mode="none")
    monkeypatch.setattr(core, "_get_client", lambda: object())
    monkeypatch.setattr(core, "_create_unbudgeted_message", lambda client, **request: _refused())
    monkeypatch.setattr(core, "_usage_ledger_path_cache", tmp_path / "usage.jsonl")
    scope = TaskScope("Measure a value", "researcher", "Reuse result", [], "light", "explicit")

    investigator.investigate(scope, max_iterations=3)

    notebook = json.loads((tmp_path / investigator.last_notebook_path).read_text())
    outcome = investigator.last_outcome
    assert outcome["stop_reason"] == "model_refusal"
    assert outcome["refusal"]["category"] == "reasoning_extraction"
    assert outcome["refusal"].get("explanation") == "Asked to reproduce reasoning."
    assert outcome["refusal"]["request_id"] == "req_123"
    assert notebook["metadata"]["opal"]["outcome"]["refusal"] == outcome["refusal"]


def test_refusal_after_a_saved_report_is_still_recorded(monkeypatch, tmp_path, caplog):
    """An investigation that saves a report and is refused on its next turn keeps the report and still records
    the refusal's category in its outcome and notebook and in exactly one model_refusal log line."""
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    tools = build_tool_executors(store, data_dir=str(tmp_path), schema_dir=str(tmp_path / "schemas"))
    definitions = [tool for tool in BACKGROUND_TOOL_DEFS if tool["function"]["name"] in {"run_python", "store_write"}]
    investigator = make_investigator("adaptive", tool_executors=tools, tool_definitions=definitions,
                                     knowledge_store=store, context_mode="none")
    report = NS(type="tool_use", id="call_1", name="store_write", input={
        "content": "The measured value is 3.", "source_user": "system", "entry_type": "finding",
        "metadata_json": json.dumps({"outcome": {"resolution": "complete", "remaining_work": []}}),
    })
    turns = iter([
        NS(content=[report], stop_reason="tool_use", stop_details=None, _request_id="req_122",
           usage=NS(input_tokens=10, output_tokens=5)),
        _refused(),
    ])
    monkeypatch.setattr(core, "_get_client", lambda: object())
    monkeypatch.setattr(core, "_create_unbudgeted_message", lambda client, **request: next(turns))
    monkeypatch.setattr(core, "_usage_ledger_path_cache", tmp_path / "usage.jsonl")
    scope = TaskScope("Measure a value", "researcher", "Reuse result", [], "light", "explicit")

    with caplog.at_level(logging.INFO):
        entry_id = investigator.investigate(scope, max_iterations=6)

    notebook = json.loads((tmp_path / investigator.last_notebook_path).read_text())
    outcome = investigator.last_outcome
    refusal_lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("model_refusal")]
    assert entry_id is not None
    assert outcome.get("refusal", {}).get("category") == "reasoning_extraction"
    assert notebook["metadata"]["opal"]["outcome"]["refusal"] == outcome["refusal"]
    assert len(refusal_lines) == 1 and "reasoning_extraction" in refusal_lines[0]
