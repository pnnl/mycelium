"""Test contract: a probe whose agent reply is a harness diagnostic (a
final-synthesis empty-text failure or the max-iterations no-progress sentinel)
is recorded as HARNESS_UNGRADABLE, not a product FAIL, and is excluded from the
product-gradeable pass-rate denominator (issue #76).

How: unit-test the `is_harness_ungradable_reply` predicate across the diagnostic
strings and a normal answer, then drive `run_probe` with `_trigger_probe`,
`build_capability_workspace`, and snapshotting monkeypatched so an empty-text
reply is returned with no LLM call — asserting the status is HARNESS_UNGRADABLE
and no grader was called. A small `_summarize` check confirms the product
denominator drops the ungradable outcome.
Out of scope: the production recovery side (making `_force_final_synthesis`
return real text on heavy probes), covered separately.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import evals.capabilities.probe_runner as pr
from evals.capabilities.probe_runner import ProbeSpec, run_probe, _summarize
from opal.core_utils import is_harness_ungradable_reply


pytestmark = pytest.mark.gate


def test_predicate_flags_synthesis_diagnostics_and_sentinel_only():
    """The predicate flags the final-synthesis error diagnostics and the
    no-progress sentinel, but not a normal answer or empty string."""
    assert is_harness_ungradable_reply("ERROR during final synthesis: model returned no text content (...)")
    assert is_harness_ungradable_reply("ERROR during final synthesis after tool-use budget exhausted: X")
    assert is_harness_ungradable_reply("(max iterations reached)")
    assert not is_harness_ungradable_reply("The gad complex is down; pvdJ is up. Persisted as finding e1.")
    assert not is_harness_ungradable_reply("")


def _probe() -> ProbeSpec:
    return ProbeSpec(
        id="mechanism_synthesis__distractor_guard", scenario="s", fixture="s",
        snapshot="interval", stimulus="Jeff: synthesize", path="interactive",
        tier="gate", contract_class="distractor_guard", graders=[], grader_args={},
        pass_criterion="",
    )


def test_run_probe_marks_empty_text_reply_ungradable(monkeypatch, tmp_path):
    """When the agent reply is a final-synthesis empty-text diagnostic, run_probe
    records HARNESS_UNGRADABLE and calls none of the structural, semantic or
    rubric graders — the diagnostic is never scored as a product FAIL."""
    graders_called = []

    def recording_grader(name):
        def record(*args, **kwargs):
            graders_called.append(name)
            return []
        return record

    class _Store:
        def read_entries(self):
            return []

    class _WS:
        workspace_id = "test"
        store = _Store()

    class _Diff:
        new_entries: list = []
        metadata_changes: list = []
        newly_stale: list = []

    monkeypatch.setattr(pr, "build_capability_workspace", lambda *a, **k: _WS())
    monkeypatch.setattr(pr.StoreSnapshot, "capture", staticmethod(lambda store: None))
    monkeypatch.setattr(pr, "diff_snapshots", lambda before, after: _Diff())
    monkeypatch.setattr(
        pr, "_trigger_probe",
        lambda ws, probe, **k: ("ERROR during final synthesis: model returned no text content (...)", []),
    )
    for grader in ("_run_structural_graders", "_run_semantic_contract_grader", "_run_rubric_graders"):
        monkeypatch.setattr(pr, grader, recording_grader(grader))

    result = run_probe(_probe(), tmp_path, grading_mode="semantic", include_rubrics=True)
    assert result.status == "HARNESS_UNGRADABLE"
    assert graders_called == []
    assert result.structural == [] and result.semantic == [] and result.rubrics == []


def test_summarize_excludes_ungradable_from_product_denominator():
    """product_gradeable_total drops HARNESS_UNGRADABLE and BLOCKED; raw total keeps them."""
    def _row(status):
        return {"status": status, "scenario": "s", "contract_class": "c", "path": "p",
                "tier": "gate", "root_label": "r", "probe_id": status, "structural": [],
                "semantic": [], "rubrics": []}
    results = [_row("PASS"), _row("PASS"), _row("FAIL"),
               _row("HARNESS_UNGRADABLE"), _row("BLOCKED")]
    overall = _summarize(results)["overall"]
    assert overall["total"] == 5 and overall["pass"] == 2
    assert overall["product_gradeable_total"] == 3      # 5 - (1 ungradable + 1 blocked)
    assert overall["excluded_non_gradeable"] == 2
    assert overall["product_gradeable_pass_rate"] == pytest.approx(2 / 3)
