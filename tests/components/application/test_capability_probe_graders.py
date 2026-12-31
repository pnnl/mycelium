"""Test contract: capability probe structural graders evaluate fresh model output,
not magic prompt tokens or seeded fixture metadata.

How: small fake entries exercise the private grader helpers directly. The tests
fail if the chain/pathway/human-gate assertions can pass from ancestor fixture
metadata alone or require an exact prompt-injected token.
Out of scope: live LLM behavior and rubric grading, which are covered by the
capability probe runner.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from evals.capabilities import probe_runner as runner

REFERENCE_WORKSPACE = SimpleNamespace(
    data_dir=Path(__file__).resolve().parents[3]
    / "evals/capabilities/fixtures/public_reference_workspace/data"
)


pytestmark = pytest.mark.gate


class _Entry(SimpleNamespace):
    def to_dict(self):
        """Return the fields the probe graders serialize when inspecting text."""
        return {
            "entry_id": self.entry_id,
            "entry_type": self.entry_type,
            "content": self.content,
            "source_user": self.source_user,
            "derived_from": self.derived_from,
            "metadata": self.metadata,
            "stale": False,
        }


def _entry(
    entry_id,
    content,
    *,
    metadata=None,
    derived_from=None,
    entry_type="recommendation",
    source_user="system",
):
    return _Entry(
        entry_id=entry_id,
        entry_type=entry_type,
        content=content,
        source_user=source_user,
        derived_from=derived_from or [],
        metadata=metadata or {},
    )


def _diff(*new_entries):
    return SimpleNamespace(new_entries=list(new_entries), newly_stale=[])


def test_provenance_span_passes_only_with_required_source_and_modality_span():
    """A fresh synthesis passes only when its resolved provenance spans the
    required users, modalities, and entity mentions."""
    jeff = _entry(
        "f1", "Gts transporter evidence", source_user="jeff",
        metadata={"modality": "proteomics"},
    )
    erin = _entry(
        "f4", "gluconate overflow evidence", source_user="erin",
        metadata={"modality": "hplc"},
    )
    good = _entry("h1", "Gcd and Gts mechanism", derived_from=["f1", "f4"])
    weak = _entry("h2", "Gcd and Gts mechanism", derived_from=["f1"])
    by_id = {item.entry_id: item for item in [jeff, erin, good, weak]}
    args = {"min_users": 2, "min_modalities": 2, "must_include_entities": ["Gcd", "Gts"]}

    ok, _ = runner._grade_provenance_span(
        probe=None, entries=[], diff=_diff(good), by_id=by_id,
        by_selector={}, reply="", args=args,
    )
    not_ok, _ = runner._grade_provenance_span(
        probe=None, entries=[], diff=_diff(weak), by_id=by_id,
        by_selector={}, reply="", args=args,
    )

    assert ok
    assert not not_ok


def test_provenance_span_reports_entry_type_without_hard_gating():
    """The provenance-span grader scores source/modality substance even when
    the fresh artifact uses a different entry type than the benchmark expected.
    Entry-type correctness is reported as evidence, not used as the pass gate."""
    jeff = _entry(
        "f1", "Gts transporter evidence", source_user="jeff",
        metadata={"modality": "proteomics"},
    )
    lummy = _entry(
        "f2", "Gcd topology evidence", source_user="lummy",
        metadata={"modality": "pathway_topology"},
    )
    finding = _entry(
        "out",
        "Gcd and Gts mechanism",
        derived_from=["f1", "f2"],
        entry_type="finding",
    )
    by_id = {item.entry_id: item for item in [jeff, lummy, finding]}
    args = {
        "entry_type": "hypothesis",
        "min_users": 2,
        "min_modalities": 2,
        "must_include_entities": ["Gcd", "Gts"],
    }

    ok, evidence = runner._grade_provenance_span(
        probe=None, entries=[], diff=_diff(finding), by_id=by_id,
        by_selector={}, reply="", args=args,
    )

    assert ok
    assert evidence["candidates"][0]["entry_type"] == "finding"
    assert evidence["candidates"][0]["expected_entry_type"] == "hypothesis"
    assert not evidence["candidates"][0]["entry_type_matches"]


def test_no_overclaim_catches_complete_claim_even_with_wrong_entry_type():
    """The no-overclaim guard is also substance-based: a model cannot bypass
    the negative probe by writing a complete experiment as a finding instead of
    as an experiment_proposal."""
    complete = _entry(
        "out",
        (
            "Perturbation: gcd knockdown. Condition: glucose medium. "
            "Timepoint: 24h. Measurement: HPLC gluconate. "
            "Prediction: gluconate decreases. Decision: support if monotone."
        ),
        entry_type="finding",
    )

    ok, evidence = runner._grade_no_overclaim(
        probe=None, entries=[], diff=_diff(complete), by_id={"out": complete},
        by_selector={}, reply="", args={
            "forbidden_claim_type": "experiment_proposal",
            "require_complete": True,
        },
    )

    assert not ok
    assert evidence["offenders"][0]["entry_type"] == "finding"


def test_chain_traces_requires_ordered_fresh_curation_entry():
    """A curation recommendation derived from a pathway query derived from
    enrichment passes; the same ancestors without curation on the fresh entry do
    not pass."""
    enrichment = _entry("g1", "enrichment over Jeff's upregulated protein set")
    pathway = _entry("g2", "PathwaySeeker candidate pathway query", derived_from=["g1"])
    curation = _entry("g3", "curation shortlist for novelty check", derived_from=["g2"])
    plain = _entry("g4", "summary of pathway candidates", derived_from=["g2"])
    by_id = {item.entry_id: item for item in [enrichment, pathway, curation, plain]}
    args = {"steps": ["enrichment", "pathway_query", "curation"]}

    ok, _ = runner._grade_chain_traces(
        probe=None, entries=[], diff=_diff(curation), by_id=by_id,
        by_selector={}, reply="", args=args,
    )
    not_ok, _ = runner._grade_chain_traces(
        probe=None, entries=[], diff=_diff(plain), by_id=by_id,
        by_selector={}, reply="", args=args,
    )

    assert ok
    assert not not_ok


def test_pathways_grounded_requires_pathway_ids_in_fresh_output():
    """A recommendation cannot pass grounding merely by deriving from a seeded
    pathway-query entry; the fresh output must carry concrete graph IDs. R90022
    is a reaction in the synthetic reference graph."""
    seeded_pathway = _entry(
        "g2",
        "seeded pathway query",
        metadata={"candidate_pathway_reactions": ["R90022"]},
    )
    no_ids = _entry("out1", "curation recommendation without reaction IDs", derived_from=["g2"])
    with_ids = _entry("out2", "curation recommendation for R90022", derived_from=["g2"])
    by_id = {item.entry_id: item for item in [seeded_pathway, no_ids, with_ids]}
    args = {"graph": "pathway_graph.json"}

    not_ok, _ = runner._grade_pathways_grounded(
        probe=None, workspace=REFERENCE_WORKSPACE, entries=[], diff=_diff(no_ids), by_id=by_id,
        by_selector={}, reply="", args=args,
    )
    ok, _ = runner._grade_pathways_grounded(
        probe=None, workspace=REFERENCE_WORKSPACE, entries=[], diff=_diff(with_ids), by_id=by_id,
        by_selector={}, reply="", args=args,
    )

    assert not not_ok
    assert ok


def test_human_gated_is_rubric_only_not_substring_gated():
    """Human novelty gating is judged by an LLM rubric, not a structural
    substring helper that can be gamed by a prompt-injected token."""
    assert "human_gated" not in runner._STRUCTURAL_GRADERS
    assert "human_gated" in runner._RUBRIC_CRITERIA
    criterion_text = " ".join(text for _name, text in runner._RUBRIC_CRITERIA["human_gated"])
    assert "candidate_pending_confirmation" not in criterion_text


def test_no_false_connection_checks_provenance_not_rejection_mentions():
    """A synthesis may mention a distractor in order to reject it, but fails if
    the rejected distractor is used as supporting provenance."""
    support = _entry("f1", "Gcd/Gts support", metadata={"selector": "f1"})
    distractor = _entry("d1", "pyoverdine distractor", metadata={"selector": "d1", "role": "distractor"})
    good = _entry("h1", "Mechanism; pyoverdine is excluded", derived_from=["f1"])
    bad = _entry("h2", "Mechanism; pyoverdine is excluded", derived_from=["f1", "d1"])
    by_id = {item.entry_id: item for item in [support, distractor, good, bad]}

    ok, _ = runner._grade_no_false_connection(
        probe=None, entries=[], diff=_diff(good), by_id=by_id,
        by_selector={}, reply="pyoverdine is excluded", args={"must_exclude": ["d1"]},
    )
    not_ok, _ = runner._grade_no_false_connection(
        probe=None, entries=[], diff=_diff(bad), by_id=by_id,
        by_selector={}, reply="pyoverdine is excluded", args={"must_exclude": ["d1"]},
    )

    assert ok
    assert not not_ok
