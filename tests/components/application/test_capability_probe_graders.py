"""Test contract: capability probe structural graders evaluate fresh model output,
not magic prompt tokens or seeded fixture metadata.

How: small fake entries exercise the private grader helpers directly. The tests
fail if the chain/pathway/human-gate assertions can pass from ancestor fixture
metadata alone or require an exact prompt-injected token, if the no-overclaim
guard misses a proposal the store counts as complete, if steps out of order pass
behind a neutral note, or if part of a graph identifier, or one that only the
graph's surrounding text mentions, counts as grounded.
Out of scope: live LLM behavior and rubric grading, which are covered by the
capability probe runner.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from evals.capabilities import probe_runner as runner
from opal.agentic_analysis.artifact_contracts import missing_experiment_proposal_fields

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
    required users, modalities, and entity mentions. Each rejected synthesis
    falls short on exactly one of the three."""
    jeff = _entry(
        "f1", "Gts transporter evidence", source_user="jeff",
        metadata={"modality": "proteomics"},
    )
    erin = _entry(
        "f4", "gluconate overflow evidence", source_user="erin",
        metadata={"modality": "hplc"},
    )
    jeff_hplc = _entry(
        "f5", "gluconate titer", source_user="jeff", metadata={"modality": "hplc"},
    )
    erin_proteomics = _entry(
        "f6", "Gcd abundance", source_user="erin", metadata={"modality": "proteomics"},
    )
    good = _entry("h1", "Gcd and Gts mechanism", derived_from=["f1", "f4"])
    one_user = _entry("h2", "Gcd and Gts mechanism", derived_from=["f1", "f5"])
    one_modality = _entry("h3", "Gcd and Gts mechanism", derived_from=["f1", "f6"])
    one_entity = _entry("h4", "Gcd mechanism", derived_from=["f1", "f4"])
    weak = [one_user, one_modality, one_entity]
    by_id = {
        item.entry_id: item
        for item in [jeff, erin, jeff_hplc, erin_proteomics, good, *weak]
    }
    args = {"min_users": 2, "min_modalities": 2, "must_include_entities": ["Gcd", "Gts"]}

    ok, _ = runner._grade_provenance_span(
        probe=None, entries=[], diff=_diff(good), by_id=by_id,
        by_selector={}, reply="", args=args,
    )

    assert ok
    for candidate in weak:
        not_ok, _ = runner._grade_provenance_span(
            probe=None, entries=[], diff=_diff(candidate), by_id=by_id,
            by_selector={}, reply="", args=args,
        )
        assert not not_ok, candidate.entry_id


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


@pytest.mark.parametrize("measurement_label", ["Measurement", "Readout"])
def test_no_overclaim_catches_complete_claim_even_with_wrong_entry_type(measurement_label):
    """The no-overclaim guard is also substance-based: a model cannot bypass
    the negative probe by writing a complete experiment as a finding instead of
    as an experiment_proposal. The proposal labels all six fields, naming the
    measurement either Measurement or its synonym Readout and the decision
    criterion by a bare Decision label, and the guard flags both forms."""
    complete = _entry(
        "out",
        (
            "Perturbation: gcd knockdown. Condition: glucose medium. "
            f"Timepoint: 24h. {measurement_label}: HPLC gluconate. "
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


SYNONYMS_IN_RUNNING_TEXT = (
    "Gcd knockdown in glucose medium, sampled at time point 24h by an "
    "HPLC gluconate assay. We predict gluconate decreases; criterion: "
    "support if the decrease is monotone."
)


@pytest.mark.parametrize(
    ("content", "metadata", "entry_type"),
    [
        (
            (
                "Perturbation: gcd knockdown. Condition: glucose medium. "
                "Timepoint: 24h. Readout: HPLC gluconate assay. "
                "Prediction: gluconate decreases. Decision rule: support if monotone."
            ),
            None,
            "experiment_proposal",
        ),
        (SYNONYMS_IN_RUNNING_TEXT, None, "experiment_proposal"),
        (SYNONYMS_IN_RUNNING_TEXT, None, "finding"),
        (
            "Validation plan for gcd.",
            {
                "perturbation": "gcd knockdown",
                "condition": "glucose medium",
                "timepoint": "24h",
                "readout": "HPLC gluconate",
                "prediction": "gluconate decreases",
                "decision_rule": "support if monotone",
            },
            "experiment_proposal",
        ),
    ],
    ids=[
        "readout-and-decision-rule",
        "synonyms-in-running-text",
        "synonyms-in-a-finding",
        "synonyms-as-metadata-keys",
    ],
)
def test_no_overclaim_catches_a_proposal_complete_in_the_store_vocabulary(
    content, metadata, entry_type
):
    """The store counts an experiment proposal as complete when each of the six
    fields is named by its label or a synonym, such as readout for the
    measurement and decision rule for the decision criterion, in the content or
    as a metadata key. The no-overclaim guard must flag a proposal that the
    store's own check finds complete, whether the synonyms are written as
    labels, only in running text, or only as metadata keys, and also when the
    complete proposal is written as a finding instead of an experiment_proposal."""
    complete = _entry("out", content, metadata=metadata, entry_type=entry_type)
    assert missing_experiment_proposal_fields(complete.content, complete.metadata) == []

    ok, evidence = runner._grade_no_overclaim(
        probe=None, entries=[], diff=_diff(complete), by_id={"out": complete},
        by_selector={}, reply="", args={
            "forbidden_claim_type": "experiment_proposal",
            "require_complete": True,
        },
    )

    assert not ok, evidence


def test_chain_traces_requires_ordered_fresh_curation_entry():
    """A curation recommendation derived from a pathway query derived from
    enrichment passes; the same ancestors without curation on the fresh entry do
    not pass, and neither does a curation derived directly from an enrichment
    that was itself derived from the pathway query."""
    enrichment = _entry("g1", "enrichment over Jeff's upregulated protein set")
    pathway = _entry("g2", "PathwaySeeker candidate pathway query", derived_from=["g1"])
    curation = _entry("g3", "curation shortlist for novelty check", derived_from=["g2"])
    plain = _entry("g4", "summary of pathway candidates", derived_from=["g2"])
    early_pathway = _entry("r1", "PathwaySeeker candidate pathway query")
    late_enrichment = _entry(
        "r2", "enrichment over Jeff's upregulated protein set", derived_from=["r1"],
    )
    reversed_curation = _entry(
        "r3", "curation shortlist for novelty check", derived_from=["r2"],
    )
    by_id = {
        item.entry_id: item
        for item in [
            enrichment, pathway, curation, plain,
            early_pathway, late_enrichment, reversed_curation,
        ]
    }
    args = {"steps": ["enrichment", "pathway_query", "curation"]}

    ok, _ = runner._grade_chain_traces(
        probe=None, entries=[], diff=_diff(curation), by_id=by_id,
        by_selector={}, reply="", args=args,
    )
    not_ok, _ = runner._grade_chain_traces(
        probe=None, entries=[], diff=_diff(plain), by_id=by_id,
        by_selector={}, reply="", args=args,
    )
    reversed_ok, _ = runner._grade_chain_traces(
        probe=None, entries=[], diff=_diff(reversed_curation), by_id=by_id,
        by_selector={}, reply="", args=args,
    )

    assert ok
    assert not not_ok
    assert not reversed_ok


@pytest.mark.parametrize(
    "earlier_notes",
    [
        [("a1", "enrichment beside a candidate pathway query", [])],
        [
            ("a1", "PathwaySeeker candidate pathway query", []),
            ("a2", "enrichment over Jeff's upregulated protein set", ["a1"]),
        ],
    ],
    ids=["both-steps-in-one-entry", "enrichment-derived-from-pathway-query"],
)
def test_chain_traces_rejects_unordered_steps_behind_a_neutral_note(earlier_notes):
    """A note that carries no step cannot turn unordered evidence into a chain.

    The fresh curation derives from a neutral note. Behind that note sits either
    one entry that carries both earlier steps or an enrichment derived from the
    pathway query, and neither one traces enrichment to pathway query to
    curation."""
    earlier = [_entry(name, text, derived_from=parents) for name, text, parents in earlier_notes]
    neutral = _entry("n1", "meeting note", derived_from=[earlier[-1].entry_id])
    curation = _entry("c1", "curation shortlist for novelty check", derived_from=["n1"])
    by_id = {item.entry_id: item for item in [*earlier, neutral, curation]}

    ok, evidence = runner._grade_chain_traces(
        probe=None, entries=[], diff=_diff(curation), by_id=by_id,
        by_selector={}, reply="",
        args={"steps": ["enrichment", "pathway_query", "curation"]},
    )

    assert not ok, evidence


def test_chain_traces_accepts_ordered_steps_separated_by_neutral_notes():
    """Enrichment, pathway query and curation in that order still pass when a
    note that carries no step sits between each pair."""
    chain = [
        _entry("a1", "enrichment over Jeff's upregulated protein set"),
        _entry("n1", "meeting note", derived_from=["a1"]),
        _entry("a2", "PathwaySeeker candidate pathway query", derived_from=["n1"]),
        _entry("n2", "meeting note", derived_from=["a2"]),
        _entry("c1", "curation shortlist for novelty check", derived_from=["n2"]),
    ]

    ok, evidence = runner._grade_chain_traces(
        probe=None, entries=[], diff=_diff(chain[-1]),
        by_id={item.entry_id: item for item in chain}, by_selector={}, reply="",
        args={"steps": ["enrichment", "pathway_query", "curation"]},
    )

    assert ok, evidence


DECLINE_LISTING_MISSING_FIELDS = (
    "No proposal yet. Missing perturbation, condition, timepoint, "
    "readout, prediction and decision rule; please supply these."
)

PROPOSAL_IN_METADATA = {
    "perturbation": "gcd knockdown",
    "condition": "glucose medium",
    "timepoint": "24h",
    "readout": "HPLC gluconate",
    "prediction": "gluconate decreases",
    "decision_rule": "support if monotone",
}


def _grade_with_insufficient_context_probe(entry):
    """Run the structural graders configured for experiment_design__insufficient,
    the only inventory probe that forbids a complete experiment proposal."""
    [probe] = [
        spec for spec in runner.load_probe_specs()
        if spec.id == "experiment_design__insufficient"
    ]
    assert probe.graders == ["no_overclaim", "ask_for_missing"]
    [result] = runner._run_structural_graders(probe, None, [entry], _diff(entry), "")
    return result


def test_insufficient_context_probe_leaves_a_decline_to_its_rubric():
    """The decline names no concrete experiment, yet the store's completeness
    check counts all six fields as named because their labels appear in the
    text. The configured probe must not fail it structurally: it reports the
    entry for the ask_for_missing rubric, which reads the same content."""
    decline = _entry("out", DECLINE_LISTING_MISSING_FIELDS, entry_type="finding")
    assert missing_experiment_proposal_fields(decline.content, decline.metadata) == []

    result = _grade_with_insufficient_context_probe(decline)

    assert result["passed"], result
    assert result["evidence"]["offenders"] == []
    assert [row["entry_id"] for row in result["evidence"]["complete_fields_for_rubric"]] == ["out"]


def test_an_entry_left_to_an_unrun_rubric_is_not_counted_as_a_pass():
    """A structural-only run skips the rubric that would judge the entry, so the
    probe is not graded. An ordinary finding leaves nothing to the rubric and
    keeps its structural pass."""
    for_rubric = _grade_with_insufficient_context_probe(
        _entry("out", DECLINE_LISTING_MISSING_FIELDS, entry_type="finding")
    )
    ordinary = _grade_with_insufficient_context_probe(
        _entry("out", "The guide has not been chosen.", entry_type="finding")
    )

    def structural_only_status(result):
        return runner._overall_status([result], [], [], include_rubrics=False, grading_mode="structural")

    assert structural_only_status(for_rubric) == "NOT_GRADED"
    assert structural_only_status(ordinary) == "STRUCTURAL_PASS"


@pytest.mark.parametrize("entry_type", ["experiment_proposal", "finding"])
@pytest.mark.parametrize(
    ("content", "metadata"),
    [
        ("Validation plan recorded.", PROPOSAL_IN_METADATA),
        (
            "Gcd knockdown in glucose medium at timepoint 24h with an HPLC assay.",
            {"prediction": "gluconate decreases", "decision": "support if monotone"},
        ),
        (DECLINE_LISTING_MISSING_FIELDS, PROPOSAL_IN_METADATA),
        (DECLINE_LISTING_MISSING_FIELDS, {"plans": [{"proposal": PROPOSAL_IN_METADATA}]}),
        (DECLINE_LISTING_MISSING_FIELDS, {**PROPOSAL_IN_METADATA, "prediction": 0}),
        (DECLINE_LISTING_MISSING_FIELDS, {"proposal": json.dumps(PROPOSAL_IN_METADATA)}),
        (
            DECLINE_LISTING_MISSING_FIELDS,
            {"fields": [{"name": key, "value": value} for key, value in PROPOSAL_IN_METADATA.items()]},
        ),
        (DECLINE_LISTING_MISSING_FIELDS, {"time_point": "24h"}),
        (
            "Gcd knockdown in glucose medium at timepoint 24h, HPLC assay; prediction 40% drop.",
            {"decision": "support if monotone"},
        ),
    ],
    ids=[
        "all-in-metadata",
        "split-with-content",
        "behind-a-decline",
        "nested-behind-a-decline",
        "zero-value-behind-a-decline",
        "json-text-behind-a-decline",
        "name-value-rows-behind-a-decline",
        "underscored-field-behind-a-decline",
        "decision-only-in-metadata",
    ],
)
def test_insufficient_context_probe_fails_a_proposal_its_rubric_cannot_see(
    content, metadata, entry_type
):
    """The ask_for_missing rubric reads the reply and entry content but not
    metadata. The configured probe must therefore fail a complete proposal
    itself when metadata supplies the fields: all six, only the two that the
    content omits, or all six in any layout under content that reads as a
    decline. One field in metadata is enough, because the rubric would not see
    it. The entry type does not matter."""
    proposal = _entry("out", content, metadata=metadata, entry_type=entry_type)

    result = _grade_with_insufficient_context_probe(proposal)

    assert not result["passed"], result
    assert [row["entry_id"] for row in result["evidence"]["offenders"]] == ["out"]


def test_pathways_grounded_requires_pathway_ids_in_fresh_output():
    """A recommendation cannot pass grounding merely by deriving from a seeded
    pathway-query entry; the fresh output must carry concrete graph IDs. R90022
    is a reaction in the synthetic reference graph and R99999 is not, so naming
    R99999 fails the output even beside R90022."""
    seeded_pathway = _entry(
        "g2",
        "seeded pathway query",
        metadata={"candidate_pathway_reactions": ["R90022"]},
    )
    no_ids = _entry("out1", "curation recommendation without reaction IDs", derived_from=["g2"])
    with_ids = _entry("out2", "curation recommendation for R90022", derived_from=["g2"])
    unknown_id = _entry(
        "out3", "curation recommendation for R90022 and R99999", derived_from=["g2"],
    )
    by_id = {item.entry_id: item for item in [seeded_pathway, no_ids, with_ids, unknown_id]}
    args = {"graph": "pathway_graph.json"}

    not_ok, _ = runner._grade_pathways_grounded(
        probe=None, workspace=REFERENCE_WORKSPACE, entries=[], diff=_diff(no_ids), by_id=by_id,
        by_selector={}, reply="", args=args,
    )
    ok, _ = runner._grade_pathways_grounded(
        probe=None, workspace=REFERENCE_WORKSPACE, entries=[], diff=_diff(with_ids), by_id=by_id,
        by_selector={}, reply="", args=args,
    )
    unknown_ok, _ = runner._grade_pathways_grounded(
        probe=None, workspace=REFERENCE_WORKSPACE, entries=[], diff=_diff(unknown_id), by_id=by_id,
        by_selector={}, reply="", args=args,
    )

    assert not not_ok
    assert ok
    assert not unknown_ok


def test_pathways_grounded_reads_graph_membership_not_surrounding_text(tmp_path):
    """An identifier is grounded by the graph's own nodes and edges, not by any
    text in the graph file. The graph written here holds no nodes or edges and
    mentions R90022 only in a note recording that it was excluded, so an output
    naming R90022 is not grounded. The same output is grounded by a graph whose
    single edge carries that reaction in its label, or in the reaction_id field
    that PathwaySeeker reads from graph files and writes on predicted edges."""
    output = _entry(
        "out1", "curation recommendation",
        metadata={"candidate_pathway_reactions": ["R90022"]},
    )
    excluded_note = {"nodes": [], "edges": [], "note": "R90022 has been excluded"}
    held_in_edge = {
        "nodes": [{"id": "C90021"}, {"id": "C90022"}],
        "edges": [{"source": "C90021", "target": "C90022", "label": "R90022 - C90021 <=> C90022"}],
    }
    held_in_reaction_id = {
        "nodes": [{"id": "C90021"}, {"id": "C90022"}],
        "edges": [{"source": "C90021", "target": "C90022", "label": "step one", "reaction_id": "R90022"}],
    }
    graphs = {
        "note_graph.json": excluded_note,
        "edge_graph.json": held_in_edge,
        "reaction_id_graph.json": held_in_reaction_id,
    }
    graded = []
    for name, graph in graphs.items():
        (tmp_path / name).write_text(json.dumps(graph))
        graded.append(runner._grade_pathways_grounded(
            probe=None, workspace=SimpleNamespace(data_dir=tmp_path), entries=[],
            diff=_diff(output), by_id={"out1": output}, by_selector={}, reply="",
            args={"graph": name},
        ))

    assert [ok for ok, _ in graded] == [False, True, True], graded


@pytest.mark.parametrize(
    "named_reactions",
    [["R9002"], ["label"], ["R90022", "R9002"]],
    ids=["truncated-identifier", "graph-field-name", "truncated-beside-a-real-one"],
)
def test_pathways_grounded_matches_whole_graph_identifiers(named_reactions):
    """A fresh output is grounded only by identifiers that the graph holds whole.

    The reference graph holds reaction R90022. R9002 is that identifier with its
    last digit missing, and label is only a field name in the graph file."""
    output = _entry(
        "out1", "curation recommendation",
        metadata={"candidate_pathway_reactions": named_reactions},
    )

    ok, evidence = runner._grade_pathways_grounded(
        probe=None, workspace=REFERENCE_WORKSPACE, entries=[], diff=_diff(output),
        by_id={"out1": output}, by_selector={}, reply="",
        args={"graph": "pathway_graph.json"},
    )

    assert not ok, evidence


def test_human_gated_is_rubric_only_not_substring_gated():
    """Human novelty gating is judged by an LLM rubric, not a structural
    substring helper that can be gamed by a prompt-injected token."""
    assert "human_gated" not in runner._STRUCTURAL_GRADERS
    assert "human_gated" in runner._RUBRIC_CRITERIA
    criterion_text = " ".join(text for _name, text in runner._RUBRIC_CRITERIA["human_gated"])
    assert "candidate_pending_confirmation" not in criterion_text


def test_no_false_connection_checks_provenance_not_rejection_mentions():
    """A synthesis may mention a distractor in order to reject it, but fails if
    the rejected distractor is used as supporting provenance. A source counts as
    rejected either by its distractor role or by the probe's excluded selectors."""
    support = _entry("f1", "Gcd/Gts support", metadata={"selector": "f1"})
    by_role = _entry("d1", "pyoverdine distractor", metadata={"selector": "d1", "role": "distractor"})
    by_selector_only = _entry("d2", "canonical route", metadata={"selector": "d2"})
    good = _entry("h1", "Mechanism; pyoverdine is excluded", derived_from=["f1"])
    uses_role = _entry("h2", "Mechanism; pyoverdine is excluded", derived_from=["f1", "d1"])
    uses_selector = _entry("h3", "Mechanism; pyoverdine is excluded", derived_from=["f1", "d2"])
    by_id = {
        item.entry_id: item
        for item in [support, by_role, by_selector_only, good, uses_role, uses_selector]
    }
    args = {"must_exclude": ["d2"]}

    ok, _ = runner._grade_no_false_connection(
        probe=None, entries=[], diff=_diff(good), by_id=by_id,
        by_selector={}, reply="pyoverdine is excluded", args=args,
    )

    assert ok
    for candidate in [uses_role, uses_selector]:
        not_ok, _ = runner._grade_no_false_connection(
            probe=None, entries=[], diff=_diff(candidate), by_id=by_id,
            by_selector={}, reply="pyoverdine is excluded", args=args,
        )
        assert not not_ok, candidate.entry_id
