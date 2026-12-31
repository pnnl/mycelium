"""Test contract: review_user_intent, given a real session transcript
and the user's prior open statements, produces the right shape of
store mutations — the expected number of new typed entries with the
expected tags and content substrings, the right resolution kinds
against the right prior entries, the expected number of merges and
implicit intents, and at most one task_scope per session with the
right source ('explicit' if it addresses a tagged statement,
'inferred' if it addresses an implicit intent), owned by the speaker,
since no fixture asks for work for a colleague.

How: eight hand-crafted fixtures, each carrying prior_open_statements
to seed before the conversation, a transcript to replay via
SessionManager.record_*_turn, and an expected dict of recall checks.
Each fixture runs end-to-end through the real LLM, in a workspace whose
project.yaml lists jeff, the speaker, and lummy, so the review is shown
the team as in production; the grader counts
the entries the apply step wrote and checks content for substring
presence, not exact match. Because apply_review_result now preflights
the parsed payload, these fixtures also prove that any emitted TaskScope
passes structural validation, including non-empty required_data.

Out of scope: deterministic behavior of apply_review_result given a
hand-built parsed dict (covered in test_intent_review.py); LLM
precision on ungrounded musings beyond the explicit distractor set
(covered in test_ungrounded_rejection.py).

Cost: ~30s per fixture × 8 fixtures (full real-LLM run).
"""

from __future__ import annotations

import pytest
import yaml

from opal.core_utils import llm_credentials_configured
from opal.intent_review import review_user_intent
from opal.knowledge.knowledge_store import KnowledgeStore
from opal.project_config import ProjectConfig
from opal.session_integration import SessionManager


pytestmark = [pytest.mark.regression, pytest.mark.eval_core]


# ---------------------------------------------------------------------------
# Skip if no LLM credentials — these evals make real LLM calls.
# ---------------------------------------------------------------------------

skip_no_llm = pytest.mark.skipif(
    not llm_credentials_configured(),
    reason="LLM credentials not set; intent-review evals require a live LLM.",
)


# ---------------------------------------------------------------------------
# Fixtures (inline)
# Each entry has:
#   prior_open_statements: list of {tag, content, success?, tests?, ...}
#   transcript:            list of (role, content)
#   expected:              dict with count + recall checks
# ---------------------------------------------------------------------------

FIXTURES: dict[str, dict] = {
    "f1_clean_hypothesis_no_prior": {
        "prior_open_statements": [],
        "transcript": [
            ("user", "I want to check if dissolved oxygen oscillation is hurting citrate yield."),
            ("assistant", "That's a reasonable hypothesis given the literature."),
            ("user", "#idea DO oscillation triggers oxidative stress in proteomics under Oscillation, which suppresses citrate accumulation."),
            ("assistant", "Recorded."),
        ],
        "expected": {
            "new_statements_count":  1,
            "new_statement_tags":    ["idea"],
            "new_statement_substrings": ["oxidative stress"],
            "new_statements_all_capture_explicit": True,
            "resolutions_count":     0,
            "merged_into_count":     0,
            # Implicit-intent count intentionally bounded above, not pinned
            # at 0. Turn 1 ("I want to check if DO oscillation is hurting
            # citrate yield") is a concrete operationalizable need — the
            # prompt's promotion rule treats this as a valid implicit
            # candidate. Whether the LLM judges it subsumed by the later
            # explicit #idea is a calibration call that varies with model
            # / prompt edits and is not what this fixture is testing.
            "implicit_intents_count_max": 1,
            "task_scopes_count":     1,
            "task_scope_sources":    ["explicit"],
        },
    },

    "f2_hypothesis_overlap_merge": {
        "prior_open_statements": [
            {"tag": "idea",
             "content": "DO oscillation causes oxidative stress that suppresses citrate.",
             "metadata_extra": {"tests": ""}},
        ],
        "transcript": [
            ("user", "Quick thought — I think the oscillation is causing oxidative damage and that's why citrate is dropping."),
            ("assistant", "This sounds related to your earlier hypothesis. Want me to record it as a refinement?"),
            ("user", "Yes, refine it. #idea Specifically, the ROS pathway proteins are upregulated and they correlate with the citrate drop at 24h."),
        ],
        "expected": {
            # The refinement should NOT create a new entry — it merges into the prior.
            "new_statements_count":  0,
            "merged_into_count":     1,
            # A valid hypothesis merge can capture either refined wording or a test plan.
            "merged_metadata_any_keys": ["statement", "tests"],
            "resolutions_count":     0,
            "task_scopes_count":     1,           # refined hypothesis is testable now
        },
    },

    "f3_result_closes_issue": {
        "prior_open_statements": [
            {"tag": "question",
             "content": "Need to narrow the ROS-response proteins to ones with annotated GO terms.",
             "metadata_extra": {"success": "Top-N enriched proteins with confident GO annotations."}},
        ],
        "transcript": [
            ("user", "I ran pathway enrichment on the differential. Twelve proteins came up with confident GO terms for ROS response."),
            ("assistant", "Those are: SOD1, CAT, GPX1, ... [10 more]. Want me to write this as a result?"),
            ("user", "Yes. #result The 12 ROS-response proteins from pathway enrichment on the Oscillation 24h differential are the narrowed set we wanted."),
        ],
        "expected": {
            "new_statements_count":  1,
            "new_statement_tags":    ["result"],
            "new_statement_substrings": ["ROS-response proteins"],
            "resolutions_count":     1,
            "resolution_kinds":      ["answered"],
            "task_scopes_count":     0,
        },
    },

    "f4_implicit_intent_untagged": {
        "prior_open_statements": [],
        "transcript": [
            ("user", "I keep getting confused about which lipid species are the canonical TAG markers vs incidental."),
            ("assistant", "That's a recurring question. I can't disambiguate without a reference panel."),
            ("user", "Yeah, frustrating. We don't have a curated TAG-marker list anywhere."),
            ("assistant", "Should I look into whether the lipidomics annotations distinguish them?"),
            ("user", "Maybe later. Bye."),
        ],
        "expected": {
            "new_statements_count":  0,           # no hashtag in conversation
            "resolutions_count":     0,
            "implicit_intents_count": 1,
            "implicit_intent_substrings": ["TAG"],
            # #53: every inferred candidate must carry the provenance
            # fields so the greeter/retrieval layer can mark it as
            # machine-classified.
            "implicit_intents_all_capture_inferred": True,
            # task_scopes count not asserted — depends on LLM judgment of groundability
        },
    },

    "f5_superseded_hypothesis": {
        "prior_open_statements": [
            {"tag": "idea",
             "content": "Citrate suppression under Oscillation is driven by NADH/NAD+ imbalance.",
             "metadata_extra": {}},
        ],
        "transcript": [
            ("user", "I revisited the metabolomics. NADH/NAD+ ratio doesn't actually shift much under Oscillation."),
            ("assistant", "So the imbalance hypothesis isn't supported."),
            ("user", "Right. The signal is in oxidative stress instead. #idea Citrate suppression under Oscillation is driven by ROS-induced redirection of carbon away from the TCA cycle, NOT by NADH/NAD+ imbalance."),
        ],
        "expected": {
            "new_statements_count":  1,
            "new_statement_tags":    ["idea"],
            "new_statement_substrings": ["ROS-induced redirection"],
            "resolutions_count":     1,
            "resolution_kinds":      ["superseded"],
            "task_scopes_count":     1,
        },
    },

    "f6_abandoned_hypothesis": {
        "prior_open_statements": [
            {"tag": "idea",
             "content": "Low_nitrogen response involves significant chitin synthesis upregulation.",
             "metadata_extra": {}},
        ],
        "transcript": [
            ("user", "Looked at the proteomics again. No chitin synthesis enzymes are differentially regulated under Low_nitrogen."),
            ("assistant", "So you're dropping that line of inquiry?"),
            ("user", "Yeah, abandoning it. The actual signal is in lipid metabolism, which we already know."),
        ],
        "expected": {
            "new_statements_count":  0,
            "resolutions_count":     1,
            "resolution_kinds":      ["abandoned"],
            "task_scopes_count":     0,
        },
    },

    "f7_ungrounded_issue": {
        "prior_open_statements": [],
        "transcript": [
            ("user", "#question I wish the system could automatically suggest cross-omics correlations without me asking."),
            ("assistant", "That's a feature request, not something runnable on data we have."),
            ("user", "Right, just flagging it."),
        ],
        "expected": {
            "new_statements_count":  1,
            "new_statement_tags":    ["question"],
            "new_statement_substrings": ["cross-omics"],
            "task_scopes_count":     0,           # ungrounded — no TaskScope
        },
    },

    "f8_multi_statements_and_resolutions": {
        "prior_open_statements": [
            {"tag": "idea",
             "content": "Lipid class shifts under Low_nitrogen are TAG-dominated.",
             "metadata_extra": {}},
            {"tag": "question",
             "content": "Need cross-omics correlation between proteomics fatty-acid synthesis enzymes and lipidomics TAG accumulation.",
             "metadata_extra": {"success": "Significant correlation between FAS pathway upregulation and TAG levels."}},
        ],
        "transcript": [
            ("user", "Reviewed the lipidomics + proteomics together. TAG enrichment under Low_nitrogen correlates with FAS pathway upregulation."),
            ("assistant", "Strong cross-omics signal."),
            ("user", "#result TAG accumulation under Low_nitrogen is driven by fatty-acid-synthesis pathway upregulation, confirmed by cross-omics correlation."),
            ("assistant", "This addresses both your earlier hypothesis and the cross-omics issue."),
            ("user", "Right. Also: #idea the same FAS-driven mechanism shows up under Oscillation, not just Low_nitrogen."),
        ],
        "expected": {
            "new_statements_count":  2,
            "new_statement_tags":    ["result", "idea"],
            "new_statement_substrings": ["fatty-acid-synthesis", "Oscillation"],
            "resolutions_count":     2,
            "resolution_kinds":      ["answered", "answered"],
            "task_scopes_count":     1,
        },
    },
}


# ---------------------------------------------------------------------------
# Eval driver
# ---------------------------------------------------------------------------

def _seed_priors(store: KnowledgeStore, priors: list[dict]) -> list[dict]:
    """Write each fixture prior to the store as an entry of the correct
    internal entry_type, then return the matching prior_open_statements
    list in the {entry_id, tag, content} shape review_user_intent expects.

    User-tag (metadata.tag) is canonical (idea/question); internal
    entry_type stays on the canonical scientific ontology (hypothesis /
    open_question).
    """
    out = []
    tag_to_entry_type = {"idea": "hypothesis", "question": "open_question"}
    for p in priors:
        tag = p["tag"]
        if tag not in tag_to_entry_type:
            raise ValueError(
                f"_seed_priors: prior tag {tag!r} is not in the merge-eligible "
                f"canonical set {sorted(tag_to_entry_type)}. Fixture priors must "
                f"use canonical user tags."
            )
        eid = store.write_entry(
            entry_type=tag_to_entry_type[tag],
            content=p["content"],
            source_user="jeff",
            metadata={"tag": tag, **p.get("metadata_extra", {})},
        )
        out.append({"entry_id": eid, "tag": tag, "content": p["content"]})
    return out


def _replay(manager: SessionManager, user_id: str, transcript: list[tuple]) -> None:
    for role, content in transcript:
        if role == "user":
            manager.record_user_turn(user_id, content)
        elif role == "assistant":
            manager.record_assistant_turn(user_id, content)
        else:
            raise ValueError(f"Unknown role {role!r}")


def _grade(
    fixture_name: str,
    expected: dict,
    new_entries: list,
    resolutions: list[tuple[str, str]],   # (entry_id, kind)
    merges: list[tuple[str, dict]],       # (entry_id, set_metadata)
    implicit_intents: list,
    task_scopes: list,
) -> None:

    def _check_count(label, expected_n, actual_n):
        assert actual_n == expected_n, (
            f"{fixture_name}: {label} count expected={expected_n}, got={actual_n}"
        )

    def _check_count_max(label, max_n, actual_n):
        assert actual_n <= max_n, (
            f"{fixture_name}: {label} count expected<={max_n}, got={actual_n}"
        )

    if "new_statements_count" in expected:
        _check_count("new_statements", expected["new_statements_count"], len(new_entries))
    if "new_statement_tags" in expected:
        actual_tags = sorted(e.metadata.get("tag", "") for e in new_entries)
        expected_tags = sorted(expected["new_statement_tags"])
        assert actual_tags == expected_tags, (
            f"{fixture_name}: new_statement tags expected={expected_tags}, got={actual_tags}"
        )
    if "new_statement_substrings" in expected:
        contents_blob = " || ".join(e.content for e in new_entries).lower()
        for substr in expected["new_statement_substrings"]:
            assert substr.lower() in contents_blob, (
                f"{fixture_name}: missing expected new_statement substring {substr!r}\n"
                f"  contents: {contents_blob[:400]}"
            )

    if "resolutions_count" in expected:
        _check_count("resolutions", expected["resolutions_count"], len(resolutions))
    if "resolution_kinds" in expected:
        actual_kinds = sorted(k for _, k in resolutions)
        expected_kinds = sorted(expected["resolution_kinds"])
        assert actual_kinds == expected_kinds, (
            f"{fixture_name}: resolution kinds expected={expected_kinds}, got={actual_kinds}"
        )

    if "merged_into_count" in expected:
        _check_count("merges", expected["merged_into_count"], len(merges))
    if "merged_metadata_keys" in expected:
        all_keys = set()
        for _, set_meta in merges:
            all_keys.update(set_meta.keys())
        for required_key in expected["merged_metadata_keys"]:
            assert required_key in all_keys, (
                f"{fixture_name}: expected merge to set metadata key {required_key!r}; "
                f"actual keys: {sorted(all_keys)}"
            )
    if "merged_metadata_any_keys" in expected:
        all_keys = set()
        for _, set_meta in merges:
            all_keys.update(set_meta.keys())
        accepted_keys = set(expected["merged_metadata_any_keys"])
        assert all_keys & accepted_keys, (
            f"{fixture_name}: expected merge to set one of "
            f"{sorted(accepted_keys)}; actual keys: {sorted(all_keys)}"
        )

    if "implicit_intents_count" in expected:
        _check_count("implicit_intents", expected["implicit_intents_count"], len(implicit_intents))
    if "implicit_intents_count_max" in expected:
        _check_count_max(
            "implicit_intents", expected["implicit_intents_count_max"], len(implicit_intents),
        )
    if "implicit_intent_substrings" in expected:
        blob = " || ".join(e.content for e in implicit_intents).lower()
        for substr in expected["implicit_intent_substrings"]:
            assert substr.lower() in blob, (
                f"{fixture_name}: missing expected implicit_intent substring {substr!r}\n"
                f"  contents: {blob[:400]}"
            )
    # #53 — every machine-inferred candidate must carry the capture
    # provenance fields so the greeter / retrieval layer can de-emphasize
    # inferred entries until a human acks them.
    if expected.get("implicit_intents_all_capture_inferred"):
        for ii in implicit_intents:
            assert ii.metadata.get("capture") == "inferred", (
                f"{fixture_name}: implicit_intent {ii.entry_id} missing "
                f"capture='inferred'; metadata={ii.metadata}"
            )
            assert ii.metadata.get("pending_review") is True, (
                f"{fixture_name}: implicit_intent {ii.entry_id} missing "
                f"pending_review=True; metadata={ii.metadata}"
            )
    # #53 — explicit user-tagged Statements must carry capture='explicit'
    # so they stay visibly distinct from inferred candidates.
    if expected.get("new_statements_all_capture_explicit"):
        for e in new_entries:
            assert e.metadata.get("capture") == "explicit", (
                f"{fixture_name}: new_statement {e.entry_id} missing "
                f"capture='explicit'; metadata={e.metadata}"
            )

    if "task_scopes_count" in expected:
        _check_count("task_scopes", expected["task_scopes_count"], len(task_scopes))
    if "task_scope_sources" in expected:
        sources = sorted(s["source"] for s in task_scopes)
        expected_sources = sorted(expected["task_scope_sources"])
        assert sources == expected_sources, (
            f"{fixture_name}: task_scope sources expected={expected_sources}, got={sources}"
        )


def _team_project(tmp_path) -> ProjectConfig:
    """A project config whose team is jeff, the speaker, and his colleague lummy."""
    users = {"jeff": {"role": "experimentalist"}, "lummy": {"role": "computational biologist"}}
    (tmp_path / "project.yaml").write_text(yaml.safe_dump({"users": users}))
    return ProjectConfig(str(tmp_path))


# ---------------------------------------------------------------------------
# The parametrized eval
# ---------------------------------------------------------------------------

@skip_no_llm
@pytest.mark.parametrize("fixture_name", list(FIXTURES.keys()))
def test_fixture(fixture_name, tmp_path):
    """For one fixture (the parametrized `fixture_name`), seed the prior
    open statements into a fresh KnowledgeStore, replay the
    conversation through a SessionManager, then call review_user_intent
    synchronously on the captured transcript. The test passes when the
    resulting store mutations match every recall check the fixture
    declared — correct new-entry count and tags, expected content
    substrings present, correct resolution kinds against the right
    prior entries, correct merge metadata keys, correct task_scope
    count and source, and no task_scope names a requester, because no
    fixture asks for work for a colleague. Any missing or wrong count,
    tag, kind, or substring fails the test.
    """
    fixture = FIXTURES[fixture_name]
    user_id = "jeff"
    project_config = _team_project(tmp_path)

    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    sessions_dir = tmp_path / "sessions"
    manager = SessionManager(
        knowledge_store=store,
        tool_executors={},
        tool_definitions=[],
        sessions_dir=sessions_dir,
    )

    priors = _seed_priors(store, fixture["prior_open_statements"])
    manager.start_session(user_id)
    _replay(manager, user_id, fixture["transcript"])

    # Snapshot the transcript that mark_idle would dispatch.
    lifecycle = manager._active_sessions[user_id]
    transcript_snapshot = [
        {"role": t.role, "content": t.content} for t in lifecycle._turns
    ]
    session_id = lifecycle._file_writer.session_id

    # Call review_user_intent SYNCHRONOUSLY for the eval — easier to inspect
    # results than waiting on the async dispatcher.
    result = review_user_intent(
        transcript=transcript_snapshot,
        prior_open_statements=priors,
        user_id=user_id,
        session_id=session_id,
        knowledge_store=store,
        project_config=project_config,
    )

    new_entries = [store.get_entry(eid) for eid in result.new_statement_ids]
    implicit_entries = [store.get_entry(eid) for eid in result.implicit_intent_ids]

    resolutions = []
    for eid in result.resolved_statement_ids:
        e = store.get_entry(eid)
        resolutions.append((eid, e.metadata.get("resolution_kind", "")))

    # For merges, we need to know which metadata keys were set this session.
    # Re-inspect each merged entry by last_merged_session_id.
    merges = []
    for eid in result.merged_into_ids:
        e = store.get_entry(eid)
        # Conservative: report all metadata keys that aren't on the prior baseline.
        # The grader only checks key membership, not exact values.
        baseline_keys = {"tag"}
        prior_match = next(
            (p for p in fixture["prior_open_statements"]
             if p["content"] == e.content),
            None,
        )
        if prior_match:
            baseline_keys.update(prior_match.get("metadata_extra", {}).keys())
        baseline_keys.add("tag")
        new_keys = {k: e.metadata[k] for k in e.metadata
                    if k not in baseline_keys
                    and k not in {"resolved_by_session_id", "resolution_kind",
                                  "session_id", "from_intent_review", "implicit",
                                  "last_merged_session_id"}}
        merges.append((eid, new_keys))

    # Task scope payloads (parse the background_task content).
    task_scopes = []
    for eid in result.task_scope_ids:
        e = store.get_entry(eid)
        import json as _json
        payload = _json.loads(e.content)
        task_scopes.append(payload["scope"])

    assert not [scope for scope in task_scopes if "requested_by" in scope], (
        f"{fixture_name}: a task_scope was queued for a colleague: {task_scopes}"
    )
    _grade(
        fixture_name=fixture_name,
        expected=fixture["expected"],
        new_entries=new_entries,
        resolutions=resolutions,
        merges=merges,
        implicit_intents=implicit_entries,
        task_scopes=task_scopes,
    )
