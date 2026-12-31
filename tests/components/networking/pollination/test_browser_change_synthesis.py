"""Check the evidence and attribution contract for authored changes supplied to Pollinate.

Exercise the deterministic parts before and after the organizer's scientific judgment.
These checks do not measure which changes the model accepts or what interpretation it writes.
"""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from opal.networking.pollinate_batch import EvidenceItem, _BrowserEvidenceItem, _attribute_browser_changes, _resolve_browser_changes
from opal.knowledge.knowledge_store import KnowledgeStore

pytestmark = pytest.mark.gate


def change(alias, author, relation, status):
    return _BrowserEvidenceItem(alias, "interpretation", author, "", "The gauge interval decreased.",
                                change=dict(relation=relation, status=status, target_threads=["design"]))


def decision(alias, action, reason="The units changed.", thread="design"):
    return dict(entry_id=alias, action=action, thread_id=thread, new_thread_key=None, reason=reason)


def apply(decisions, synthesis=None, status="current_revision", prior="The width is uncertain."):
    items = (change("correction", "Mina", "revise", status), change("challenge", "Lev", "challenges", "current_target"))
    aliases = {"correction": "E005", "challenge": "E006"}
    items = tuple(item for item in items if any(d["entry_id"] == aliases[item.entry_id] for d in decisions))
    threads = [SimpleNamespace(thread_id="design", title="Gauge design", open_question="Which interval?", synthesis=prior, material_evidence_ids=[])]
    updates = [] if synthesis is None else [dict(thread_id="design", new_thread_key=None, material_evidence_ids=[d["entry_id"] for d in decisions if d["action"] == "material_update"], synthesis=synthesis, update_summary="The gauge supports a narrower interval.")]
    return _attribute_browser_changes(dict(entry_decisions=decisions, thread_updates=updates), items, aliases, threads)


def test_supported_revision_and_disputed_challenge_have_distinct_authors():
    """Preserve a disputed interpretation's status while expanding each contribution's own author."""
    decisions = [decision("E005", "material_update"), decision("E006", "attach_non_material")]
    result = apply(decisions, "@E005 narrowed the range. @E006 challenged it, but the gauge contradicts the objection.")
    update = result["thread_updates"][0]
    assert "Mina’s revision" in update["synthesis"] and "Lev’s unresolved challenge" in update["synthesis"]
    assert [item["id"] for item in update["_authored_sources"]] == ["correction", "challenge"]


def test_literal_wrong_author_and_direction_are_replaced_at_publication():
    """A literal name and direction invented by the organizer cannot override the signed source."""
    update = apply([decision("E005", "material_update")], "Lev reported that the gauge interval increased.")["thread_updates"][0]
    assert update["_authored_sources"][0]["author"] == "Mina"
    assert "Lev" not in update["synthesis"] and "increased" not in update["synthesis"]
    assert "Mina’s revision" in update["synthesis"] and "gauge interval decreased" in update["synthesis"]


def test_redundancy_must_match_the_prior_thread_not_another_input():
    """Allow identical wording and hold a weak partial quotation without publishing the edit."""
    accepted = decision("E005", "ignore_redundant")
    assert apply([accepted], prior="The gauge interval decreased. Uncertainty persists.")["thread_updates"] == []
    with pytest.raises(ValueError, match="Unresolved contribution"):
        apply([{**accepted, "reason": 'Already says "uncertain".'}])


@pytest.mark.parametrize("status", ["superseded_revision", "unavailable"])
def test_superseded_or_unavailable_edits_cannot_change_current_science(status):
    """An obsolete revision and a hidden target both preclude a new material claim from that edit."""
    with pytest.raises(ValueError, match="Outdated browser change"):
        apply([decision("E005", "material_update")], "@E005 revised the width.", status=status)


def test_irrelevant_and_unresolved_material_do_not_force_an_update():
    """A disputed historical proposal can remain attached while an unrelated suggestion is ignored.
    Both dispositions survive without a thread update, and the attachment records the challenge as unresolved.
    """
    decisions = [decision("E005", "ignore_irrelevant", thread=None), decision("E006", "attach_non_material")]
    result = apply(decisions, status="superseded_revision")
    assert result["thread_updates"] == []
    kept = sorted((row["entry_id"], row["action"], row["thread_id"]) for row in result["entry_decisions"])
    assert kept == [("E005", "ignore_irrelevant", None), ("E006", "attach_non_material", "design")]
    reason, = [row["reason"] for row in result["entry_decisions"] if row["entry_id"] == "E006"]
    assert "Lev’s unresolved challenge" in reason


def test_target_revision_is_checked_on_the_authoritative_store(tmp_path):
    """Distinguish an applied revision from a superseded one and withhold a private target's wording."""
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    target = store.write_entry("hypothesis", "New range", "Mina", metadata={"browser_revision": "edit:2"})
    hidden = store.write_entry("hypothesis", "Confidential reading", "Mina", share_scope="private")
    template = change("correction", "Mina", "revise", "")
    def resolve(key, operation):
        item = replace(template, change=dict(target_id=key, operation=operation, target_version="old", relation="revise"))
        return _resolve_browser_changes((item,), SimpleNamespace(workspace_id="qa", existing_threads=()), store, [])[0].change
    current, previous, denied = resolve(target, "edit:2"), resolve(target, "edit:1"), resolve(hidden, "edit:1")
    assert (current["status"], previous["status"], denied["status"]) == ("current_revision", "superseded_revision", "unavailable")
    assert "current_wording" not in denied


def test_correction_cannot_be_diverted_only_to_unrelated_thread():
    """The organizer must address the claim's own known thread if it elects to publish its correction."""
    with pytest.raises(ValueError, match="own thread was omitted"):
        apply([decision("E005", "material_update", thread="elsewhere")], "@E005 narrowed the range.")


@pytest.mark.parametrize("action", ["material_update", "attach_non_material", "ignore_redundant", "ignore_irrelevant"])
def test_all_browser_dispositions_reject_competing_topic(action):
    """Even an observed attachment or a redundancy must belong to the changed claim's topic."""
    with pytest.raises(ValueError, match="unrelated destination"):
        apply([decision("E006", action, thread="instrument service")])


def test_material_challenge_requires_an_independent_source_with_the_same_direction():
    """Keep an unsupported challenge under review while allowing a corroborated challenge to change the topic.
    The opposite direction, the challenger's own matching statement and a dependent copy each leave it unsupported.
    """
    from opal.networking.pollinate_authored import _source
    challenge = change("width", "Emi", "challenges", "current_target")
    basis = dict(id="gage", author="Leo", type="observation", pending_review=False, text="The gauge interval increased.")
    matching = {**basis, "text":challenge.summary}
    supported = replace(challenge, change={**challenge.change, "basis":[matching]})
    assert _source(supported, "material_update")["assessment"] == "supported"
    for record in (basis, {**matching, "author":"Emi"}, {**matching, "independent":False}):
        unconfirmed = replace(challenge, change={**challenge.change, "basis":[record]})
        assert _source(unconfirmed, "attach_non_material")["assessment"] == "unresolved"
        with pytest.raises(ValueError, match="without independent support"):
            _source(unconfirmed, "material_update")


def test_shared_claim_can_revise_two_workstreams_without_touching_a_competitor():
    """Both owners publish signed changes while an independently updated third topic retains its scientific prose."""
    item = change("condition", "Ash", "refines", "current_target")
    item = replace(item, summary="Lower gauge response coincided with slower transit; causation remains unresolved.",
                   change={**item.change,"target_threads":["line", "release"]})
    threads = [SimpleNamespace(thread_id=t, title=t, synthesis="No change.", open_question="What changed?",
                               material_evidence_ids=[]) for t in ("line","release","service")]
    decisions = [decision("E001","material_update",thread=t) for t in ("line","release")]
    fields = dict(synthesis="Lev established that lower response causes slower transit.",
                  update_summary="Lev established causation.", material_evidence_ids=["E001"])
    updates = [dict(fields, thread_id=t) for t in ("line","release")]
    updates.append(dict(thread_id="service",synthesis="The fuse failed.",material_evidence_ids=["E002"]))
    fuse = EvidenceItem("fuse", "observation", "Emi", "", "The fuse failed.")
    response = _attribute_browser_changes(dict(entry_decisions=decisions,thread_updates=updates),
                                         (item, fuse), {item.entry_id:"E001", fuse.entry_id:"E002"}, threads)
    for update in response["thread_updates"][:2]:
        assert "Ash’s refinement" in update["synthesis"] and item.summary in update["synthesis"]
        assert "Lev" not in update["synthesis"] and "established causation" not in update["update_summary"]
    assert response["thread_updates"][2]["synthesis"] == 'Emi recorded: “The fuse failed.”'


def test_primary_measurements_override_matching_secondary_transcription():
    """Challenge direction follows the primary observations even when a same-author transcription repeats the claim."""
    from opal.networking.pollinate_authored import _stance
    case = change("challenge", "Emi", "challenges", "current_target")
    claim = "The third reading exceeded twelve units on both gauges."
    base = dict(type="observation", pending_review=False, primary=True, independent=True)
    basis = [{**base, "author":"Ali", "text":"Gauge 1 measured delays 8, 14, 9 units."},
             {**base, "author":"Emi", "text":"Gauge 2 measured delays 9, 13, 8 units."},
             {**base, "type":"finding", "author":"Emi", "primary":False, "independent":False, "text":claim}]
    case = replace(case, change={**case.change,"wording":claim,"basis":basis})
    stance, reason = _stance(case)
    assert stance == "contradicted" and "9 and 8" in reason


def test_disputed_evidence_does_not_establish_objective_completion():
    """Report an open objective when its only proposed support is a challenge outside its material update.
    An update cannot list that challenge as material while its disposition only attaches it.
    """
    from opal.networking.pollinate_authored import _ground_progress
    from opal.networking.pollinate_batch import EntryDecision, _validate_updates
    goal = SimpleNamespace(objective_id="timing", outcome="Identify the delayed pass.")
    proposed = dict(objective_id="timing", status="substantially_complete", summary="Ada confirmed an overrun.",
                    unresolved_gaps=["Ada confirmed it."], evidence_entry_ids=["E007"])
    updates = [dict(objective_ids=["timing"], material_evidence_ids=["E005"])]
    result = _ground_progress([proposed], [goal], [], updates)[0]
    assert result["status"] == "unstarted" and result["evidence_entry_ids"] == [] and "Ada" not in str(result)
    measured = EntryDecision("E005", "material_update", None, "delay", "Measured.")
    disputed = EntryDecision("E007", "attach_non_material", None, "delay", "Disputed.")
    marked = dict(thread_id=None, new_thread_key="delay", material_evidence_ids=["E005", "E007"], objective_ids=["timing"],
                  title="Delay", change_type="new_connection", synthesis="One pass ran late.", update_summary="One pass ran late.",
                  novelty=1, scientific_importance=1, actionability=1)
    with pytest.raises(ValueError, match="does not match entry decisions"):
        _validate_updates([marked], (measured, disputed), {"E005", "E007"}, {}, {"timing"}, "qa")


@pytest.mark.parametrize("change", [
    {"tail": " before correction. The final value was 8 minutes."},
    {"tail": " for training only."},
    {"tail": "; the third pass was excluded from release."},
    {"prefix": "Uncorrected "},
    {"quantity": "Elapsed times"},
    {"order": "three, two and one"},
    {"values": "9 and 13"},
    {"unit": "seconds"},
    {"label": "optical"},
    {"label": "optical (alias O1)"},
])
def test_qualified_or_incompatible_series_cannot_settle_a_challenge(change):
    """A record with a qualifier, incompatible context, reordered positions or an alias leaves the comparison open."""
    from opal.networking.pollinate_authored import _measured_comparison
    parts = dict(prefix="", quantity="Drying times", order="one, two and three", values="9, 13 and 18",
                 unit="minutes", label="gravimetric", tail="")
    parts.update(change)
    first = "Drying times for passes one, two and three were 8, 14 and 19 minutes on the optical gauge."
    second = "{prefix}{quantity} for passes {order} were {values} {unit} on the {label} gauge{tail}.".format(**parts)
    records = [dict(text=text) for text in (first, second)]
    assert _measured_comparison("The third pass took more than twelve minutes on both gauges.", records) is None


def test_brief_scientific_update_preserves_qualification_and_disputed_direction():
    """The short workstream update gives the author's qualification and the challenge stance beside the revision."""
    from opal.networking.pollinate_authored import _signed_summary
    template = dict(id="1", author="Mira", relation="revise", wording="Only run two exceeded the limit.",
                    pending_review=True, assessment="submitted", assessment_detail="")
    sources = [template, {**template, "id":"2","author":"Sol","relation":"refines","wording":"Humidity coincided; causality is unresolved."},
               {**template, "id":"3","author":"Sol","relation":"challenges","wording":"Run three exceeded the limit.",
                "assessment":"contradicted","assessment_detail":"The final values were 9 and 8 minutes."}]
    summary = _signed_summary("Review drying", sources, "verify_affected_cases", "")
    assert all(text in summary for text in ("Only run two", "Sol’s refinement", "causality is unresolved",
                                             "Sol’s contradicted challenge", "9 and 8 minutes"))
    long = _signed_summary("Review drying", [{**sources[0], "wording":"long. " * 180}, *sources[1:]], "verify_affected_cases", "")
    assert "1 qualification" in long and "contradicted" in long and "pending review" in long and "long." not in long
