"""Test contract: map and prepared chat project one bounded, current, authorized plan.

How: change a real plan's evidence, roster, membership, forecast and on-disk history between reads.
Out of scope: model judgment, frontend rendering and network authentication.
"""

from copy import copy, deepcopy
from datetime import timedelta
import json

import pytest

from opal.knowledge.planning import planning_time, source_pins
from opal.networking import pollinate
from opal.optimization.browser_reader import BrowserReader, MAX_BYTES
from tests.components.networking.germination.test_planning_forecast import _options, _save, _source
from tests.components.networking.germination.test_planning_journal import (
    _journals, _proposal, _record, _wait_target, site,
)
from tests.components.networking.pollination.test_pollinate_publication import _restart


pytestmark = pytest.mark.gate


def _effects(site):
    paths = [site.store.store_path, *site.root.rglob("*.jsonl"), *site.root.rglob("*.json")]
    return {path: path.read_bytes() for path in paths if path.is_file()}


def _read(site, reader):
    before = _effects(site)
    with planning_time(site.time):
        overview = reader.overview()
        chat = reader.chat_context("release")
    assert _effects(site) == before
    assert len(json.dumps(overview).encode()) <= MAX_BYTES
    assert overview.get("planning") == chat.get("planning")
    return overview.get("planning")


def test_inferred_question_keeps_qualified_evidence_until_revised(site, monkeypatch):
    """One pending question cites the exact qualified source and disappears after a change to the same ID."""
    key = _record(site)
    site.store.update_entry_metadata_fields(key, {"qualification": "Only one site.", "pending_review": True})
    monkeypatch.setattr(pollinate, "complete_structured", lambda *a, **kw: _proposal(key))
    site.drain()
    journal, = _journals(site)
    reader = BrowserReader(site, "lee")
    snapshot = _read(site, reader)
    row, = snapshot["rows"]
    assert row["pending_review"] and row["questions"][0]["pending_review"]
    assert row["owner"] is None and row["journal_id"] == journal.entry_id
    assert row["objectives"] == [dict(id="goal", outcome="Verify coverage")]
    assert row["reason"] == "Record absent."
    assert row["evidence"] == [dict(id=key, author="pat", text="A shared check lacks a record.",
                                    pending_review=True, qualification="Only one site.", at=site.store.get_entry(key).timestamp,
                                    version=source_pins(site.store, [key])[key])]

    site.store.update_entry_metadata_fields(key, {"qualification": "Only a draft."})
    assert _read(site, reader) is None


def test_forecast_reversal_preserves_owner_basis_and_makes_no_receipts(site):
    """At 60% timely response, a four-hour penalty changes 1 to 2.6 expected hours and 3 to 4.6, past direct work."""
    pins = _source(site)
    first = _save(site, pins, request_id="first")
    reader = BrowserReader(site, "lee")
    initial, = _read(site, reader)["comparisons"]
    assert initial["id"] == first and initial["owner"] == "pat"
    assert initial["assessment"]["preferred"] == ["wait"]
    assert initial["assessment"]["options"][0]["expected_hours"] == pytest.approx(2.6)
    second = _save(site, pins, request_id="second", head=first, decision=_options(site, 3))
    site.config.raw["planning"]["mode"] = "paused"
    site.store = _restart(site.store)
    replacement, = _read(site, reader)["comparisons"]
    assert replacement["id"] == second and pins.items() <= replacement["pins"].items()
    assert replacement["assessment"]["preferred"] == ["direct"]
    assert replacement["assessment"]["options"][0]["expected_hours"] == pytest.approx(4.6)
    site.time += timedelta(days=2)
    assert _read(site, reader) is None


def test_live_profiles_membership_and_workspace_bounds(site):
    """The current role follows the roster, while another workspace or a removed viewer receives no plan."""
    _, _, key = _wait_target(site)
    reader = BrowserReader(site, "lee")
    initial, = _read(site, reader)["rows"]
    assert initial["id"] == key and initial["role"] == "author" and initial["state"] == "possible"
    site.config.users["pat"]["role"] = "editor"
    changed = _read(site, reader)
    assert changed["rows"][0]["role"] == "editor"
    site.store = _restart(site.store)
    assert _read(site, BrowserReader(site, "lee")) == changed
    other = copy(site)
    other.workspace_id = "another"
    other.project_config = deepcopy(site.config)
    other.project_config.raw["project"] = {"workspace_id": site.workspace_id}
    assert _read(other, BrowserReader(other, "lee")) is None
    site.config.users.pop("lee")
    assert _read(site, reader) is None
    assert _read(site, BrowserReader(site, "pat")) == changed


def test_private_or_revoked_evidence_never_contributes_text_or_omissions(site):
    """An unrelated private question stays invisible even when oversized, and revocation removes the dependent task."""
    _, question, _ = _wait_target(site)
    reader = BrowserReader(site, "lee")
    before = _read(site, reader)
    assert before and not before["omitted"]
    site.store.write_entry("open_question", "secret" * 12000, "pat", share_scope="private")
    assert _read(site, reader) == before
    owner = _read(site, BrowserReader(site, "pat"))
    assert owner["omitted"] and "secret" not in json.dumps(owner)
    site.store.update_entry_metadata_fields(question, {"revoked": True})
    assert _read(site, reader) is None


def test_manual_task_edit_cannot_invent_consent(site):
    """After a full index rebuild, a hand-edited refusal is not shown as accepted, while a real acceptance still is."""
    writer, question, key = _wait_target(site)
    head = writer.event("pat", "ignore", key, key, "ignore", reason="No time.")
    assert _read(site, BrowserReader(site, "lee"))["rows"][0]["state"] == "ignored"
    instruction = dict(owner="pat", questions=[question], inputs=[], output="Index", check="Signed", reason="Confirm.")
    genuine = writer.propose("pat", "index", instruction, source_pins(site.store, [question]))
    writer.event("pat", "accept", genuine, genuine, "accept")
    path = site.store.store_path
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    event, = [row for row in rows if row["entry_id"] == head]
    event["content"] = event["content"].replace('"ignore"', '"accept"')
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    site.store = _restart(site.store)
    assert json.loads(site.store.get_entry(head).content)["action"] == "accept"
    current = _read(site, BrowserReader(site, "lee")) or {"rows": []}
    assert [row["id"] for row in current["rows"] if row["state"] == "accepted"] == [genuine]


def test_wait_acceptance_and_deadline_use_current_task_head(site):
    """An acceptance clears the old wake and the exact deadline blocks the task. Only explicit substitutes compete."""
    writer, question, _ = _wait_target(site)
    closing = site.time + timedelta(hours=1)
    instruction = dict(output="Verify scope", check="Signed statement", owner="pat", questions=[question],
                       reason="Review scope.", inputs=[["Copy", "Archive"], ["Independent audit"]],
                       deadline=closing.isoformat())
    key = writer.propose("pat", "verify", instruction, source_pins(site.store, [question]))
    wait = writer.event("pat", "wait", key, key, "wait", reason="Pending", wake="Meet the reviewer.")
    reader = BrowserReader(site, "lee")
    waiting = _read(site, reader)["rows"][0]
    assert waiting["alternatives"] == ["Copy or Archive"]
    assert waiting["wake"] == "Meet the reviewer." and "Independent audit" in waiting["blockers"]
    accepted = writer.event("pat", "accept", key, wait, "accept")
    site.time = closing
    current = _read(site, reader)["rows"][0]
    assert current["head"] == accepted and current["wake"] is None and "Deadline reached" in current["blockers"]
    writer.event("pat", "cancel", key, accepted, "cancel", reason="No longer needed.")
    ended = _read(site, reader)["rows"][0]
    assert ended["state"] == "cancelled" and not ended["blockers"] and ended["reason"] == "No longer needed."


def _bind(site):
    from opal.knowledge.knowledge_store import KnowledgeStore

    site.store = KnowledgeStore(site.root / "knowledge_store.jsonl", workspace_id=site.workspace_id,
                                browser_config=lambda: site.config)
    return BrowserReader(site, "lee")


@pytest.mark.parametrize("change", ["viewer", "workspace", "policy"])
def test_retained_reader_rechecks_workspace_and_membership(site, change):
    """Removing the member or changing either declared workspace denies every read on the retained reader."""
    reader = _bind(site)
    _, question, _ = _wait_target(site)
    assert question in str(reader.overview())
    if change == "viewer":
        del site.config.users["lee"]
    elif change == "workspace":
        site.workspace_id = "elsewhere"
    else:
        site.config.raw["project"] = {"workspace_id": "elsewhere"}
    for read in (reader.overview, lambda: reader.record(question), lambda: reader.search("release"),
                 lambda: reader.chat_context("release")):
        with pytest.raises(KeyError, match="not_found"):
            read()


def test_departed_supplier_cannot_appear_in_other_views(site):
    """Rebuild after removal hides both planning notes, the hours report and its dependent record."""
    from opal.knowledge.planning_preferences import Preferences
    from opal.knowledge.planning_history import PlanHistory

    reader = _bind(site)
    preferences = Preferences(site.store, site.workspace_id, site.config.users)
    history = PlanHistory(site.store, site.workspace_id, site.config.users)
    note = preferences.edit("pat", "hours", subject="pat", topic="availability", text="Morning only", shared=True)
    hours = history.observe("pat", "hours", kind="availability", scope="Catalog", start=site.time,
                            end=site.time + timedelta(hours=2), amount=7, unit="slots", sources=_source(site))
    child = site.store.write_entry("open_question", "Are slots open?", "lee", derived_from=[hours])
    with planning_time(site.time):
        assert note in str(reader.search("morning")) and hours in str(reader.search("slots"))
        assert child in str(reader.overview())
        del site.config.users["pat"]
        site.store._index.rebuild()
        assert note not in str(reader.search("morning")) and hours not in str(reader.search("slots"))
        assert child not in str(reader.overview()) and child not in str(reader.chat_context("slots"))
        for key in (note, hours, child):
            with pytest.raises(KeyError, match="not_found"):
                reader.record(key)


def test_expired_forecast_disappears_from_topics_and_records(site, monkeypatch):
    """An expired estimate and derived question leave every view at the exact cutoff."""
    reader = _bind(site)
    forecast = _save(site, _source(site), request_id="estimate", expires=site.time + timedelta(hours=1))
    monkeypatch.setattr(pollinate, "complete_structured", lambda *a, **kw: _proposal(forecast))
    site.drain()
    entry, = site.store.read_entries(entry_type="open_question")
    with planning_time(lambda: site.time):
        assert entry.entry_id in str(reader.overview()["topics"])
        assert forecast in str(reader.record(forecast))
        site.time += timedelta(hours=1)
        assert entry.entry_id not in str(reader.overview())
        assert entry.entry_id not in str(reader.chat_context("record"))
        with pytest.raises(KeyError, match="not_found"):
            reader.record(forecast)


def test_planning_keeps_investigator_credit_separate_from_requester(site):
    """A finding stored under its requester keeps the actual producer and the distinct beneficiary."""
    reader = _bind(site)
    plan, question, _ = _wait_target(site)
    finding = site.store.write_entry("finding", "Counts agree.", "pat", metadata=dict(
        system_generated=True, producer="investigator", requested_by="pat", derived_from_user="lee"))
    task = dict(questions=[question], owner="lee", inputs=[], output="Review", check="Signed.", reason="Confirm.")
    plan.propose("pat", "count", task, source_pins(site.store, [question, finding]))
    item, = _read(site, reader)["rows"][0]["evidence"]
    assert (item["author"], item["producer"], item["requested_by"], item["beneficiary"]) == ("pat", "agent", "pat", "lee")


def test_alternative_sparse_edits_do_not_replace_the_task_reason(site, monkeypatch):
    """Two owner proposals remain distinguishable until acceptance changes their exact head."""
    plan, _, task = _wait_target(site)
    key = _record(site)
    edits = [dict(action="edit", ref=task, head=task, reason="Use " + output, instruction=dict(output=output),
                  sources=[key]) for output in ("Atlas", "Crosswalk")]
    result = dict(questions=[], tasks=edits, queue=[])
    monkeypatch.setattr(pollinate, "complete_structured", lambda *a, **kw: result)
    site.drain()
    reader = BrowserReader(site, "lee")
    row, = _read(site, reader)["rows"]
    assert (row["task"], row["reason"]) == ("Copy", "Need authority.")
    choices = row["proposed_changes"]
    assert {item["changes"]["output"] for item in choices} == {"Atlas", "Crosswalk"}
    for item in choices:
        assert item["action"] == "edit" and item["reason"] == "Use " + item["changes"]["output"]
        assert item["journal_id"] and item["evidence"][0]["id"] == key
    plan.event("pat", "accept", task, task, "accept")
    accepted, = _read(site, reader)["rows"]
    assert accepted["reason"] == "Need authority." and not accepted.get("proposed_changes")


@pytest.mark.parametrize("target", ["question", "task", "new question", "new with task"])
def test_map_preserves_distinct_wake_and_date(site, monkeypatch, target):
    """Every wait carries both conditions. A task linked to a waiting question has no wait of its own."""
    _, question, task = _wait_target(site)
    source = _record(site)
    deadline = (site.time + timedelta(hours=2)).isoformat()
    conditions = dict(wake="Signed memo", wait_until=deadline)
    if target.startswith("new"):
        result = _proposal(source)
        result["questions"][0].update(conditions)
        if target == "new with task":
            instruction = dict(owner="lee", questions=["shared"], inputs=[], output="Index", check="Signed")
            result["tasks"].append(dict(action="add", ref="index", sources=[source], reason="Need an index.",
                                        instruction=instruction))
    else:
        key = question if target == "question" else task
        result = dict(questions=[], tasks=[], queue=[])
        result[target + "s"].append(dict(ref=key, head=key, action="wait", reason="Missing memo",
                                          sources=[source], **conditions))
    monkeypatch.setattr(pollinate, "complete_structured", lambda *a, **kw: result)
    site.drain()
    rows = _read(site, BrowserReader(site, "lee"))["rows"]
    row = next(r for r in rows if (r["id"] != task) == target.startswith("new"))
    if target in ("question", "new with task"):
        assert not row["wake"] and not row.get("wait_until")
        row, = row["questions"]
    assert row["wake"] == "Signed memo" and row["wait_until"] == deadline
    assert row["journal_id"] and row["evidence"][0]["id"] == source


@pytest.mark.parametrize("reviewer", [None, "pat"])
def test_agent_review_required_before_dispatch_and_visible_at_submission(site, monkeypatch, reviewer):
    """An unnamed review holds a proposal. A named review exposes its exact submitted report until revised."""
    from tests.components.networking.germination import test_planning_effects as effects

    _, question, _ = _wait_target(site)
    instruction = dict(owner="agent", beneficiary="lee", questions=[question], inputs=[],
                       output="Index", check="Numbering reviewed by an editor")
    if reviewer:
        instruction["reviewer"] = reviewer
    change = dict(action="add", ref="index", instruction=instruction, sources=[question], reason="Check numbering.")
    (_, step), = effects._save(site, monkeypatch, dict(questions=[], tasks=[change], queue=["index"]))
    effects._settings(site)
    site.drain()
    assert len(effects._queue(site)) == int(bool(reviewer))
    reports = []

    def work(scope):
        key = site.store.write_entry("finding", "Correct range.", "system")
        reports.append(key)
        return key

    assert effects._run(site, work) == int(bool(reviewer))
    reader = BrowserReader(site, "lee")
    row, = [item for item in _read(site, reader)["rows"] if item["id"] == step["task_id"]]
    assert row.get("reviewer") == reviewer and row["wake"]
    if reviewer:
        assert row["state"] == "submitted" and "Awaiting review" in row["blockers"]
        assert reports[0] in {source["id"] for source in row["evidence"]}
        site.store.update_entry_metadata(reports[0], "qualification", "Correction.")
        assert "Correct range." not in str(_read(site, reader))
    else:
        assert row["state"] == "possible" and "Reviewer needed" in row["blockers"]


def test_acceptance_ends_both_wait_conditions_on_inline_proposal(site, monkeypatch):
    """Accepting a proposal retires its inline wait without removing the task reason."""
    writer, question, _ = _wait_target(site)
    source = _record(site)
    instruction = dict(owner="pat", questions=[question], inputs=[], output="Index", check="Signed.")
    task = dict(action="add", ref="index", instruction=instruction, sources=[source], reason="Check numbering.",
                wake="Confirmed headcount", wait_until=(site.time + timedelta(hours=1)).isoformat())
    reply = dict(questions=[], tasks=[task], queue=[])
    monkeypatch.setattr(pollinate, "complete_structured", lambda *a, **kw: reply)
    site.drain()
    reader = BrowserReader(site, "lee")
    first = _read(site, reader)["rows"][0]
    assert first["wake"] == task["wake"] and first["wait_until"] == task["wait_until"]
    writer.event("pat", "accept", first["id"], first["head"], "accept")

    row = _read(site, reader)["rows"][0]
    assert row["reason"] == task["reason"] and row["state"] == "accepted"
    assert not row["wake"] and not row.get("wait_until") and not row["blockers"]


@pytest.mark.parametrize("change", ["qualification", "pending_review", "result"])
def test_held_completion_does_not_look_usable(site, change):
    """A summary approved on a now disputed count leaves the plan after restart, while an independent contribution stays."""
    from tests.components.networking.germination import test_planning_lifecycle as lifecycle

    site.workspace_id = "comparison"
    site.config.users = {"mira": {}, "ravi": {}, "ana": {}}
    plan = lifecycle._plan(site.store)
    question = lifecycle._question(site.store)
    x = lifecycle._offer(site.store, question, "Counts")
    y = lifecycle._offer(site.store, question, "Summary", [["Counts"]])
    source = site.store.write_entry("finding", "Source table counts agree.", "mira")
    submitted = lifecycle._submit(site.store, x, source)
    plan.event("ravi", "approve-X", x, submitted, "approve")
    child = site.store.write_entry("finding", "Summary depends on the counts.", "mira")
    submitted = lifecycle._submit(site.store, y, child)
    plan.event("ravi", "approve-Y", y, submitted, "approve")
    z = lifecycle._offer(site.store, question, "Labels")
    independent = site.store.write_entry("finding", "Label spellings agree.", "mira")
    submitted = lifecycle._submit(site.store, z, independent)
    plan.event("ravi", "approve-Z", z, submitted, "approve")
    reader = BrowserReader(site, "mira")
    assert child in str(_read(site, reader))
    site.store.update_entry_metadata(source, change, True if change == "pending_review" else "Correction.")
    site.store = _restart(site.store)

    snapshot = _read(site, reader) or {"rows": []}
    assert lifecycle._plan(site.store).view("mira")["tasks"][y]["held"]
    assert all(row["id"] != y for row in snapshot["rows"])
    assert child not in str(snapshot)
    assert [row["state"] for row in snapshot["rows"] if row["id"] == z] == ["completed"]
    assert independent in str(snapshot)


@pytest.mark.parametrize("timed", [False, True])
@pytest.mark.parametrize("linked", [False, True])
def test_reopened_question_keeps_the_reason_and_current_wait(site, monkeypatch, timed, linked):
    """A challenge and later wait stay distinct, with or without a task and an optional date."""
    from opal.knowledge.planning import Plan

    if linked:
        plan, question, _ = _wait_target(site)
    else:
        plan = Plan(site.store, site.workspace_id, site.config.users)
        question = site.store.write_entry("open_question", "Is the release approved?", "pat")
    initial = site.store.write_entry("observation", "Approved.", "pat")
    correction = site.store.write_entry("observation", "Signature incomplete.", "lee")
    answer = plan.resolve("pat", "answer", question, question, "answer", reason="Approval recorded.",
                          sources=source_pins(site.store, [question, initial]))
    head = plan.resolve("lee", "challenge", question, answer, "challenge", reason="Verify signature.",
                        sources=source_pins(site.store, [question, correction]))
    _record(site)
    wait = dict(action="wait", ref=question, head=head, sources=[correction],
                reason="Await confirmation.", wake="Receive second signature")
    if timed:
        wait["wait_until"] = (site.time + timedelta(hours=1)).isoformat()
    proposal = dict(questions=[wait], tasks=[], queue=[])
    monkeypatch.setattr(pollinate, "complete_structured", lambda *args, **kwargs: proposal)

    site.drain()
    row, = _read(site, BrowserReader(site, "lee"))["rows"]

    if linked:
        target, = row["questions"]
        assert target.get("decision_reason") == "Verify signature."
        assert target["reason"] == wait["reason"] and wait["reason"] not in row["blockers"]
    else:
        target = row
        assert row["reason"] == "Verify signature." and row["blockers"] == [wait["reason"]]
    assert target["state"] == "open" and target["wake"] == wait["wake"]
    assert target.get("wait_until") == wait.get("wait_until") and target["journal_id"]
