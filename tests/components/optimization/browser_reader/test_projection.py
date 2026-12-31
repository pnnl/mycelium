"""Verify viewer-scoped, versioned current claims and linked work from persisted research records.

The cases write data to a real store, then read through the browser entry points and change
one input at a time. They cover the projection after publication and leave model synthesis
and transport authentication to their respective evaluations.
"""
import json
from types import SimpleNamespace

import pytest

from opal.optimization.browser_reader import BrowserReader, MAX_BYTES
from opal.knowledge.knowledge_store import KnowledgeStore
from tests.components.knowledge.context_graph_evolution.mycelium_model_support import publish_thread


pytestmark = pytest.mark.gate


@pytest.fixture
def ctx(tmp_path):
    return SimpleNamespace(store=KnowledgeStore(str(tmp_path / "knowledge_store.jsonl")), root=tmp_path,
                           workspace_id="team", project_config=SimpleNamespace(project_objectives=()))


def link(store, source, target, predicate):
    return store.write_entry("relationship", "Recorded evidence link.", "alice", [source, target],
                             metadata=dict(predicate=predicate, source_id=source, target_id=target))


def test_current_claim_and_qualification_versions(ctx):
    """A revision replaces the old claim, and editing an external challenge changes only the view token."""
    s = ctx.store
    h = s.write_entry("hypothesis", "All batches.", "alice", metadata=dict(statement="Only group A.", tests="Repeat A."))
    other = s.write_entry("hypothesis", "Batch B failed.", "bob")
    support = s.write_entry("observation", "Independent replicate.", "alice")
    link(s, other, h, "challenges")
    link(s, support, h, "supports")
    read = BrowserReader(ctx, "alice")
    before = read.record(h)["record"]
    assert (before["text"], before["plan"]) == ("Only group A.", "Repeat A.")
    assert [(q["id"], q["text"]) for q in before["qualifications"]] == [(other, "Batch B failed.")]
    assert before["evidence"][0]["id"] == support
    s.update_entry_metadata(other, "statement", "Only one batch B replicate failed.")
    after = read.record(h)["record"]
    assert before["record_token"] == after["record_token"] and before["view_token"] != after["view_token"]


def test_thread_alias_review_and_material_membership(ctx):
    """Older versions resolve to the latest synthesis, whose review state follows current evidence in both directions."""
    s = ctx.store
    h = s.write_entry("hypothesis", "Calibration affects readings.", "alice")
    first = publish_thread(s, ctx.root, evidence_ids=[h], key="signal", question="When?")
    reader = BrowserReader(ctx, "bob")
    old = reader.overview()["topics"][0]["current_record_id"]
    e = s.write_entry("finding", "Replicate confirmed.", "alice", metadata=dict(pending_review=True))
    publish_thread(s, ctx.root, evidence_ids=[e], previous=first, question="When?", synthesis="Only after calibration.")
    topic = reader.topic(old)
    assert topic["requested_id"] == old and topic["topic"]["id"] == first.thread_id
    assert topic["topic"]["current_record_id"] != old and topic["topic"]["pending_review"]
    assert any(r.get("record_id") == e and r.get("membership") == "material" for r in topic["relations"])
    s.update_entry_metadata(e, "pending_review", False)
    assert not reader.topic(first.thread_id)["topic"]["pending_review"]
    s.update_entry_metadata(e, "pending_review", True)
    assert reader.topic(first.thread_id)["topic"]["pending_review"]


def test_private_search_detail_and_read_purity(ctx):
    """Repeated reads preserve store bytes and exclude a colleague's private record from every result."""
    s = ctx.store
    secret = s.write_entry("open_question", "Private calibration exception", "alice", share_scope="private")
    visible = s.write_entry("open_question", "Team calibration question", "bob")
    data = s.store_path.read_bytes()
    bob = BrowserReader(ctx, "bob")
    assert [r["id"] for r in bob.search("calibration")["topics"]] == [visible]
    assert "Private calibration" not in json.dumps(bob.overview())
    for get in (bob.topic, bob.record, bob.task):
        for key in (secret, "missing"):
            with pytest.raises(KeyError, match="not_found"):
                get(key)
    assert BrowserReader(ctx, "alice").record(secret)["record"]["id"] == secret
    assert s.store_path.read_bytes() == data


def test_qualified_claim_is_withheld_when_preview_would_drop_the_exception(ctx):
    """A late reversal in a long qualification survives on detail, while overview omits the qualified wording."""
    s = ctx.store
    q = s.write_entry("open_question", "Team agrees calibration holds.", "alice")
    c = s.write_entry("interpretation", "Measured in one run. " * 60 + "It reverses after adjustment.", "bob")
    link(s, c, q, "challenges")
    r = BrowserReader(ctx, "alice")
    overview = r.overview()
    shown = next(x for x in overview["topics"] if x["id"] == q)
    assert shown["incomplete"] and not shown["text"] and len(json.dumps(overview).encode()) <= MAX_BYTES
    assert r.record(q)["record"]["qualifications"][0]["text"].endswith("It reverses after adjustment.")


def test_task_history_links_generated_result_and_unrelated_retry(ctx):
    """The task links to its actual result and reports a separate unlinked investigation awaiting retry."""
    s = ctx.store
    q = s.write_entry("open_question", "What is the replicate mean?", "alice")
    body = json.dumps(dict(pending_investigation=True, scope=dict(consumer="alice")))
    t = s.write_entry("background_task", body, "alice", metadata=dict(target_id=q))
    f = s.write_entry("finding", "Mean = 4.", "alice", metadata=dict(system_generated=True, requester="alice"))
    s.update_entry_metadata_fields(t, dict(investigation_status="completed", investigation_finding_id=f))
    s.flag_stale(t, "execution complete", t)
    retry = s.write_entry("background_task", body, "bob", metadata=dict(investigation_attempts=1))
    r = BrowserReader(ctx, "alice")
    detail = r.topic(q)
    assert detail["unlinked_in_flight"] == 1 and [i["id"] for i in detail["work"]] == [t]
    assert r.task(t)["result_record_id"] == f and r.task(retry)["retry_scheduled"]
    assert r.record(f)["record"]["authorship"] == dict(author_id="alice", producer="agent", requested_by="alice")


def test_step_decided_on_an_earlier_version_uses_current_review_and_visibility(ctx):
    """A proposed review stays open across a thread update until review, and a private journal stays private."""
    s = ctx.store
    finding = s.write_entry("finding", "Unreviewed replicate.", "alice", metadata={"pending_review": True})
    first = publish_thread(s, ctx.root, evidence_ids=[finding], key="replicate", question="Replicate?")
    r = BrowserReader(ctx, "bob")
    old = r.topic(first.thread_id)["topic"]["current_record_id"]
    step = dict(actor="bob", thread_id=first.thread_id, thread_entry_id=old, record_ids=[finding],
                step="Review replicate.")
    s.write_entry("relationship", json.dumps({"steps": [step]}), "system", metadata={"origin": "germinate_decision"})
    private_step = dict(step, step="Private work for Alice.")
    private = s.write_entry("relationship", json.dumps({"steps": [private_step]}), "alice", share_scope="private",
                            metadata={"origin": "germinate_decision"})
    other = s.write_entry("observation", "Second measurement.", "bob")
    publish_thread(s, ctx.root, evidence_ids=[other], previous=first, question="Replicate?")
    shown = r.topic(old)
    before = shown["work"]
    assert len(before) == 1 and before[0]["state"] == "proposed" and before[0]["open"] and before[0]["earlier_version"]
    assert before[0]["text"] == "Review replicate."
    assert "Private work" not in json.dumps(shown) and private not in json.dumps(shown)
    s.update_entry_metadata_fields(finding, {"pending_review": False, "reviewed_at": "2099-01-01T00:00:00+00:00"})
    after = r.topic(first.thread_id)["work"]
    assert [(item["text"], item["open"]) for item in after] == [("Review replicate.", False)]


def test_search_cursor_does_not_transfer_across_workspace_viewer_or_query(ctx):
    """Pagination reaches the remaining visible record and rejects a cursor from a different route context."""
    for n in range(25):
        ctx.store.write_entry("observation", f"Signal {n}", "alice")
    r = BrowserReader(ctx, "alice")
    first = r.search("signal")
    cursor = first["coverage"]["next_cursor"]
    assert len(r.search("signal", cursor)["records"]) == 1
    with pytest.raises(ValueError, match="Invalid cursor"):
        BrowserReader(ctx, "bob").search("signal", cursor)
    with pytest.raises(ValueError, match="Invalid cursor"):
        r.search("different", cursor)
    with pytest.raises(ValueError, match="Invalid cursor"):
        r.overview(cursor)
    elsewhere = BrowserReader(SimpleNamespace(**dict(vars(ctx), workspace_id="second")), "alice")
    own_cursor = elsewhere.search("signal")["coverage"]["next_cursor"]
    assert len(elsewhere.search("signal", own_cursor)["records"]) == 1
    with pytest.raises(ValueError, match="Invalid cursor"):
        elsewhere.search("signal", cursor)


def test_revoked_ancestor_and_its_descendants_disappear_without_a_count(ctx):
    """Revoking an ancestor removes a dependent finding from search, detail and unprocessed counts."""
    s = ctx.store
    source = s.write_entry("observation", "Calibrated signal measured.", "alice")
    derived = s.write_entry("finding", "Calibrated signal validated.", "bob", derived_from=[source])
    r = BrowserReader(ctx, "alice")
    assert len(r.search("calibrated")["records"]) == 2
    s.update_entry_metadata(source, "revoked", True)
    with pytest.raises(KeyError, match="not_found"):
        r.record(derived)
    assert r.search("calibrated")["records"] == [] and r.overview()["unprocessed"]["count"] == 0


def test_large_qualification_pages_reach_the_last_word_and_expire_after_revision(ctx):
    """Follow issued part IDs to a late reversal, and reject the old continuation after the source changes."""
    s = ctx.store
    claim = s.write_entry("hypothesis", "The signal rose.", "alice")
    text = "Independent measurement. " * 2500 + "The signal fell."
    source = s.write_entry("hypothesis", text, "bob")
    edge = link(s, source, claim, "challenges")
    reader = BrowserReader(ctx, "alice")
    page = reader.record(claim)
    first_continuation = page["record"]["next_detail_id"]
    pieces = []
    while True:
        assert len(json.dumps(page).encode()) <= MAX_BYTES
        item = page["record"]
        if item["section"] == "qualification/" + edge:
            pieces.append(item["excerpt"])
        if not item["next_detail_id"]:
            break
        page = reader.record(item["next_detail_id"])
    assert "".join(pieces) == text
    s.update_entry_metadata(source, "statement", "Updated evidence.")
    with pytest.raises(KeyError):
        reader.record(first_continuation)


def test_versioned_challenge_and_owned_revision_evidence(ctx):
    """A later edit marks the challenge for reassessment and exposes the exact basis of the current revision."""
    s = ctx.store
    reader = BrowserReader(ctx, "alice")
    target = s.write_entry("hypothesis", "The reading held.", "alice")
    basis = s.write_entry("observation", "An independent replicate.", "alice")
    original = reader.record(target)["record"]["record_token"]
    source = s.write_entry("interpretation", "The effect varied.", "bob",
                           metadata={"browser_contribution": {"target_id": target, "target_token": original}})
    link(s, source, target, "challenges")
    assert not reader.record(target)["record"]["qualifications"][0]["needs_reassessment"]
    basis_token = reader.record(basis)["record"]["record_token"]
    s.update_entry_metadata_fields(target, dict(statement="Only A held.", browser_revision="r2",
        browser_history=[dict(evidence=[dict(id=basis, record_token=basis_token)])]))
    result = reader.record(target)["record"]
    assert result["qualifications"][0]["needs_reassessment"]
    assert any(x["id"] == basis and x["cited_token"] == basis_token for x in result["evidence"])


def test_current_topic_continues_to_every_member(ctx):
    """The first page announces a continuation, and the two pages together list every observed member exactly once."""
    s = ctx.store
    member = s.write_entry("hypothesis", "Compare readings.", "alice")
    thread = publish_thread(s, ctx.root, evidence_ids=[member], key="measure", question="Which readings?")
    more = [s.write_entry("observation", f"Reading {n}", "alice") for n in range(52)]
    changes = [dict(thread_id=thread.thread_id, entry_id=i, kind="observed") for i in more]
    s.write_entry("relationship", "Recorded membership.", "system", metadata=dict(membership_changes=changes))
    r = BrowserReader(ctx, "bob")
    first = r.topic(thread.thread_id)
    assert first["records"] and first["coverage"]["next_cursor"]
    second = r.topic(thread.thread_id, cursor=first["coverage"]["next_cursor"])
    assert second["records"]
    assert sorted(v["id"] for page in (first, second) for v in page["records"]) == sorted([member, *more])
    assert not second["coverage"]["next_cursor"]


def test_task_and_result_report_computed_file_versions_only(ctx):
    """The requested hash and a preview-only file cannot become evidence of the executed input version."""
    s = ctx.store
    body = json.dumps(dict(pending_investigation=True,scope=dict(consumer="alice",source="explicit")))
    task = s.write_entry("background_task", body, "alice",
                         metadata=dict(inputs=[dict(id="signal",sha256="0"*64)]))
    result, = s.publish("browser-result:"+task, [dict(output_id="finding", entry_type="finding", content="Mean 4.",
                         metadata=dict(browser_files=[dict(id="signal",sha256="1"*64,computed=True),
                                                      dict(id="preview",sha256="2"*64)]))],source_user="alice")
    s.update_entry_metadata_fields(task, dict(investigation_status="completed",investigation_finding_id=result))
    r = BrowserReader(ctx,"alice")
    expected = [dict(id="signal",sha256="1"*64)]
    assert r.record(result)["record"]["checked_inputs"] == r.task(task)["checked_inputs"] == expected


def _narrow_to_author(store, entry_id):
    """Make one stored record private after others have already cited it."""
    rows = [json.loads(line) for line in store.store_path.read_text().splitlines()]
    row, = [row for row in rows if row["entry_id"] == entry_id]
    row["share_scope"] = "private"
    store.store_path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_chat_evidence_observes_privacy_and_current_wording(ctx):
    """A berth query returns shared records in their current wording and nothing from another member's private sources.

    One descendant is private itself. The other is still marked shared, but its source became private later.
    """
    shared = ctx.store.write_entry("observation", "Berth access confirmed.", "alex")
    revised = ctx.store.write_entry("hypothesis", "Berth access is unlimited.", "alex",
                                    metadata=dict(statement="Berth access ends at dusk."))
    private = ctx.store.write_entry("observation", "Berth contract discount.", "alex", share_scope="private")
    derived = ctx.store.write_entry("observation", "Berth supplier discount.", "alex", derived_from=[private], share_scope="private")
    source = ctx.store.write_entry("observation", "Berth broker terms.", "alex")
    dependent = ctx.store.write_entry("finding", "Berth broker rebate.", "alex", derived_from=[source])
    _narrow_to_author(ctx.store, source)
    reader = BrowserReader(ctx, "noor")

    result = reader.chat_context("berth")
    assert {item["id"]: item["text"] for item in result["items"]} == {
        shared: "Berth access confirmed.", revised: "Berth access ends at dusk."}
    response = json.dumps(result)
    assert not any(hidden in response for hidden in ("discount", "broker", private, derived, source, dependent))
    for item in result["items"]:
        assert item["record_token"] == reader.record(item["id"])["record"]["record_token"]
    assert {item["id"] for item in BrowserReader(ctx, "alex").chat_context("berth")["items"]} == {
        shared, revised, private, derived, source, dependent}
    ctx.store.flag_stale(shared, "The port withdrew this notice.", shared)
    assert [item["id"] for item in reader.chat_context("berth")["items"]] == [revised]
