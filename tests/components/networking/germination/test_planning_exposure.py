"""Test contract: a planner's uncited inputs limit disclosure without becoming supporting evidence.

How: inspect the worker's fitted prompt, supply a controlled proposal and reopen its products after access changes.
Out of scope: whether a provider would choose the proposal or mention an uncited record.
"""

import json

import pytest

from opal.knowledge.knowledge_store import KnowledgeStore
from opal.knowledge.planning import planning_time, source_pins
from opal.knowledge.planning_view import projection
from opal.networking import planning_journal, pollinate
from opal.networking.planning_journal import read_decision
from opal.optimization.browser_reader import BrowserReader
from tests.components.networking.germination.test_planning_journal import (
    _journals, _proposal, _record, _wait_target, site,
)


pytestmark = pytest.mark.gate
_NOTE = "Project Marmalade"


def _answer(cited, action, question, task):
    response = dict(questions=[], tasks=[], queue=[])
    if action == "question":
        response = _proposal(cited)
        response["questions"][0]["text"] = f"Can we release {_NOTE}?"
    elif action == "task":
        instruction = dict(owner="pat", questions=[question], inputs=[], output=f"Signed {_NOTE} release",
                           check="Independent signature.")
        response["tasks"].append(dict(ref="copy", action="add", instruction=instruction,
                                      reason="Need a signed copy.", sources=[cited]))
    else:
        kind, key = ("questions", question) if action == "question wait" else ("tasks", task)
        response[kind].append(dict(ref=key, head=key, action="wait", reason="Signature required.",
                                   wake=f"Receive the {_NOTE} release", sources=[cited]))
    return response


def _results(ctx, reader, journal, product, descendant):
    store = ctx.store
    with planning_time(ctx.time):
        return {
            "journal": read_decision(store, ctx.workspace_id, "pat", journal) is not None,
            "worker": read_decision(store, ctx.workspace_id, "system", journal) is not None,
            "product": store.get_visible_entry(product, "pat") is not None,
            "descendant": store.get_visible_entry(descendant, "pat") is not None,
            "plan": _NOTE in json.dumps(projection(ctx, "pat")),
            "map": _NOTE in json.dumps(reader.overview()),
            "chat": _NOTE in json.dumps(reader.chat_context("release")),
        }


@pytest.mark.parametrize("action", ["question", "task", "question wait", "task wait"])
def test_uncited_context_protects_every_publication(site, monkeypatch, action):
    """An uncited pending note never earns credit or holds unrelated work. Revising it preserves the
    four independent proposals. Revoking it hides each proposal, its descendants and its journal.
    """
    site.workspace_id = "site"  # Match the Pollinate dispatch fixture's workspace.
    site.store = KnowledgeStore(site.root / "knowledge_store.jsonl", workspace_id=site.workspace_id,
                                browser_config=lambda: site.config)
    store = site.store
    plan, question, task = _wait_target(site)
    if action == "question wait":
        question = store.write_entry("open_question", "Has the copy arrived?", "pat")
    note = store.write_entry("observation", _NOTE, "lee",
                             metadata=dict(tag="note", capture="explicit", pending_review=True))
    omitted = store.write_entry("observation", "Outside the request.", "lee")
    cited = _record(site)
    requests = []

    def complete(prompt, **kwargs):
        requests.append(json.loads(prompt.split("\n", 1)[1])["data"])
        return _answer(cited, action, question, task)

    monkeypatch.setattr(pollinate, "complete_structured", complete)
    status = site.drain()["germinate"]["status"]
    data, = requests
    assert status == ("waiting" if action.endswith("wait") else "proposed")
    assert data["records"][note]["text"] == _NOTE and data["records"][note]["pending_review"]
    assert cited in data["versions"] and omitted not in data["versions"]
    journal, = _journals(site)
    group = json.loads(journal.content)
    if action == "question":
        product, = group["questions"]
    elif action == "task":
        product, = group["tasks"]
    elif action == "task wait":
        product = plan.view("pat")["tasks"][task]["head"]
    else:
        product = journal.entry_id
    descendant = store.write_entry("finding", f"Release summary for {_NOTE}.", "pat", derived_from=[product])
    reader = BrowserReader(site, "pat")
    before = _results(site, reader, journal.entry_id, product, descendant)

    old = source_pins(store, [note])
    store.update_entry_metadata(note, "condition", "Initial release only.")
    store.update_entry_metadata(omitted, "revoked", True)
    store._index.rebuild()
    revised = _results(site, reader, journal.entry_id, product, descendant)
    allowed, facts = store._index.context_lineage(product, "pat", "team", None)
    assert old != source_pins(store, [note])
    assert note not in group["sources"] and cited in group["sources"]
    assert note not in store.get_entry(product).derived_from and facts["source_authors"] == ["pat"]
    assert allowed and facts["pending_review"] == (action == "question")
    assert all(before.values()) and revised == before
    with pytest.raises(ValueError, match="Planning disclosure dependencies are immutable"):
        store.update_entry_metadata(product, "planning_exposure_ids", [])
    with monkeypatch.context() as membership:
        membership.delitem(site.config.users, "pat")
        assert read_decision(store, site.workspace_id, "pat", journal.entry_id) is None

    store.update_entry_metadata(note, "revoked", True)
    store._index.rebuild()
    revoked = _results(site, reader, journal.entry_id, product, descendant)
    assert store.get_visible_entry(note, "pat") is None
    assert plan.view("pat")["tasks"][task]["head"] == task
    assert revoked == dict.fromkeys(before, False)


def test_recovered_answer_protects_a_later_plan(site, monkeypatch):
    """After a crash the worker reuses one answer for two questions. A later task sees only their
    prose. Withdrawing the original note must still hide the task and all three decisions.
    """
    store = site.store
    plan, question, task = _wait_target(site)
    note = store.write_entry("observation", _NOTE, "lee", metadata=dict(tag="note", capture="explicit"))
    first = _record(site)
    requests = []

    def complete(prompt, **kwargs):
        requests.append(json.loads(prompt.split("\n", 1)[1])["data"])
        if len(requests) == 1:
            response = _answer(first, "question", question, task)
            other = dict(response["questions"][0], ref="archive", text=f"Who archives {_NOTE}?")
            response["questions"].append(other)
            return response
        return _answer(second, "task", question, task)

    def interrupt(*args):
        raise InterruptedError("Before transaction commit")

    monkeypatch.setattr(pollinate, "complete_structured", complete)
    with monkeypatch.context() as fault:
        fault.setattr(planning_journal, "_save_manifest", interrupt)
        assert site.drain()["germinate"]["status"] == "failed"
    assert not _journals(site) and len(plan.view("pat")["questions"]) == 1
    assert site.drain()["germinate"]["status"] == "proposed"
    assert len(requests) == 1 and note in requests[0]["records"]

    store.update_entry_metadata(note, "tag", "result")
    second = _record(site)
    assert site.drain()["germinate"]["status"] == "proposed"
    assert len(requests) == 2 and note not in requests[1]["versions"]
    assert _NOTE in json.dumps(requests[1]["plan"]["questions"])
    journals = _journals(site)
    assert len(journals) == 3 and len(plan.view("pat")["tasks"]) == 2
    assert all(read_decision(store, site.workspace_id, "pat", row.entry_id) for row in journals)

    store.update_entry_metadata(note, "revoked", True)
    store._index.rebuild()
    view = plan.view("pat")
    assert set(view["questions"]) == {question} and set(view["tasks"]) == {task}
    assert not any(read_decision(store, site.workspace_id, "pat", row.entry_id) for row in journals)


@pytest.mark.parametrize("target", ["inputs", "question"])
@pytest.mark.parametrize("damage", ["deleted", "empty"])
def test_damaged_disclosure_is_unreadable_after_restore(site, monkeypatch, target, damage):
    """Removing a disclosure field or emptying its list on restore cannot expose a withdrawn note.
    The question and every decision that saw it must stay restricted.
    """
    from opal.knowledge.network_context import read_context_entries
    from tests.components.networking.pollination.test_pollinate_publication import _dispatch

    site.workspace_id = "site"
    store = site.store
    a = store.write_entry("observation", "Check release.", "pat")
    b = store.write_entry("observation", _NOTE, "lee")
    inputs = [dict(entry_id=key, reason="Unmatched") for key in (a, b)]
    _dispatch(store, [a, b], dict(inputs=inputs, changes=[]))
    reply = _proposal(a)
    reply["questions"][0]["text"] = f"Release {_NOTE}?"
    monkeypatch.setattr(pollinate, "complete_structured", lambda *a, **kw: reply)
    site.drain()
    journal, = _journals(site)
    question, = store.read_entries(entry_type="open_question")
    link, = question.metadata["planning_exposure_ids"]
    assert b in store.get_entry(link).metadata["planning_exposure_ids"]
    store.update_entry_metadata(b, "revoked", True)
    victim = dict(inputs=link, question=question.entry_id)[target]
    rows = [json.loads(line) for line in store.store_path.read_text().splitlines()]
    row, = [entry for entry in rows if entry["entry_id"] == victim]
    if damage == "deleted":
        del row["metadata"]["planning_exposure_ids"]
    else:
        row["metadata"]["planning_exposure_ids"] = []
    path = site.root / "restored" / "knowledge_store.jsonl"
    path.parent.mkdir()
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    site.store = KnowledgeStore(path, workspace_id="site", browser_config=lambda: site.config)
    reader = BrowserReader(site, "pat")

    assert site.store.get_visible_entry(victim, "pat") is None
    assert read_decision(site.store, "site", "pat", journal.entry_id) is None
    assert _NOTE not in str(reader.overview()) and _NOTE not in str(reader.chat_context("release"))
    assert _NOTE not in str(read_context_entries(site.store, "pat", [question.entry_id]))
