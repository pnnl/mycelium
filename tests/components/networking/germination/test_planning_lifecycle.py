"""Test contract: Mycelium reconstructs authorized tasks and their exact dependencies.

How: advance real Knowledge Store records, race two sessions of one owner and rebuild
each relevant projection from a copy of the authoritative JSONL alone.
Out of scope: model decisions, contact authorization, delivery and job execution.
"""

import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from opal.knowledge.authoritative_changes import effective_version
from opal.knowledge.knowledge_store import KnowledgeStore
from opal.knowledge.planning import Plan

pytestmark = pytest.mark.gate


def _plan(store):
    return Plan(store, "comparison", {"mira", "ravi", "ana"})


@pytest.fixture
def store(tmp_path):
    return KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))


def _rebuild(store, name, *, restrict=None, through=None):
    """Restore a JSONL prefix, optionally narrowing an ancestor's scope offline."""
    path = store.store_path.parent / name / "knowledge_store.jsonl"
    path.parent.mkdir()
    with path.open("w") as target:
        for line in store.store_path.read_text().splitlines():
            record = json.loads(line)
            if record["entry_id"] == restrict:
                record["share_scope"] = "private"
                line = json.dumps(record)
            target.write(line + "\n")
            if record["entry_id"] == through:
                break
    return _plan(KnowledgeStore(str(path)))


def _question(store, text="Is the change reproducible?", parents=None):
    return store.write_entry(
        "open_question", text, "ravi", derived_from=parents,
        metadata={"tag": "question", "capture": "explicit", "success": "Review both records."},
    )


def _pins(store, *ids):
    return {key: effective_version(store.get_entry(key)) for key in ids}


def _task(questions, output, inputs=None):
    return dict(
        owner="mira", reviewer="ravi", questions=questions, inputs=inputs or [],
        output=output, check="Report the comparison and its scope for review.",
        reason="A scoped result will inform the remaining decision.",
    )


def _offer(store, question, output, inputs=None, *, request=None):
    task = _task([question], output, inputs)
    return _plan(store).propose("ravi", request or output, task, _pins(store, question))


def _head(plan, task):
    return plan.view("mira")["tasks"][task]["head"]


def _submit(store, task, report):
    plan = _plan(store)
    accepted = plan.event("mira", task + "-accept", task, _head(plan, task), "accept")
    started = plan.event("mira", task + "-start", task, accepted, "start")
    return plan.event("mira", task + "-submit", task, started, "submit", sources=_pins(store, report))


def test_shared_question_and_task_rebuild_without_duplicating_evidence(store):
    """Two threads support one question and one task serves both questions.
    Replaying the proposal preserves every source pin and both paths to the same missing input.
    """
    left = store.write_entry("thread", "The initial comparison has a gap.", "ravi")
    right = store.write_entry("thread", "The repeat comparison has a gap.", "mira")
    shared = _question(store, parents=[left, right])
    second = _question(store, "Can we publish this comparison?")
    task = _task([shared, second], "figure", [["reviewed table"]])
    sources = _pins(store, shared, second, left, right)
    plan = _plan(store)
    key = plan.propose("ravi", "figure-request", task, sources)
    original = plan.view("mira")

    copy = _rebuild(store, "restore")
    replay = copy.propose("ravi", "figure-request", task, sources)
    restored = copy.view("mira")

    assert replay == key
    assert restored == original
    assert set(restored["questions"]) == {shared, second}
    assert set(restored["tasks"]) == {key}
    row = restored["tasks"][key]
    assert set(row["questions"]) == {shared, second}
    assert row["sources"] == sources
    assert restored["questions"][shared]["version"] == sources[shared]
    assert restored["questions"][shared]["author"] == "ravi"
    assert restored["questions"][shared]["settlement"] == "Review both records."
    assert row["missing"] == [["reviewed table"]]
    assert row["revision"] == row["head"]
    assert set(store.get_entry(row["revision"]).derived_from) == set(sources)
    assert store.get_entry(shared).derived_from == [left, right]


def test_an_accepted_alternative_cannot_bootstrap_a_cycle(store):
    """A needs B plus either X or Y, and B needs A. Approving X leaves the cycle
    blocked. A separate reviewed B frees only A, without accepting work on anyone's behalf.
    """
    plan = _plan(store)
    question = _question(store)
    a = _offer(store, question, "A", [["B"], ["X", "Y"]])
    b = _offer(store, question, "B", [["A"]])
    x = _offer(store, question, "X")
    other_b = _offer(store, question, "B", request="independent-B")
    x_report = store.write_entry("finding", "Reviewed comparison X.", "mira")
    x_submission = _submit(store, x, x_report)
    x_approved = plan.event("ravi", "review-X", x, x_submission, "approve")
    after_x = plan.view("mira")["tasks"]

    b_report = store.write_entry("finding", "Independent check of B.", "mira")
    b_submission = _submit(store, other_b, b_report)
    awaiting_review = plan.view("mira")["tasks"]
    b_approved = plan.event("ravi", "review-B", other_b, b_submission, "approve")
    final = _rebuild(store, "after-B").view("mira")["tasks"]

    assert set(final) == {a, b, x, other_b}
    assert b != other_b
    for prefix in [after_x, awaiting_review]:
        assert prefix[a]["missing"] == [["B"]]
        assert prefix[b]["missing"] == [["A"]]
    assert final[a]["missing"] == []
    assert set(final[a]["satisfied_by"]) == {x_approved, b_approved}
    assert final[b]["missing"] == [["A"]]
    assert final[a]["state"] == final[b]["state"] == "possible"


def test_receipts_and_review_do_not_invent_work_dates(store):
    """Replay each prefix from invitation through rejection. Only start sets a
    start date, a duplicate read adds nothing, and rejection leaves completion unset.
    """
    plan = _plan(store)
    task = _offer(store, _question(store), "comparison")
    report = store.write_entry("finding", "Partial comparison.", "mira")
    revision = _head(plan, task)
    invite = plan.event("ravi", "invite", task, revision, "invite")
    opened = plan.event("mira", "opened", task, invite, "read")
    before_retry = store.store_path.read_bytes()
    duplicate = plan.event("mira", "opened", task, invite, "read")
    assert duplicate == opened
    assert store.store_path.read_bytes() == before_retry
    accepted = plan.event("mira", "accept", task, opened, "accept")
    started = plan.event("mira", "start", task, accepted, "start")
    submitted = plan.event("mira", "submit", task, started, "submit", sources=_pins(store, report))
    rejected = plan.event("ravi", "reject", task, submitted, "reject", reason="Missing repeat.")
    start_date = store.get_entry(started).timestamp

    prefixes = [
        (revision, "possible", None), (invite, "possible", None), (opened, "possible", None),
        (accepted, "accepted", None), (started, "started", start_date),
        (submitted, "submitted", start_date), (rejected, "rejected", start_date),
    ]
    for head, state, start in prefixes:
        row = _rebuild(store, head, through=head).view("mira")["tasks"][task]
        assert row["owner"] == "mira"
        assert row["revision"] == revision
        assert row["head"] == head
        assert (row["state"], row["started_at"], row["completed_at"]) == (state, start, None)
        if state == "possible":
            assert row["last_activity"] is None
    history = row["history"]
    assert [event["id"] for event in history] == [key for key, _, _ in prefixes]
    assert [event["actor"] for event in history] == ["ravi", "ravi", "mira", "mira", "mira", "mira", "ravi"]
    assert history[-1]["reason"] == "Missing repeat."


def test_only_authorized_review_can_accept_a_negative_report(store):
    """An owner cannot self-approve. Review of a negative report completes the
    scoped comparison and only then makes its result available to a dependent task.
    An explicit answer and subsequent challenge change only the question's status.
    """
    plan = _plan(store)
    question = _question(store)
    task = _offer(store, question, "comparison")
    followup = _offer(store, question, "figure", [["comparison"]])
    report = store.write_entry("finding", "Neither comparison supports the prediction.", "mira")
    submitted = _submit(store, task, report)
    with pytest.raises(PermissionError):
        plan.event("mira", "self-review", task, submitted, "approve")
    waiting = plan.view("ana")["tasks"]

    approved = plan.event("ravi", "review", task, submitted, "approve")
    replayed = plan.event("ravi", "review", task, submitted, "approve")
    reviewed = _rebuild(store, "negative").view("ana")
    final = reviewed["tasks"]

    assert waiting[task]["completed_at"] is None
    assert waiting[followup]["missing"] == [["comparison"]]
    assert replayed == approved
    assert reviewed["questions"][question]["state"] == "open"
    assert final[task]["state"] == "completed"
    assert final[task]["submission"] == _pins(store, report)
    assert final[task]["completed_at"] == store.get_entry(approved).timestamp
    assert report in store.get_entry(submitted).derived_from
    assert final[followup]["missing"] == []

    answer_sources = _pins(store, question, report)
    answer = plan.resolve("ravi", "answer", question, question, "answer",
                          reason="Both records contradict the prediction.", sources=answer_sources)
    answered = plan.view("ana")["questions"][question]
    challenge = store.write_entry("finding", "The repeat record has a scope error.", "ana")
    challenge_sources = _pins(store, question, challenge)
    plan.resolve("ana", "challenge", question, answer, "challenge",
                 reason="Review the repeat scope.", sources=challenge_sources)
    reopened = _rebuild(store, "challenge").view("ana")

    assert answered["state"] == "answered"
    assert answered["decision"]["sources"] == answer_sources
    assert answered["decided_by"] == "ravi"
    assert reopened["questions"][question]["state"] == "open"
    assert reopened["questions"][question]["decision"]["sources"] == challenge_sources
    assert reopened["questions"][question]["decided_by"] == "ana"
    assert reopened["tasks"][task] == final[task]


def test_cancellation_cannot_substitute_for_an_output(store):
    """Withdrawal of accepted work cannot satisfy another task's input or imply completion."""
    plan = _plan(store)
    question = _question(store)
    other = _question(store, "Is the figure complete?")
    task = _offer(store, question, "comparison")
    followup = _offer(store, other, "figure", [["comparison"]])
    accepted = plan.event("mira", "accept", task, _head(plan, task), "accept")

    plan.event("mira", "cancel", task, accepted, "cancel", reason="The claim was withdrawn.")
    plan.resolve("ravi", "withdraw", question, question, "withdraw",
                 reason="No longer pursuing this claim.", sources=_pins(store, question))
    restored = _rebuild(store, "withdrawal").view("ravi")
    tasks = restored["tasks"]

    assert tasks[task]["state"] == "cancelled"
    assert tasks[task]["completed_at"] is None
    assert tasks[followup]["missing"] == [["comparison"]]
    assert restored["questions"][other]["state"] == "open"
    assert restored["questions"][question]["state"] == "withdrawn"
    assert restored["questions"][question]["decision"]["sources"] == _pins(store, question)
    assert store.read_entries(entry_type="finding") == []


def test_only_one_session_can_act_on_a_commitment_head(store):
    """Race two changed instructions from the same owner against one accepted head.
    Either can win, but there must be exactly one publication and one stale-head error.
    Each instruction succeeds alone on a separate copy, so only the lost head can refuse it.
    """
    plan = _plan(store)
    question = _question(store)
    task = _offer(store, question, "comparison")
    accepted = plan.event("mira", "accept", task, _head(plan, task), "accept")
    sources = _pins(store, question)
    for scope in ("full table", "summary table"):
        assert _rebuild(store, scope).revise("mira", scope, task, accepted, _task([question], scope), sources)
    frontier = store.change_frontier()
    ready = Barrier(2)

    def compete(scope):
        session = _plan(KnowledgeStore(str(store.store_path)))
        instruction = _task([question], scope)
        ready.wait(timeout=5)
        try:
            return session.revise("mira", scope, task, accepted, instruction, sources)
        except ValueError as conflict:
            assert "Task changed" in str(conflict)
            return None

    with ThreadPoolExecutor(max_workers=2) as sessions:
        full, partial = sessions.map(compete, ["full table", "summary table"])
    restored = _rebuild(store, "winner").view("mira")["tasks"][task]

    assert (full is None) != (partial is None)
    assert store.change_frontier() == frontier + 1
    assert restored["head"] == (full or partial)
    assert restored["output"] == ("full table" if full else "summary table")
    assert restored["state"] == "possible"


def test_hidden_ancestor_withholds_the_entire_dependent_history(store):
    """Privatize an indirect source to its author, then revoke it for everyone.
    Unauthorized projections match a snapshot with only the unrelated task and question.
    """
    plan = _plan(store)
    public = _question(store, "Is a public summary due?")
    _offer(store, public, "summary")
    before = {viewer: plan.view(viewer) for viewer in ("mira", "ravi")}
    source = store.write_entry("finding", "A restricted observation.", "ravi")
    thread = store.write_entry("thread", "Restricted synthesis.", "ravi", derived_from=[source])
    question = _question(store, parents=[thread])
    task = _offer(store, question, "restricted comparison")
    plan.event("mira", "accept", task, _head(plan, task), "accept")
    visible = plan.view("ravi")

    restricted = _rebuild(store, "restricted", restrict=source)
    store.update_entry_metadata(source, "revoked", True)
    revoked = _rebuild(store, "revoked")

    assert visible["tasks"][task]["history"]
    assert restricted.view("ravi") == visible
    assert restricted.view("mira") == before["mira"]
    for viewer in ("mira", "ravi"):
        assert revoked.view(viewer) == before[viewer]


def test_stale_or_unowned_work_cannot_enter_the_plan(store):
    """An old question version, unknown actor and attempted proxy acceptance
    must all fail without publishing a new record. Only the owner can accept.
    """
    plan = _plan(store)
    question = _question(store)
    old = _pins(store, question)
    store.update_entry_metadata(question, "need", "Which comparisons are reproducible?")
    task = _task([question], "comparison")
    current = _pins(store, question)
    before = store.store_path.read_bytes()

    with pytest.raises(ValueError):
        plan.propose("ravi", "obsolete", task, old)
    with pytest.raises(PermissionError):
        plan.propose("outsider", "impersonate", task, current)
    assert store.store_path.read_bytes() == before
    key = plan.propose("ravi", "valid", task, current)
    head = _head(plan, key)
    offered = store.store_path.read_bytes()
    with pytest.raises(PermissionError):
        plan.event("ravi", "proxy", key, head, "accept")

    assert _head(plan, key) == head
    assert store.store_path.read_bytes() == offered


def test_reassignment_does_not_transfer_consent_or_erase_prior_work(store):
    """An owner changes the instruction after starting. The stable task keeps
    its history, but the new owner must accept the changed scope before a new start.
    """
    plan = _plan(store)
    question = _question(store)
    key = _offer(store, question, "comparison")
    initial = _head(plan, key)
    accepted = plan.event("mira", "accept", key, initial, "accept")
    started = plan.event("mira", "start", key, accepted, "start")
    next_task = dict(_task([question], "extended comparison"), owner="ana")
    sources = _pins(store, question)

    with pytest.raises(PermissionError):
        plan.revise("ravi", "override", key, started, next_task, sources)
    revision = plan.revise("mira", "handover", key, started, next_task, sources)
    with pytest.raises(ValueError):
        plan.revise("mira", "stale", key, started, next_task, sources)
    with pytest.raises(ValueError):
        plan.revise("mira", "handover", key, started, dict(next_task, output="other"), sources)
    with pytest.raises(ValueError):
        plan.event("ana", "start", key, revision, "start")
    restored = _rebuild(store, "reassigned").view("ana")["tasks"]

    assert set(restored) == {key}
    row = restored[key]
    assert row["owner"] == "ana"
    assert row["revision"] == row["head"] == revision
    assert row["state"] == "possible"
    assert row["started_at"] is None
    assert [event["id"] for event in row["history"]] == [initial, accepted, started, revision]


def test_revised_science_invalidates_answer_and_blocks_new_work(store):
    """Changing an approved report removes its value as a prerequisite. Changing
    an answered question's wording separately requires a new decision on that version.
    """
    plan = _plan(store)
    question = _question(store)
    task = _offer(store, question, "comparison")
    next_task = _offer(store, question, "figure", [["comparison"]])
    accepted = plan.event("mira", "consent", next_task, _head(plan, next_task), "accept")
    with pytest.raises(ValueError):
        plan.event("mira", "premature", next_task, accepted, "start")
    report = store.write_entry("finding", "The comparison covers both records.", "mira")
    submitted = _submit(store, task, report)
    plan.event("ravi", "review", task, submitted, "approve")
    plan.resolve("ravi", "answer", question, question, "answer",
                 reason="Agreed across both records.", sources=_pins(store, question, report))
    ready = plan.view("mira")

    revised_question = _rebuild(store, "new-question")
    revised_question.store.update_entry_metadata(question, "need", "Is the change persistent?")
    new_wording = revised_question.view("mira")["questions"][question]
    store.update_entry_metadata(report, "result", "Only the first record was checked.")
    revised_report = _rebuild(store, "new-report")
    blocked = revised_report.view("mira")
    with pytest.raises(ValueError):
        revised_report.event("mira", "outdated", next_task, accepted, "start")

    assert ready["questions"][question]["state"] == "answered"
    assert ready["tasks"][next_task]["missing"] == []
    assert new_wording["text"] == "Is the change persistent?"
    assert new_wording["state"] == "open"
    assert blocked["questions"][question]["state"] == "open"
    assert blocked["tasks"][task]["held"] is True
    assert blocked["tasks"][next_task]["missing"] == [["comparison"]]
    assert blocked["tasks"][next_task]["started_at"] is None


def test_changed_prerequisite_blocks_all_work_based_on_its_old_version(store):
    """A was computed using X and B requires A. Changing X must hold both
    completed results. Independent replacement X cannot recertify the original A.
    """
    plan = _plan(store)
    question = _question(store)
    x = _offer(store, question, "X")
    a = _offer(store, question, "A", [["X"]])
    b = _offer(store, question, "B", [["A"]])
    original = store.write_entry("finding", "Both records agree.", "mira")
    x_submission = _submit(store, x, original)
    plan.event("ravi", "review-X", x, x_submission, "approve")
    derived = store.write_entry("finding", "The summary is based on the original comparison.", "mira")
    a_submission = _submit(store, a, derived)
    plan.event("ravi", "review-A", a, a_submission, "approve")
    accepted = plan.event("mira", "accept-B", b, _head(plan, b), "accept")
    ready = plan.view("mira")["tasks"]

    store.update_entry_metadata(original, "result", "The first record was misclassified.")
    revised = _rebuild(store, "revised").view("mira")["tasks"]
    other_x = _offer(store, question, "X", request="other-X")
    other_report = store.write_entry("finding", "An independent comparison disagrees.", "mira")
    other_submission = _submit(store, other_x, other_report)
    plan.event("ravi", "review-other-X", other_x, other_submission, "approve")
    replacement = _rebuild(store, "replacement").view("mira")["tasks"]

    assert ready[b]["missing"] == []
    assert replacement[other_x]["held"] is False
    for tasks in [revised, replacement]:
        assert tasks[x]["held"] is True
        assert tasks[a]["held"] is True
        assert tasks[b]["missing"] == [["A"]]
    with pytest.raises(ValueError):
        plan.event("mira", "start-B", b, accepted, "start")
