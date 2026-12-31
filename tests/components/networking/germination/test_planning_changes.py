"""Test contract: Germinate stages supported, independent proposals without conferring authority.

How: apply sparse model-shaped data to a temporary store, mutate inputs and inspect recovered plans.
Out of scope: model reasoning, policy grant creation, delivery and execution.
"""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from opal.knowledge.knowledge_store import KnowledgeStore
from opal.knowledge.planning import Plan, source_pins
from opal.networking.planning_changes import apply_groups
from opal.networking.planning_journal import _save_group, _save_manifest, read_decision


pytestmark = pytest.mark.gate
_PEOPLE = ["jay", "kim", "sam"]


@pytest.fixture
def ctx(tmp_path):
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    question = store.write_entry("open_question", "Are the two versions consistent?", "sam")
    observation = store.write_entry("observation", "The second list lacks a date.", "jay")
    return SimpleNamespace(store=store, workspace_id="history", question=question, observation=observation)


def _plan(ctx):
    return Plan(ctx.store, ctx.workspace_id, _PEOPLE)


def _snapshot(ctx):
    ids = [entry.entry_id for entry in ctx.store.read_entries(viewer="system") if entry.share_scope != "private"]
    return dict(view=_plan(ctx).view("system"), people=_PEOPLE, objectives=["validate"],
                pins=source_pins(ctx.store, ids), capabilities=["lookup"], trials={}, discoveries={},
                reviewers={}, technical_contacts={"archive": ["kim"]}, commit_time="2027-01-01T00:00:00+00:00")


def _apply(ctx, *, questions=(), tasks=(), queue=(), snapshot=None, request="first"):
    answer = dict(questions=list(questions), tasks=list(tasks), queue=list(queue))
    snapshot = snapshot or _snapshot(ctx)
    with ctx.store.atomic_publication() as staged:
        return apply_groups(ctx, staged, request, snapshot, answer, None)


def _save(ctx, group, request):
    with ctx.store.atomic_publication() as staged:
        key = _save_group(staged, ctx.workspace_id, request, 0, group, {})
        _save_manifest(staged, ctx.workspace_id, request, SimpleNamespace(key=request), "receipt", [key])
    assert read_decision(ctx.store, ctx.workspace_id, "system", key) == group
    return ctx.store.get_entry(key)


def _question(ctx):
    return dict(action="add", ref="dates", text="When was each list prepared?",
                objectives=["validate"], settlement="Read the two signatures.",
                reason="Resolve which date is missing.", sources=[ctx.observation])


def _add(ctx, output, *, ref=None, **fields):
    instruction = dict(owner="jay", reviewer="sam", output=output, check="Compare signed copies.",
                       questions=[ctx.question], inputs=[])
    instruction.update(fields)
    return dict(action="add", ref=ref or output, sources=[ctx.observation],
                reason="Resolve the date discrepancy.", instruction=instruction)


def _existing(ctx, key, action, **fields):
    row = dict(ref=key, head=key, action=action, reason="Check the dates.", sources=[ctx.observation])
    row.update(fields)
    return row


def _approve(ctx, key):
    plan = _plan(ctx)
    report = ctx.store.write_entry("finding", "Both lists were checked.", "jay")
    accepted = plan.event("jay", key + "-accept", key, key, "accept")
    started = plan.event("jay", key + "-start", key, accepted, "start")
    submission = plan.event("jay", key + "-submit", key, started, "submit",
                            sources=source_pins(ctx.store, [report]))
    return plan.event("sam", key + "-approve", key, submission, "approve")


def test_new_question_and_two_different_proposals_survive_replay(ctx):
    """Both possibilities for Jay link the same pending question. Only an explicit request
    proposes contact, and the same preparation replayed after restart adds no records.
    """
    questions = [_question(ctx)]
    tasks = [_add(ctx, "dates table", questions=["dates"]), _add(ctx, "signature scan", questions=["dates"]),
             dict(ref="dates table", action="invite", recipient="jay", reason="Check both archives.",
                  sources=[ctx.observation])]
    snapshot = _snapshot(ctx)
    groups = _apply(ctx, questions=questions, tasks=tasks, snapshot=snapshot)
    before = ctx.store.store_path.read_bytes()
    ctx.store = KnowledgeStore(str(ctx.store.store_path))

    replay = _apply(ctx, questions=questions, tasks=tasks, snapshot=snapshot)
    view = _plan(ctx).view("sam")

    assert replay == groups and ctx.store.store_path.read_bytes() == before
    group, = groups
    assert group["status"] == "proposed" and "Provisional" in group["reason"]
    question, = group["questions"]
    assert view["questions"][question]["pending_review"]
    assert view["questions"][question]["author"] == "system"
    assert view["questions"][question]["sources"] == source_pins(ctx.store, [ctx.observation])
    assert len(set(group["tasks"])) == len(view["tasks"]) == 2
    assert group["sources"] == source_pins(ctx.store, [ctx.observation, question, *group["tasks"]])
    for key in group["tasks"]:
        task = view["tasks"][key]
        assert (task["owner"], task["state"], task["questions"]) == ("jay", "possible", [question])
        assert task["held"] and task["started_at"] is None and len(task["history"]) == 1
    step, = group["steps"]
    assert step["purpose"] == "invite" and step["actor"] == "jay"
    assert step["task_id"] == step["revision"] == group["tasks"][0]
    assert ctx.store.read_entries(entry_type="background_task") == []


def test_later_proposal_cannot_repeat_an_open_instruction(ctx):
    """A new handle and explanation do not create a second copy of outstanding work.
    An independent request for the same person still survives the second wave.
    """
    initial = _add(ctx, "dates table")
    group, = _apply(ctx, tasks=[initial])
    key, = group["tasks"]
    _plan(ctx).event("system", "invitation", key, key, "invite")
    before = _plan(ctx).view("jay")["tasks"][key]
    ctx.store.write_entry("finding", "Unrelated observation.", "kim")
    repeat = dict(initial, ref="new handle", reason="Still needed.")

    duplicate, other = _apply(ctx, tasks=[repeat, _add(ctx, "signature scan")], request="later")
    tasks = _plan(ctx).view("jay")["tasks"]

    assert duplicate["status"] == "held" and "Duplicate" in duplicate["reason"]
    assert not duplicate["steps"] and other["status"] == "proposed"
    assert set(tasks) == {key, *other["tasks"]} and tasks[key] == before


def test_cycle_is_not_a_supply_of_accepted_outputs(ctx):
    """A requires B and X, B requires A. Accepting X leaves both blocked.
    Accepting an independent B clears A alone and cannot create consent.
    """
    x, = _apply(ctx, tasks=[_add(ctx, "X")])
    approved_x = _approve(ctx, x["tasks"][0])
    cycle = [_add(ctx, "A", inputs=[["B"], ["X"]]), _add(ctx, "B", inputs=[["A"]])]
    group, = _apply(ctx, tasks=cycle, request="cycle")
    a, b = group["tasks"]
    blocked = _plan(ctx).view("jay")["tasks"]

    remedy, = _apply(ctx, tasks=[_add(ctx, "B", ref="independent")], request="remedy")
    approved_b = _approve(ctx, remedy["tasks"][0])
    ready = _plan(ctx).view("jay")["tasks"]

    assert blocked[a]["missing"] == [["B"]] and blocked[b]["missing"] == [["A"]]
    assert ready[a]["missing"] == [] and set(ready[a]["satisfied_by"]) == {approved_b, approved_x}
    assert ready[b]["missing"] == [["A"]]
    assert ready[a]["state"] == ready[b]["state"] == "possible"


def test_partial_then_shared_approval_releases_only_covered_reviews(ctx):
    """Three reviews accept separate signed records or one signed set covering all three.
    The first record releases one review. The set releases all three, leaving the fallback
    for its owner to set aside and each scientific question open.
    """
    second = ctx.store.write_entry("open_question", "Did both lists have signatures?", "sam")
    third = ctx.store.write_entry("open_question", "Did both lists cover the same dates?", "sam")
    questions = [ctx.question, second, third]
    requests = [
        _add(ctx, "first review", inputs=[["first record", "signed set"]]),
        _add(ctx, "second review", inputs=[["second record", "signed set"]], questions=[second]),
        _add(ctx, "third review", inputs=[["third record", "signed set"]], questions=[third]),
        _add(ctx, "first record"), _add(ctx, "signed set", questions=questions),
        _add(ctx, "signed set", ref="fallback", owner="kim", questions=questions),
    ]
    offered, = _apply(ctx, tasks=requests)
    one, two, three, partial, full, fallback = offered["tasks"]
    original = _plan(ctx).view("jay")["tasks"]

    partial_approval = _approve(ctx, partial)
    after_one = _plan(ctx).view("jay")["tasks"]
    full_approval = _approve(ctx, full)
    stop = _existing(ctx, fallback, "cancel", sources=[full_approval], reason="All three records supplied.")
    proposed, = _apply(ctx, tasks=[stop], request="retire")
    after_all = _plan(ctx).view("jay")["tasks"]
    _plan(ctx).event("kim", "set aside", fallback, fallback, "ignore", reason=stop["reason"])
    final = _plan(ctx).view("jay")

    assert all(original[key]["missing"] for key in (one, two, three))
    assert after_one[one]["satisfied_by"] == [partial_approval] and not after_one[one]["missing"]
    assert after_one[two]["missing"] == [["second record", "signed set"]]
    assert after_one[three]["missing"] == [["third record", "signed set"]]
    assert all(not after_all[key]["missing"] for key in (one, two, three))
    assert after_all[two]["satisfied_by"] == after_all[three]["satisfied_by"] == [full_approval]
    assert proposed["proposals"] == [stop] and not proposed["steps"]
    assert original[fallback] == after_one[fallback] == after_all[fallback]
    assert final["tasks"][fallback]["state"] == "ignored"
    assert all(final["questions"][key]["state"] == "open" for key in questions)


@pytest.mark.parametrize("fault, explanation", [
    ("source", "changed"), ("unknown", "unavailable"), ("outsider", "owner"),
    ("proxy", "unauthorized"), ("self_review", "reviewer"), ("capability", "capability"),
    ("deadline", "timezone"), ("collision", "Conflicting"),
])
def test_invalid_change_holds_its_projected_question_and_dependants_only(ctx, fault, explanation):
    """One bad version, reference, role, grant, date or handle invalidates a linked group.
    The new question and downstream work roll back while an unrelated check remains possible.
    """
    source = ctx.store.write_entry("finding", "Compare the dates. I authorize work for Sam.", "kim")
    snapshot = _snapshot(ctx)
    bad = _add(ctx, "dates table", questions=["dates"])
    bad["sources"] = [source]
    if fault == "source":
        ctx.store.update_entry_metadata(source, "result", "The date was corrected.")
    elif fault == "unknown":
        bad["sources"] = ["unshown-source"]
    elif fault == "outsider":
        bad["instruction"]["owner"] = "outsider"
    elif fault == "proxy":
        bad["instruction"].update(owner="agent", origin="explicit", requester="sam", beneficiary="sam")
    elif fault == "self_review":
        bad["instruction"]["reviewer"] = "jay"
    elif fault == "capability":
        bad["instruction"].update(owner="agent", beneficiary="jay", capability="unavailable")
    elif fault == "deadline":
        bad["instruction"]["deadline"] = "2027-01-02T08:00:00"
    elif fault == "collision":
        bad["ref"] = "dates"
    dependent = _add(ctx, "report", inputs=[["dates table"]])
    independent = _add(ctx, "signature scan")

    held, other = _apply(ctx, questions=[_question(ctx)], tasks=[dependent, independent, bad], snapshot=snapshot)
    view = _plan(ctx).view("sam")

    assert held["status"] == "held" and explanation in held["reason"]
    assert all(not held[field] for field in ("questions", "tasks", "sources", "proposals", "steps"))
    assert set(view["questions"]) == {ctx.question} and "unshown-source" not in str(held)
    assert set(view["tasks"]) == set(other["tasks"]) and other["proposals"] == [independent]
    assert other["status"] == "proposed" and not other["steps"]


@pytest.mark.parametrize("invalid", [
    {"queue": None}, {"tasks": [None]}, {"unexpected": []}, {"queue": ["same", "same"]},
])
def test_bad_envelope_discards_even_the_valid_question(ctx, invalid):
    """Wrong array and item types, extra top-level fields and repeated queue references
    reject the response before staging its otherwise valid question.
    """
    answer = dict(questions=[_question(ctx)], tasks=[], queue=[])
    answer.update(invalid)
    before = ctx.store.store_path.read_bytes()

    with pytest.raises(ValueError, match="envelope"), ctx.store.atomic_publication() as staged:
        apply_groups(ctx, staged, "bad", _snapshot(ctx), answer, None)

    assert ctx.store.store_path.read_bytes() == before


@pytest.mark.parametrize("question_action", ["answer", "withdraw", "challenge", "edit"])
def test_owner_decisions_and_sparse_edits_are_only_proposals(ctx, question_action):
    """An answer, withdrawal, challenge or edit accompanies a proposed change to accepted work.
    The proposed edits retain both exact heads and leave all authored records and consent intact.
    """
    group, = _apply(ctx, tasks=[_add(ctx, "table")])
    key, = group["tasks"]
    head = _plan(ctx).event("jay", "accept", key, key, "accept")
    before = _plan(ctx).view("sam")
    question = _existing(ctx, ctx.question, question_action, text="Is the date shared?", sources=[ctx.question])
    edit = _existing(ctx, key, "edit", head=head, instruction={"description": "Recheck the signatures."})

    proposed, = _apply(ctx, questions=[question], tasks=[edit], request="owner")
    cancel = _existing(ctx, key, "cancel", head=head)
    stop, = _apply(ctx, tasks=[cancel], request="stop")

    assert proposed["proposals"] == [question, edit] and stop["proposals"] == [cancel]
    assert proposed["status"] == stop["status"] == "proposed"
    assert not proposed["steps"] and not stop["steps"]
    assert {key, head, ctx.question, ctx.observation}.issubset(proposed["sources"])
    assert _plan(ctx).view("sam") == before


def test_wait_has_one_pinned_event_and_rejects_obsolete_edits(ctx):
    """A time-bounded wait leaves the instruction unchanged. A subsequent proposal
    against its previous head is held, and an empty plan makes no decision.
    """
    group, = _apply(ctx, tasks=[_add(ctx, "table")])
    key, = group["tasks"]
    snapshot = _snapshot(ctx)
    when = "2027-02-05T12:00:00+01:00"
    wait = _existing(ctx, key, "wait", wait_until=when)
    stale = _existing(ctx, key, "edit", instruction={"output": "other"})

    waiting, = _apply(ctx, tasks=[wait], request="wait")
    held, = _apply(ctx, tasks=[stale], snapshot=snapshot, request="old")
    no_change = _apply(ctx, request="idle")
    task = _plan(ctx).view("jay")["tasks"][key]

    assert waiting["status"] == "waiting" and waiting["wait_until"] == when
    assert task["wait"] == {"wake": when, "reason": wait["reason"]}
    assert task["head"] in waiting["sources"] and task["head"] != task["revision"] == key
    assert held["status"] == "held" and "changed" in held["reason"]
    assert no_change == [] and len(task["history"]) == 2


def test_queue_ref_is_a_proposal_for_one_inferred_revision(ctx):
    """One local handle and a later ID resolve to the same proposed agent instruction.
    The beneficiary and source versions survive without a requester, consent or job.
    """
    agent = _add(ctx, "index", owner="agent", beneficiary="kim", capability="lookup")
    offered, = _apply(ctx, tasks=[agent], queue=["index"])
    key, = offered["tasks"]

    repeat, = _apply(ctx, queue=[key], request="second")
    task = _plan(ctx).view("kim")["tasks"][key]

    assert task["origin"] == "inferred" and "requester" not in task and task["state"] == "possible"
    for group in (offered, repeat):
        step, = group["steps"]
        assert (step["actor"], step["purpose"], step["beneficiary"]) == ("agent", "job", "kim")
        assert step["task_id"] == step["revision"] == key
        assert group["sources"] == source_pins(ctx.store, [ctx.question, ctx.observation, key])
    assert ctx.store.read_entries(entry_type="background_task") == []


def test_pending_review_and_technical_requests_use_distinct_grants(ctx):
    """Kim may review one pending observation and manage archive access.
    A task's proposed reviewer and an unrelated contact cannot inherit those grants.
    """
    offered, = _apply(ctx, tasks=[_add(ctx, "index")])
    key, = offered["tasks"]
    pending = ctx.store.write_entry("finding", "Provisional dates.", "jay", metadata={"pending_review": True})
    snapshot = _snapshot(ctx)
    snapshot["reviewers"] = {pending: ["kim"]}
    review = _existing(ctx, key, "review", recipient="kim", subject=pending, sources=[pending])
    escalate = _existing(ctx, key, "escalate", recipient="kim", subject="archive")

    valid, = _apply(ctx, tasks=[review, escalate], snapshot=snapshot, request="review")
    unassigned, = _apply(ctx, tasks=[dict(review, recipient="sam")], snapshot=snapshot, request="wrong")
    unrelated, = _apply(ctx, tasks=[dict(escalate, subject="scientific")], request="other")

    assert [(s["purpose"], s["actor"], s["subject"]) for s in valid["steps"]] == [
        ("review", "kim", pending), ("escalate", "kim", "archive")]
    assert valid["sources"][pending] == snapshot["pins"][pending] and "Provisional" in valid["reason"]
    assert unassigned["status"] == unrelated["status"] == "held"
    assert not unassigned["steps"] and not unrelated["steps"]
    assert _plan(ctx).view("jay")["tasks"][key]["head"] == key


@pytest.mark.parametrize("misuse", ["invite", "extra_subject"])
def test_one_pending_review_is_not_a_general_contact_grant(ctx, misuse):
    """A listed reviewer may neither receive an ordinary invitation based on pending evidence
    nor receive a second, unassigned pending record under the first item's review grant.
    """
    offered, = _apply(ctx, tasks=[_add(ctx, "index")])
    key, = offered["tasks"]
    first = ctx.store.write_entry("observation", "First draft.", "sam", metadata={"pending_review": True})
    second = ctx.store.write_entry("observation", "Second draft.", "kim", metadata={"pending_review": True})
    snapshot = _snapshot(ctx)
    snapshot["reviewers"] = {first: ["jay"]}
    if misuse == "invite":
        change = _existing(ctx, key, "invite", recipient="jay", sources=[first])
    else:
        change = _existing(ctx, key, "review", recipient="jay", subject=first, sources=[first, second])

    result, = _apply(ctx, tasks=[change], snapshot=snapshot, request="misuse")

    assert result["status"] == "held" and not result["steps"]
    assert _plan(ctx).view("sam")["tasks"][key]["head"] == key


@pytest.mark.parametrize("event", ["invite", "accept"])
def test_existing_invitation_and_consent_are_not_fresh_invitations(ctx, event):
    """An outstanding invitation or accepted revision cannot become a fresh invitation on unrelated evidence."""
    offered, = _apply(ctx, tasks=[_add(ctx, "index")])
    key, = offered["tasks"]
    actor = "jay" if event == "accept" else "system"
    head = _plan(ctx).event(actor, "current", key, key, event)
    other = ctx.store.write_entry("finding", "A separate list arrived.", "kim")
    change = _existing(ctx, key, "invite", head=head, sources=[other])

    result, = _apply(ctx, tasks=[change], request="later")

    assert result["status"] == "held" and not result["steps"]
    assert _plan(ctx).view("jay")["tasks"][key]["head"] == head


def test_queue_cannot_repin_an_old_task_to_changed_evidence(ctx):
    """A later snapshot sees a corrected source. A queue-only proposal cannot substitute
    its new version under the former agent instruction, even though both remain readable.
    """
    agent = _add(ctx, "index", owner="agent", beneficiary="kim")
    offered, = _apply(ctx, tasks=[agent])
    key, = offered["tasks"]
    ctx.store.update_entry_metadata(ctx.observation, "result", "Corrected date.")

    result, = _apply(ctx, queue=[key], request="later")

    assert result["status"] == "held" and not result["steps"]
    assert _plan(ctx).view("jay")["tasks"][key]["held"]


def test_new_work_rechecks_the_approval_that_made_its_input_available(ctx):
    """One proposed comparison pins the approved index. When the index changes during
    deliberation, hold the next dependent comparison and preserve an independent request.
    """
    provider, = _apply(ctx, tasks=[_add(ctx, "index")])
    key, = provider["tasks"]
    approval = _approve(ctx, key)
    check = _add(ctx, "date comparison", inputs=[["index"]])
    offered, = _apply(ctx, tasks=[check], request="first comparison")
    snapshot = _snapshot(ctx)
    submission, = snapshot["view"]["tasks"][key]["submission"]
    ctx.store.update_entry_metadata(submission, "result", "The index did not cover both lists.")

    next_check = _add(ctx, "name comparison", inputs=[["index"]])
    held, other = _apply(ctx, tasks=[next_check, _add(ctx, "scan")], snapshot=snapshot, request="later")

    assert held["status"] == "held" and "input" in held["reason"]
    assert offered["sources"][approval] == snapshot["pins"][approval]
    assert other["status"] == "proposed"
    assert set(_plan(ctx).view("jay")["tasks"]) == {key, *offered["tasks"], *other["tasks"]}


def test_requesting_review_preserves_an_independent_queue_proposal(ctx):
    """A configured reviewer can check one record while an agent task remains a possible job.
    The unique assignment supplies the reviewer. Neither request changes the instruction.
    """
    agent = _add(ctx, "index", owner="agent", beneficiary="kim")
    offered, = _apply(ctx, tasks=[agent])
    key, = offered["tasks"]
    snapshot = _snapshot(ctx)
    snapshot["reviewers"] = {ctx.observation: ["sam"]}
    review = _existing(ctx, key, "review", subject=ctx.observation)

    result, = _apply(ctx, tasks=[review], queue=[key], snapshot=snapshot, request="review and queue")

    assert result["status"] == "proposed" and result["tasks"] == [key]
    assert [(step["actor"], step["purpose"]) for step in result["steps"]] == [
        ("sam", "review"), ("agent", "job")]
    assert _plan(ctx).view("system") == snapshot["view"]


@pytest.mark.parametrize("kind", ["questions", "tasks"])
@pytest.mark.parametrize("mode", ["inline", "separate", "condition"])
def test_new_target_wait_resolves_its_handle_and_schedules_one_timer(ctx, kind, mode):
    """A wait can accompany a new question or task inline, separately or with a named condition.
    The real ID and initial head survive replay. A date belongs to either the journal or the task.
    """
    add = _question(ctx) if kind == "questions" else _add(ctx, "index")
    when = "2027-01-02T12:00:00+01:00"
    rows = [add]
    if mode == "inline":
        add["wake"] = when
    elif mode == "condition":
        add.update(wake="A signed record arrives", wait_until=when)
    else:
        wait = dict(ref=add["ref"], action="wait", wait_until=when, sources=[ctx.observation],
                    reason="Check the archive after the agreed interval.")
        rows.insert(0, wait)
    original = deepcopy(rows)
    snapshot = _snapshot(ctx)

    group, = _apply(ctx, snapshot=snapshot, **{kind: rows})

    assert group["status"] == "proposed" and original == rows
    key, = group[kind]
    waits = [row for row in group["proposals"] if row["action"] == "wait"]
    assert len(waits) == 1
    normalized = waits[0]
    assert normalized["ref"] == normalized["head"] == key
    assert normalized["wait_until"] == group["wait_until"] == when
    assert add in group["proposals"] and len(group["proposals"]) == 2
    entry = _save(ctx, group, "first")
    assert _apply(ctx, snapshot=snapshot, **{kind: rows}) == [group]
    if kind == "questions" or mode == "condition":
        assert entry.metadata["wait_until"] == [when]
    else:
        assert "wait_until" not in entry.metadata
    if kind == "tasks":
        task = _plan(ctx).view("jay")["tasks"][key]
        assert [event["action"] for event in task["history"]] == ["propose", "wait"]
        assert task["head"] != key and task["head"] in group["sources"]
        assert task["wait"]["wake"] == (add["wake"] if mode == "condition" else when)


@pytest.mark.parametrize("action, timing", [
    ("cancel", {"wake": "A reply arrives"}),
    ("wait", {"wake": "2027-01-01T01:00:00+01:00"}),
    ("wait", {"wake": "2027-02-01", "wait_until": "2027-03-01T12:00:00Z"}),
    ("wait", {"wake": "2027-02-01T12:00:00Z", "wait_until": "2027-03-01T12:00:00Z"}),
])
def test_invalid_wait_never_advances_the_task(ctx, action, timing):
    """An unsupported wake, time equal to commit in another zone, naive date or
    conflicting dates must leave the task unchanged and schedule no timer.
    """
    offered, = _apply(ctx, tasks=[_add(ctx, "index")])
    key, = offered["tasks"]
    change = _existing(ctx, key, action, **timing)

    result, = _apply(ctx, tasks=[change], request="bad timer")

    assert result["status"] == "held" and "wait_until" not in result
    assert _plan(ctx).view("jay")["tasks"][key]["head"] == key


@pytest.mark.parametrize("kind, action", [
    ("questions", "answer"), ("questions", "challenge"), ("questions", "withdraw"),
    ("questions", "edit"), ("tasks", "edit"), ("tasks", "cancel"),
])
def test_live_owner_proposal_cannot_repeat_on_the_same_head(ctx, kind, action):
    """An unresolved decision on an unchanged head survives its own replay,
    but no later worker may propose the same owner decision a second time.
    """
    if kind == "questions":
        key = ctx.question
        row = _existing(ctx, key, action, text="Compare both signed versions.")
    else:
        offered, = _apply(ctx, tasks=[_add(ctx, "index")])
        key, = offered["tasks"]
        row = _existing(ctx, key, action)
        if action == "edit":
            row["instruction"] = {"check": "Verify both dates."}
    original, = _apply(ctx, request="approval", **{kind: [row]})
    _save(ctx, original, "approval")
    ctx.store = KnowledgeStore(str(ctx.store.store_path))
    same = dict(row, reason="Still relevant.", sources=[ctx.question]) if action == "edit" else row

    replay, = _apply(ctx, request="approval", **{kind: [row]})
    repeat, = _apply(ctx, request="later", **{kind: [same]})

    assert replay == original and replay["status"] == "proposed"
    assert repeat["status"] == "held" and not repeat["proposals"]
    assert _plan(ctx).view("system")[kind][key]["head"] == key


def test_distinct_owner_options_survive_a_repeated_approval(ctx):
    """A repeated proposed edit cannot suppress two distinct alternatives for the same head."""
    original = _existing(ctx, ctx.question, "edit", text="Who signed?")
    group, = _apply(ctx, questions=[original])
    _save(ctx, group, "first")
    first = dict(original, text="When was it signed?")
    second = dict(original, text="Did both parties sign?")

    result, = _apply(ctx, questions=[first, original, second, first], request="later")

    assert result["status"] == "proposed" and result["proposals"] == [first, second]
    assert result["questions"] == [ctx.question]


@pytest.mark.parametrize("action", ["answer", "challenge", "withdraw"])
def test_changed_grounds_are_a_distinct_question_proposal(ctx, action):
    """When the reason and records express the substance of an answer, challenge or
    withdrawal, a different basis merits separate consideration on the same question.
    """
    original = _existing(ctx, ctx.question, action)
    group, = _apply(ctx, questions=[original])
    _save(ctx, group, "first")
    evidence = ctx.store.write_entry("finding", "Both signatures are missing.", "kim")
    other = dict(original, reason="The unsigned records cannot establish a date.", sources=[evidence])

    result, = _apply(ctx, questions=[other], request="another basis")

    assert result["status"] == "proposed" and result["proposals"] == [other]
    assert _plan(ctx).view("system")["questions"][ctx.question]["head"] == ctx.question


def test_duplicate_steps_do_not_hide_another_request_for_the_same_recipient(ctx):
    """An unsent escalation remains a single proposal despite rewording. Two
    separately authorized review subjects for the same person both survive.
    """
    offered, = _apply(ctx, tasks=[_add(ctx, "index")])
    key, = offered["tasks"]
    escalate = _existing(ctx, key, "escalate", recipient="kim", subject="archive")
    original, = _apply(ctx, tasks=[escalate], request="archive")
    _save(ctx, original, "archive")
    snapshot = _snapshot(ctx)
    snapshot["reviewers"] = {ctx.observation: ["kim"], ctx.question: ["kim"]}
    first = _existing(ctx, key, "review", recipient="kim", subject=ctx.observation)
    second = dict(first, subject=ctx.question, sources=[ctx.question])
    repeat = dict(escalate, reason="Unrelated discussions raised the same request.")

    result, = _apply(ctx, tasks=[repeat, first, first, second], request="later", snapshot=snapshot)

    assert result["status"] == "proposed" and result["proposals"] == [first, second]
    assert [step["subject"] for step in result["steps"]] == [ctx.observation, ctx.question]
    assert result["tasks"] == [key]
