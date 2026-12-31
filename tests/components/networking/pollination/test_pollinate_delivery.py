"""Test contract: Pollinate routing is recipient-specific and fails closed.

How: send synthetic threads through deterministic eligibility plus a captured
structured completion, then validate exact pairs, messages, safety, and errors.
Out of scope: real-model accuracy, inbox persistence, and session rendering.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace

import pytest

from opal.knowledge.knowledge_store import Entry
from opal.networking.pollinate_delivery import (
    RecipientContext,
    build_recipient_contexts,
    material_version_for_thread,
    select_recipient_messages,
)


pytestmark = pytest.mark.gate


@dataclass(frozen=True)
class RoutingThread:
    thread_id: str
    named_question: str
    entry_ids: tuple[str, ...]


def test_current_goals_are_targets_while_background_only_informs_matching():
    """Do not turn expertise or background into notification-triggering active work."""
    profiles = {
        "erin": {
            "role": "cell biologist",
            "current_goals": ["Relate deletion phenotypes to redox control."],
            "expertise": ["redox biology"],
            "research_background": "fungal signaling",
        }
    }

    contexts = build_recipient_contexts([], profiles, {"erin": set()}, notes={})

    assert contexts[0].active_targets == (
        "Relate deletion phenotypes to redox control.",
    )
    assert contexts[0].stable_profile["current_goals"] == [
        "Relate deletion phenotypes to redox control."
    ]
    assert contexts[0].stable_profile["expertise"] == ["redox biology"]
    assert contexts[0].stable_profile["research_background"] == "fungal signaling"


def test_recipient_awareness_combines_authored_and_actually_surfaced_evidence():
    """Treat a user's own entries plus surfaced peer entries as prior awareness."""
    entries = [
        _entry("own", "finding", "Own result.", "erin"),
        _entry("peer", "finding", "Peer result.", "lummy"),
    ]

    context = build_recipient_contexts(
        entries, {"erin": {"role": "scientist"}}, {}, {"erin": {"peer"}}, notes={},
    )[0]

    assert context.aware_entry_ids == ("own", "peer")


@pytest.mark.parametrize("thread_count", (8, 9))
def test_routing_preserves_every_ranked_thread_without_a_productivity_wedge(thread_count):
    """Route eight and then nine material updates, so a ninth cannot open the workspace circuit. Every thread
    reaches one policy call in the given rank order, which is not alphabetical, and is offered to the recipient."""
    ranked_threads, entries = _routing_threads(thread_count)
    ranked_ids = [thread.thread_id for thread in ranked_threads]
    prompts = []

    def complete(prompt, schema):
        prompts.append(prompt)
        return {"decisions": [_abstain("recipient")]}

    messages = select_recipient_messages(
        threads=ranked_threads,
        entries_by_id=entries,
        recipient_contexts=(_context("recipient", "Resolve the ranked mechanism."),),
        project_objectives=[],
        complete=complete,
    )

    assert messages == ()
    assert len(prompts) == 1
    shown = _prompt_section(prompts[0], "CHANGED THREADS")
    offered = _prompt_section(prompts[0], "ELIGIBLE THREAD IDS BY USER")
    assert [thread["thread_id"] for thread in shown] == ranked_ids
    assert sorted(offered["recipient"]) == sorted(ranked_ids)


def test_recipient_profile_preserves_every_configured_researcher():
    """Build the full configured roster instead of wedging a thirteen-person workspace. Each of the
    thirteen people appears once, with their own role."""
    roles = {
        f"user-{index:02d}": f"researcher {index:02d}"
        for index in range(13)
    }
    profiles = {user_id: {"role": role} for user_id, role in roles.items()}

    contexts = build_recipient_contexts([], profiles, {}, notes={})

    assert len(contexts) == 13
    assert {context.user_id: context.role for context in contexts} == roles


def test_recipient_roster_above_32_fails_before_inference():
    """Reject user 33 before building or calling the recipient-policy prompt."""
    profiles = {
        f"user-{index:02d}": {"role": "researcher"}
        for index in range(33)
    }

    with pytest.raises(ValueError, match="33 users.*maximum is 32"):
        build_recipient_contexts([], profiles, {}, notes={})


def test_direct_recipient_policy_call_above_32_fails_before_completion():
    """Enforce the roster maximum even when a caller constructs contexts directly."""
    contexts = tuple(
        _context(f"user-{index:02d}", "Resolve the mechanism.")
        for index in range(33)
    )

    with pytest.raises(ValueError, match="33 users.*maximum is 32"):
        select_recipient_messages(
            threads=[],
            entries_by_id={},
            recipient_contexts=contexts,
            project_objectives=[],
            complete=lambda prompt, schema: pytest.fail(
                "User 33 reached recipient inference."
            ),
        )


def test_recipient_policy_judges_every_eligible_user_and_enqueues_only_one():
    """Judge all three users once, each with their own target, and preserve only Jeff's high-utility message
    as the policy wrote it. Its material version differs for a reworded question or other evidence."""
    thread, entries = _cross_user_thread()
    decision = _enqueue("jeff", thread)
    contexts = (
        _context("jeff", "Resolve whether membrane damage explains the proteome."),
        _context("lummy", "Complete lipid annotation."),
        _context("erin", "Correct instrument drift."),
    )
    calls = []

    def complete(prompt, schema):
        calls.append((prompt, schema))
        return {"decisions": [
            decision,
            _abstain("lummy"),
            _abstain("erin"),
        ]}

    messages = select_recipient_messages(
        threads=[thread],
        entries_by_id=entries,
        recipient_contexts=contexts,
        project_objectives=["Explain oxygen-pulse membrane damage."],
        complete=complete,
    )

    assert len(calls) == 1
    judged = _prompt_section(calls[0][0], "USER CONTEXTS")
    assert sorted((user["user_id"], user["active_targets"]) for user in judged) == [
        ("erin", ["Correct instrument drift."]),
        ("jeff", ["Resolve whether membrane damage explains the proteome."]),
        ("lummy", ["Complete lipid annotation."]),
    ]
    assert len(messages) == 1
    assert messages[0].recipient_user_id == "jeff"
    assert messages[0].message == decision["message"]
    assert messages[0].reason == decision["reason"]
    assert messages[0].target_advanced == decision["target_advanced"]
    assert messages[0].utility == decision["utility"]
    assert messages[0].evidence_entry_ids == tuple(thread.entry_ids)
    assert messages[0].material_version == material_version_for_thread(thread)
    reworded = replace(thread, named_question="Do sterols explain the membrane-damage proteome?")
    other_evidence = replace(thread, entry_ids=("protein-question", "sterol-result"))
    assert messages[0].material_version != material_version_for_thread(reworded)
    assert messages[0].material_version != material_version_for_thread(other_evidence)


def test_policy_chooses_one_primary_and_compact_alternatives_per_user():
    """Prepare one highlight while retaining two lower-ranked options in one line."""
    threads, entries = _routing_threads(3)
    decision = _enqueue("recipient", threads[0])
    decision["alternative_thread_ids"] = [threads[1].thread_id, threads[2].thread_id]
    decision["alternative_summary"] = "Also consider mechanisms 1 and 2."

    messages = select_recipient_messages(
        threads=threads,
        entries_by_id=entries,
        recipient_contexts=(_context("recipient", "Resolve the ranked mechanism."),),
        project_objectives=[],
        complete=lambda prompt, schema: {"decisions": [decision]},
    )

    assert len(messages) == 1
    assert messages[0].thread_id == threads[0].thread_id
    assert messages[0].alternative_thread_ids == (
        threads[1].thread_id, threads[2].thread_id,
    )
    assert messages[0].alternative_summary == "Also consider mechanisms 1 and 2."


@pytest.mark.parametrize("unsafe_entry_id", ("protein-question", "lipid-result"))
@pytest.mark.parametrize(("field", "value"), (("share_scope", "private"), ("stale", True)))
def test_private_or_stale_thread_never_reaches_the_model(unsafe_entry_id, field, value):
    """Make one of the thread's two entries private or stale. Either alone blocks the thread before
    completion, whichever entry carries it, and returns no prepared messages."""
    thread, entries = _cross_user_thread()
    setattr(entries[unsafe_entry_id], field, value)

    def forbidden_complete(prompt, schema):
        raise AssertionError("Unsafe evidence reached the semantic selector.")

    messages = select_recipient_messages(
        threads=[thread],
        entries_by_id=entries,
        recipient_contexts=(_context("jeff", "Resolve membrane damage."),),
        project_objectives=[],
        complete=forbidden_complete,
    )

    assert messages == ()


def test_a_thread_held_back_for_review_is_logged_once_and_prepares_nothing(caplog):
    """Give routing one updated thread whose evidence awaits review, and check that it prepares no message,
    makes no model call, and logs exactly one warning counting one thread held back."""
    thread, entries = _cross_user_thread()
    entries["lipid-result"].metadata["pending_review"] = True

    def forbidden_complete(prompt, schema):
        raise AssertionError("Unreviewed evidence reached the semantic selector.")

    with caplog.at_level("WARNING", logger="opal.networking.pollinate_delivery"):
        messages = select_recipient_messages(
            threads=[thread],
            entries_by_id=entries,
            recipient_contexts=(_context("jeff", "Resolve membrane damage."),),
            project_objectives=[],
            complete=forbidden_complete,
        )

    warnings = [record.getMessage() for record in caplog.records if record.levelname == "WARNING"]
    assert messages == ()
    assert warnings == ["Routing held back 1 updated thread(s) whose evidence is unreviewed or not shareable."]


def test_already_prepared_material_and_fully_self_authored_threads_are_excluded():
    """Skip pairs that cannot provide novel network value without calling a model. The shared thread is
    already prepared for both users. Jeff's own thread is prepared for Lummy only, so nothing but his sole
    authorship keeps it from him."""
    thread, entries = _cross_user_thread()
    own_entries = {
        "own-gel": _entry("own-gel", "observation", "The gel shows one band.", "jeff"),
        "own-repeat": _entry("own-repeat", "finding", "The repeat shows one band.", "jeff"),
    }
    own_thread = RoutingThread("thread-own", "Is the band reproducible?", tuple(own_entries))
    version = material_version_for_thread(thread)
    own_version = material_version_for_thread(own_thread)
    contexts = (
        _context("jeff", "Resolve membrane damage.", prepared=(version,)),
        _context("lummy", "Complete lipid annotation.", prepared=(version, own_version)),
    )

    def forbidden_complete(prompt, schema):
        raise AssertionError("Ineligible pairs reached the semantic selector.")

    messages = select_recipient_messages(
        threads=[thread, own_thread],
        entries_by_id={**entries, **own_entries},
        recipient_contexts=contexts,
        project_objectives=[],
        complete=forbidden_complete,
    )

    assert messages == ()


def test_fully_surfaced_evidence_is_not_routed_again():
    """Suppress a thread when every material fact was already shown to the user."""
    thread, entries = _cross_user_thread()
    context = _context(
        "erin", "Resolve membrane damage.", aware=tuple(thread.entry_ids),
    )

    def forbidden_complete(prompt, schema):
        raise AssertionError("Previously surfaced evidence reached recipient inference.")

    messages = select_recipient_messages(
        threads=[thread],
        entries_by_id=entries,
        recipient_contexts=(context,),
        project_objectives=[],
        complete=forbidden_complete,
    )

    assert messages == ()


def test_ineligible_users_are_absent_from_the_recipient_prompt():
    """Show the model only users that still have at least one eligible thread."""
    thread, entries = _cross_user_thread()
    captured = []
    contexts = (
        _context("aware", "Resolve membrane damage.", aware=tuple(thread.entry_ids)),
        _context("candidate", "Resolve membrane damage."),
    )

    def complete(prompt, schema):
        captured.append(prompt)
        return {"decisions": [_abstain("candidate")]}

    select_recipient_messages(
        threads=[thread],
        entries_by_id=entries,
        recipient_contexts=contexts,
        project_objectives=[],
        complete=complete,
    )

    assert '"user_id": "candidate"' in captured[0]
    assert '"user_id": "aware"' not in captured[0]


def test_missing_user_decision_fails_closed():
    """Reject a partial response instead of silently skipping a configured recipient."""
    thread, entries = _cross_user_thread()
    contexts = (
        _context("jeff", "Resolve membrane damage."),
        _context("erin", "Correct instrument drift."),
    )

    with pytest.raises(ValueError, match="omitted requested users"):
        select_recipient_messages(
            threads=[thread],
            entries_by_id=entries,
            recipient_contexts=contexts,
            project_objectives=[],
            complete=lambda prompt, schema: {
                "decisions": [_enqueue("jeff", thread)]
            },
        )


def test_low_utility_enqueue_fails_closed():
    """Reject an enqueue below the policy threshold rather than publishing it."""
    thread, entries = _cross_user_thread()
    decision = _enqueue("jeff", thread)
    decision["utility"] = 0.2

    with pytest.raises(ValueError, match="utility must be"):
        select_recipient_messages(
            threads=[thread],
            entries_by_id=entries,
            recipient_contexts=(_context("jeff", "Resolve membrane damage."),),
            project_objectives=[],
            complete=lambda prompt, schema: {"decisions": [decision]},
        )


def _prompt_section(prompt: str, heading: str):
    """The JSON value the routing prompt shows under one heading."""
    section = prompt.split(f"{heading}:\n", 1)[1]
    value, _ = json.JSONDecoder().raw_decode(section)
    return value


def _cross_user_thread() -> tuple[RoutingThread, dict[str, Entry]]:
    entries = {
        "protein-question": _entry(
            "protein-question",
            "open_question",
            "Does the oxygen-pulse proteome indicate membrane damage?",
            "jeff",
        ),
        "lipid-result": _entry(
            "lipid-result",
            "observation",
            "Oxidized phospholipids rise during the same oxygen pulse.",
            "lummy",
        ),
    }
    thread = RoutingThread(
        thread_id="thread-membrane",
        named_question="Do oxidized lipids explain the membrane-damage proteome?",
        entry_ids=tuple(entries),
    )
    return thread, entries


def _routing_threads(count: int) -> tuple[list[RoutingThread], dict[str, Entry]]:
    threads = []
    entries = {}
    for index in range(count):
        thread_id = "thread-z-priority" if index == 0 else f"thread-{index:02d}"
        entry_id = f"evidence-{index:02d}"
        entries[entry_id] = _entry(
            entry_id,
            "finding",
            f"Ranked mechanism evidence {index} changes the active project decision.",
            f"author-{index:02d}",
        )
        threads.append(RoutingThread(
            thread_id=thread_id,
            named_question=f"Does ranked mechanism {index} change the project decision?",
            entry_ids=(entry_id,),
        ))
    return threads, entries


def _entry(entry_id: str, entry_type: str, content: str, user_id: str) -> Entry:
    return Entry(
        entry_type=entry_type,
        content=content,
        source_user=user_id,
        derived_from=[],
        entry_id=entry_id,
        timestamp="2026-01-01T00:00:00+00:00",
        metadata={},
    )


def _context(
    user_id: str,
    target: str,
    *,
    prepared: tuple[str, ...] = (),
    aware: tuple[str, ...] = (),
) -> RecipientContext:
    return RecipientContext(
        user_id=user_id,
        role="researcher",
        active_targets=(target,),
        aware_entry_ids=aware,
        prepared_material_versions=prepared,
        stable_profile={"role": "researcher"},
        notes=(),
    )


def _enqueue(user_id: str, thread: RoutingThread) -> dict:
    return {
        "thread_id": thread.thread_id,
        "recipient_user_id": user_id,
        "action": "enqueue",
        "utility": 0.91,
        "target_advanced": "Resolve membrane damage.",
        "reason": "The peer lipid result discriminates the active mechanism.",
        "message": "Lummy's lipid result may explain your membrane-damage proteome. Compare the oxidized-lipid and stress signatures next.",
        "evidence_entry_ids": list(thread.entry_ids),
        "alternative_thread_ids": [],
        "alternative_summary": "",
    }


def _abstain(user_id: str) -> dict:
    return {
        "thread_id": "",
        "recipient_user_id": user_id,
        "action": "abstain",
        "utility": 0.1,
        "target_advanced": "",
        "reason": "The connection does not advance this user's current target.",
        "message": "",
        "evidence_entry_ids": [],
        "alternative_thread_ids": [],
        "alternative_summary": "",
    }
