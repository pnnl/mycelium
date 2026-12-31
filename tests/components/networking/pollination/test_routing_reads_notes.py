"""Test contract: delivery's recipient selection shows each person's own #note records in their own user context of the routing prompt, and in no one else's, and withholds a note whose source was revoked.

How: publish one Pollinate thread from a peer's finding into a real Knowledge Store, write notes as the tag_entry tool writes them, run delivery's recipient selection up to its model call and read the user contexts out of the prompt it would send.
Out of scope: whether the model honors a note, which only a real-model case can show.
"""

from __future__ import annotations

import json

import pytest

from opal.knowledge.knowledge_store import MAX_NOTES
from opal.networking.inbox import InboxStore
from opal.networking.pollinate_batch import ProjectObjective
from opal.networking.pollinate_delivery_work import _select_recipient_messages
from tests.components.knowledge.context_graph_evolution.mycelium_model_support import make_workspace, publish_thread_result

pytestmark = pytest.mark.gate

ROSTER = {
    "alice": {"current_goals": ["Explain the yield gap."]},
    "carol": {"current_goals": ["Explain the yield gap."]},
    "dave": {"current_goals": ["Explain the yield gap."]},
}


class _PromptCaptured(Exception):
    pass


def test_a_persons_notes_appear_in_their_own_routing_context_and_no_other(tmp_path):
    """Bob's finding makes one thread, and Alice, Carol and Dave are each a candidate for it. Alice writes
    two notes and Carol one, and Dave writes none. The prompt's user context for Alice lists her two
    notes, newest first, Carol's lists only hers, and Dave's lists none. Each person has one context and
    each note's text occurs once in the whole prompt, so no note reaches the model anywhere but in its
    author's context."""
    root, store = make_workspace(tmp_path)
    finding = store.write_entry("finding", "Acetate overflow explains the yield gap.", "bob")
    result = publish_thread_result(store, root, evidence_ids=[finding], question="Why does yield drop?", key="yield")
    _note(store, "alice", "Do not raise the assay with me until October.")
    _note(store, "carol", "I am away until the 20th.")
    _note(store, "alice", "Tell me only about flux results.")

    prompt = _routing_prompt(store, root, result)
    contexts = _user_contexts(prompt)
    notes = {user["user_id"]: user["notes"] for user in contexts}

    assert sorted(user["user_id"] for user in contexts) == ["alice", "carol", "dave"]
    assert prompt.count("Do not raise the assay with me until October.") == 1
    assert prompt.count("I am away until the 20th.") == 1
    assert prompt.count("Tell me only about flux results.") == 1
    assert notes == {
        "alice": ["Tell me only about flux results.", "Do not raise the assay with me until October."],
        "carol": ["I am away until the 20th."],
        "dave": [],
    }


def test_notes_from_a_revoked_source_are_absent_and_do_not_displace_a_readable_note(tmp_path):
    """Alice writes one note derived from a live finding, then as many newer notes as a person's context can hold,
    all derived from a finding that is later revoked. The whole prompt contains none of the newer notes' text, and her context lists the
    older note, which the newer ones would have pushed out had they counted toward the limit."""
    root, store = make_workspace(tmp_path)
    finding = store.write_entry("finding", "Acetate overflow explains the yield gap.", "bob")
    result = publish_thread_result(store, root, evidence_ids=[finding], question="Why does yield drop?", key="yield")
    _note(store, "alice", "Tell me only about flux results.", derived_from=[finding])
    revoked = store.write_entry("finding", "Strain 7 overproduces citrate.", "bob")
    for number in range(MAX_NOTES):
        _note(store, "alice", f"Withdrawn citrate note {number}.", derived_from=[revoked])
    store.update_entry_metadata_fields(revoked, {"revoked": True})

    prompt = _routing_prompt(store, root, result)
    notes = {user["user_id"]: user["notes"] for user in _user_contexts(prompt)}

    assert "Withdrawn citrate note" not in prompt
    assert notes == {"alice": ["Tell me only about flux results."], "carol": [], "dave": []}


def test_a_person_with_more_notes_than_the_limit_shows_only_the_newest(tmp_path):
    """Alice has one readable note more than a person's context may hold. Her context lists the newest ones, newest first,
    and leaves out the oldest."""
    root, store = make_workspace(tmp_path)
    finding = store.write_entry("finding", "Acetate overflow explains the yield gap.", "bob")
    result = publish_thread_result(store, root, evidence_ids=[finding], question="Why does yield drop?", key="yield")
    written = [f"Note {number}." for number in range(MAX_NOTES + 1)]
    for text in written:
        _note(store, "alice", text)

    contexts = _user_contexts(_routing_prompt(store, root, result))
    [alice] = [user for user in contexts if user["user_id"] == "alice"]

    assert alice["notes"] == written[:0:-1]


def _note(store, author: str, text: str, derived_from=None) -> str:
    """A #note record as the tag_entry tool writes it for its author."""
    return store.write_entry("observation", text, author, derived_from=derived_from,
                             metadata={"tag": "note", "capture": "explicit"})


def _routing_prompt(store, root, result) -> str:
    """Run delivery's recipient selection for the result up to its model call and return the prompt it would send."""
    def capture(prompt, schema, stage):
        raise _PromptCaptured(prompt)

    with pytest.raises(_PromptCaptured) as captured:
        _select_recipient_messages(
            store=store, updates=result.material_updates, thread_states=result.thread_states,
            objectives=(ProjectObjective("yield", "Explain yield."),), recipient_profiles=ROSTER,
            inbox_store=InboxStore(root, root / "sessions"), complete=capture,
        )
    return str(captured.value)


def _user_contexts(prompt: str) -> list[dict]:
    """The JSON list the prompt shows under USER CONTEXTS."""
    section = prompt.split("USER CONTEXTS:\n", 1)[1].split("\n\nELIGIBLE THREAD IDS BY USER:", 1)[0]
    return json.loads(section)
