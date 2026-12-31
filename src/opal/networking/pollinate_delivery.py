"""Select recipients and compose prepared inbox messages for Pollinate threads.

Deterministic gates first remove unsafe, already-prepared, and self-contained
options. One structured model call then chooses at most one highlight per user
plus compact alternatives. ``select_recipient_messages`` is the semantic entry
point; callers own persistence and the Pollinate call budget.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from typing import Any, Callable

from opal.knowledge.knowledge_store import current_plan, revised_text

logger = logging.getLogger(__name__)


MINIMUM_DELIVERY_UTILITY = 0.65
MAX_ROUTING_USERS = 32
MAX_MESSAGE_CHARS = 1600
MAX_ROUTING_EVIDENCE_PER_THREAD = 12
MAX_ALTERNATIVE_THREADS = 2
MAX_ALTERNATIVE_SUMMARY_CHARS = 240


_ROUTING_SCHEMA = {
    "type": "object",
    "required": ["decisions"],
    "properties": {
        "decisions": {
            "type": "array",
            "items": {
                "type": "object",
                "required": [
                    "recipient_user_id",
                    "action",
                    "thread_id",
                    "utility",
                    "target_advanced",
                    "reason",
                    "message",
                    "evidence_entry_ids",
                    "alternative_thread_ids",
                    "alternative_summary",
                ],
                "properties": {
                    "thread_id": {"type": "string"},
                    "recipient_user_id": {"type": "string"},
                    "action": {"enum": ["enqueue", "abstain"]},
                    "utility": {"type": "number"},
                    "target_advanced": {"type": "string"},
                    "reason": {"type": "string"},
                    "message": {"type": "string"},
                    "evidence_entry_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "alternative_thread_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "alternative_summary": {"type": "string"},
                },
            },
        },
    },
}


_ROUTING_PROMPT = """\
You are the recipient and activation-message policy for an asynchronous
scientific collaboration system. Pollinate has already decided that each
thread below is a meaningful scientific connection. Your task is narrower:
decide whether that connection has high marginal utility for each requested
user *now*, then prepare the exact message that can be shown later.

PROJECT OBJECTIVES:
{project_objectives}

CHANGED THREADS:
{threads}

USER CONTEXTS:
{users}

ELIGIBLE THREAD IDS BY USER:
{candidates}

Return exactly one decision for every listed user and no other users. For each
user, choose the single highest-utility thread from that user's eligible IDs or
abstain. Do not emit one decision per thread.

Choose `enqueue` only when the evidence is novel to that user and advances a
specific active target. Shared vocabulary or general scientific interest is
not enough. Prefer `abstain` when uncertain. Contributors may receive a thread
only if peer evidence in it adds new value to their current target.
Treat `active_targets` as authoritative. Role, expertise, authorship, and general
project relevance may help interpret or tailor a message only after an active-target
match; they do not create utility by themselves. Never invent a new target for a
user from their background or from evidence they authored. If the update would be
useful only after the user changed goals, abstain now.
`notes` are the person's own instructions about what to raise with them. Prepare
no message that a note rules out.

For `enqueue`:
- utility must be at least {minimum_utility};
- target_advanced names the user's active question or decision;
- reason explains the marginal benefit;
- message is a self-contained, recipient-specific activation of at most three
  sentences: name the contributing researcher(s), say what the team connected,
  explain why it matters to this user now, and give a useful next question or
  action;
- preserve any uncertainty or qualification that changes the recipient's decision
  in the message itself, including uncertain measurements, missing independent
  validation, and pending review. A caveat present only in the underlying thread
  or the internal reason does not reach the recipient. Shorten other detail to
  keep the material caveat within the message limit;
- evidence_entry_ids contains only evidence from that thread;
- alternative_thread_ids contains at most two other eligible threads with real
  but lower utility for this user;
- alternative_summary is one compact line describing those alternatives, or an
  empty string when there are none.

For `abstain`, use an empty thread_id, message, evidence_entry_ids,
alternative_thread_ids, and alternative_summary, and explain the reason.

Return exactly this JSON shape and use these key names verbatim. Do not use
`user_id` in place of `recipient_user_id` or `decision` in place of `action`:
{{
  "decisions": [
    {{
      "recipient_user_id": "exact requested user id",
      "action": "enqueue or abstain",
      "thread_id": "chosen eligible thread id; empty for abstain",
      "utility": 0.0,
      "target_advanced": "string; empty only for abstain",
      "reason": "string",
      "message": "string; empty only for abstain",
      "evidence_entry_ids": [],
      "alternative_thread_ids": [],
      "alternative_summary": "compact one-line alternatives or empty"
    }}
  ]
}}
"""


@dataclass(frozen=True)
class RecipientContext:
    """Bounded stable and current context for one configured researcher.

    `notes` are the person's own `#note` records, newest first, as KnowledgeStore.person_notes reads them.
    """

    user_id: str
    role: str
    active_targets: tuple[str, ...]
    aware_entry_ids: tuple[str, ...]
    prepared_material_versions: tuple[str, ...]
    stable_profile: dict[str, Any]
    notes: tuple[str, ...]


@dataclass(frozen=True)
class PreparedRecipientMessage:
    """One validated semantic decision ready for durable inbox persistence."""

    thread_id: str
    recipient_user_id: str
    material_version: str
    utility: float
    target_advanced: str
    reason: str
    message: str
    evidence_entry_ids: tuple[str, ...]
    alternative_thread_ids: tuple[str, ...]
    alternative_summary: str


def build_recipient_contexts(
    entries: list[Any],
    user_profiles: dict[str, dict[str, Any]],
    prepared_material_versions: dict[str, set[str]],
    aware_entry_ids: dict[str, set[str]] | None = None,
    *,
    notes: dict[str, tuple[str, ...]],
) -> tuple[RecipientContext, ...]:
    """Build bounded user state from configured profiles and authored knowledge.

    `notes` maps a user ID to that person's notes as KnowledgeStore.person_notes returns them;
    a person the map does not name has none.
    """
    user_ids = sorted(user_profiles)
    _validate_roster_size(len(user_ids))
    contexts = []
    for user_id in user_ids:
        profile = user_profiles[user_id] or {}
        if not isinstance(profile, dict):
            raise ValueError(f"Configured profile for {user_id!r} must be a mapping.")
        authored = [
            entry
            for entry in entries
            if getattr(entry, "source_user", None) == user_id
            and not getattr(entry, "stale", False)
            and getattr(entry, "share_scope", "workspace") != "private"
        ]
        authored.sort(key=lambda entry: getattr(entry, "timestamp", ""), reverse=True)
        authored_ids = {
            str(getattr(entry, "entry_id", ""))
            for entry in authored
            if getattr(entry, "entry_id", None)
        }
        target_entries = [
            entry
            for entry in authored
            if getattr(entry, "entry_type", None)
            in {"open_question", "hypothesis", "task", "recommendation"}
            and not (getattr(entry, 'metadata', {}) or {}).get('resolved_by_session_id')
            and (getattr(entry, 'metadata', {}) or {}).get('status') not in ('completed', 'abandoned', 'resolved')
        ][:8]
        active_targets = tuple(
            target for target in map(_active_target, target_entries) if target
        )
        configured_targets = _configured_targets(profile)
        contexts.append(RecipientContext(
            user_id=user_id,
            role=str(profile.get("role") or "researcher"),
            active_targets=tuple(dict.fromkeys(active_targets + configured_targets)),
            aware_entry_ids=tuple(sorted(
                authored_ids | (aware_entry_ids or {}).get(user_id, set())
            )),
            prepared_material_versions=tuple(sorted(
                prepared_material_versions.get(user_id, set())
            )),
            stable_profile=_bounded_profile(profile),
            notes=tuple(notes.get(user_id, ())),
        ))
    return tuple(contexts)


def select_recipient_messages(
    *,
    threads: list[Any],
    entries_by_id: dict[str, Any],
    recipient_contexts: tuple[RecipientContext, ...],
    project_objectives: list[str],
    complete: Callable[[str, dict], dict],
) -> tuple[PreparedRecipientMessage, ...]:
    """Gate changed threads, choose at most one highlight per user, and validate it."""
    _validate_roster_size(len(recipient_contexts))
    routed_threads = _eligible_threads(threads, entries_by_id)
    _warn_of_threads_held_for_review(threads, entries_by_id)
    context_by_user = {context.user_id: context for context in recipient_contexts}
    candidates_by_user = _eligible_candidates(
        routed_threads, entries_by_id, context_by_user,
    )
    if not candidates_by_user:
        return ()

    prompt = _ROUTING_PROMPT.format(
        project_objectives=json.dumps(project_objectives[:12], indent=2),
        threads=json.dumps(
            [_thread_payload(thread, entries_by_id) for thread in routed_threads],
            indent=2,
        ),
        users=json.dumps(
            [
                _context_payload(context_by_user[user_id])
                for user_id in candidates_by_user
            ],
            indent=2,
        ),
        candidates=json.dumps(candidates_by_user, indent=2, sort_keys=True),
        minimum_utility=MINIMUM_DELIVERY_UTILITY,
    )
    response = complete(prompt, _ROUTING_SCHEMA)
    return _validated_messages(
        response=response,
        candidates_by_user=candidates_by_user,
        threads={thread.thread_id: thread for thread in routed_threads},
    )


def material_version_for_thread(thread: Any) -> str:
    """Hash the user-visible question and evidence identity into a stable version."""
    accepted_version = getattr(thread, "material_version", None)
    if accepted_version:
        return f"{thread.thread_id}:{accepted_version}"
    payload = json.dumps({
        "thread_id": thread.thread_id,
        "named_question": thread.named_question,
        "entry_ids": sorted(thread.entry_ids),
    }, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]
    return f"{thread.thread_id}:{digest}"


def _eligible_threads(threads: list[Any], entries_by_id: dict[str, Any]) -> list[Any]:
    eligible = []
    for thread in threads:
        if not thread.named_question:
            continue
        evidence = [entries_by_id.get(entry_id) for entry_id in thread.entry_ids]
        if not evidence or any(entry is None for entry in evidence):
            continue
        if any(_unsafe_evidence(entry) for entry in evidence):
            continue
        eligible.append(thread)
    return eligible


def _warn_of_threads_held_for_review(threads: list[Any], entries_by_id: dict[str, Any]) -> None:
    """Make the review gate's silence visible: count the named threads whose evidence is all present but unsafe."""
    held = 0
    for thread in threads:
        evidence = [entries_by_id.get(entry_id) for entry_id in thread.entry_ids]
        if thread.named_question and evidence and None not in evidence and any(map(_unsafe_evidence, evidence)):
            held += 1
    if held:
        logger.warning("Routing held back %d updated thread(s) whose evidence is unreviewed or not shareable.", held)


def _unsafe_evidence(entry: Any) -> bool:
    metadata = getattr(entry, "metadata", {}) or {}
    return (
        getattr(entry, "share_scope", "workspace") == "private"
        or bool(getattr(entry, "stale", False))
        or bool(metadata.get("pending_review"))
        or bool(metadata.get("revoked"))
    )


def _validate_roster_size(user_count: int) -> None:
    if user_count > MAX_ROUTING_USERS:
        raise ValueError(
            f"Recipient routing received {user_count} users; "
            f"the approved maximum is {MAX_ROUTING_USERS}."
        )


def _eligible_candidates(
    threads: list[Any],
    entries_by_id: dict[str, Any],
    contexts: dict[str, RecipientContext],
) -> dict[str, list[str]]:
    candidates: dict[str, list[str]] = {}
    for user_id, context in contexts.items():
        for thread in threads:
            authors = {
                entries_by_id[entry_id].source_user
                for entry_id in thread.entry_ids
            }
            if authors == {user_id}:
                continue
            if set(thread.entry_ids) <= set(context.aware_entry_ids):
                continue
            if material_version_for_thread(thread) in context.prepared_material_versions:
                continue
            candidates.setdefault(user_id, []).append(thread.thread_id)
    return candidates


def _thread_payload(thread: Any, entries_by_id: dict[str, Any]) -> dict[str, Any]:
    evidence_ids = list(thread.entry_ids[-MAX_ROUTING_EVIDENCE_PER_THREAD:])
    return {
        "thread_id": thread.thread_id,
        "named_question": thread.named_question,
        "material_version": material_version_for_thread(thread),
        "evidence": [
            {
                "entry_id": entry_id,
                "author": entries_by_id[entry_id].source_user,
                "entry_type": entries_by_id[entry_id].entry_type,
                "content": _bounded_text(_current_wording(entries_by_id[entry_id]), 500),
            }
            for entry_id in evidence_ids
        ],
        "contributing_users": sorted({
            entries_by_id[entry_id].source_user
            for entry_id in thread.entry_ids
        }),
    }


def _context_payload(context: RecipientContext) -> dict[str, Any]:
    return {
        "user_id": context.user_id,
        "role": context.role,
        "active_targets": list(context.active_targets),
        "notes": list(context.notes),
        "aware_entry_ids": list(context.aware_entry_ids),
        "stable_profile": context.stable_profile,
    }


def _validated_messages(
    *,
    response: dict,
    candidates_by_user: dict[str, list[str]],
    threads: dict[str, Any],
) -> tuple[PreparedRecipientMessage, ...]:
    raw_decisions = response.get("decisions", [])
    seen_users = set()
    messages = []
    for decision in raw_decisions:
        user_id = decision["recipient_user_id"]
        if user_id not in candidates_by_user:
            raise ValueError(f"Recipient policy returned unrequested user {user_id!r}.")
        if user_id in seen_users:
            raise ValueError(f"Recipient policy returned duplicate user {user_id!r}.")
        seen_users.add(user_id)
        if decision["action"] == "abstain":
            _validate_abstention(decision)
            continue
        thread_id = decision["thread_id"]
        if thread_id not in candidates_by_user[user_id]:
            raise ValueError(
                f"Recipient policy chose ineligible thread {thread_id!r} for {user_id!r}."
            )
        messages.append(_validated_enqueue(
            decision,
            threads[thread_id],
            set(candidates_by_user[user_id]),
        ))

    missing_users = sorted(set(candidates_by_user) - seen_users)
    if missing_users:
        raise ValueError(f"Recipient policy omitted requested users: {missing_users}.")
    return tuple(messages)


def _validated_enqueue(
    decision: dict,
    thread: Any,
    eligible_thread_ids: set[str],
) -> PreparedRecipientMessage:
    if isinstance(decision["utility"], bool):
        raise ValueError("Enqueued decision utility must be numeric, not boolean.")
    utility = float(decision["utility"])
    if not MINIMUM_DELIVERY_UTILITY <= utility <= 1.0:
        raise ValueError(
            f"Enqueued decision utility must be in "
            f"[{MINIMUM_DELIVERY_UTILITY}, 1.0], got {utility}."
        )
    message = decision["message"].strip()
    if not message or len(message) > MAX_MESSAGE_CHARS:
        raise ValueError("Enqueued decision requires a bounded non-empty message.")
    target = decision["target_advanced"].strip()
    reason = decision["reason"].strip()
    if not target or not reason:
        raise ValueError("Enqueued decision requires target_advanced and reason.")
    evidence_ids = tuple(dict.fromkeys(decision["evidence_entry_ids"]))
    if not evidence_ids or not set(evidence_ids) <= set(thread.entry_ids):
        raise ValueError("Enqueued decision cites evidence outside its thread.")
    alternatives = tuple(dict.fromkeys(decision["alternative_thread_ids"]))
    allowed_alternatives = eligible_thread_ids - {thread.thread_id}
    if len(alternatives) > MAX_ALTERNATIVE_THREADS or not set(alternatives) <= allowed_alternatives:
        raise ValueError("Enqueued decision contains invalid alternative threads.")
    alternative_summary = decision["alternative_summary"].strip()
    if alternatives and not alternative_summary:
        raise ValueError("Alternative threads require a compact summary.")
    if not alternatives and alternative_summary:
        raise ValueError("Alternative summary requires alternative threads.")
    if len(alternative_summary) > MAX_ALTERNATIVE_SUMMARY_CHARS:
        raise ValueError("Alternative summary exceeds its bounded length.")
    return PreparedRecipientMessage(
        thread_id=thread.thread_id,
        recipient_user_id=decision["recipient_user_id"],
        material_version=material_version_for_thread(thread),
        utility=utility,
        target_advanced=target,
        reason=reason,
        message=message,
        evidence_entry_ids=evidence_ids,
        alternative_thread_ids=alternatives,
        alternative_summary=alternative_summary,
    )


def _validate_abstention(decision: dict) -> None:
    if isinstance(decision["utility"], bool):
        raise ValueError("Abstention utility must be numeric, not boolean.")
    utility = float(decision["utility"])
    if not 0.0 <= utility <= 1.0:
        raise ValueError(f"Abstention utility must be in [0.0, 1.0], got {utility}.")
    if not decision["reason"].strip():
        raise ValueError("Abstention requires a non-empty reason.")
    if (
        decision["thread_id"].strip()
        or decision["target_advanced"].strip()
        or decision["message"].strip()
        or decision["evidence_entry_ids"]
        or decision["alternative_thread_ids"]
        or decision["alternative_summary"].strip()
    ):
        raise ValueError("Abstention cannot contain a message or evidence payload.")


def _configured_targets(profile: dict[str, Any]) -> tuple[str, ...]:
    values = []
    for key in (
        "current_goals", "goals", "owns_objectives",
    ):
        raw = profile.get(key)
        if isinstance(raw, str) and raw.strip():
            values.append(_bounded_text(raw, 300))
        elif isinstance(raw, list):
            values.extend(
                _bounded_text(str(value), 300)
                for value in raw[:8]
                if str(value).strip()
            )
    return tuple(dict.fromkeys(values))


def _bounded_profile(profile: dict[str, Any]) -> dict[str, Any]:
    allowed = {}
    for key in (
        "role", "current_goals", "goals", "interests", "expertise",
        "research_background", "datasets", "owns_objectives",
    ):
        value = profile.get(key)
        if isinstance(value, str):
            allowed[key] = _bounded_text(value, 500)
        elif isinstance(value, list):
            allowed[key] = [
                _bounded_text(str(item), 200)
                for item in value[:12]
            ]
    return allowed


def _active_target(entry: Any) -> str:
    """An author's current wording and plan, so routing matches what they work on now.

    Returns "" for a record with no wording, which the caller drops.
    """
    entry_type = getattr(entry, "entry_type", "")
    metadata = getattr(entry, "metadata", None) or {}
    text = _current_wording(entry)
    if not text.strip():
        return ""
    target = _bounded_text(text, 400)
    plan = current_plan(entry_type, metadata)
    if plan:
        target += f" Plan: {_bounded_text(plan, 200)}"
    return target


def _current_wording(entry: Any) -> str:
    """A thread member's text in its author's latest wording: a merge's revision, else its content."""
    metadata = getattr(entry, "metadata", None) or {}
    return revised_text(getattr(entry, "entry_type", ""), metadata) or getattr(entry, "content", "")


def _bounded_text(value: str, limit: int) -> str:
    return " ".join(str(value).split())[:limit]
