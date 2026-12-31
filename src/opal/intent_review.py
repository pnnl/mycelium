"""Own bounded intent review and durable publication for recorded conversation intervals.

One model call extracts statements, refinements, and optional background work from
supplied transcript and source evidence. The session journal retains the proposed
payload before publication; stable operation identities make retries complete the
same outputs once. Validation checks structure and allowed source references;
real-model regressions measure semantic extraction. When the caller passes the
project's direction, the review is shown it and each queued task may name the
listed thread or objective it advances; without one the prompt is unchanged.
Every review is shown the workspace's team members, and a queued task may name
the listed colleague its result is for; the task is then owned by that person
and remembers the speaker as who asked. Every review also says whether the
person told it to start no work they did not ask for, and then queues no
inferred task.

Start with review_user_intent for extraction or apply_review_result for prepared
payloads. Explicit capture and automatically inferred candidates retain different
review qualifications."""

from __future__ import annotations

import json
import hashlib
import logging
from dataclasses import asdict, dataclass, field
from typing import Any

from opal.core_utils import llm_call
from opal.networking.session_direction import direction_json
from opal.knowledge.reference_enrichment import enrich_reference_metadata

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------

@dataclass
class IntentReviewResult:
    new_statement_ids: list[str] = field(default_factory=list)
    resolved_statement_ids: list[str] = field(default_factory=list)
    merged_into_ids: list[str] = field(default_factory=list)
    implicit_intent_ids: list[str] = field(default_factory=list)
    task_scope_ids: list[str] = field(default_factory=list)
    cross_user_link_ids: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """\
You are a session analyst for a workspace-scoped collaborative assistant. You analyze a session transcript between
a user and the assistant, plus a list of the user's prior open
Statements (ideas or questions that have not been resolved yet), and
produce a structured review.

## Tag vocabulary for explicit user hashtags

These five are the entire supported set. No other tag value is accepted on
new_statements — emitting an unsupported tag will fail validation.

- "idea"       — a claim, mechanism, or proposed approach worth testing.
- "question"   — an unmet need or open problem.
- "result"     — a key finding or resolved problem.
- "note"       — an observation or context note worth preserving.
- "share"      — a recommendation or connection intended for the team.

## What to produce

Return ONE JSON object (no markdown fences) with SIX arrays and one boolean:

{
  "new_statements": [
    /* idea:     */ {"tag": "idea",     "statement": "<text>", "tests": "<text or empty>"},
    /* result:   */ {"tag": "result",   "statement": "<text>", "driver": "<driving question>", "computation": ["<ref1>", ...]},
    /* question: */ {"tag": "question", "need":      "<text>", "success": "<data-driven success criterion>"},
    /* note:     */ {"tag": "note",     "statement": "<text>", "context": "<optional context>"},
    /* share:    */ {"tag": "share",    "statement": "<text>", "reason": "<why this should be shared>"}
  ],
  "resolutions": [
    {"resolved_entry_id": "<id from prior_open_statements>",
     "by_text": "<short snippet from the transcript that addresses it>",
     "kind":    "answered|superseded|abandoned"}
  ],
  "merges": [
    {"into_entry_id": "<id from prior_open_statements>",
     "set_metadata": {"<field>": "<value>", ...}}
  ],
  "implicit_intents": [
    {"description":    "<independently useful statement retaining qualifications and applicability>",
     "entry_type":     "open_question|hypothesis|finding|recommendation",
     "derived_from":   ["<entry_id>", ...],
     "source_excerpt": "<short quote (<=240 chars) from the originating user or assistant turn so the candidate is auditable>"}
  ],
  "task_scopes": [
    {"description":    "<what to investigate>",
     "benefit":        "<why this matters for the user>",
     "required_data":  ["<dataset, entry, or file reference the work depends on>", ...],
     "estimated_cost": "light|moderate|heavy",
     "source":         "explicit|inferred",
     "for_user":       "<the ID, exactly as listed under Team members, of a team member, only when the speaker says the result is for that person and not for themselves; otherwise null>"}
  ],
  "cross_user_links": [
    {"description":  "<one-sentence text of the cross-user contradiction, synthesis, causal link, or actionable recommendation>",
     "kind":         "contradiction|cross_user_synthesis|causal_link|cross_source_recommendation",
     "entry_type":   "hypothesis|open_question|recommendation",
     "derived_from": ["<entry_id from one user>", "<entry_id from another user>", ...]}
  ],
  "no_new_work": <true when the person said, in this session, not to start, queue or run work they did not ask for; otherwise false>
}

## Rules

- new_statements: ONLY include turns where the user explicitly typed one of
  the supported hashtags (#idea, #question, #result, #note, #share). Do
  not invent explicit statements the user did not tag, and do not accept
  any tag outside this five-item set.
  - For a refinement of an existing prior Statement, do NOT create a new
    entry — emit a `merges` item instead.
  - Per-tag fields:
    - idea: `statement` (the claim), `tests` (how to test it; "" if not
      articulated).
    - question: `need` (what's needed), `success` (data-driven success
      criterion).
    - result: `statement` (the finding), `driver` (the question/problem this
      addresses), `computation` (list of refs — tool_call IDs, observation
      entry_ids, or short turn descriptors).
    - note: `statement` (the observation/context), `context` (optional).
    - share: `statement` (the recommendation/connection), `reason` (why it
      should be shared).

- resolutions: ONLY against entries listed in prior_open_statements. Do not
  fabricate IDs.
  - "answered"   — the prior statement was directly addressed/answered.
  - "superseded" — the prior statement was replaced by a stronger / refined one.
  - "abandoned"  — the prior statement was explicitly dropped or made obsolete.

- merges: a new turn that REFINES (not supersedes) an existing prior open
  Statement. Use this when the user adds detail without contradicting or
  closing the prior. `set_metadata` keys must be valid for that tag (e.g.
  `tests` for an idea, `success` for a question).
  `set_metadata` must record the new refinement, not repeat an empty or
  unchanged prior value. For an idea, set `statement` when the wording or
  mechanism is refined, and set `tests` when the user adds a concrete test
  plan.

- implicit_intents: substantive untagged work in any domain that the user
  articulated or that the assistant produced in response to the user.
  These ARE persisted as inferred candidate Statements (marked
  pending_review=True so the greeter / retrieval layer can flag them
  as machine-inferred rather than user-tagged). Preserve qualifications, negation,
  applicability, and uncertainty even when this requires several sentences.
  Pick the `entry_type` from the content's nature:
  - "open_question" — an unmet need or operationalizable problem.
  - "hypothesis"    — a causal/mechanistic scientific claim the user or
                       assistant articulated but did not hashtag.
  - "finding"       — a concrete result or completed check reported by the user,
                       or a factual conclusion drawn from the assistant's tool work.
                       Retain user-reported results as reported, not independently
                       verified, and preserve their limitations. A completed result
                       does not require a hashtag or a request to save it.
  - "recommendation" — a concrete experiment, comparison, or next-step
                       proposal grounded in the transcript.
                       If it tests a causal claim, name the phenotype or
                       readout the test is meant to change or explain.
  - `derived_from` lists the entry_ids of prior store entries (from this
    user, the other user, or system) that informed the intent. References
    must be exact entry_ids drawn from the "Referenced store entries"
    section below or from prior_open_statements. Empty list when no prior
    entry was clearly leaned on.
  - `source_excerpt` is a short quote (<=240 chars) from the originating
    user or assistant turn so a human reviewer can audit the
    classification later. Empty string is allowed when no single turn
    is the clear source, but prefer to include a quote when one exists.
  - DO NOT promote: ungrounded chit-chat ("ok", "thanks"), logistics
    ("I'll be back in 10", "let me check tomorrow"), social filler
    ("sounds good", "interesting"), vague gestures with no concrete
    claim ("we should look into this more"), or restatements of
    information the agent itself just produced. The threshold for
    promotion is "a collaborator reading this later would treat it as a
    real claim, question, finding, or recommendation."
  - Skip if nothing implicit emerged.
  - "No follow-up requested" limits task creation, not retention of a concrete
    completed result. An untested boundary alone does not authorize new work.

- task_scopes: executable follow-ups for grounded #idea / #question
  Statements OR for grounded implicit_intents. Only emit when the work is
  concretely actionable from data the project has access to.
  - An explicit request to investigate is actionable even when the first step
    must locate the relevant workspace data or report a missing prerequisite.
    Preserve its stated scope and timing. For "after I leave", a quiet period
    is not permission to start; a later actual sign-off satisfies that condition.
    Before the condition is satisfied, retain the request as an open_question
    and leave task_scopes empty. Do not reinterpret ordinary completed checks
    as requests for more investigation.
    A new or revised grounded #idea remains a hypothesis to test: evidence
    against the old explanation does not establish its proposed replacement.
  - **Emit AT MOST ONE task_scope for the entire session.** Pick the single
    most concrete, highest-leverage follow-up. Do NOT emit multiple scopes
    for the same Statement (e.g. one to test it and another to dig deeper);
    fold both intents into one scope. If the session has no grounded
    actionable follow-up, return an empty array.
  - "source" = "explicit" if the scope addresses a user-tagged Statement.
  - "source" = "inferred" if it addresses an implicit intent.
  - "required_data" is a list (empty when no data is needed) of dataset, entry, file, or
    other project-data references named or clearly implied by the transcript.
  - "estimated_cost" reflects rough compute weight.

- cross_user_links: emit ONE item per cross-user contradiction, synthesis,
  causal link, or actionable recommendation the assistant explicitly drew
  during this session between entries that belong to DIFFERENT non-system
  researchers. This is the only category that crosses the source_user
  boundary, and the resulting entry is always written with
  source_user="system". `derived_from` MUST list entry_ids from at least
  two distinct non-system researchers (e.g. one from "jeff" and one from
  "lummy"); system seeds (datasets, condition metadata, prior system
  findings) may appear additionally but do NOT satisfy the bridge by
  themselves. Pull entry_ids from the "Referenced store entries" section
  below — each line there has the entry_id, source_user, and entry_type.
  Use `kind`:
  - "contradiction"               — two entries' claims conflict on mechanism.
  - "cross_user_synthesis"        — two entries combine into a new finding.
  - "causal_link"                 — one entry's observation explains another's
                                     variance / drift / outlier.
  - "cross_source_recommendation" — the assistant proposed a concrete
                                     experiment, comparison, or next-step
                                     grounded in entries from two or more
                                     users. Use this when the cross-user
                                     content is an actionable recommendation,
                                     not a claim or question.
  Pick `entry_type`:
  - "hypothesis" or "open_question" when kind is contradiction /
    cross_user_synthesis / causal_link (a testable claim or a raised
    question, respectively).
  - "recommendation" when kind is "cross_source_recommendation" (an
    actionable next step the team can execute).
  Skip if the assistant did not draw such a link during this session.

- Cross-author boundaries: new_statements, resolutions, merges, and
  implicit_intents all stay within the session user's lane — they belong
  to the researcher whose session this is. cross_user_links is the one
  exception and is always system-authored.

- If no items in a category, return an empty array. Never omit the keys.
"""


# Rendered only with a direction, so a review shown none gets the prompt it got before.
_DIRECTION_INSTRUCTION = (
    "Direction shows what the project is trying to settle and the work already under way. Prefer follow-up "
    "work that advances a listed open question or gap, and name it in `advances`. Work on something new is "
    "welcome when it continues what the person was doing; set `advances` to null. Do not queue work that In "
    "flight already lists, and honor the person's notes."
)
_ADVANCES_DEFINITION = (
    'Each task_scopes item may also carry "advances": the `thread_id` or objective `id` from Direction that '
    "this work would move forward, or null when it follows the person's own new line of work."
)
# IDs the store and Germinate use for actors that are not people; a result is never for one of them.
_NON_PERSON_IDS = ("system", "agent")


def _review_team(project_config: Any) -> tuple[str, ...]:
    """The people a review may name in `for_user`: the user IDs of the project's roster, sorted, without `system`
    or `agent`. The roster is the one routing and Germinate read, `pollinate_user_profiles`, read again for every
    review as the direction is, so a change to project.yaml takes effect at the next review; without a config it
    is empty."""
    if project_config is None:
        return ()
    return tuple(user_id for user_id in sorted(project_config.reload().pollinate_user_profiles)
                 if user_id not in _NON_PERSON_IDS)


def _build_user_prompt(
    transcript: list[dict],
    prior_open_statements: list[dict],
    referenced_entries: list[dict] | None = None,
    direction: dict | None = None,
    team: tuple[str, ...] = (),
    speaker: str | None = None,
) -> str:
    transcript_text = "\n".join(
        f"[{t['role']}] {t['content']}" for t in transcript
    )
    if prior_open_statements:
        prior_text = "\n".join(_render_prior_statement(s) for s in prior_open_statements)
    else:
        prior_text = "(none)"
    if referenced_entries:
        referenced_text = "\n".join(_render_referenced_entry(e) for e in referenced_entries)
    else:
        referenced_text = "(none)"
    if team:
        team_text = "\n".join(f"- {member} (the speaker)" if member == speaker else f"- {member}" for member in team)
    else:
        team_text = "(none)"
    if direction is not None:
        direction_text = (f"## Direction\n{_DIRECTION_INSTRUCTION}\n{_ADVANCES_DEFINITION}\n\n"
                          f"{direction_json(direction)}\n\n")
    else:
        direction_text = ""
    return (
        f"## Session transcript\n{transcript_text}\n\n"
        f"## Prior open statements\n{prior_text}\n\n"
        f"## Referenced store entries\n{referenced_text}\n\n"
        f"## Team members\n{team_text}\n\n"
        f"{direction_text}"
        f"Produce the JSON review now."
    )


def _render_referenced_entry(entry: dict) -> str:
    """A referenced record's line; qualified=True appears only on a record later evidence challenges or refines."""
    qualified = ", qualified=True" if entry.get("qualified") else ""
    return (f"- {entry['entry_id']} (source_user={entry['source_user']}, "
            f"type={entry['entry_type']}, capture={entry.get('capture', 'unknown')}, "
            f"pending_review={entry.get('pending_review', False)}{qualified}): {entry['content_head']}")


def _render_prior_statement(statement: dict) -> str:
    line = f"- {statement['entry_id']} ({statement['tag']}): {statement['content']}"
    if statement.get("plan"):
        line += f"\n  Plan: {statement['plan']}"
    return line


# ---------------------------------------------------------------------------
# Apply review to the knowledge store
# ---------------------------------------------------------------------------

# Tag → entry_type is owned by opal.knowledge.tag_taxonomy. Importing the shared
# dict here ties intent_review to the canonical contract; any future
# tag-set change happens in one place.
from opal.knowledge.tag_taxonomy import TAG_ENTRY_TYPE as _TAG_TO_ENTRY_TYPE  # noqa: E402

_REQUIRED_KEYS = (
    "new_statements", "resolutions", "merges", "implicit_intents",
    "task_scopes", "cross_user_links",
)

_RESOLUTION_KINDS = ("answered", "superseded", "abandoned")
_TASK_SCOPE_SOURCES = ("explicit", "inferred")
_TASK_SCOPE_COSTS = ("light", "moderate", "heavy")
# Keyed by canonical bare-tag values matching CANONICAL_USER_TAGS.
_MERGE_METADATA_KEYS_BY_TAG = {
    "idea":     {"statement", "tests"},
    "question": {"need", "success"},
}
# Entry types the LLM may choose for an implicit_intent. open_question stays
# the default so a missing entry_type field keeps prior behavior.
_IMPLICIT_INTENT_ENTRY_TYPES = (
    "open_question", "hypothesis", "finding", "recommendation",
)
_CROSS_USER_LINK_KINDS = (
    "contradiction",
    "cross_user_synthesis",
    "causal_link",
    "cross_source_recommendation",
)
_CROSS_USER_LINK_ENTRY_TYPES = ("hypothesis", "open_question", "recommendation")


def review_user_intent(
    transcript: list[dict],
    prior_open_statements: list[dict],
    user_id: str,
    session_id: str,
    knowledge_store: Any,
    project_config: Any = None,
    schema_dir: str | None = None,
    referenced_entries: list[dict] | None = None,
    journal=None,
    overlap: list[dict] | None = None,
    direction: dict | None = None,
    injection_receipts=(),
    direction_receipts=(),
    decision_context=None,
    guidance_context=None,
    workspace_id=None,
) -> IntentReviewResult:
    """Run the LLM once over a non-empty transcript and persist its review.

    The transcript must be a list of role/content turns, and
    prior_open_statements must use entry_id/tag/content records from this
    user's unresolved hypotheses or issues, with content in its current
    wording and an optional plan. referenced_entries optionally
    carries lightweight records (entry_id, source_user, entry_type,
    content_head, in its current wording) for entries the assistant
    touched during the session — typically harvested from the session
    JSONL's tool_call results — so the
    LLM has the entry_ids it needs to populate derived_from on
    implicit_intents and cross_user_links. direction, when given, is the
    block session_direction.direction builds; the review is shown it, and a task
    scope's `advances` must then be a thread or objective ID it lists, or
    null. Without it any non-null `advances` is rejected. The review is
    shown the team members of project_config, and a task scope's `for_user`
    naming anyone but user_id must be one of them. The journal keeps the direction
    and the team shown, so a replay checks the answer against them; a review
    journaled before reviews returned `no_new_work` replays with it false. Raises
    ValueError for an empty transcript or for malformed LLM output rejected
    by apply_review_result.
    """
    if not transcript:
        raise ValueError(
            f"review_user_intent called with empty transcript for {user_id}/{session_id}"
        )

    prior_open_statements = prior_open_statements[-30:]
    referenced_entries = (referenced_entries or [])[:40]
    allowed = {entry['entry_id'] for entry in prior_open_statements + referenced_entries}
    prior = [{**entry, 'content': entry['content'][:1200]} for entry in prior_open_statements]
    prepared = journal.prepared if journal is not None else None
    if prepared:
        parsed = prepared['parsed']
        # A review prepared before reviews returned no_new_work has no key. It was never asked, and every
        # scope it held was queued, as false queues them.
        parsed = {'no_new_work': False, **parsed}
        prior = prepared['prior']
        allowed = set(prepared['allowed'])
        # A review prepared before reviews were shown a direction or a team has no key, and was shown none.
        direction = prepared.get('direction')
        team = tuple(prepared.get('team_members', ()))
    else:
        team = _review_team(project_config)
        user_prompt = _build_user_prompt(transcript, prior, referenced_entries, direction, team, user_id)
        if overlap:
            user_prompt += '\nEarlier overlap for interpretation only; do not recapture:\n' + json.dumps(overlap)
        user_prompt += ('\nRetain distinct new statements only. Do not duplicate supplied findings or '
                        'existing executable investigations. A recorded open question or deferred note '
                        'does not by itself queue work. required_data may be [] for work requiring no dataset.')
        if guidance_context:
            from opal.distributed.current_guidance import guidance_text
            user_prompt += guidance_text(guidance_context["rows"])
        if decision_context:
            from opal.optimization.session_decisions import decision_prompt
            user_prompt += decision_prompt(decision_context)
        from opal.distributed.release_basis import observe_requests
        from opal.distributed.session_release_basis import session_capture_enabled
        if journal is not None and session_capture_enabled(project_config):
            from opal.distributed.session_release_basis import review_capture
            recorded = (transcript == journal.pending['transcript']
                        and (overlap or []) == journal.pending.get('overlap', []))
            def observe(request):
                review_capture(journal, project_config, knowledge_store, user_id, prior, referenced_entries,
                               direction, request, injections=injection_receipts,
                               direction_receipts=direction_receipts, decision_context=decision_context,
                               guidance_context=guidance_context,
                               expected_prompt=user_prompt if recorded else None,
                               expected_system=_SYSTEM_PROMPT)
        else:
            observe = None
        from opal.distributed.federation_readers import shared_basis
        shared_basis(knowledge_store)
        with observe_requests(observe):
            parsed = llm_call(task_prompt=user_prompt, sys_prompt=_SYSTEM_PROMPT,
                              parse_json=True, reasoning_effort='high', max_output_tokens=16384)
        parsed = _bound_model_source_excerpts(parsed)
        _validate_review_payload(parsed, prior, knowledge_store, direction, team, user_id)
        _validate_review_visibility(parsed, prior, knowledge_store, user_id, allowed)
        if journal is not None:
            journal.append(dict(event='review_prepared', schema_version=1, **shared_basis(knowledge_store),
                                operation_id=journal.pending['operation_id'], parsed=parsed,
                                prior=prior, allowed=sorted(allowed), direction=direction,
                                team_members=list(team), **(dict(decision_context=decision_context) if decision_context else {})))
    from opal.distributed.federation_readers import shared_basis
    basis = shared_basis(knowledge_store)
    if basis.get("federation_input_ids") and (parsed["resolutions"] or parsed["merges"] or decision_context):
        raise PermissionError("A shared edit requires a separate cleared session")
    result = apply_review_result(
        parsed=parsed, prior_open_statements=prior, user_id=user_id,
        session_id=session_id, knowledge_store=knowledge_store,
        project_config=project_config, schema_dir=schema_dir,
        operation_id=journal.pending['operation_id'] if journal is not None else None,
        allowed_reference_ids=allowed, direction=direction, team_members=team,
    )
    if journal is not None:
        saved = asdict(result)
        from opal.distributed.release_basis import configured_destinations
        if any('federation_feed' in rule for rule in configured_destinations(project_config).values()):
            from opal.distributed.statement_release import bind_review_statement
            for entry_id in result.new_statement_ids:
                entry = knowledge_store.get_entry(entry_id)
                if entry.entry_type in ('open_question', 'hypothesis'):
                    bind_review_statement(journal, knowledge_store, user_id, entry_id, source_excerpt=entry.content)
        if journal.prepared.get('decision_context'):
            from opal.optimization.session_decisions import apply_prepared_decision
            decision_id = apply_prepared_decision(knowledge_store, project_config, user_id, workspace_id, journal)
            saved['decision_ids'] = [decision_id] if decision_id else []
        journal.complete(saved)
        if saved.get('decision_ids'):
            from opal.optimization.session_decisions import evaluate_statement_destinations
            evaluate_statement_destinations(knowledge_store, project_config, user_id, decision_id)
    return result


def _bound_model_source_excerpts(parsed):
    # Excerpts are bounded audit previews; keep full scientific descriptions
    # and derivation unchanged. The direct persistence API remains strict.
    if not isinstance(parsed, dict) or not isinstance(parsed.get('implicit_intents'), list):
        return parsed
    intents = []
    for intent in parsed['implicit_intents']:
        if isinstance(intent, dict) and isinstance(intent.get('source_excerpt'), str):
            intent = {**intent, 'source_excerpt': intent['source_excerpt'][:240]}
        intents.append(intent)
    return {**parsed, 'implicit_intents': intents}


class _ReviewPublication:
    def __init__(self, store, operation_id, session_id, known_entries=()):
        self.store = store
        self.operation_id = operation_id
        self.session_id = session_id
        self.next_output = 0
        self.known_entries = known_entries

    def __getattr__(self, name):
        return getattr(self.store, name)

    def write_entry(self, *, source_user, **output):
        output['output_id'] = str(self.next_output)
        self.next_output += 1
        operation = self.operation_id
        for existing in self.known_entries:
            same_content = ' '.join(existing.content.split()) == ' '.join(output['content'].split())
            if (same_content and existing.source_user == source_user
                    and existing.entry_type == output['entry_type']
                    and existing.metadata.get('capture') == 'explicit'):
                return existing.entry_id
        if output['entry_type'] == 'background_task':
            request = json.loads(output['content'])['scope']
            identity = json.dumps([self.session_id, request['consumer'],
                                   ' '.join(request['description'].split()).casefold(),
                                   sorted(request['required_data'])], sort_keys=True)
            operation = 'review-task:' + hashlib.sha256(identity.encode()).hexdigest()
            output['output_id'] = 'task'
            existing = self.store.get_publication(operation, 'task', source_user=source_user)
            if existing is not None:
                return existing.entry_id
            output.setdefault('metadata', {})['inferred_proposal'] = request['source'] == 'inferred'
        refs = output.get('derived_from', [])
        if any(self.store.get_entry(ref).share_scope == 'private' for ref in refs):
            output['share_scope'] = 'private'
        from opal.distributed.federation_readers import shared_basis
        output.setdefault('metadata', {}).update(producer='intent_review', validation_status='generated',
                                                 **shared_basis(self.store))
        return self.store.publish(operation, [output], source_user=source_user)[0]


def apply_review_result(
    parsed: Any,
    prior_open_statements: list[dict],
    user_id: str,
    session_id: str,
    knowledge_store: Any,
    project_config: Any = None,
    schema_dir: str | None = None,
    *,
    operation_id: str | None = None,
    allowed_reference_ids: set[str] | None = None,
    direction: dict | None = None,
    team_members: tuple[str, ...] = (),
) -> IntentReviewResult:
    """Validate the entire review and publish stable interval outputs under one lock.

    The caller journals model payloads before applying them. Legacy callers use
    a stable session operation; incremental callers must identify their interval.
    `direction` is the block the review was shown, None when it was shown none;
    a task scope's `advances` is checked against it and saved on the task.
    `team_members` is the team the review was shown, none by default; a task
    scope's `for_user` naming anyone but user_id must be one of them, and then owns
    the task. Empty or naming user_id, it means user_id, as absent does.
    `parsed` must carry a boolean `no_new_work`; when it is true, no inferred
    task scope is queued, and an explicit one still is.
    """
    operation_id = operation_id or 'review:' + session_id
    with knowledge_store.locked():
        _validate_review_payload(parsed, prior_open_statements, knowledge_store, direction,
                                 team_members, user_id)
        _validate_review_visibility(parsed, prior_open_statements, knowledge_store,
                                    user_id, allowed_reference_ids)
        known = knowledge_store.get_entries(sorted(allowed_reference_ids or [])[:100], viewer=user_id)
        publication = _ReviewPublication(knowledge_store, operation_id, session_id, known)
        return _apply_validated_review(parsed, prior_open_statements, user_id, session_id,
                                       publication, project_config, schema_dir, direction)


def _validate_review_visibility(parsed, prior, store, user_id, supplied):
    for entry in prior:
        if store.get_visible_entry(entry['entry_id'], user_id) is None:
            raise ValueError('Prior review statement is not visible')
    for group in ('implicit_intents', 'cross_user_links'):
        for output in parsed[group]:
            for reference in output.get('derived_from', []):
                if supplied is not None and reference not in supplied:
                    raise ValueError('Review reference was not supplied in eligible context')
                source = store.get_visible_entry(reference, user_id)
                if source is None:
                    raise ValueError('Review reference is not visible')
                if group == 'cross_user_links' and source.share_scope == 'private':
                    raise ValueError('Cross-user synthesis cannot broaden private scope')


def _apply_validated_review(
    parsed: Any,
    prior_open_statements: list[dict],
    user_id: str,
    session_id: str,
    knowledge_store: Any,
    project_config: Any = None,
    schema_dir: str | None = None,
    direction: dict | None = None,
) -> IntentReviewResult:
    result = IntentReviewResult()

    # --- new_statements -------------------------------------------------
    # User-tagged content. capture="explicit" marks the entry as one the
    # user explicitly hashtagged, distinct from inferred candidates the
    # implicit_intents branch persists below. Downstream surfacing
    # treats explicit and inferred entries differently — explicit
    # statements are durable user claims, inferred ones are
    # machine-classified candidates pending review.
    for s in parsed["new_statements"]:
        tag = s.get("tag")
        content, metadata_extra = _statement_content_and_metadata(s)
        metadata = {
            "tag":                tag,
            "session_id":         session_id,
            "from_intent_review": True,
            "capture":            "explicit",
            **metadata_extra,
        }
        metadata = enrich_reference_metadata(
            content=content,
            metadata=metadata,
            project_config=project_config,
            schema_dir=schema_dir,
        )
        eid = knowledge_store.write_entry(
            entry_type=_TAG_TO_ENTRY_TYPE[tag],
            content=content,
            source_user=user_id,
            metadata=metadata,
        )
        result.new_statement_ids.append(eid)

    # --- resolutions ----------------------------------------------------
    for r in parsed["resolutions"]:
        eid = r.get("resolved_entry_id")
        kind = r.get("kind")
        knowledge_store.update_entry_metadata_fields(eid, {
            "resolved_by_session_id": session_id, "resolution_kind": kind,
        })
        result.resolved_statement_ids.append(eid)

    # --- merges ---------------------------------------------------------
    for m in parsed["merges"]:
        eid = m.get("into_entry_id")
        set_meta = m.get("set_metadata")
        knowledge_store.update_entry_metadata_fields(eid, {
            **set_meta, "last_merged_session_id": session_id,
        })
        result.merged_into_ids.append(eid)

    # --- implicit_intents ----------------------------------------------
    # Inferred candidate Statements. source_user is the session owner —
    # the inference is about content this user produced or interacted
    # with. capture="inferred" + pending_review=True together mark these
    # as machine-classified rather than user-tagged, so the greeter and
    # retrieval layers can de-emphasize them until a human acks them
    # (per #53's "candidate/reviewed-statement workflow" framing). The
    # optional source_excerpt preserves a short quote from the
    # originating turn so the inference is auditable later.
    for it in parsed["implicit_intents"]:
        desc = it.get("description")
        entry_type = it.get("entry_type", "open_question")
        derived_from = it.get("derived_from", []) or []
        source_excerpt = it.get("source_excerpt", "") or ""
        metadata: dict = {
            "session_id":         session_id,
            "from_intent_review": True,
            "implicit":           True,
            "capture":            "inferred",
            "pending_review":     True,
        }
        if source_excerpt:
            metadata["source_excerpt"] = source_excerpt
        eid = knowledge_store.write_entry(
            entry_type=entry_type,
            content=desc,
            source_user=user_id,
            derived_from=derived_from,
            metadata=enrich_reference_metadata(
                content=desc,
                metadata=metadata,
                project_config=project_config,
                schema_dir=schema_dir,
            ),
        )
        result.implicit_intent_ids.append(eid)

    # --- task_scopes ---------------------------------------------------
    # Persisted as background_task w/ pending_investigation=true. The
    # Knowledge Store append callback wakes the sole BackgroundWorker consumer.
    # What a scope advances is saved as metadata.thread_id, the key Germinate's
    # In flight reads, or metadata.objective_id. A scope for a colleague is
    # owned by them and remembers the speaker as who asked.
    # When the person said not to start work they did not ask for, no inferred scope is queued; a request
    # the person made still is.
    for ts in parsed["task_scopes"]:
        if parsed["no_new_work"] and ts["source"] == "inferred":
            log.info("Intent review for %s/%s: no_new_work holds back an inferred scope: %s", user_id, session_id,
                     ts["description"][:200])
            continue
        colleague = _named_colleague(ts, user_id)
        scope_payload = {
            "description":    ts["description"],
            "consumer":       colleague or user_id,
            "benefit":        ts["benefit"],
            "required_data":  ts["required_data"],
            "estimated_cost": ts["estimated_cost"],
            "source":         ts["source"],
        }
        if colleague:
            scope_payload["requested_by"] = user_id
        eid = knowledge_store.write_entry(
            entry_type="background_task",
            content=json.dumps({
                "pending_investigation": True,
                "scope": scope_payload,
            }),
            source_user="system",
            metadata={
                "session_id":         session_id,
                "from_intent_review": True,
                **_advances_metadata(ts, direction),
            },
        )
        result.task_scope_ids.append(eid)

    # --- cross_user_links ---------------------------------------------
    # System-authored entries that bridge two users' contributions:
    # contradictions on mechanism, joint syntheses, causal links one
    # user's observation draws through another's, or cross-source
    # recommendations the assistant grounded in entries from multiple
    # users. source_user is "system" by definition; derived_from carries
    # entry_ids from BOTH users. metadata.pending_review=True per the
    # ADR-008 implicit/inferred attribution path — the consumer is not
    # pre-committed here. When the entry is a cross-source recommendation
    # (entry_type="recommendation") we additionally stamp the same
    # metadata shape user-tagged recommendations carry (tag, source,
    # recommendation_type), so downstream surfacing/retrieval treats
    # them uniformly with hashtag-driven recommendation entries.
    for link in parsed["cross_user_links"]:
        desc = link["description"]
        metadata: dict = {
            "session_id":         session_id,
            "from_intent_review": True,
            "cross_user_link":    True,
            "kind":               link["kind"],
            "pending_review":     True,
        }
        if link["entry_type"] == "recommendation":
            metadata["tag"] = "#recommendation"
            metadata["source"] = "intent_review"
            metadata["recommendation_type"] = "cross_source_linkage"
        eid = knowledge_store.write_entry(
            entry_type=link["entry_type"],
            content=desc,
            source_user="system",
            derived_from=link["derived_from"],
            metadata=enrich_reference_metadata(
                content=desc,
                metadata=metadata,
                project_config=project_config,
                schema_dir=schema_dir,
            ),
        )
        result.cross_user_link_ids.append(eid)

    return result


def _validate_review_payload(
    parsed: Any,
    prior_open_statements: list[dict],
    knowledge_store: Any,
    direction: dict | None,
    team: tuple[str, ...],
    speaker: str,
) -> None:
    if not isinstance(parsed, dict):
        raise ValueError(f"apply_review_result: parsed must be dict. Got: {parsed!r}")

    for required_key in _REQUIRED_KEYS:
        if required_key not in parsed:
            raise ValueError(
                f"apply_review_result: parsed missing key {required_key!r}. "
                f"Got: {json.dumps(parsed)[:500]}"
            )
        if not isinstance(parsed[required_key], list):
            raise ValueError(
                f"apply_review_result: parsed key {required_key!r} must be a list. "
                f"Got: {type(parsed[required_key]).__name__}"
            )

    if not isinstance(parsed.get("no_new_work"), bool):
        raise ValueError(
            "apply_review_result: parsed key 'no_new_work' must be present and a boolean. "
            f"Got: {parsed.get('no_new_work', '<missing>')!r}"
        )

    if sum(len(parsed[key]) for key in _REQUIRED_KEYS) > 100 or len(json.dumps(parsed)) > 128000:
        raise ValueError('Review output exceeds publication budget')
    if len(parsed["task_scopes"]) > 1:
        raise ValueError(
            "apply_review_result: parsed may contain at most one task_scope. "
            f"Got: {len(parsed['task_scopes'])}"
        )

    prior_by_id = {s["entry_id"]: s for s in prior_open_statements}
    _validate_new_statements(parsed["new_statements"])
    _validate_resolutions(parsed["resolutions"], prior_by_id)
    _validate_merges(parsed["merges"], prior_by_id)
    _validate_implicit_intents(parsed["implicit_intents"], knowledge_store)
    _validate_task_scopes(parsed["task_scopes"], direction, team, speaker)
    _validate_cross_user_links(parsed["cross_user_links"], knowledge_store)


def _validate_new_statements(statements: list[dict]) -> None:
    for s in statements:
        if not isinstance(s, dict):
            raise ValueError(f"apply_review_result: new_statement must be dict. Entry: {s!r}")
        tag = s.get("tag")
        if tag not in _TAG_TO_ENTRY_TYPE:
            raise ValueError(
                f"apply_review_result: invalid tag {tag!r} on new_statement. "
                f"Valid: {list(_TAG_TO_ENTRY_TYPE)}. Entry: {s}"
            )
        content, _ = _statement_content_and_metadata(s)
        if not content.strip():
            raise ValueError(f"apply_review_result: new_statement text is blank. Entry: {s}")


def _validate_resolutions(
    resolutions: list[dict],
    prior_by_id: dict[str, dict],
) -> None:
    prior_ids = set(prior_by_id)
    for r in resolutions:
        if not isinstance(r, dict):
            raise ValueError(f"apply_review_result: resolution must be dict. Entry: {r!r}")
        eid = r.get("resolved_entry_id")
        kind = r.get("kind")
        if eid not in prior_by_id:
            raise ValueError(
                f"apply_review_result: resolution references unknown entry_id {eid!r}. "
                f"Prior IDs: {sorted(prior_ids)}"
            )
        if kind not in _RESOLUTION_KINDS:
            raise ValueError(
                f"apply_review_result: invalid resolution kind {kind!r}. Entry: {r}"
            )


def _validate_merges(merges: list[dict], prior_by_id: dict[str, dict]) -> None:
    prior_ids = set(prior_by_id)
    for m in merges:
        if not isinstance(m, dict):
            raise ValueError(f"apply_review_result: merge must be dict. Entry: {m!r}")
        eid = m.get("into_entry_id")
        if eid not in prior_by_id:
            raise ValueError(
                f"apply_review_result: merge references unknown entry_id {eid!r}. "
                f"Prior IDs: {sorted(prior_ids)}"
            )
        set_meta = m.get("set_metadata")
        if not isinstance(set_meta, dict) or not set_meta:
            raise ValueError(
                f"apply_review_result: merge needs non-empty set_metadata dict. Entry: {m}"
            )
        prior_tag = prior_by_id[eid].get("tag")
        valid_keys = _MERGE_METADATA_KEYS_BY_TAG.get(prior_tag, set())
        invalid_keys = sorted(set(set_meta) - valid_keys)
        if invalid_keys:
            raise ValueError(
                f"apply_review_result: merge metadata keys {invalid_keys} are invalid "
                f"for prior tag {prior_tag!r}. Valid: {sorted(valid_keys)}. Entry: {m}"
            )


def _validate_implicit_intents(intents: list[dict], knowledge_store: Any) -> None:
    for it in intents:
        if not isinstance(it, dict):
            raise ValueError(f"apply_review_result: implicit_intent must be dict. Entry: {it!r}")
        desc = it.get("description")
        if not isinstance(desc, str) or not desc.strip():
            raise ValueError(
                f"apply_review_result: implicit_intent missing description. Entry: {it}"
            )
        # entry_type is optional; default open_question. When provided it must
        # be one of the explicit allow-list — bad types are loud failures.
        entry_type = it.get("entry_type")
        if entry_type is not None and entry_type not in _IMPLICIT_INTENT_ENTRY_TYPES:
            raise ValueError(
                f"apply_review_result: implicit_intent invalid entry_type "
                f"{entry_type!r}. Valid: {list(_IMPLICIT_INTENT_ENTRY_TYPES)}. "
                f"Entry: {it}"
            )
        # derived_from is optional and may be empty. When non-empty it must
        # be a list of strings each pointing at an entry the store already
        # has, so KnowledgeStore.write_entry's referential check cannot fail
        # halfway through the apply pass.
        derived_from = it.get("derived_from") or []
        if derived_from:
            _validate_derived_from_refs(
                derived_from, knowledge_store, context=f"implicit_intent {it}",
            )
        # source_excerpt is optional. When provided it must be a short
        # string (<=240 chars) so the per-entry metadata stays compact
        # and auditable. A multi-page paste would defeat the "short
        # quote" intent and bloat the store. Empty string is allowed.
        source_excerpt = it.get("source_excerpt")
        if source_excerpt is not None:
            if not isinstance(source_excerpt, str):
                raise ValueError(
                    f"apply_review_result: implicit_intent source_excerpt "
                    f"must be a string. Entry: {it}"
                )
            if len(source_excerpt) > 240:
                raise ValueError(
                    f"apply_review_result: implicit_intent source_excerpt "
                    f"must be <=240 chars. Got: {len(source_excerpt)}. "
                    f"Entry: {it}"
                )


def _validate_cross_user_links(links: list[dict], knowledge_store: Any) -> None:
    for link in links:
        if not isinstance(link, dict):
            raise ValueError(
                f"apply_review_result: cross_user_link must be dict. Entry: {link!r}"
            )
        desc = link.get("description")
        if not isinstance(desc, str) or not desc.strip():
            raise ValueError(
                f"apply_review_result: cross_user_link missing description. Entry: {link}"
            )
        kind = link.get("kind")
        if kind not in _CROSS_USER_LINK_KINDS:
            raise ValueError(
                f"apply_review_result: cross_user_link invalid kind {kind!r}. "
                f"Valid: {list(_CROSS_USER_LINK_KINDS)}. Entry: {link}"
            )
        entry_type = link.get("entry_type")
        if entry_type not in _CROSS_USER_LINK_ENTRY_TYPES:
            raise ValueError(
                f"apply_review_result: cross_user_link invalid entry_type "
                f"{entry_type!r}. Valid: {list(_CROSS_USER_LINK_ENTRY_TYPES)}. "
                f"Entry: {link}"
            )
        if kind == "cross_source_recommendation" and entry_type != "recommendation":
            raise ValueError(
                "apply_review_result: cross_user_link kind "
                "'cross_source_recommendation' requires entry_type "
                f"'recommendation'. Got: {entry_type!r}. Entry: {link}"
            )
        if kind != "cross_source_recommendation" and entry_type == "recommendation":
            raise ValueError(
                "apply_review_result: cross_user_link entry_type "
                "'recommendation' is only valid for kind "
                f"'cross_source_recommendation'. Got kind: {kind!r}. "
                f"Entry: {link}"
            )
        derived_from = link.get("derived_from")
        resolved = _validate_derived_from_refs(
            derived_from, knowledge_store, context=f"cross_user_link {link}",
        )
        # The defining property of a cross_user_link is that it bridges two
        # researchers' contributions. system-authored seeds (datasets,
        # condition metadata, prior system findings) do NOT count toward
        # that bridge — a link derived from a system seed plus one user is
        # still a single-user inference, not cross-user. Require at least
        # two distinct non-system source_users among the resolved refs.
        non_system_users = {
            e.source_user for e in resolved if e.source_user != "system"
        }
        if len(non_system_users) < 2:
            all_users = sorted({e.source_user for e in resolved})
            raise ValueError(
                f"apply_review_result: cross_user_link derived_from must span "
                f"at least two distinct non-system source_users. "
                f"Got source_users: {all_users!r} (non-system: "
                f"{sorted(non_system_users)!r}). Entry: {link}"
            )


def _validate_derived_from_refs(
    refs: Any, knowledge_store: Any, *, context: str,
) -> list[Any]:
    """Confirm refs is a list of entry_id strings each present in the store.

    Returns the resolved Entry objects so callers can apply further
    constraints (e.g. cross-user-source check). Raises ValueError with the
    caller's context on any malformed or unknown id.
    """
    if not isinstance(refs, list) or not refs:
        raise ValueError(
            f"apply_review_result: derived_from must be a non-empty list. {context}"
        )
    bad_shape = [r for r in refs if not isinstance(r, str) or not r.strip()]
    if bad_shape:
        raise ValueError(
            f"apply_review_result: derived_from entries must be non-empty "
            f"strings. Bad refs: {bad_shape!r}. {context}"
        )
    resolved = []
    missing = []
    for r in refs:
        try:
            resolved.append(knowledge_store.get_entry(r))
        except KeyError:
            missing.append(r)
    if missing:
        raise ValueError(
            f"apply_review_result: derived_from references unknown entry_ids "
            f"{missing!r}. {context}"
        )
    return resolved


def _validate_task_scopes(scopes: list[dict], direction: dict | None, team: tuple[str, ...], speaker: str) -> None:
    for ts in scopes:
        if not isinstance(ts, dict):
            raise ValueError(f"apply_review_result: task_scope must be dict. Entry: {ts!r}")
        for required in ("description", "benefit", "estimated_cost", "source"):
            if required not in ts or not isinstance(ts[required], str) or not ts[required]:
                raise ValueError(
                    f"apply_review_result: task_scope missing/invalid {required!r}. Entry: {ts}"
                )
        required_data = ts.get("required_data")
        if not isinstance(required_data, list):
            raise ValueError(
                f"apply_review_result: task_scope required_data must be a list (empty for dataset-free work). "
                f"Entry: {ts}"
            )
        bad_refs = [
            ref for ref in required_data
            if not isinstance(ref, str) or not ref.strip()
        ]
        if bad_refs:
            raise ValueError(
                f"apply_review_result: task_scope required_data entries must be "
                f"non-empty strings. Bad refs: {bad_refs!r}. Entry: {ts}"
            )
        if ts["source"] not in _TASK_SCOPE_SOURCES:
            raise ValueError(
                f"apply_review_result: task_scope source must be "
                f"{'/'.join(_TASK_SCOPE_SOURCES)}. Got: {ts['source']!r}"
            )
        if ts["estimated_cost"] not in _TASK_SCOPE_COSTS:
            raise ValueError(
                f"apply_review_result: task_scope estimated_cost must be "
                f"{'/'.join(_TASK_SCOPE_COSTS)}. Got: {ts['estimated_cost']!r}"
            )
        _validate_advances(ts, direction)
        _validate_for_user(ts, team, speaker)


def _validate_advances(scope: dict, direction: dict | None) -> None:
    """`advances` is absent, null, or exactly one thread or objective ID the direction lists.

    With no direction shown nothing is listed, so any non-null value is rejected.
    """
    advances = scope.get("advances")
    if advances is None:
        return
    if not isinstance(advances, str):
        raise ValueError(f"apply_review_result: task_scope advances must be a string or null. Entry: {scope}")
    thread_ids, objective_ids = _advanceable_ids(direction)
    if advances in thread_ids and advances in objective_ids:
        raise ValueError(
            f"apply_review_result: task_scope advances {advances!r} names both a thread and an objective "
            f"in Direction. Entry: {scope}"
        )
    if advances not in thread_ids | objective_ids:
        raise ValueError(
            f"apply_review_result: task_scope advances must be a thread_id or objective id listed in "
            f"Direction, or null. Got: {advances!r}. Listed: {sorted(thread_ids | objective_ids)}"
        )


def _named_colleague(scope: dict, speaker: str) -> Any:
    """The `for_user` a scope names someone else with, or None when it is absent, null, empty or the speaker,
    which all mean the result is the speaker's."""
    for_user = scope.get("for_user")
    if for_user in (None, "", speaker):
        return None
    return for_user


def _validate_for_user(scope: dict, team: tuple[str, ...], speaker: str) -> None:
    """A `for_user` that names someone other than the speaker must be a person the review listed as a team member."""
    for_user = _named_colleague(scope, speaker)
    if for_user is None:
        return
    if not isinstance(for_user, str):
        raise ValueError(f"apply_review_result: task_scope for_user must be a string or null. Entry: {scope}")
    if for_user in _NON_PERSON_IDS:
        raise ValueError(f"apply_review_result: task_scope for_user {for_user!r} is not a person. Entry: {scope}")
    if for_user not in team:
        raise ValueError(
            f"apply_review_result: task_scope for_user must be a listed team member. Got: {for_user!r}. "
            f"Listed: {list(team)}")


def _advanceable_ids(direction: dict | None) -> tuple[set, set]:
    """The thread IDs and objective IDs a direction lists; none when no direction was shown."""
    if direction is None:
        return set(), set()
    return ({thread["thread_id"] for thread in direction["open_threads"]},
            {objective["id"] for objective in direction["objectives"]})


def _advances_metadata(scope: dict, direction: dict | None) -> dict:
    """The task metadata naming what a validated scope advances: thread_id, objective_id, or nothing for null."""
    advances = scope.get("advances")
    if advances is None:
        return {}
    thread_ids, _ = _advanceable_ids(direction)
    return {"thread_id": advances} if advances in thread_ids else {"objective_id": advances}


def _statement_content_and_metadata(s: dict) -> tuple[str, dict]:
    tag = s["tag"]
    if tag in ("idea", "hypothesis"):
        statement = s.get("statement")
        if not statement or not isinstance(statement, str):
            raise ValueError(f"{tag} missing 'statement'. Entry: {s}")
        return statement, {"tests": s.get("tests", "")}
    if tag == "result":
        statement = s.get("statement")
        if not statement or not isinstance(statement, str):
            raise ValueError(f"result missing 'statement'. Entry: {s}")
        driver = s.get("driver", "")
        computation = s.get("computation", [])
        if not isinstance(computation, list):
            raise ValueError(f"result 'computation' must be a list. Entry: {s}")
        return statement, {"driver": driver, "computation": computation}
    if tag in ("question", "issue"):
        need = s.get("need") or s.get("statement")
        if not need or not isinstance(need, str):
            raise ValueError(f"{tag} missing 'need'. Entry: {s}")
        return need, {"success": s.get("success", "")}
    if tag == "note":
        statement = s.get("statement")
        if not statement or not isinstance(statement, str):
            raise ValueError(f"note missing 'statement'. Entry: {s}")
        return statement, {"context": s.get("context", "")}
    if tag == "share":
        statement = s.get("statement")
        if not statement or not isinstance(statement, str):
            raise ValueError(f"share missing 'statement'. Entry: {s}")
        return statement, {
            "reason": s.get("reason", ""),
            "recommendation_type": "shared_context",
        }
    raise ValueError(f"_statement_content_and_metadata: unhandled tag {tag!r}")
