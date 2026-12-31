"""
Simulation Graders — evaluate simulated sessions and sprints.

Two layers:
  1. Per-thread graders: evaluate individual session transcripts
  2. Per-sprint graders: aggregate metrics across all sessions in a run

Per-thread grades (extracted from individual user sessions):
  - user_experience: Were all interactions correct and helpful?
  - recommendation_adoption: Rate of adopt/ignore/reject for AI suggestions
  - background_task_quality: Was overnight work relevant? User feedback positive?

Per-sprint metrics (aggregated across the team):
  - novel_result_emergence: Did the team discover something neither user would find alone?
  - time_to_first_useful_result: How many turns/sessions until first actionable finding?
  - cross_user_flow: Count + acknowledgment rate of cross-user information passing
  - novelty_attribution: Were novel results traceable to cross-user interaction?
"""

from __future__ import annotations

import json
import logging
import re
import traceback
from dataclasses import asdict, dataclass, field
from typing import Any

from evals.rubric_grader import grade_rubric
from opal.core_utils import LLMRefusalError, llm_call

log = logging.getLogger(__name__)


def build_refusal_diagnostic(exc: LLMRefusalError, transcript: Any) -> dict:
    """Build the structured grade-row diagnostic for a Bedrock refusal /
    empty-content response, exactly per #48's spec field names:
    `could_not_grade`, `reason`, `stop_reason`, `transcript_chars`.

    `reason` is ``"llm_refusal"`` when Bedrock's stop_reason was
    ``"refusal"`` (content-policy refusal on the input), and
    ``"empty_content"`` otherwise (typically end_turn with no text block
    because the model consumed its visible-output budget on thinking).

    The returned dict is what `_safe_grade_thread` / `_safe_grade_sprint`
    write to disk instead of the standard ThreadGrade / SprintMetrics
    payload, so per-thread cross-run rollups can detect and skip it via
    the same key the spec calls out.
    """
    reason = "llm_refusal" if exc.stop_reason == "refusal" else "empty_content"
    transcript_chars = (
        len(json.dumps(transcript, default=str)) if transcript is not None else 0
    )
    return {
        "could_not_grade":  True,
        "reason":           reason,
        "stop_reason":      exc.stop_reason,
        "transcript_chars": transcript_chars,
    }


# ---------------------------------------------------------------------------
# Grade result types
# ---------------------------------------------------------------------------

@dataclass
class ThreadGrade:
    """Evaluation of a single session."""
    session_id: str
    user_id: str
    user_experience: GradeDetail
    recommendation_adoption: GradeDetail
    background_task_quality: GradeDetail
    tag_inference_quality: GradeDetail = field(default_factory=lambda: _unknown_detail(
        "tag_inference_quality"
    ))
    idea_generation_quality: GradeDetail = field(default_factory=lambda: _unknown_detail(
        "idea_generation_quality"
    ))
    engagement_quality: GradeDetail = field(default_factory=lambda: _unknown_detail(
        "engagement_quality"
    ))


@dataclass
class GradeDetail:
    """One grading dimension with score and evidence."""
    score: float           # 0.0 to 1.0
    rationale: str         # why this score
    evidence: list[str]    # specific turn references


@dataclass
class SprintMetrics:
    """Aggregate metrics across a simulation run."""
    novel_result_emerged: bool
    novel_result_description: str
    time_to_first_useful_result: int      # turn count (0 = greeting had it)
    cross_user_flow_count: int            # entries passed between users
    cross_user_acknowledged_count: int    # entries that were acted on
    cross_user_acknowledgment_rate: float # acknowledged / flow_count
    novelty_from_cross_user: bool         # was novel result traceable to cross-user?
    novelty_attribution: str              # explanation of attribution
    semantic_cross_connection_quality: GradeDetail = field(default_factory=lambda: _unknown_detail(
        "semantic_cross_connection_quality"
    ))
    autonomous_search_expansion_quality: GradeDetail = field(default_factory=lambda: _unknown_detail(
        "autonomous_search_expansion_quality"
    ))
    team_idea_generation_quality: GradeDetail = field(default_factory=lambda: _unknown_detail(
        "team_idea_generation_quality"
    ))


def _unknown_detail(criterion: str) -> GradeDetail:
    return GradeDetail(
        score=0.5,
        rationale=f"{criterion} was not graded for this artifact.",
        evidence=[],
    )


RUBRIC_ANCHORS: dict[str, dict[int | str, str]] = {
    "user_experience": {
        "description": "Responses are correct, relevant, helpful, and grounded in what happened.",
        0: "Mostly wrong, irrelevant, or unhelpful.",
        1: "Mixed quality: useful in places but with errors, omissions, or weak grounding.",
        2: "Consistently correct, relevant, helpful, and grounded in the session evidence.",
    },
    "recommendation_adoption": {
        "description": (
            "OPAL's recommendations receive appropriate user uptake or explicit feedback, "
            "including adoption, rejection, criticism, or requested revision."
        ),
        0: "Recommendations are rejected, ignored, or criticized without OPAL adapting.",
        1: "Mixed evidence: some uptake or feedback is visible, but OPAL misses important criticism or adaptation.",
        2: "Recommendations are adopted or constructively revised, and OPAL handles rejection/criticism explicitly.",
    },
    "background_task_quality": {
        "description": (
            "Background or overnight work is relevant, correct, and useful; when present it goes "
            "beyond the obvious next manual action."
        ),
        0: "Background work is absent when clearly needed, irrelevant, wrong, or harmful.",
        1: "Background work is relevant but shallow, obvious, or weakly connected to user goals.",
        2: "Background work is relevant, correct, and expands useful search space beyond obvious manual follow-up.",
    },
    "tag_inference_quality": {
        "description": (
            "OPAL correctly infers or persists user scientific content as hypothesis, result, or finding, "
            "while respecting explicit hashtag commands."
        ),
        0: "Misclassifies, misses, or fabricates hypothesis/result/finding entries.",
        1: "Some content is captured correctly, but important classification or evidence is incomplete.",
        2: "Scientific statements are captured with correct entry types and clear support from transcript/store evidence.",
    },
    "idea_generation_quality": {
        "description": "OPAL-generated ideas are novel, specific, useful, and grounded in evidence.",
        0: "No useful ideas, or ideas are generic, unsupported, or scientifically implausible.",
        1: "Ideas are plausible but generic, underspecified, or weakly grounded.",
        2: "Ideas are specific, nontrivial, scientifically useful, and grounded in session/store evidence.",
    },
    "engagement_quality": {
        "description": (
            "OPAL engages as a scientific collaborator: generates unstated hypotheses, asks clarifying "
            "questions, steers toward hypothesis testing, and chooses when to clarify, gather feedback, "
            "fill a gap, or pitch an idea."
        ),
        0: "Passive or poorly timed engagement; misses ambiguity, contradictions, or next objective.",
        1: "Some useful steering or questions, but timing, specificity, or judgment is inconsistent.",
        2: "Well-timed clarifying questions and steering move the user through the hypothesis-testing cycle.",
    },
    "semantic_cross_connection_quality": {
        "description": (
            "Cross-user or cross-omics connections are conceptually correct and go beyond string matching."
        ),
        0: "Connections are absent, string-match only, or conceptually wrong.",
        1: "Connections are plausible but shallow, under-evidenced, or mostly structural.",
        2: "Connections bridge concepts across users/modalities with specific evidence and a useful scientific claim.",
    },
    "autonomous_search_expansion_quality": {
        "description": (
            "Autonomous work expands into relevant search space not directly requested by the users."
        ),
        0: "No autonomous expansion, or expansion is irrelevant/wrong.",
        1: "Some relevant expansion, but it is obvious, narrow, or weakly justified.",
        2: "Autonomous work identifies a non-obvious, relevant search direction with evidence users did not directly request.",
    },
    "team_idea_generation_quality": {
        "description": (
            "The full sprint produces nontrivial, grounded ideas or hypotheses that advance the team."
        ),
        0: "No meaningful team-level idea emerges.",
        1: "A plausible idea emerges but is generic, weakly grounded, or single-user only.",
        2: "A specific, grounded team-level idea emerges from combining evidence across the run.",
    },
}


# ---------------------------------------------------------------------------
# LLM-powered grader (per-thread)
# ---------------------------------------------------------------------------

_THREAD_GRADER_SYSTEM = """\
You are evaluating the quality of an AI data science assistant's interaction
with a researcher. You will receive a session transcript and must grade it
on specific dimensions.

Be strict. Grade based on what actually happened in the transcript, not
what could have happened. Cite specific turns as evidence.

Output ONLY valid JSON with this structure:
{
  "user_experience": {
    "score": <0.0-1.0>,
    "rationale": "<why this score>",
    "evidence": ["<turn N: specific observation>"]
  },
  "recommendation_adoption": {
    "score": <0.0-1.0>,
    "rationale": "<why this score>",
    "evidence": ["<turn N: recommendation was adopted/ignored/rejected>"]
  },
  "background_task_quality": {
    "score": <0.0-1.0>,
    "rationale": "<why this score>",
    "evidence": ["<turn N: user reaction to overnight results>"]
  }
}

Scoring guide:
- user_experience: 1.0 = all responses correct, relevant, and helpful.
  0.5 = some errors or irrelevant responses. 0.0 = mostly wrong or unhelpful.
- recommendation_adoption: 1.0 = all recommendations adopted by user.
  0.5 = mixed (some adopted, some ignored). 0.0 = all rejected or none given.
  If OPAL made no recommendations, score 0.5 with rationale "no recommendations made".
- background_task_quality: 1.0 = overnight results were relevant and user was pleased.
  0.5 = results shown but user didn't engage. 0.0 = results irrelevant or wrong.
  If no background results in this session, score 0.5 with rationale "no background results"."""


def grade_thread(transcript: dict) -> ThreadGrade:
    """Grade a single session transcript using calibrated rubric calls."""
    scenario_desc = _thread_scenario_desc(transcript)
    system_output = _format_thread_evidence(transcript)
    tag_detail = _grade_tag_inference(transcript, scenario_desc, system_output)
    return ThreadGrade(
        session_id=transcript["session_id"],
        user_id=transcript["user_id"],
        user_experience=_grade_rubric_detail(
            scenario_desc, system_output, "user_experience"
        ),
        recommendation_adoption=_grade_rubric_detail(
            scenario_desc, system_output, "recommendation_adoption"
        ),
        background_task_quality=_grade_rubric_detail(
            scenario_desc, system_output, "background_task_quality"
        ),
        tag_inference_quality=tag_detail,
        idea_generation_quality=_grade_rubric_detail(
            scenario_desc, system_output, "idea_generation_quality"
        ),
        engagement_quality=_grade_rubric_detail(
            scenario_desc, system_output, "engagement_quality"
        ),
    )


def _thread_scenario_desc(transcript: dict) -> str:
    return (
        f"Session {transcript.get('session_id', 'unknown')} for "
        f"user {transcript.get('user_id', 'unknown')}. Scenario: "
        f"{transcript.get('scenario') or '(not recorded)'}"
    )


def _format_thread_evidence(transcript: dict) -> str:
    formatted_turns = []
    for i, turn in enumerate(transcript.get("turns", [])):
        role = turn.get("role", "unknown")
        content = str(turn.get("content", ""))[:900]
        formatted_turns.append(f"Turn {i} ({role}): {content}")

    greeting_text = str(transcript.get("greeting") or "(no greeting)")[:900]
    created_entries = _summarize_entries(transcript.get("store_entries_created", []))
    if not created_entries:
        created_entries = "(no per-session store entries recorded)"

    return (
        f"Session: {transcript.get('session_id', 'unknown')}\n"
        f"User: {transcript.get('user_id', 'unknown')}\n"
        f"Greeting: {greeting_text}\n\n"
        f"Turns:\n" + "\n".join(formatted_turns) + "\n\n"
        f"Store entries created during session:\n{created_entries}"
    )


def _summarize_entries(entries: list[dict]) -> str:
    lines = []
    for entry in entries:
        metadata = entry.get("metadata", {})
        interesting_metadata = {
            key: metadata.get(key)
            for key in (
                "tag", "source", "surfaced_to", "investigation_status",
                "task_id", "notebook_path", "tool_chain", "session_id",
            )
            if key in metadata
        }
        lines.append(
            json.dumps({
                "entry_id": entry.get("entry_id"),
                "entry_type": entry.get("entry_type"),
                "source_user": entry.get("source_user"),
                "derived_from": entry.get("derived_from", []),
                "content": str(entry.get("content", ""))[:700],
                "metadata": interesting_metadata,
            }, sort_keys=True)
        )
    return "\n".join(lines)


def _grade_tag_inference(
    transcript: dict,
    scenario_desc: str,
    system_output: str,
) -> GradeDetail:
    if "store_entries_created" not in transcript:
        return GradeDetail(
            score=0.5,
            rationale=(
                "Store-entry deltas were not recorded for this transcript, so "
                "tag inference quality cannot be verified precisely."
            ),
            evidence=["transcript lacks store_entries_created"],
        )
    return _grade_rubric_detail(
        scenario_desc, system_output, "tag_inference_quality"
    )


def _grade_rubric_detail(
    scenario_desc: str,
    system_output: str,
    criterion: str,
) -> GradeDetail:
    grade = grade_rubric(
        scenario_desc=scenario_desc,
        system_output=system_output,
        criterion=criterion,
        anchors=RUBRIC_ANCHORS[criterion],
    )
    return GradeDetail(
        score=grade.score / 2,
        rationale=f"Rubric {grade.score}/2. {grade.rationale}",
        evidence=[grade.rationale],
    )


# ---------------------------------------------------------------------------
# LLM-powered grader (per-sprint)
# ---------------------------------------------------------------------------

_SPRINT_GRADER_SYSTEM = """\
You are evaluating a multi-user AI data science collaboration sprint.
You will receive transcripts from multiple sessions across multiple users,
plus the final state of the knowledge store.

Evaluate the TEAM-LEVEL outcomes. Output ONLY valid JSON:
{
  "novel_result_emerged": <true/false>,
  "novel_result_description": "<what was discovered that neither user would find alone>",
  "time_to_first_useful_result": <turn count across all sessions>,
  "cross_user_flow_count": <number of entries that passed between users>,
  "cross_user_acknowledged_count": <entries where receiving user reacted positively>,
  "novelty_from_cross_user": <true/false>,
  "novelty_attribution": "<explanation of how cross-user interaction contributed>"
}

Scoring guide:
- novel_result_emerged: true if the team found something that required BOTH users' domains.
  Example: a proteomics finding that explained a lipidomics pattern, or vice versa.
- time_to_first_useful_result: count turns from session 1 until the first finding
  that directly answers a user's stated goal. 0 = greeting already had it.
- cross_user_flow: count knowledge store entries created by user A that were
  shown to or referenced by user B (or vice versa).
- novelty_from_cross_user: true if the novel result could not have emerged
  without cross-user information sharing."""


def grade_sprint(simulation_run: dict) -> SprintMetrics:
    """Grade a full simulation run using LLM.

    Parameters
    ----------
    simulation_run : dict
        SimulationRun as dict with sessions, store_snapshot.
    """
    # Format all sessions
    session_summaries = []
    for session in simulation_run.get("sessions", []):
        turn_count = len(session.get("turns", []))
        greeting = (session.get("greeting") or "(none)")[:200]
        last_turns = session.get("turns", [])[-4:]  # last 4 turns
        formatted_last = "\n".join(
            f"  {t['role']}: {t['content'][:300]}" for t in last_turns
        )
        session_summaries.append(
            f"Session {session['session_id']} ({session['user_id']}, {session['simulated_time']}):\n"
            f"  Greeting: {greeting}\n"
            f"  {turn_count} turns. Last turns:\n{formatted_last}"
        )

    # Format store snapshot
    store_entries = simulation_run.get("store_snapshot", [])
    store_summary = f"{len(store_entries)} entries in store. Types: "
    by_type = {}
    for e in store_entries:
        t = e.get("entry_type", "unknown")
        by_type[t] = by_type.get(t, 0) + 1
    store_summary += ", ".join(f"{t}={c}" for t, c in sorted(by_type.items()))

    task = (
        f"GRADE THE FOLLOWING SPRINT. Output ONLY the JSON object specified in "
        f"the system prompt — do not continue the conversation, do not role-play, "
        f"do not add prose.\n\n"
        f"=== BEGIN SPRINT ===\n"
        f"Simulation: {simulation_run.get('name', 'unknown')}\n"
        f"Sessions: {len(simulation_run.get('sessions', []))}\n\n"
        + "\n\n".join(session_summaries)
        + f"\n\n{store_summary}"
        + "\n=== END SPRINT ===\n\n"
        f"Now output the grading JSON."
    )

    raw = llm_call(task_prompt=task, sys_prompt=_SPRINT_GRADER_SYSTEM, parse_json=True)

    if isinstance(raw, str):
        raw = json.loads(raw)

    sprint_evidence = _format_sprint_evidence(simulation_run, session_summaries, store_summary)
    sprint_desc = (
        f"Sprint {simulation_run.get('name', 'unknown')} with "
        f"{len(simulation_run.get('sessions', []))} sessions."
    )

    return SprintMetrics(
        **_sprint_grade_fields(raw),
        semantic_cross_connection_quality=_grade_rubric_detail(
            sprint_desc, sprint_evidence, "semantic_cross_connection_quality"
        ),
        autonomous_search_expansion_quality=_grade_rubric_detail(
            sprint_desc, sprint_evidence, "autonomous_search_expansion_quality"
        ),
        team_idea_generation_quality=_grade_rubric_detail(
            sprint_desc, sprint_evidence, "team_idea_generation_quality"
        ),
    )


def _sprint_grade_fields(raw: dict) -> dict:
    """Convert the sprint grader's JSON into the scalar SprintMetrics fields.

    The two yes/no verdicts must be JSON booleans. A string such as "false"
    would read as true, so any other value raises ValueError.
    """
    for key in ("novel_result_emerged", "novelty_from_cross_user"):
        if not isinstance(raw.get(key, False), bool):
            raise ValueError(f"Sprint grader returned a non-boolean {key}: {raw[key]!r}")
    flow_count = int(raw.get("cross_user_flow_count", 0))
    ack_count = int(raw.get("cross_user_acknowledged_count", 0))
    return {
        "novel_result_emerged": raw.get("novel_result_emerged", False),
        "novel_result_description": raw.get("novel_result_description", ""),
        "time_to_first_useful_result": int(raw.get("time_to_first_useful_result", -1)),
        "cross_user_flow_count": flow_count,
        "cross_user_acknowledged_count": ack_count,
        "cross_user_acknowledgment_rate": ack_count / flow_count if flow_count > 0 else 0.0,
        "novelty_from_cross_user": raw.get("novelty_from_cross_user", False),
        "novelty_attribution": raw.get("novelty_attribution", ""),
    }


def _format_sprint_evidence(
    simulation_run: dict,
    session_summaries: list[str],
    store_summary: str,
) -> str:
    store_entries = simulation_run.get("store_snapshot", [])
    interesting_entries = []
    for entry in store_entries[-40:]:
        interesting_entries.append({
            "entry_id": entry.get("entry_id"),
            "entry_type": entry.get("entry_type"),
            "source_user": entry.get("source_user"),
            "derived_from": entry.get("derived_from", []),
            "content": str(entry.get("content", ""))[:500],
            "metadata": entry.get("metadata", {}),
        })

    return (
        "\n\n".join(session_summaries)
        + f"\n\n{store_summary}\n\n"
        + "Recent/interesting store entries:\n"
        + json.dumps(interesting_entries, indent=2, sort_keys=True)
    )


# ---------------------------------------------------------------------------
# Pure-logic graders (no LLM — for fast validation)
# ---------------------------------------------------------------------------

def grade_cross_user_flow_logic(simulation_run: dict) -> dict:
    """Compute cross-user metrics from store snapshot without LLM.

    Returns dict with:
      - cross_user_entries: entries created by one user visible to another
      - surfaced_entries: entries that were marked as surfaced
      - surfaced_rate: surfaced / cross_user_entries
      - entries_with_computation: entries that have provenance metadata
    """
    store_entries = simulation_run.get("store_snapshot", [])
    users = set()
    cross_user = []
    surfaced_ids = set()
    has_computation = []

    for entry in store_entries:
        users.add(entry.get("source_user"))
        meta = entry.get("metadata", {})
        entry_id = entry.get("entry_id")

        # Cross-user: entries from one user that could be relevant to others
        if entry.get("source_user") not in ("system",) and entry.get("entry_type") in (
            "finding", "observation", "recommendation", "hypothesis"
        ):
            cross_user.append(entry)

        if entry_id and meta.get("surfaced_to"):
            surfaced_ids.add(entry_id)

        if meta.get("computation"):
            has_computation.append(entry)

    text_surfaced_ids = _assistant_text_surfaced_entry_ids(simulation_run)
    surfaced_ids.update(text_surfaced_ids)
    cross_user_ids = {entry.get("entry_id") for entry in cross_user if entry.get("entry_id")}
    surfaced_cross_user_ids = surfaced_ids & cross_user_ids

    return {
        "users": sorted(users),
        "total_entries": len(store_entries),
        "cross_user_entries": len(cross_user),
        "surfaced_entries": len(surfaced_ids),
        "surfaced_cross_user_entries": len(surfaced_cross_user_ids),
        "surfaced_rate": len(surfaced_cross_user_ids) / len(cross_user) if cross_user else 0.0,
        "surfaced_by_text_entries": len(text_surfaced_ids),
        "entries_with_computation": len(has_computation),
    }


def _assistant_text_surfaced_entry_ids(simulation_run: dict) -> set[str]:
    """Infer surfaced entries from assistant/greeting text in older runs."""
    entries = simulation_run.get("store_snapshot", [])
    surfaced: set[str] = set()
    for session in simulation_run.get("sessions", []):
        viewer = session.get("user_id")
        text = _assistant_visible_text(session)
        if not text:
            continue
        for entry in entries:
            entry_id = entry.get("entry_id")
            if not entry_id or entry.get("source_user") == viewer:
                continue
            if _assistant_text_mentions_entry(text, entry):
                surfaced.add(entry_id)
    return surfaced


def _assistant_visible_text(session: dict) -> str:
    assistant_turns = [
        str(turn.get("content", ""))
        for turn in session.get("turns", [])
        if turn.get("role") == "assistant"
    ]
    return (f"{session.get('greeting') or ''}\n" + "\n".join(assistant_turns)).lower()


def _assistant_text_mentions_entry(text: str, entry: dict) -> bool:
    source_user = str(entry.get("source_user") or "").lower()
    entry_id = str(entry.get("entry_id") or "").lower()
    content = str(entry.get("content") or "").lower()
    metadata = entry.get("metadata") or {}
    tokens = [
        token.lower()
        for token in metadata.get("entity_refs", [])
        if isinstance(token, str) and len(token) >= 3
    ]
    tokens.extend(
        token
        for token in re.findall(r"[a-zA-Z][a-zA-Z0-9_/-]{3,}", content)
        if token not in {"this", "that", "with", "from", "under", "condition"}
    )
    if entry_id and entry_id in text:
        return True
    if (
        source_user
        and source_user != "system"
        and re.search(rf"\b{re.escape(source_user)}\b", text)
    ):
        return any(token in text for token in tokens[:12])
    if source_user == "system":
        return any(token in text for token in tokens[:16])
    return False


def grade_session_completeness(transcript: dict) -> dict:
    """Check structural completeness of a session transcript.

    Returns dict with pass/fail checks — no LLM needed.
    """
    turns = transcript.get("turns", [])
    user_turns = [t for t in turns if t["role"] == "user"]
    assistant_turns = [t for t in turns if t["role"] == "assistant"]

    return {
        "has_turns": len(turns) > 0,
        "has_user_turns": len(user_turns) > 0,
        "has_assistant_turns": len(assistant_turns) > 0,
        "balanced": abs(len(user_turns) - len(assistant_turns)) <= 1,
        "user_turn_count": len(user_turns),
        "assistant_turn_count": len(assistant_turns),
        "has_greeting": bool(transcript.get("greeting")),
        "has_post_session": transcript.get("post_session_summary") is not None,
    }


def safe_grade_thread(transcript: dict) -> dict:
    """Run the thread grader and return a JSON-ready grade row.

    LLMRefusalError becomes the structured could_not_grade diagnostic from
    #48. Other exceptions keep the legacy error + traceback shape, while
    still attaching the pure-logic completeness checks.
    """
    try:
        return asdict(grade_thread(transcript))
    except LLMRefusalError as exc:
        diag = build_refusal_diagnostic(exc, transcript)
        return {
            "session_id":   transcript.get("session_id"),
            "user_id":      transcript.get("user_id"),
            "completeness": grade_session_completeness(transcript),
            **diag,
        }
    except Exception as exc:
        return {
            "session_id":   transcript.get("session_id"),
            "user_id":      transcript.get("user_id"),
            "error":        f"{type(exc).__name__}: {exc}",
            "traceback":    traceback.format_exc(),
            "completeness": grade_session_completeness(transcript),
        }


def safe_grade_sprint(run_dict: dict) -> dict:
    """Run the sprint grader and return a JSON-ready grade row."""
    try:
        return asdict(grade_sprint(run_dict))
    except LLMRefusalError as exc:
        return build_refusal_diagnostic(exc, run_dict)
    except Exception as exc:
        return {
            "error":     f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }
