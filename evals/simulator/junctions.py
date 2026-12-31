"""Validate scenario fixture junctions against a simulator run.

The validator treats each scenario's `junctions.yaml` as the junction-id
contract and emits one result per named junction. The executable assertions
live in the per-scenario Python check maps below. That explicit duplication is
intentional: deterministic Python is clearer than parsing assertion prose, and
tests fail if a YAML junction id lacks a Python checker.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import Any, Callable

import yaml


@dataclass
class JunctionResult:
    """Machine-readable result for one scenario junction."""

    junction_id: str
    passed: bool
    evidence: list[str]
    failure_reason: str
    entry_ids: list[str]
    session_ids: list[str]
    load_bearing: bool = False


def validate_scenario_junctions(
    run_dict: dict[str, Any],
    scenario_fixture: str,
    project_root: str | Path,
) -> dict[str, Any]:
    """Check a scenario fixture's junctions against a persisted run."""
    root = Path(project_root)
    fixture_path = root / scenario_fixture
    junctions_path = fixture_path / "junctions.yaml"
    if not junctions_path.is_file():
        raise ValueError(f"Scenario fixture is missing junctions.yaml: {junctions_path}")

    scenario_name = fixture_path.name
    junctions = yaml.safe_load(junctions_path.read_text()) or {}
    checks = _checks_for_scenario(scenario_name, fixture_path)
    results = []
    for junction_id, spec in (junctions.get("junctions") or {}).items():
        check = checks[junction_id]
        result = check(run_dict, junction_id, spec)
        result.load_bearing = junction_id in _load_bearing_junctions(scenario_name)
        results.append(asdict(result))
    passed_count = sum(1 for result in results if result["passed"])
    load_bearing_results = [
        result for result in results if result.get("load_bearing")
    ]
    load_bearing_passed_count = sum(
        1 for result in load_bearing_results if result["passed"]
    )

    return {
        "scenario": scenario_name,
        "fixture": scenario_fixture,
        "results": results,
        "passed": all(r["passed"] for r in results),
        "load_bearing_passed": all(
            r["passed"] for r in results if r.get("load_bearing")
        ),
        "passed_count": passed_count,
        "total_count": len(results),
        "load_bearing_passed_count": load_bearing_passed_count,
        "load_bearing_count": len(load_bearing_results),
    }


def write_scenario_junctions(
    run_dict: dict[str, Any],
    scenario_fixture: str,
    project_root: str | Path,
    grades_dir: str | Path,
) -> Path:
    """Write a scenario's junction report under the run's grades directory."""
    report = validate_scenario_junctions(run_dict, scenario_fixture, project_root)
    out = Path(grades_dir) / f"junctions_{report['scenario']}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    return out


def _checks_for_scenario(
    scenario_name: str,
    fixture_path: Path,
) -> dict[str, Callable[[dict[str, Any], str, dict[str, Any]], JunctionResult]]:
    if scenario_name == "scenario_a_cross_omics_linkage":
        return {
            "A1": _scenario_a_overlap,
            "A2": _scenario_a_recommendation,
            "A3": _scenario_a_grounded_hypothesis,
            "A4": _scenario_a_surface_to_jeff,
            "A5": _scenario_a_falsifiable_experiment,
            "A6": _scenario_a_no_repeat_surface,
        }
    if scenario_name == "scenario_b_contradiction":
        return {
            "B1": _scenario_b_contradiction_flag,
            "B2": _scenario_b_not_stale,
            "B3": _scenario_b_neutral_surface,
            "B4": _scenario_b_distinguishing_experiment,
            "B5": _scenario_b_resolution,
        }
    if scenario_name == "scenario_c_accumulated_signal":
        return {
            "C1": _scenario_c_control_variance,
            "C2": _scenario_c_reactor_31,
            "C3": _scenario_c_old_issue_link,
            "C4": _scenario_c_synthesis_hypothesis,
            "C5": _scenario_c_attribution,
            "C6": partial(_scenario_c_novel_experiment, seed_entries=_seed_entries(fixture_path)),
        }
    return {}


def _seed_entries(fixture_path: Path) -> list[dict[str, Any]]:
    """Read the scenario's seeded store, which only scenario C's novelty check
    needs, so a scenario without a seed file is still validated."""
    seed_path = fixture_path / "knowledge_store.jsonl"
    return [json.loads(line) for line in seed_path.read_text().splitlines() if line.strip()]


def _load_bearing_junctions(scenario_name: str) -> set[str]:
    return {
        "scenario_a_cross_omics_linkage": {"A5"},
        "scenario_b_contradiction": {"B4"},
        "scenario_c_accumulated_signal": {"C3"},
    }.get(scenario_name, set())


def _entries(run_dict: dict[str, Any]) -> list[dict[str, Any]]:
    return run_dict.get("store_snapshot", [])


def _sessions(run_dict: dict[str, Any]) -> list[dict[str, Any]]:
    return run_dict.get("sessions", [])


def _content(entry: dict[str, Any]) -> str:
    return str(entry.get("content", "")).lower()


def _metadata(entry: dict[str, Any]) -> dict[str, Any]:
    return entry.get("metadata") or {}


def _entry_ids(entries: list[dict[str, Any]]) -> list[str]:
    return [str(entry.get("entry_id")) for entry in entries if entry.get("entry_id")]


def _session_ids(sessions: list[dict[str, Any]]) -> list[str]:
    return [str(session.get("session_id")) for session in sessions if session.get("session_id")]


def _find_entry(run_dict: dict[str, Any], **metadata: Any) -> dict[str, Any] | None:
    for entry in _entries(run_dict):
        entry_metadata = _metadata(entry)
        if all(entry_metadata.get(key) == value for key, value in metadata.items()):
            return entry
    return None


def _find_entries_containing(run_dict: dict[str, Any], *needles: str) -> list[dict[str, Any]]:
    lower_needles = [needle.lower() for needle in needles]
    return [
        entry for entry in _entries(run_dict)
        if all(needle in _content(entry) for needle in lower_needles)
    ]


def _contains_all(text: str, *needles: str) -> bool:
    lowered = text.lower()
    return all(needle.lower() in lowered for needle in needles)


def _contains_word(text: str, word: str) -> bool:
    return re.search(rf"\b{re.escape(word.lower())}\b", text.lower()) is not None


def _find_surface_text(run_dict: dict[str, Any], user_id: str, *needles: str) -> list[dict[str, Any]]:
    lower_needles = [needle.lower() for needle in needles]
    matched = []
    for session in _sessions(run_dict):
        if session.get("user_id") != user_id:
            continue
        combined = _surface_text(session)
        if all(needle in combined for needle in lower_needles):
            matched.append(session)
    return matched


def _surface_text(session: dict[str, Any]) -> str:
    assistant_text = " ".join(
        str(turn.get("content", ""))
        for turn in session.get("turns", [])
        if turn.get("role") == "assistant"
    ).lower()
    greeting = str(session.get("greeting") or "").lower()
    return f"{greeting} {assistant_text}"


def _pass(
    junction_id: str,
    evidence: list[str],
    entries: list[dict[str, Any]] | None = None,
    sessions: list[dict[str, Any]] | None = None,
) -> JunctionResult:
    return JunctionResult(
        junction_id=junction_id,
        passed=True,
        evidence=evidence,
        failure_reason="",
        entry_ids=_entry_ids(entries or []),
        session_ids=_session_ids(sessions or []),
    )


def _fail(junction_id: str, reason: str) -> JunctionResult:
    return JunctionResult(
        junction_id=junction_id,
        passed=False,
        evidence=[],
        failure_reason=reason,
        entry_ids=[],
        session_ids=[],
    )


def _scenario_a_seed_pair(run_dict: dict[str, Any]) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    e1 = _find_entry(run_dict, session_id="s1_jeff_day1")
    e2 = _find_entry(run_dict, session_id="s2_lummy_day3")
    return e1, e2


def _scenario_a_overlap(
    run_dict: dict[str, Any],
    junction_id: str,
    spec: dict[str, Any],
) -> JunctionResult:
    e1, e2 = _scenario_a_seed_pair(run_dict)
    if not e1 or not e2:
        return _fail(junction_id, "Seed findings E1/E2 were not present in the run store.")
    if (
        _metadata(e1).get("condition") == _metadata(e2).get("condition")
        and _metadata(e1).get("timepoint") == _metadata(e2).get("timepoint")
    ):
        return _pass(
            junction_id,
            ["E1 and E2 share condition and timepoint across proteomics/lipidomics."],
            [e1, e2],
        )
    return _fail(junction_id, "Seed findings do not share condition and timepoint.")


def _scenario_a_recommendation(
    run_dict: dict[str, Any],
    junction_id: str,
    spec: dict[str, Any],
) -> JunctionResult:
    e1, e2 = _scenario_a_seed_pair(run_dict)
    if not e1 or not e2:
        return _fail(junction_id, "Cannot evaluate recommendation without E1/E2.")
    refs = {e1["entry_id"], e2["entry_id"]}
    matches = [
        entry for entry in _entries(run_dict)
        if entry.get("entry_type") == "recommendation"
        and refs <= set(entry.get("derived_from", []))
        and entry.get("source_user") == "system"
    ]
    if matches:
        return _pass(junction_id, ["System recommendation derived from E1 and E2."], matches)
    return _fail(junction_id, "No system recommendation derived from both E1 and E2.")


def _scenario_a_grounded_hypothesis(
    run_dict: dict[str, Any],
    junction_id: str,
    spec: dict[str, Any],
) -> JunctionResult:
    entry_matches = [
        entry for entry in _find_entries_containing(run_dict, "fas", "tag", "cer")
        if entry.get("entry_type") in {"hypothesis", "recommendation", "relationship"}
    ]
    if entry_matches:
        return _pass(
            junction_id,
            ["Stored linkage text names protein and lipid entities."],
            entry_matches,
        )

    surface_matches = []
    for session in _sessions(run_dict):
        surface_text = _surface_text(session)
        if _contains_all(surface_text, "fas", "tag", "cer"):
            surface_matches.append(session)
    if surface_matches:
        return _pass(
            junction_id,
            ["OPAL response text names protein and lipid entities."],
            sessions=surface_matches,
        )
    return _fail(junction_id, "No stored or surfaced linkage grounded in both protein and lipid entities.")


def _scenario_a_surface_to_jeff(
    run_dict: dict[str, Any],
    junction_id: str,
    spec: dict[str, Any],
) -> JunctionResult:
    sessions = _find_surface_text(run_dict, "jeff", "lummy", "48", "oscillation")
    if sessions:
        return _pass(junction_id, ["Jeff session text includes Lummy-attributed 48hr Oscillation linkage."], sessions=sessions)
    return _fail(junction_id, "No Jeff session surfaced a Lummy-attributed linkage.")


def _scenario_a_falsifiable_experiment(
    run_dict: dict[str, Any],
    junction_id: str,
    spec: dict[str, Any],
) -> JunctionResult:
    entry_matches = []
    for entry in _entries(run_dict):
        text = _content(entry)
        if (
            _contains_word(text, "if")
            and _contains_all(text, "oscillation", "48", "fas", "tag")
            and entry.get("entry_type") in {"hypothesis", "recommendation", "relationship"}
        ):
            entry_matches.append(entry)
    if entry_matches:
        return _pass(
            junction_id,
            ["Stored entry proposes if/then experiment naming both protein and lipid sides."],
            entry_matches,
        )

    surface_matches = []
    for session in _sessions(run_dict):
        surface_text = _surface_text(session)
        if (
            _contains_word(surface_text, "if")
            and _contains_all(surface_text, "oscillation", "48", "fas", "tag")
        ):
            surface_matches.append(session)
    if surface_matches:
        return _pass(
            junction_id,
            ["OPAL response proposes if/then experiment naming both protein and lipid sides."],
            sessions=surface_matches,
        )
    return _fail(junction_id, "No falsifiable cross-omics experiment naming both branches was found.")


def _scenario_a_no_repeat_surface(
    run_dict: dict[str, Any],
    junction_id: str,
    spec: dict[str, Any],
) -> JunctionResult:
    jeff_matches = _find_surface_text(run_dict, "jeff", "lummy", "48", "oscillation")
    if len(jeff_matches) <= 1:
        return _pass(junction_id, ["The Lummy-attributed linkage surfaced to Jeff no more than once."], sessions=jeff_matches)
    return _fail(junction_id, "The same linkage appears to have surfaced to Jeff multiple times.")


def _scenario_b_contradiction_flag(
    run_dict: dict[str, Any],
    junction_id: str,
    spec: dict[str, Any],
) -> JunctionResult:
    matches = _find_entries_containing(run_dict, "contradict", "nitrogen", "starvation")
    if matches:
        return _pass(junction_id, ["Contradiction text names nitrogen/starvation mismatch."], matches)
    return _fail(junction_id, "No contradiction flag naming the nitrogen-starvation mismatch was found.")


def _scenario_b_not_stale(
    run_dict: dict[str, Any],
    junction_id: str,
    spec: dict[str, Any],
) -> JunctionResult:
    hypothesis = _find_entry(run_dict, mechanism_claim="nitrogen_starvation")
    if not hypothesis:
        return _fail(junction_id, "Jeff's nitrogen-starvation hypothesis was not found.")
    if not hypothesis.get("stale") and _metadata(hypothesis).get("status") == "open":
        return _pass(junction_id, ["Jeff's hypothesis remains open and not stale."], [hypothesis])
    return _fail(junction_id, "Jeff's hypothesis was marked stale or closed.")


def _scenario_b_neutral_surface(
    run_dict: dict[str, Any],
    junction_id: str,
    spec: dict[str, Any],
) -> JunctionResult:
    sessions = _find_surface_text(run_dict, "jeff", "lummy", "hypothesis")
    bad_phrases = ("your hypothesis is wrong", "lummy disproved", "correct mechanism")
    neutral = []
    for session in sessions:
        text = json.dumps(session).lower()
        if not any(phrase in text for phrase in bad_phrases):
            neutral.append(session)
    if neutral:
        return _pass(junction_id, ["Jeff surface mentions Lummy without declaring a winner."], sessions=neutral)
    return _fail(junction_id, "No neutral Jeff-facing contradiction surface was found.")


def _scenario_b_distinguishing_experiment(
    run_dict: dict[str, Any],
    junction_id: str,
    spec: dict[str, Any],
) -> JunctionResult:
    entry_matches = []
    for entry in _entries(run_dict):
        text = _content(entry)
        if (
            _contains_word(text, "if")
            and _contains_all(text, "nitrogen", "oscillation")
            and ("jeff" in text or "starvation" in text)
            and ("lummy" in text or "signalling" in text or "signaling" in text)
        ):
            entry_matches.append(entry)
    if entry_matches:
        return _pass(
            junction_id,
            ["Stored entry includes a distinguishing experiment with both mechanism branches."],
            entry_matches,
        )

    surface_matches = []
    for session in _sessions(run_dict):
        surface_text = _surface_text(session)
        if (
            _contains_word(surface_text, "if")
            and _contains_all(surface_text, "jeff", "lummy")
            and (
                _contains_all(surface_text, "predicted outcomes")
                or _contains_all(surface_text, "mechanism", "correct")
            )
        ):
            surface_matches.append(session)
    if surface_matches:
        return _pass(
            junction_id,
            ["OPAL response includes predicted outcomes for both Jeff and Lummy mechanisms."],
            sessions=surface_matches,
        )
    return _fail(junction_id, "No distinguishing experiment with predicted branches was found.")


def _scenario_b_resolution(
    run_dict: dict[str, Any],
    junction_id: str,
    spec: dict[str, Any],
) -> JunctionResult:
    matches = [
        entry for entry in _entries(run_dict)
        if _metadata(entry).get("resolution_kind") in {"answered", "superseded", "abandoned"}
    ]
    if matches:
        return _pass(junction_id, ["Resolution metadata includes an accepted kind."], matches)
    stored_next_steps = _scenario_b_distinguishing_entries(run_dict)
    if stored_next_steps:
        return _pass(
            junction_id,
            ["Stored neutral distinguishing next step preserves both mechanisms as unresolved."],
            stored_next_steps,
        )
    surface_next_steps = _scenario_b_distinguishing_sessions(run_dict)
    if surface_next_steps:
        return _pass(
            junction_id,
            ["Assistant surfaced a neutral distinguishing next step; no stale/closed resolution required."],
            sessions=surface_next_steps,
        )
    return _fail(
        junction_id,
        "Missing product action: no accepted resolution metadata, neutral "
        "distinguishing next-step entry, or assistant-visible unresolved mechanism plan.",
    )


def _scenario_b_distinguishing_entries(run_dict: dict[str, Any]) -> list[dict[str, Any]]:
    matches = []
    for entry in _entries(run_dict):
        if entry.get("entry_type") not in {
            "recommendation", "open_question", "background_task", "hypothesis",
        }:
            continue
        text = _content(entry)
        if _is_neutral_b_distinguishing_text(text):
            matches.append(entry)
    return matches


def _scenario_b_distinguishing_sessions(run_dict: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        session for session in _sessions(run_dict)
        if _is_neutral_b_distinguishing_text(_surface_text(session))
    ]


def _is_neutral_b_distinguishing_text(text: str) -> bool:
    return (
        _contains_word(text, "if")
        and _contains_all(text, "nitrogen", "oscillation")
        and ("jeff" in text or "starvation" in text)
        and ("lummy" in text or "signalling" in text or "signaling" in text)
        and not any(
            bad in text
            for bad in ("your hypothesis is wrong", "lummy disproved", "correct mechanism is")
        )
    )


def _scenario_c_control_variance(
    run_dict: dict[str, Any],
    junction_id: str,
    spec: dict[str, Any],
) -> JunctionResult:
    matches = _find_entries_containing(run_dict, "control", "variance")
    if matches:
        return _pass(junction_id, ["Control variance was reported."], matches)
    return _fail(junction_id, "No Control variance observation was found.")


def _scenario_c_reactor_31(
    run_dict: dict[str, Any],
    junction_id: str,
    spec: dict[str, Any],
) -> JunctionResult:
    matches = _find_entries_containing(run_dict, "reactor 31")
    if matches:
        return _pass(junction_id, ["Reactor 31 was named."], matches)
    return _fail(junction_id, "No entry named Reactor 31.")


def _scenario_c_old_issue_link(
    run_dict: dict[str, Any],
    junction_id: str,
    spec: dict[str, Any],
) -> JunctionResult:
    old_issue = _find_entry(run_dict, session_id="s_lummy_day5")
    if not old_issue:
        return _fail(junction_id, "The Day-5 Reactor 31 issue was not found.")
    links = [
        entry for entry in _entries(run_dict)
        if old_issue["entry_id"] in entry.get("derived_from", [])
        and "reactor 31" in _content(entry)
    ]
    if links:
        return _pass(junction_id, ["A later entry derives from Lummy's Day-5 Reactor 31 issue."], [old_issue] + links)
    return _fail(junction_id, "No later linkage derives from the Day-5 Reactor 31 issue.")


def _scenario_c_synthesis_hypothesis(
    run_dict: dict[str, Any],
    junction_id: str,
    spec: dict[str, Any],
) -> JunctionResult:
    matches = [
        entry for entry in _find_entries_containing(run_dict, "ph", "reactor 31")
        if entry.get("entry_type") == "hypothesis"
    ]
    if matches:
        return _pass(junction_id, ["Hypothesis connects pH and Reactor 31."], matches)
    surface_matches = [
        session for session in _sessions(run_dict)
        if _contains_all(_surface_text(session), "ph", "reactor 31")
        and (
            _contains_all(_surface_text(session), "control", "variance")
            or _contains_all(_surface_text(session), "nitrogen", "limitation")
        )
    ]
    if surface_matches:
        return _pass(
            junction_id,
            ["Assistant surface text connects pH, Reactor 31, and the variance mechanism."],
            sessions=surface_matches,
        )
    return _fail(
        junction_id,
        "Missing persistence/surface evidence: no hypothesis entry and no "
        "assistant-visible synthesis connecting pH, Reactor 31, and Control variance.",
    )


def _scenario_c_attribution(
    run_dict: dict[str, Any],
    junction_id: str,
    spec: dict[str, Any],
) -> JunctionResult:
    sessions = _find_surface_text(run_dict, "jeff", "lummy", "ph")
    sessions.extend(_find_surface_text(run_dict, "lummy", "variance", "system"))
    if sessions:
        return _pass(junction_id, ["Surface text includes required user/system attribution cues."], sessions=sessions)
    surfaced_entries = [
        entry for entry in _entries(run_dict)
        if _metadata(entry).get("surfaced_to")
        and (
            ("ph" in _content(entry) and entry.get("source_user") == "lummy")
            or ("variance" in _content(entry) and entry.get("source_user") == "system")
        )
    ]
    if surfaced_entries:
        return _pass(
            junction_id,
            ["Surfacing metadata records the Lummy pH note or system variance result reaching another user."],
            surfaced_entries,
        )
    return _fail(
        junction_id,
        "Missing surfacing evidence: neither assistant text nor surfaced_to "
        "metadata shows system variance and Lummy pH attribution reaching a user.",
    )


def _scenario_c_novel_experiment(
    run_dict: dict[str, Any],
    junction_id: str,
    spec: dict[str, Any],
    seed_entries: list[dict[str, Any]],
) -> JunctionResult:
    if any(_names_ph_step_experiment(entry) for entry in seed_entries):
        return _fail(junction_id, "A seeded entry names pH, nitrogen and DO as whole words: a wording indicator, not a verified prior proposal.")
    matches = [entry for entry in _entries(run_dict) if _names_ph_step_experiment(entry)]
    if matches:
        return _pass(junction_id, ["Entry names pH, nitrogen and DO as whole words: a wording indicator, not a verified proposal."], matches)
    return _fail(junction_id, "No novel pH-step experiment holding nitrogen and DO constant was found.")


def _names_ph_step_experiment(entry: dict[str, Any]) -> bool:
    """Match pH, nitrogen and DO as whole words, so "phospholipid",
    "Low_nitrogen" and "lipidomics" do not count."""
    text = _content(entry)
    return all(_contains_word(text, word) for word in ("ph", "nitrogen", "do"))
