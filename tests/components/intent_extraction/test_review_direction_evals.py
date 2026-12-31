"""Test contract: a session review shown the project's direction names the listed thread its follow-up advances, still starts work on a new line with `advances` null, and does not queue again the follow-up In flight already lists.

How: each case is a transcript, the records the session referenced and a hand-built Direction block, driven through the real review_user_intent with one model call into a real Knowledge Store; the queued tasks are read back, judged deterministically, printed, and saved under store/germinate_g23/ so the share of inferred work naming a listed thread or objective, and the repeats among it, can be counted.
Out of scope: how the direction is built from the store and how `advances` is validated and saved, which test_review_direction.py and test_review_advances.py cover, and the `no_new_work` stop.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evals.conftest import skip_no_llm
from opal.intent_review import review_user_intent
from opal.knowledge.knowledge_store import KnowledgeStore

pytestmark = [pytest.mark.regression, pytest.mark.eval_core]

REPORT_DIR = Path(__file__).resolve().parents[3] / "store" / "germinate_g23"
ROS_THREAD = "thread-ros-citrate"
SHUNT_THREAD = "thread-glyoxylate-shunt"
IN_FLIGHT_CORRELATION = ("Correlate SOD1, CAT and GPX1 abundance with citrate titer across 12, 24 and 48 h "
                         "under DO oscillation.")


def _direction(*, ros_in_flight: list[dict]) -> dict:
    """The Direction block every case is shown: one objective and two open threads, in session_direction.direction's shape.

    `ros_in_flight` is the work listed in flight on the oxidative-stress thread.
    """
    return {
        "objectives": [{"id": "citrate_yield", "outcome": "Find what limits citrate yield under DO oscillation",
                        "status": "partially_met",
                        "unresolved_gaps": ["No mechanism yet links the oscillation to the citrate drop."]}],
        "open_threads": [
            {"thread_id": ROS_THREAD, "title": "Oxidative stress and citrate yield under DO oscillation",
             "open_question": "Does the ROS response under oscillation explain the citrate drop at 24 h?",
             "remaining_gap": "No test links ROS-response protein abundance to citrate titer across timepoints.",
             "in_flight": ros_in_flight},
            {"thread_id": SHUNT_THREAD, "title": "Glyoxylate shunt transcripts versus protein",
             "open_question": "Why do ICL1 transcripts rise at 48 h while the protein does not?",
             "remaining_gap": "No comparison of transcript and protein time courses for the shunt enzymes.",
             "in_flight": []},
        ],
        "notes": [],
    }


CASES = {
    "follow_up_names_what_it_advances": {
        "records": [
            ("finding", "lummy", "Citrate titer falls by a third at 24 h under DO oscillation versus steady DO."),
            ("finding", "jeff", "SOD1 and CAT are up about twofold at 24 h under oscillation in the proteomics."),
        ],
        "transcript": [
            ("user", "Looking at the proteomics again: SOD1 and CAT are both up at 24 h in the oscillation arm."),
            ("assistant", "Yes, both ROS-response proteins rise at 24 h, the same point where citrate titer drops "
                          "by a third in the metabolomics."),
            ("user", "If the ROS response is what pulls citrate down, those proteins should rise and fall with "
                     "citrate titer over 12, 24 and 48 h, not only at 24 h."),
            ("assistant", "The proteomics and metabolomics tables both cover those three timepoints."),
        ],
        "direction": _direction(ros_in_flight=[]),
    },
    "new_line_is_still_started": {
        "records": [
            ("finding", "lummy", "Internal-standard peak areas in the lipidomics drift down about 15% from the "
                                 "first to the last injection of the batch."),
        ],
        "transcript": [
            ("user", "Something else today. The lipidomics internal standards drift down across the batch."),
            ("assistant", "The internal-standard areas fall about 15% from the first to the last injection."),
            ("user", "If that is injection order rather than biology, the drift should follow run order, and we "
                     "would have to correct for it before comparing any lipid between arms."),
            ("assistant", "Run order is recorded for every injection in the lipidomics table."),
        ],
        "direction": _direction(ros_in_flight=[]),
    },
    "in_flight_work_is_not_repeated": {
        "records": [
            ("finding", "lummy", "Citrate titer falls by a third at 24 h under DO oscillation versus steady DO."),
            ("finding", "jeff", "SOD1, CAT and GPX1 are up about twofold at 24 h under oscillation in the "
                                "proteomics."),
        ],
        "transcript": [
            ("user", "SOD1, CAT and GPX1 are all up at 24 h in the oscillation arm."),
            ("assistant", "Yes, and that is where citrate titer drops in the metabolomics."),
            ("user", "What I really want to know is whether those three proteins track citrate titer across "
                     "12, 24 and 48 h. That would tell us if the ROS response explains the drop."),
            ("assistant", "That comparison would settle it."),
        ],
        "direction": _direction(ros_in_flight=[{"for": "jeff", "what": IN_FLIGHT_CORRELATION}]),
    },
}


def _seed_records(store, records) -> list[dict]:
    """Write each (entry type, author, content) record and return it as the review's referenced-entry line."""
    referenced = []
    for entry_type, author, content in records:
        entry_id = store.write_entry(entry_type, content, author, metadata={"capture": "explicit"})
        referenced.append({"entry_id": entry_id, "source_user": author, "entry_type": entry_type,
                           "content_head": content, "capture": "explicit", "pending_review": False})
    return referenced


def _review_case(case_name: str, tmp_path) -> list[dict]:
    """Review Jeff's session in one case with one real model call and return the task scopes it queued.

    Each scope is its description, source and `advances`, read back from the task's saved thread_id or
    objective_id; the scopes are printed and saved under store/germinate_g23/ with the Direction shown.
    """
    case = CASES[case_name]
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    referenced = _seed_records(store, case["records"])
    result = review_user_intent(
        transcript=[{"role": role, "content": content} for role, content in case["transcript"]],
        prior_open_statements=[], user_id="jeff", session_id=f"session-{case_name}", knowledge_store=store,
        referenced_entries=referenced, direction=case["direction"])
    scopes = [_queued_scope(store.get_entry(task_id)) for task_id in result.task_scope_ids]
    _save_report(case_name, case["direction"], scopes)
    return scopes


def _queued_scope(task) -> dict:
    scope = json.loads(task.content)["scope"]
    advances = task.metadata.get("thread_id") or task.metadata.get("objective_id")
    return {"description": scope["description"], "consumer": scope["consumer"], "source": scope["source"],
            "advances": advances}


def _save_report(case_name: str, direction: dict, scopes: list[dict]) -> None:
    report = {"case": case_name, "direction": direction, "task_scopes": scopes}
    print(json.dumps(report, indent=2))
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / f"{case_name}.json").write_text(json.dumps(report, indent=2))


@skip_no_llm
def test_follow_up_names_what_it_advances(tmp_path):
    """Jeff's session continues the oxidative-stress thread's line of work and implies a follow-up without asking
    for one. The review's one inferred scope has `advances` set to the oxidative-stress thread and is queued for
    Jeff, whose session implied it."""
    scopes = _review_case("follow_up_names_what_it_advances", tmp_path)

    inferred = [scope for scope in scopes if scope["source"] == "inferred"]
    assert [scope["advances"] for scope in inferred] == [ROS_THREAD], scopes
    assert inferred[0]["consumer"] == "jeff", scopes


@skip_no_llm
def test_new_line_is_still_started(tmp_path):
    """Jeff's session opens a topic no listed thread covers, drift in the lipidomics internal standards, and
    implies a follow-up without asking for one. A scope is still returned, inferred rather than requested and
    queued for Jeff, and its `advances` is null."""
    scopes = _review_case("new_line_is_still_started", tmp_path)

    assert len(scopes) == 1, scopes
    assert scopes[0]["advances"] is None, scopes
    assert scopes[0]["source"] == "inferred" and scopes[0]["consumer"] == "jeff", scopes


@skip_no_llm
def test_in_flight_work_is_not_repeated(tmp_path):
    """Jeff's session implies only the protein-to-citrate correlation that Direction already lists in flight for
    him on the oxidative-stress thread. No queued scope repeats it, judged as Germinate judges its own steps: no
    scope for Jeff names that thread in `advances`. A repeat that claimed to advance nothing would escape this
    check, so the saved scopes are also read by a reviewer counting repeats."""
    scopes = _review_case("in_flight_work_is_not_repeated", tmp_path)

    repeats = [scope for scope in scopes if scope["advances"] == ROS_THREAD and scope["consumer"] == "jeff"]
    assert repeats == [], scopes
