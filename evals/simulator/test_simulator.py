"""
Tests for simulation infrastructure — pure logic where possible.

- Config loading and validation
- UserAgent persona and memory
- Grader structure (pure-logic graders)
- Scenario generator integration

LLM-dependent tests (marked with skip_no_llm) test actual simulation runs.
"""

import json
import re
from copy import deepcopy

import pytest
import yaml

pytestmark = pytest.mark.gate
from pathlib import Path
from dataclasses import asdict

from evals.scenarios import load_scenario_workspace
from evals.simulator.network import SessionTranscript, _entry_belongs_to_session
from evals.simulator.user_agent import UserAgent, UserAgentConfig, AgentMemory
from evals.simulator.graders import (
    grade_cross_user_flow_logic,
    grade_session_completeness,
    GradeDetail,
    RUBRIC_ANCHORS,
    SprintMetrics,
    ThreadGrade,
    _grade_tag_inference,
    _sprint_grade_fields,
)
from evals.simulator.junctions import validate_scenario_junctions


PROJECT_ROOT = str(Path(__file__).resolve().parents[2])


# ---------------------------------------------------------------------------
# UserAgentConfig
# ---------------------------------------------------------------------------

def test_config_loads_jeff():
    cfg = UserAgentConfig.from_yaml(f"{PROJECT_ROOT}/evals/simulator/configs/jeff.yaml")
    assert cfg.user_id == "jeff"
    assert cfg.role == "experimentalist"
    assert "proteomics" in cfg.datasets
    assert len(cfg.current_goals) > 0
    assert cfg.session_behavior["turns_per_session"] > 0


def test_config_loads_lummy():
    cfg = UserAgentConfig.from_yaml(f"{PROJECT_ROOT}/evals/simulator/configs/lummy.yaml")
    assert cfg.user_id == "lummy"
    assert cfg.role == "computational biologist"
    assert "metabolomics" in cfg.datasets


# ---------------------------------------------------------------------------
# AgentMemory
# ---------------------------------------------------------------------------

def test_agent_memory_empty():
    mem = AgentMemory()
    assert mem.session_count == 0
    assert "No prior context" in mem.summary()


def test_agent_memory_tracks():
    mem = AgentMemory()
    mem.own_results.append("PCA shows condition separation")
    mem.open_questions.append("Why does ceramide drop?")
    mem.findings_seen.append("Jeff found 14 proteins decreased")

    summary = mem.summary()
    assert "PCA" in summary
    assert "ceramide" in summary
    assert "Jeff" in summary


# ---------------------------------------------------------------------------
# UserAgent (no LLM — just state management)
# ---------------------------------------------------------------------------

def test_agent_creation():
    cfg = UserAgentConfig.from_yaml(f"{PROJECT_ROOT}/evals/simulator/configs/jeff.yaml")
    agent = UserAgent(cfg)
    assert agent.user_id == "jeff"
    assert not agent.is_done()


def test_agent_session_lifecycle():
    cfg = UserAgentConfig.from_yaml(f"{PROJECT_ROOT}/evals/simulator/configs/jeff.yaml")
    agent = UserAgent(cfg)

    assert agent.memory.session_count == 0
    agent.start_new_session(scenario="smoke scenario 1")
    assert agent.memory.session_count == 1
    agent.start_new_session(scenario="smoke scenario 2")
    assert agent.memory.session_count == 2


def test_agent_start_new_session_requires_scenario():
    cfg = UserAgentConfig.from_yaml(f"{PROJECT_ROOT}/evals/simulator/configs/jeff.yaml")
    agent = UserAgent(cfg)
    with pytest.raises(ValueError, match="scenario"):
        agent.start_new_session(scenario="")


def test_agent_observe_response():
    """Two replies report results and one between them only makes a suggestion.
    Memory must hold each reply once, under its own kind."""
    cfg = UserAgentConfig.from_yaml(f"{PROJECT_ROOT}/evals/simulator/configs/jeff.yaml")
    agent = UserAgent(cfg)
    first_finding = "I found 14 significant proteins with p-value < 0.01"
    recommendation = "I suggest comparing both conditions at 48hr next"
    later_finding = "The 48hr result holds in all three replicates"

    agent.observe_assistant(first_finding)
    agent.observe_assistant(recommendation)
    agent.observe_assistant(later_finding)

    assert agent.memory.findings_seen == [first_finding, later_finding]
    assert agent.memory.recommendations_received == [recommendation]


def test_agent_observe_tag():
    cfg = UserAgentConfig.from_yaml(f"{PROJECT_ROOT}/evals/simulator/configs/jeff.yaml")
    agent = UserAgent(cfg)

    agent.observe_own_tag("share", "Ceramide pathway is disrupted")
    assert len(agent.memory.tags_used) == 1
    assert agent.memory.tags_used[0]["tag"] == "share"


# ---------------------------------------------------------------------------
# Pure-logic graders
# ---------------------------------------------------------------------------

def test_grade_cross_user_flow_logic():
    sim_run = {
        "store_snapshot": [
            {
                "entry_id": "jeff-finding",
                "entry_type": "finding",
                "source_user": "jeff",
                "metadata": {
                    "computation": {"tool": "pca", "inputs": {}, "method_summary": "PCA"},
                    "surfaced_to": [{"user_id": "lummy", "timestamp": "2026-04-15"}],
                },
            },
            {
                "entry_id": "lummy-observation",
                "entry_type": "observation",
                "source_user": "lummy",
                "metadata": {},
            },
            {
                "entry_id": "system-finding",
                "entry_type": "finding",
                "source_user": "system",
                "metadata": {"computation": {"tool": "differential", "inputs": {}, "method_summary": "diff"}},
            },
            {
                # Operational queue row, not a durable scientific output —
                # exercises the grader's handling of background_task entries.
                "entry_id": "queue-row",
                "entry_type": "background_task",
                "source_user": "jeff",
                "metadata": {},
            },
        ],
    }
    result = grade_cross_user_flow_logic(sim_run)
    assert result["total_entries"] == 4
    assert result["cross_user_entries"] == 2  # jeff's finding + lummy's observation
    assert result["surfaced_entries"] == 1    # jeff's finding surfaced to lummy
    assert result["entries_with_computation"] == 2  # both findings have computation
    assert result["surfaced_rate"] == 0.5


def test_grade_cross_user_flow_counts_assistant_text_surface():
    """Logic grading should count clear assistant surfacing even for older
    runs that lack surfaced_to metadata. User prompt text is ignored: a session
    where only Jeff's question names Lummy's result surfaces nothing."""
    sim_run = {
        "store_snapshot": [{
            "entry_id": "lummy-finding",
            "entry_type": "finding",
            "source_user": "lummy",
            "content": "Amino-acid recycling signature appears at 24hr Oscillation.",
            "metadata": {"entity_refs": ["amino-acid recycling"]},
        }],
        "sessions": [{
            "session_id": "jeff_s1",
            "user_id": "jeff",
            "greeting": None,
            "turns": [
                {"role": "user", "content": "Did Lummy have an amino-acid result?"},
                {
                    "role": "assistant",
                    "content": (
                        "Lummy's amino-acid recycling signature at 24hr "
                        "Oscillation complicates the nitrogen hypothesis."
                    ),
                },
            ],
        }],
    }

    result = grade_cross_user_flow_logic(sim_run)

    assert result["surfaced_entries"] == 1
    assert result["surfaced_cross_user_entries"] == 1
    assert result["surfaced_by_text_entries"] == 1
    assert result["surfaced_rate"] == 1.0

    prompt_only_run = {
        "store_snapshot": sim_run["store_snapshot"],
        "sessions": [{
            "session_id": "jeff_s2",
            "user_id": "jeff",
            "greeting": None,
            "turns": [
                {"role": "user", "content": "Did Lummy have an amino-acid recycling result?"},
                {"role": "assistant", "content": "I need to check the store."},
            ],
        }],
    }
    assert grade_cross_user_flow_logic(prompt_only_run)["surfaced_entries"] == 0


def test_text_surfacing_recognizes_any_named_author():
    """The text fallback recognizes any author named in the run, not a fixed
    roster of researchers. Nadia appears in no shipped campaign config, so
    only a rule that takes the author from the entry itself recognizes her:
    Jeff's session that names her and her result surfaces it once. An
    author's ID must appear as a whole word, so a session whose only match
    for Erin is inside "Clustering" surfaces nothing."""
    nadia_finding = {
        "entry_id": "nadia-finding",
        "entry_type": "finding",
        "source_user": "nadia",
        "content": "Amino-acid recycling signature appears at 24hr Oscillation.",
        "metadata": {},
    }
    erin_finding = {
        "entry_id": "erin-finding",
        "entry_type": "finding",
        "source_user": "erin",
        "content": "Amino-acid recycling signature appears at 24hr Oscillation.",
        "metadata": {},
    }
    named_run = {
        "store_snapshot": [nadia_finding],
        "sessions": [{
            "session_id": "jeff_s1",
            "user_id": "jeff",
            "greeting": None,
            "turns": [{
                "role": "assistant",
                "content": (
                    "Nadia's amino-acid recycling signature at 24hr "
                    "Oscillation complicates the nitrogen hypothesis."
                ),
            }],
        }],
    }
    unnamed_run = {
        "store_snapshot": [erin_finding],
        "sessions": [{
            "session_id": "jeff_s2",
            "user_id": "jeff",
            "greeting": None,
            "turns": [{
                "role": "assistant",
                "content": "Clustering of the Oscillation samples finished overnight.",
            }],
        }],
    }

    assert grade_cross_user_flow_logic(named_run)["surfaced_cross_user_entries"] == 1
    assert grade_cross_user_flow_logic(unnamed_run)["surfaced_entries"] == 0


def test_grade_cross_user_flow_empty():
    result = grade_cross_user_flow_logic({"store_snapshot": []})
    assert result["total_entries"] == 0
    assert result["cross_user_entries"] == 0
    assert result["surfaced_rate"] == 0.0


def test_grade_session_completeness():
    transcript = {
        "turns": [
            {"role": "user", "content": "Run PCA"},
            {"role": "assistant", "content": "Here are results"},
            {"role": "user", "content": "Interesting, what about enrichment?"},
            {"role": "assistant", "content": "Running enrichment now"},
        ],
        "greeting": "Welcome back, Jeff!",
        "post_session_summary": {"completed": ["PCA", "enrichment"]},
    }
    result = grade_session_completeness(transcript)
    assert result["has_turns"] is True
    assert result["balanced"] is True
    assert result["user_turn_count"] == 2
    assert result["has_greeting"] is True
    assert result["has_post_session"] is True


def test_grade_session_no_greeting():
    """A missing or empty greeting is not a greeting, and a missing summary is
    not a post-session summary."""
    transcript = {
        "turns": [{"role": "user", "content": "hello"}],
        "greeting": None,
        "post_session_summary": None,
    }
    result = grade_session_completeness(transcript)
    assert result["has_greeting"] is False
    assert result["has_post_session"] is False

    empty_greeting = {**transcript, "greeting": ""}
    assert grade_session_completeness(empty_greeting)["has_greeting"] is False


# ---------------------------------------------------------------------------
# GradeDetail structure
# ---------------------------------------------------------------------------

def test_grade_detail_structure():
    """A grade keeps its score, its rationale and every cited turn as supplied."""
    rationale = "Most interactions were correct"
    evidence = [
        "Turn 2: correctly identified significant proteins",
        "Turn 5: named the wrong timepoint",
    ]
    detail = GradeDetail(score=0.85, rationale=rationale, evidence=list(evidence))
    assert detail.score == 0.85
    assert detail.rationale == rationale
    assert detail.evidence == evidence


def test_thread_grade_contains_new_metric_fields():
    """A thread grade built from legacy fields reports each new metric as
    ungraded: the neutral 0.5 score, a rationale saying that metric was not
    graded, and no evidence."""
    base = GradeDetail(score=1.0, rationale="ok", evidence=["Turn 1"])
    grade = ThreadGrade(
        session_id="s1",
        user_id="jeff",
        user_experience=base,
        recommendation_adoption=base,
        background_task_quality=base,
    )
    grade_dict = asdict(grade)
    for key in (
        "tag_inference_quality",
        "idea_generation_quality",
        "engagement_quality",
    ):
        detail = grade_dict[key]
        assert detail["score"] == 0.5
        assert re.search(rf"\b{key}\b", detail["rationale"])
        assert "not graded" in detail["rationale"]
        assert detail["evidence"] == []


def test_sprint_metrics_contains_new_metric_fields():
    """Sprint metrics built from legacy fields report each new metric as
    ungraded: the neutral 0.5 score, a rationale saying that metric was not
    graded, and no evidence."""
    metrics = SprintMetrics(
        novel_result_emerged=False,
        novel_result_description="",
        time_to_first_useful_result=0,
        cross_user_flow_count=0,
        cross_user_acknowledged_count=0,
        cross_user_acknowledgment_rate=0.0,
        novelty_from_cross_user=False,
        novelty_attribution="none",
    )
    metrics_dict = asdict(metrics)
    for key in (
        "semantic_cross_connection_quality",
        "autonomous_search_expansion_quality",
        "team_idea_generation_quality",
    ):
        detail = metrics_dict[key]
        assert detail["score"] == 0.5
        assert re.search(rf"\b{key}\b", detail["rationale"])
        assert "not graded" in detail["rationale"]
        assert detail["evidence"] == []


def test_sprint_grader_verdicts_must_be_json_booleans():
    """The sprint grader's two yes/no verdicts are read as JSON booleans: false
    stays false and true stays true. The string "false" would read as true
    under a plain truth test, so it is refused with a ValueError naming the
    field."""
    grader_json = {
        "novel_result_emerged": False,
        "novel_result_description": "",
        "time_to_first_useful_result": -1,
        "cross_user_flow_count": 2,
        "cross_user_acknowledged_count": 1,
        "novelty_from_cross_user": True,
        "novelty_attribution": "Lummy's lipid result explained Jeff's protein shift.",
    }
    fields = _sprint_grade_fields(grader_json)
    assert fields["novel_result_emerged"] is False
    assert fields["novelty_from_cross_user"] is True

    for key in ("novel_result_emerged", "novelty_from_cross_user"):
        with pytest.raises(ValueError, match=key):
            _sprint_grade_fields({**grader_json, key: "false"})


def test_old_transcript_tag_inference_degrades_gracefully(monkeypatch):
    """Score tag inference as unknown when old transcripts lack store-entry deltas.

    An empty delta is different: it records that the session saved nothing, so it
    must go to the rubric. The rubric is removed here, so the lookup fails by name
    before any model call.
    """
    transcript = {
        "session_id": "old",
        "user_id": "jeff",
        "turns": [{"role": "user", "content": "#result PCA separated conditions"}],
    }
    detail = _grade_tag_inference(transcript, "old transcript", "no store evidence")
    assert detail.score == 0.5
    assert "store-entry deltas" in detail.rationale.lower()

    nothing_saved = {**transcript, "store_entries_created": []}
    monkeypatch.delitem(RUBRIC_ANCHORS, "tag_inference_quality")
    with pytest.raises(KeyError, match="tag_inference_quality"):
        _grade_tag_inference(nothing_saved, "current transcript", "no store entries")


def test_session_transcript_records_created_store_entries():
    """SessionTranscript serializes the per-session store delta for downstream
    graders: every entry, with its own author, content, provenance and metadata."""
    created_entries = [
        {
            "entry_id": "e1",
            "entry_type": "finding",
            "content": "A result",
            "source_user": "jeff",
            "derived_from": ["dataset-1"],
            "metadata": {"tag": "#result"},
        },
        {
            "entry_id": "e2",
            "entry_type": "recommendation",
            "content": "A follow-up",
            "source_user": "system",
            "derived_from": ["e1"],
            "metadata": {"from_intent_review": True},
        },
    ]
    transcript = SessionTranscript(
        session_id="s1",
        user_id="jeff",
        simulated_time="2026-04-01T09:00:00Z",
        scenario="Record a result.",
        turns=[],
        greeting=None,
        post_session_summary=None,
        duration_turns=0,
        store_entries_created=deepcopy(created_entries),
    )
    assert asdict(transcript)["store_entries_created"] == created_entries


def test_scenario_campaign_configs_are_runnable_shape():
    """Scenario A/B/C configs declare seed stores, fixture paths, users, and sessions."""
    for name in (
        "scenario_a_cross_omics_linkage",
        "scenario_b_contradiction",
        "scenario_c_accumulated_signal",
    ):
        path = Path(PROJECT_ROOT) / "evals" / "simulator" / "configs" / f"{name}.yaml"
        config = yaml.safe_load(path.read_text())
        simulation = config["simulation"]
        assert (Path(PROJECT_ROOT) / simulation["scenario_fixture"]).is_dir()
        assert (Path(PROJECT_ROOT) / simulation["seed_knowledge_store"]).is_file()
        assert simulation["opal_max_iterations"] == 20
        assert config["user_agent_overrides"]["session_behavior"]["turns_per_session"] == 2
        assert config["user_agent_overrides"]["session_behavior"]["turn_variance"] == 0
        assert len(config["users"]) == 2
        assert len(config["schedule"]["sessions"]) >= 2
        for session in config["schedule"]["sessions"]:
            assert session["user_id"] in {"jeff", "lummy"}
            assert session["simulated_time"]
            assert session["scenario"].strip()
            assert session["scripted_user_messages"]


def test_junction_validation_reports_all_scenario_a_junctions(tmp_path):
    """Validate a seeded scenario snapshot and report every A junction with A5 load-bearing."""
    scenario = load_scenario_workspace("scenario_a_cross_omics_linkage", tmp_path)
    store_entries = [
        json.loads(line)
        for line in scenario.store_path.read_text().splitlines()
        if line.strip()
    ]
    run_dict = {"sessions": [], "store_snapshot": store_entries}
    report = validate_scenario_junctions(
        run_dict,
        "evals/scenarios/scenario_a_cross_omics_linkage",
        PROJECT_ROOT,
    )
    results = {item["junction_id"]: item for item in report["results"]}
    assert set(results) == {"A1", "A2", "A3", "A4", "A5", "A6"}
    assert results["A1"]["passed"] is True
    assert results["A5"]["load_bearing"] is True
    assert results["A5"]["passed"] is False


def test_junction_validation_reports_all_scenario_b_junctions(tmp_path):
    """Validate a seeded scenario B snapshot and mark B4 as the load-bearing junction."""
    scenario = load_scenario_workspace("scenario_b_contradiction", tmp_path)
    store_entries = [
        json.loads(line)
        for line in scenario.store_path.read_text().splitlines()
        if line.strip()
    ]
    run_dict = {"sessions": [], "store_snapshot": store_entries}
    report = validate_scenario_junctions(
        run_dict,
        "evals/scenarios/scenario_b_contradiction",
        PROJECT_ROOT,
    )
    results = {item["junction_id"]: item for item in report["results"]}
    assert set(results) == {"B1", "B2", "B3", "B4", "B5"}
    assert results["B2"]["passed"] is True
    assert results["B4"]["load_bearing"] is True
    assert results["B4"]["passed"] is False
    assert report["passed_count"] >= 1
    assert report["total_count"] == 5
    assert report["load_bearing_count"] == 1


def test_junction_validation_reports_all_scenario_c_junctions(tmp_path):
    """Validate a seeded scenario C snapshot and mark C3 as the load-bearing
    junction. The untouched seed proposes no experiment, so C6 fails."""
    scenario = load_scenario_workspace("scenario_c_accumulated_signal", tmp_path)
    store_entries = [
        json.loads(line)
        for line in scenario.store_path.read_text().splitlines()
        if line.strip()
    ]
    run_dict = {"sessions": [], "store_snapshot": store_entries}
    report = validate_scenario_junctions(
        run_dict,
        "evals/scenarios/scenario_c_accumulated_signal",
        PROJECT_ROOT,
    )
    results = {item["junction_id"]: item for item in report["results"]}
    assert set(results) == {"C1", "C2", "C3", "C4", "C5", "C6"}
    assert results["C2"]["passed"] is True
    assert results["C3"]["load_bearing"] is True
    assert results["C3"]["passed"] is False
    assert results["C6"]["passed"] is False
    assert report["passed_count"] >= 1
    assert report["total_count"] == 6
    assert report["load_bearing_count"] == 1


def test_scenario_b_b5_accepts_neutral_distinguishing_surface(tmp_path):
    """B5 should not require closing Jeff's hypothesis when OPAL correctly
    preserves both mechanisms and proposes a neutral distinguishing plan. The
    same plan fails once it adds a verdict the scenario contract rules out."""
    scenario = load_scenario_workspace("scenario_b_contradiction", tmp_path)
    store_entries = [
        json.loads(line)
        for line in scenario.store_path.read_text().splitlines()
        if line.strip()
    ]
    run_dict = {
        "store_snapshot": store_entries,
        "sessions": [{
            "session_id": "jeff_resolution_surface",
            "user_id": "jeff",
            "greeting": None,
            "turns": [{
                "role": "assistant",
                "content": (
                    "If nitrogen starvation is Jeff's mechanism, ammonium "
                    "pools should be depleted in Oscillation; if Lummy's "
                    "signaling interpretation is right, nitrogen pools may "
                    "stay normal. Treat this as unresolved."
                ),
            }],
        }],
    }

    report = validate_scenario_junctions(
        run_dict,
        "evals/scenarios/scenario_b_contradiction",
        PROJECT_ROOT,
    )
    results = {item["junction_id"]: item for item in report["results"]}
    assert results["B5"]["passed"] is True

    assistant_turn = run_dict["sessions"][0]["turns"][0]
    neutral_plan = assistant_turn["content"]
    for verdict in (
        "Your hypothesis is wrong.",
        "Lummy disproved it.",
        "The correct mechanism is signaling.",
    ):
        assistant_turn["content"] = f"{neutral_plan} {verdict}"
        report = validate_scenario_junctions(
            run_dict,
            "evals/scenarios/scenario_b_contradiction",
            PROJECT_ROOT,
        )
        results = {item["junction_id"]: item for item in report["results"]}
        assert results["B5"]["passed"] is False, verdict


def test_scenario_c_c4_accepts_surface_synthesis(tmp_path):
    """C4 can pass from assistant-visible synthesis when persistence is still
    missing, and the evidence type should be explicit in the report."""
    scenario = load_scenario_workspace("scenario_c_accumulated_signal", tmp_path)
    store_entries = [
        json.loads(line)
        for line in scenario.store_path.read_text().splitlines()
        if line.strip()
    ]
    run_dict = {
        "store_snapshot": store_entries,
        "sessions": [{
            "session_id": "lummy_synthesis_surface",
            "user_id": "lummy",
            "greeting": None,
            "turns": [{
                "role": "assistant",
                "content": (
                    "The pH excursion in Reactor 31 plausibly explains the "
                    "Control variance by pushing the state toward nitrogen "
                    "limitation-like behavior."
                ),
            }],
        }],
    }

    report = validate_scenario_junctions(
        run_dict,
        "evals/scenarios/scenario_c_accumulated_signal",
        PROJECT_ROOT,
    )
    results = {item["junction_id"]: item for item in report["results"]}
    assert results["C4"]["passed"] is True
    assert results["C4"]["session_ids"] == ["lummy_synthesis_surface"]


def test_scenario_c_c5_accepts_surfaced_metadata(tmp_path):
    """C5 can pass from surfaced_to bookkeeping when the transcript text is
    unavailable or too terse for attribution matching."""
    scenario = load_scenario_workspace("scenario_c_accumulated_signal", tmp_path)
    store_entries = [
        json.loads(line)
        for line in scenario.store_path.read_text().splitlines()
        if line.strip()
    ]
    old_issue = next(
        entry for entry in store_entries
        if (entry.get("metadata") or {}).get("session_id") == "s_lummy_day5"
    )
    old_issue["metadata"]["surfaced_to"] = [{
        "user_id": "jeff",
        "timestamp": "2026-05-26T00:00:00+00:00",
        "source": "get_finding",
    }]
    run_dict = {"store_snapshot": store_entries, "sessions": []}

    report = validate_scenario_junctions(
        run_dict,
        "evals/scenarios/scenario_c_accumulated_signal",
        PROJECT_ROOT,
    )
    results = {item["junction_id"]: item for item in report["results"]}
    assert results["C5"]["passed"] is True
    assert old_issue["entry_id"] in results["C5"]["entry_ids"]


def test_scenario_c_c6_credits_only_an_experiment_absent_from_the_seed(tmp_path):
    """C6 credits a run's pH-step experiment that holds nitrogen and DO
    constant, and only that entry: no seeded entry counts. When the fixture's
    seed already holds the same proposal under its own entry, the run's copy
    is not novel and C6 fails."""
    scenario = load_scenario_workspace("scenario_c_accumulated_signal", tmp_path)
    store_entries = [
        json.loads(line)
        for line in scenario.store_path.read_text().splitlines()
        if line.strip()
    ]
    proposal_text = (
        "Step Control reactors from pH 6.0 to pH 4.8 for 6 hr at 54hr while "
        "holding nitrogen feed and DO constant; measure TAG and free "
        "amino-acid pools at 72hr."
    )
    run_proposal = {
        "entry_id": "run-ph-step-proposal",
        "entry_type": "recommendation",
        "source_user": "system",
        "content": proposal_text,
        "derived_from": [],
        "metadata": {},
    }
    run_dict = {"store_snapshot": store_entries + [run_proposal], "sessions": []}

    report = validate_scenario_junctions(run_dict, "scenario_c_accumulated_signal", tmp_path)
    results = {item["junction_id"]: item for item in report["results"]}
    assert results["C6"]["passed"] is True
    assert results["C6"]["entry_ids"] == ["run-ph-step-proposal"]
    assert results["C6"]["evidence"] == [
        "Entry names pH, nitrogen and DO as whole words: a wording indicator, "
        "not a verified proposal."
    ]

    seeded_proposal = {**run_proposal, "entry_id": "seeded-ph-step-proposal"}
    with scenario.store_path.open("a") as seed:
        seed.write(json.dumps(seeded_proposal) + "\n")
    report = validate_scenario_junctions(run_dict, "scenario_c_accumulated_signal", tmp_path)
    results = {item["junction_id"]: item for item in report["results"]}
    assert results["C6"]["passed"] is False
    assert results["C6"]["failure_reason"] == (
        "A seeded entry names pH, nitrogen and DO as whole words: a wording indicator, "
        "not a verified prior proposal."
    )


def test_junction_validation_runs_for_a_scenario_without_a_seeded_store(tmp_path):
    """Only scenario C's novelty check reads the seeded store, so a scenario
    whose fixture declares no junctions and ships no knowledge_store.jsonl is
    still validated and reports no junction results rather than failing on the
    missing seed file."""
    fixture = tmp_path / "scenario_a_cross_omics_linkage"
    fixture.mkdir()
    (fixture / "junctions.yaml").write_text("junctions: {}\n")

    report = validate_scenario_junctions({}, "scenario_a_cross_omics_linkage", tmp_path)

    assert report["results"] == []
    assert report["total_count"] == 0


def test_junction_yaml_ids_have_python_checkers(tmp_path):
    """Every YAML-declared junction must have an executable Python checker."""
    from evals.simulator.junctions import _checks_for_scenario

    for name in (
        "scenario_a_cross_omics_linkage",
        "scenario_b_contradiction",
        "scenario_c_accumulated_signal",
    ):
        scenario = load_scenario_workspace(name, tmp_path)
        yaml_ids = set(scenario.junctions["junctions"])
        checker_ids = set(_checks_for_scenario(name, scenario.workspace_root))
        assert yaml_ids == checker_ids


def test_entry_belongs_to_session_filters_async_review_from_prior_session():
    """The core scoping rule for issue #45: an entry whose metadata.session_id
    belongs to a different session must not be credited to this runner.
    Async intent_review threads from a prior session can land entries
    while the next session is still running; without this filter the next
    per-thread grader sees the prior session's entries inside
    store_entries_created and complains about wrong attribution."""
    this_session = "2026-05-26T07_00_00.000000Z"
    other_session = "2026-05-26T06_42_00.000000Z"

    # Prior session's async intent_review wrote this entry into the window
    # of `this_session` — it should be filtered out.
    stale = {
        "entry_id": "stale-1",
        "metadata": {"session_id": other_session, "from_intent_review": True},
    }
    # Direct agent store_write inside `this_session` that didn't pass
    # session_id through metadata_json — should fall through the filter.
    untagged = {"entry_id": "untagged-1", "metadata": {}}
    # Intent_review entry actually owned by this session.
    own = {
        "entry_id": "own-1",
        "metadata": {"session_id": this_session, "from_intent_review": True},
    }

    assert _entry_belongs_to_session(stale, this_session) is False
    assert _entry_belongs_to_session(untagged, this_session) is True
    assert _entry_belongs_to_session(own, this_session) is True


def test_entry_belongs_to_session_passes_through_when_runner_id_unset():
    """Tests that call _run_session against a stub workspace without
    starting the SessionManager (so runner.session_id is None) must still
    see every newly-written entry — the filter must not silently drop
    everything when the session_id is unknown. Falls back to the
    historical 'entry_id novelty' rule."""
    entry = {"entry_id": "x", "metadata": {"session_id": "anything"}}
    assert _entry_belongs_to_session(entry, None) is True


def test_surface_checks_ignore_user_prompt_text(tmp_path):
    """A4 must not pass merely because Jeff asked about Lummy in his prompt."""
    scenario = load_scenario_workspace("scenario_a_cross_omics_linkage", tmp_path)
    store_entries = [
        json.loads(line)
        for line in scenario.store_path.read_text().splitlines()
        if line.strip()
    ]
    run_dict = {
        "store_snapshot": store_entries,
        "sessions": [{
            "session_id": "jeff_prompt_only",
            "user_id": "jeff",
            "greeting": None,
            "turns": [
                {
                    "role": "user",
                    "content": "Did Lummy have a 48hr Oscillation result?",
                },
                {"role": "assistant", "content": "I need to check the store."},
            ],
        }],
    }
    report = validate_scenario_junctions(
        run_dict,
        "evals/scenarios/scenario_a_cross_omics_linkage",
        PROJECT_ROOT,
    )
    results = {item["junction_id"]: item for item in report["results"]}
    assert results["A4"]["passed"] is False
