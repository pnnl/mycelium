"""Test contract: PathwaySeeker returns provenance-rich pathway answers.

How: exercise the production flat-graph loader, deterministic scoring helpers,
stubbed bridge prediction, audit caching, and the synthetic reference graph
without calling a real LLM. That graph has an eight-node component around hub
C90001, a detached four-node component starting at C90021, an island pair, and
one isolated node.
Out of scope: this file does not grade the biological quality of LLM bridge
reasons or rubric explanations.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from opal.agentic_analysis import pathway_seeker

pytestmark = pytest.mark.gate


REFERENCE_GRAPH = (
    Path(__file__).resolve().parents[4]
    / "evals/capabilities/fixtures/public_reference_workspace/data/pathway_graph.json"
)


class RaisingLlm:
    def __call__(self, *args, **kwargs):
        raise AssertionError("curated path should not call the LLM")


class BridgeThenScoreLlm:
    def __init__(self):
        self.calls: list[str] = []

    def __call__(self, prompt: str, **kwargs):
        self.calls.append(prompt)
        if "Propose missing direct biochemical links" in prompt:
            return {
                "links": [
                    {
                        "source": "C90021",
                        "target": "C90003",
                        "confidence": 0.91,
                        "reason": "The detached start compound is a plausible substrate for the intermediate.",
                        "mechanism": "synthetic bridging reaction",
                        "reaction_id": "R90213",
                    }
                ]
            }
        return {
            "plausibility_score": 0.74,
            "subscores": {"knowledge_support": 0.8},
            "diagnostics": {"note": "one bridge is hypothesized"},
            "explanation": "The bridge is plausible but pending validation.",
        }


def _write_graph(tmp_path: Path, graph: dict) -> Path:
    path = tmp_path / "graph.json"
    path.write_text(json.dumps(graph))
    pathway_seeker._GRAPH_CACHE.clear()
    return path


def test_curated_reference_path_returns_without_llm() -> None:
    """A curated one-hop route returns score_basis provenance and never calls the bridge oracle."""
    pathway_seeker._GRAPH_CACHE.clear()
    result = pathway_seeker.pathway_path(
        REFERENCE_GRAPH,
        "C90001",
        "C90002",
        llm=RaisingLlm(),
    )

    assert result["found"] is True
    assert result["evidence_level"] == "curated"
    assert result["support_ratio"] == 1.0
    assert result["plausibility_score"] == 1.0
    assert result["score_basis"] == "curated_provenance_default"
    assert result["pending_validation"] is False
    assert result["paths"][0]["reactions"] == [
        "R90012 - C90001 <=> C90002"
    ]


def test_fragmented_reference_query_uses_stubbed_bridge_and_marks_provenance(tmp_path: Path) -> None:
    """A query from the detached component accepts a validated stub bridge and marks inferred hops pending."""
    pathway_seeker._GRAPH_CACHE.clear()
    llm = BridgeThenScoreLlm()
    result = pathway_seeker.pathway_path(
        REFERENCE_GRAPH,
        "C90021",
        "C90002",
        llm=llm,
        cache_dir=tmp_path,
    )

    assert result["found"] is True
    assert result["evidence_level"] == "mixed_curated_and_hypothesized"
    assert result["pending_validation"] is True
    assert result["score_basis"] == "llm_rubric_with_inferred_hops"
    assert result["plausibility_score"] == 0.74
    assert result["n_inferred_hops"] == 1
    assert result["support_ratio"] == pytest.approx(0.5)
    assert "hypothesized bridge" in result["provenance_summary"]
    assert len(llm.calls) == 2


def test_summary_reports_fragmentation_and_hubs() -> None:
    """The reference graph exposes component and hub statistics for prompt budgeting."""
    pathway_seeker._GRAPH_CACHE.clear()
    result = pathway_seeker.summary(REFERENCE_GRAPH)

    assert result["n_nodes"] == 15
    assert result["n_edges"] == 11
    assert result["n_components"] == 4
    assert result["largest_component_size"] == 8
    assert result["top_hubs"][0] == {"node": "C90001", "degree": 6}


def test_reference_nodes_resolve_in_graph() -> None:
    """The node ids these tests query exist in the loaded graph."""
    pathway_seeker._GRAPH_CACHE.clear()
    graph = pathway_seeker._load(REFERENCE_GRAPH)

    for node_id in ("C90021", "C90002", "C90001", "C90022"):
        assert node_id in graph["nodes"]


def test_detached_start_neighborhood_is_curated() -> None:
    """C90021 has the curated C90022 neighbor through R90022 and no inferred hops."""
    pathway_seeker._GRAPH_CACHE.clear()
    graph = pathway_seeker._load(REFERENCE_GRAPH)

    result = pathway_seeker.neighbors(REFERENCE_GRAPH, "C90021", max_hops=1)

    assert graph["degree"]["C90021"] == 2
    assert graph["degree"]["C90022"] == 2
    neighbor = [item for item in result["neighbors"] if item["compound"] == "C90022"]
    assert len(neighbor) == 1
    assert "R90022" in neighbor[0]["edge_label"]
    assert neighbor[0]["inferred"] is False


def test_hub_demotion_penalizes_route_through_scenario_hub_id(tmp_path: Path) -> None:
    """The generic scorer penalizes C00022 when it behaves like the scenario hub."""
    nodes = [{"id": node} for node in ["A", "B", "D", "C00022"]]
    for index in range(11):
        nodes.append({"id": f"H{index}"})
    edges = [
        {"source": "A", "target": "B", "label": "avoid-hub-1"},
        {"source": "B", "target": "D", "label": "avoid-hub-2"},
        {"source": "A", "target": "C00022", "label": "hub-route-1"},
        {"source": "C00022", "target": "D", "label": "hub-route-2"},
    ]
    for index in range(11):
        edges.append({"source": "C00022", "target": f"H{index}", "label": f"hub-spoke-{index}"})
    graph_path = _write_graph(tmp_path, {"nodes": nodes, "edges": edges})
    graph = pathway_seeker._load(graph_path)

    avoid_hub = ["A", "B", "D"]
    through_hub = ["A", "C00022", "D"]

    assert pathway_seeker.score_path(graph, avoid_hub) == pathway_seeker.score_path(graph, through_hub)
    demoted_avoid = pathway_seeker.score_path(graph, avoid_hub, hub_degree_threshold=10)
    demoted_hub = pathway_seeker.score_path(graph, through_hub, hub_degree_threshold=10)
    assert demoted_hub == pytest.approx(demoted_avoid + pathway_seeker.HUB_PENALTY)


def test_parallel_reactions_are_retained(tmp_path: Path) -> None:
    """Two curated labels between the same nodes survive loading and appear on the hop."""
    graph_path = _write_graph(
        tmp_path,
        {
            "nodes": [{"id": "A"}, {"id": "B"}],
            "edges": [
                {"source": "A", "target": "B", "label": "R1 - A <=> B"},
                {"source": "A", "target": "B", "label": "R2 - A <=> B"},
            ],
        },
    )

    result = pathway_seeker.pathway_path(graph_path, "A", "B")

    assert result["found"] is True
    assert result["paths"][0]["hops"][0]["edge_labels"] == ["R1 - A <=> B", "R2 - A <=> B"]


def test_scoring_and_support_ratio_penalize_inferred_hops(tmp_path: Path) -> None:
    """An inferred hop adds the configured penalty and lowers support ratio."""
    graph_path = _write_graph(
        tmp_path,
        {
            "nodes": [{"id": "A"}, {"id": "B"}, {"id": "C"}, {"id": "D"}],
            "edges": [
                {"source": "A", "target": "B", "label": "curated-ab"},
                {"source": "B", "target": "C", "label": "curated-bc"},
                {"source": "C", "target": "D", "label": "bridge-cd", "inferred": True},
            ],
        },
    )
    graph = pathway_seeker._load(graph_path)

    curated_score = pathway_seeker.score_path(graph, ["A", "B", "C"])
    inferred_score = pathway_seeker.score_path(graph, ["A", "B", "C", "D"])

    assert inferred_score == pytest.approx(curated_score + 1.0 + pathway_seeker.INFERRED_HOP_PENALTY + pathway_seeker.LENGTH_PENALTY)
    assert pathway_seeker.support_ratio(graph, ["A", "B", "C", "D"]) == pytest.approx(2 / 3)


def test_predict_links_validation_and_cache_audit(tmp_path: Path) -> None:
    """Bridge prediction keeps only valid cross-component links and caches prompt plus raw result."""
    graph_path = _write_graph(
        tmp_path,
        {
            "nodes": [{"id": "A", "label": "alpha"}, {"id": "B"}, {"id": "C"}, {"id": "D"}],
            "edges": [
                {"source": "A", "target": "B", "label": "curated-ab"},
                {"source": "C", "target": "D", "label": "curated-cd"},
            ],
        },
    )
    graph = pathway_seeker._load(graph_path)
    calls = []

    def llm(prompt: str, **kwargs):
        calls.append(prompt)
        return {
            "links": [
                {"source": "A", "target": "C", "confidence": 0.9, "reason": "named mechanism", "mechanism": "bridge"},
                {"source": "A", "target": "Z", "confidence": 0.9, "reason": "bad", "mechanism": "bad"},
                {"source": "A", "target": "B", "confidence": 0.9, "reason": "existing", "mechanism": "bad"},
                {"source": "A", "target": "C", "confidence": 0.1, "reason": "weak", "mechanism": "bad"},
                {"source": "B", "target": "D", "confidence": 0.8, "reason": "", "mechanism": "missing reason"},
            ]
        }

    first = pathway_seeker.predict_links(graph, "A", "C", llm, cache_dir=tmp_path)
    second = pathway_seeker.predict_links(graph, "A", "C", llm, cache_dir=tmp_path)

    assert first == second
    assert first == [
        {
            "source": "A",
            "target": "C",
            "confidence": 0.9,
            "reason": "named mechanism",
            "mechanism": "bridge",
            "reaction_id": "",
            "direction": "",
            "evidence_status": "hypothesized",
        }
    ]
    assert len(calls) == 1
    cache_files = list(tmp_path.glob("bridge_*.json"))
    assert len(cache_files) == 1
    cached = json.loads(cache_files[0].read_text())
    assert "prompt" in cached
    assert "raw_result" in cached
    assert cached["accepted_edges"] == first


def test_connected_but_cutoff_guard_does_not_bridge(tmp_path: Path) -> None:
    """Connected endpoints outside the search budget return a budget reason without calling the LLM."""
    graph_path = _write_graph(
        tmp_path,
        {
            "nodes": [{"id": node} for node in ["A", "B", "C", "D"]],
            "edges": [
                {"source": "A", "target": "B", "label": "ab"},
                {"source": "B", "target": "C", "label": "bc"},
                {"source": "C", "target": "D", "label": "cd"},
            ],
        },
    )

    result = pathway_seeker.pathway_path(
        graph_path,
        "A",
        "D",
        cutoff=2,
        llm=RaisingLlm(),
    )

    assert result["found"] is False
    assert result["reason"] == "connected_but_no_path_within_search_budget"
    assert "no bridge was hypothesized" in result["provenance_summary"]


def test_explain_path_uses_labels_and_falls_back_to_ids(tmp_path: Path) -> None:
    """Human-readable path text uses node labels where present and raw ids otherwise."""
    graph_path = _write_graph(
        tmp_path,
        {
            "nodes": [{"id": "foo", "label": "Foo compound"}, {"id": "bar"}],
            "edges": [{"source": "foo", "target": "bar", "label": "foo to bar"}],
        },
    )
    graph = pathway_seeker._load(graph_path)

    explanation = pathway_seeker.explain_path(graph, ["foo", "bar"])

    assert "foo (Foo compound)" in explanation
    assert "bar" in explanation
    assert "curated hop" in explanation
