"""Component tests for opal.pathway_seeker — pure graph logic, no LLM."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytestmark = pytest.mark.gate

from opal import pathway_seeker


@pytest.fixture
def tiny_graph(tmp_path: Path) -> Path:
    g = {
        "nodes": [
            {"id": "A", "origin": "proteomics"},
            {"id": "B", "origin": "proteomics"},
            {"id": "C", "origin": "proteomics"},
            {"id": "D", "origin": "proteomics"},
            {"id": "Z", "origin": "proteomics"},
        ],
        "edges": [
            {"source": "A", "target": "B", "label": "R001 - A <=> B"},
            {"source": "B", "target": "C", "label": "R002 - B <=> C"},
            {"source": "C", "target": "D", "label": "R003 - C <=> D"},
        ],
    }
    p = tmp_path / "graph.json"
    p.write_text(json.dumps(g))
    pathway_seeker._GRAPH_CACHE.clear()
    return p


def test_summary(tiny_graph: Path):
    s = pathway_seeker.summary(tiny_graph)
    assert s["n_nodes"] == 5
    assert s["n_edges"] == 3
    assert "A" in s["sample_node_ids"]


def test_neighbors_one_hop(tiny_graph: Path):
    r = pathway_seeker.neighbors(tiny_graph, "B", max_hops=1)
    assert r["found"] is True
    ids = {n["compound"] for n in r["neighbors"]}
    assert ids == {"A", "C"}
    for n in r["neighbors"]:
        assert n["hop"] == 1
        assert "R00" in n["edge_label"]


def test_neighbors_multi_hop(tiny_graph: Path):
    r = pathway_seeker.neighbors(tiny_graph, "A", max_hops=3)
    ids = {n["compound"] for n in r["neighbors"]}
    assert ids == {"B", "C", "D"}


def test_neighbors_unknown_compound(tiny_graph: Path):
    r = pathway_seeker.neighbors(tiny_graph, "QQQ", max_hops=1)
    assert r["found"] is False


def test_path_simple(tiny_graph: Path):
    r = pathway_seeker.path(tiny_graph, "A", "D")
    assert r["found"] is True
    assert r["n_paths"] == 1
    p0 = r["paths"][0]
    assert p0["compounds"] == ["A", "B", "C", "D"]
    assert p0["n_hops"] == 3
    assert len(p0["reactions"]) == 3


def test_path_self(tiny_graph: Path):
    r = pathway_seeker.path(tiny_graph, "B", "B")
    assert r["found"] is True
    assert r["n_paths"] == 1
    assert r["paths"][0]["n_hops"] == 0


def test_path_disconnected(tiny_graph: Path):
    r = pathway_seeker.path(tiny_graph, "A", "Z")
    assert r["found"] is False
    assert "no simple path" in r["reason"]


def test_path_unknown_endpoint(tiny_graph: Path):
    r = pathway_seeker.path(tiny_graph, "QQQ", "A")
    assert r["found"] is False
    assert "source" in r["reason"]


def test_path_cutoff_excludes_too_long(tiny_graph: Path):
    r = pathway_seeker.path(tiny_graph, "A", "D", cutoff=2)
    assert r["found"] is False
    assert "within 2 hops" in r["reason"]


def test_path_multiple_simple_paths(tmp_path: Path):
    # Diamond graph: A-B-D and A-C-D both 2 hops; A-B-C-D is 3 hops.
    g = {
        "nodes": [{"id": x, "origin": "test"} for x in "ABCD"],
        "edges": [
            {"source": "A", "target": "B", "label": "rAB"},
            {"source": "A", "target": "C", "label": "rAC"},
            {"source": "B", "target": "D", "label": "rBD"},
            {"source": "C", "target": "D", "label": "rCD"},
            {"source": "B", "target": "C", "label": "rBC"},
        ],
    }
    gp = tmp_path / "diamond.json"
    gp.write_text(json.dumps(g))
    pathway_seeker._GRAPH_CACHE.clear()
    r = pathway_seeker.path(gp, "A", "D", cutoff=3, max_paths=5)
    assert r["found"] is True
    assert r["n_paths"] >= 2
    # Shortest first.
    hops = [p["n_hops"] for p in r["paths"]]
    assert hops == sorted(hops)
    # Both 2-hop routes (A-B-D and A-C-D) must appear.
    chains = {tuple(p["compounds"]) for p in r["paths"]}
    assert ("A", "B", "D") in chains
    assert ("A", "C", "D") in chains


def test_path_truncation_flag(tmp_path: Path):
    # Build a graph with > max_paths simple paths between A and B.
    edges = []
    nodes = [{"id": "A", "origin": "x"}, {"id": "B", "origin": "x"}]
    for i in range(8):
        mid = f"M{i}"
        nodes.append({"id": mid, "origin": "x"})
        edges.append({"source": "A", "target": mid, "label": f"r_a_{i}"})
        edges.append({"source": mid, "target": "B", "label": f"r_b_{i}"})
    gp = tmp_path / "fan.json"
    gp.write_text(json.dumps({"nodes": nodes, "edges": edges}))
    pathway_seeker._GRAPH_CACHE.clear()
    r = pathway_seeker.path(gp, "A", "B", cutoff=2, max_paths=3)
    assert r["found"] is True
    assert r["n_paths"] == 3
    assert r["truncated"] is True


def test_missing_file(tmp_path: Path):
    pathway_seeker._GRAPH_CACHE.clear()
    with pytest.raises(FileNotFoundError):
        pathway_seeker.summary(tmp_path / "nope.json")
