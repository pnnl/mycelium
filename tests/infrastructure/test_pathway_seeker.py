"""Component tests for opal.agentic_analysis.pathway_seeker — pure graph logic, no LLM."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytestmark = pytest.mark.gate

from opal.agentic_analysis import pathway_seeker


@pytest.fixture
def tiny_graph(tmp_path: Path) -> Path:
    """The undirected chain A-B-C-D and an unconnected Z.

    Neither the file order nor the label order of the reactions follows the
    chain, and the C-D reaction is stored from D to C.
    """
    g = {
        "nodes": [
            {"id": "A", "origin": "proteomics"},
            {"id": "B", "origin": "proteomics"},
            {"id": "C", "origin": "proteomics"},
            {"id": "D", "origin": "proteomics"},
            {"id": "Z", "origin": "proteomics"},
        ],
        "edges": [
            {"source": "D", "target": "C", "label": "R002 - D <=> C"},
            {"source": "A", "target": "B", "label": "R003 - A <=> B"},
            {"source": "B", "target": "C", "label": "R001 - B <=> C"},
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


def test_neighbors_multi_hop(tmp_path: Path):
    """Each compound within three hops of A is listed once, at its shortest hop.

    A-B-C-D-E is a ring, so C and D can each be reached in two hops one way
    round and three hops the other. F hangs off D, and Z is unconnected. Every
    row names the preceding compound and the reaction on the shortest route.
    G joins C by two reactions and D by one, so it has three equally short
    routes; it still gets one row, which may name any of them.
    """
    g = {
        "nodes": [{"id": x, "origin": "test"} for x in "ABCDEFGZ"],
        "edges": [
            {"source": "A", "target": "B", "label": "rAB"},
            {"source": "B", "target": "C", "label": "rBC"},
            {"source": "C", "target": "D", "label": "rCD"},
            {"source": "D", "target": "E", "label": "rDE"},
            {"source": "E", "target": "A", "label": "rEA"},
            {"source": "D", "target": "F", "label": "rDF"},
            {"source": "C", "target": "G", "label": "rCG1"},
            {"source": "C", "target": "G", "label": "rCG2"},
            {"source": "D", "target": "G", "label": "rDG"},
        ],
    }
    gp = tmp_path / "ring.json"
    gp.write_text(json.dumps(g))
    pathway_seeker._GRAPH_CACHE.clear()
    r = pathway_seeker.neighbors(gp, "A", max_hops=3)
    rows = [(n["compound"], n["hop"], n["via"], n["edge_label"]) for n in r["neighbors"]]
    g_rows = [row for row in rows if row[0] == "G"]
    other_rows = [row for row in rows if row[0] != "G"]
    assert sorted(other_rows) == [
        ("B", 1, "A", "rAB"),
        ("C", 2, "B", "rBC"),
        ("D", 2, "E", "rDE"),
        ("E", 1, "A", "rEA"),
        ("F", 3, "D", "rDF"),
    ]
    assert len(g_rows) == 1
    assert g_rows[0] in [("G", 3, "C", "rCG1"), ("G", 3, "C", "rCG2"), ("G", 3, "D", "rDG")]


def test_neighbors_unknown_compound(tiny_graph: Path):
    r = pathway_seeker.neighbors(tiny_graph, "QQQ", max_hops=1)
    assert r["found"] is False


def test_path_simple(tiny_graph: Path):
    """The only A-to-D route lists its reactions in travel order, hop by hop."""
    r = pathway_seeker.path(tiny_graph, "A", "D")
    assert r["found"] is True
    assert r["n_paths"] == 1
    p0 = r["paths"][0]
    assert p0["compounds"] == ["A", "B", "C", "D"]
    assert p0["n_hops"] == 3
    ab, bc, cd = "R003 - A <=> B", "R001 - B <=> C", "R002 - D <=> C"
    assert p0["reactions"] == [ab, bc, cd]
    steps = [(h["from"], h["to"], h["reaction"], h["edge_labels"]) for h in p0["hops"]]
    assert steps == [("A", "B", ab, [ab]), ("B", "C", bc, [bc]), ("C", "D", cd, [cd])]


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
    """A limit of three over eight A-to-B routes returns three different routes, flagged truncated."""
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
    # The routes cost the same, so any three of the eight are acceptable.
    all_routes = {("A", f"M{i}", "B") for i in range(8)}
    returned = [tuple(p["compounds"]) for p in r["paths"]]
    assert len(returned) == 3
    assert len(set(returned)) == 3
    assert set(returned) <= all_routes


def test_missing_file(tmp_path: Path):
    pathway_seeker._GRAPH_CACHE.clear()
    with pytest.raises(FileNotFoundError):
        pathway_seeker.summary(tmp_path / "nope.json")
