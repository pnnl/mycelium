"""Query and hypothesize over flat metabolic-network JSON graphs.

Strategy: load the curated graph as the source of truth, preserve all parallel
reaction labels, and rank simple paths by a small linear cost function. When a
source and target live in different connected components, an injected LLM can
propose a few missing cross-component links between existing nodes; those links
are added only to an augmented copy and are always returned as hypothesized.

Entry points: summary(), neighbors(), pathway_path(), and the legacy path()
compatibility wrapper. Tests and callers may also use score_path(),
support_ratio(), predict_links(), augment_graph(), explain_path(), and
evaluate_path().

Scope: the module assumes only the flat JSON shape already used by OPAL. It does
not assume KEGG identifiers, organism, node types, or a multilayer pathway graph.
"""

from __future__ import annotations

import hashlib
import json
from collections import deque
from pathlib import Path
from typing import Any, Callable

import networkx as nx

INFERRED_HOP_PENALTY = 2.0
LENGTH_PENALTY = 0.1
LP_WEIGHT_SCALE = 10.0
LP_MIN_CONFIDENCE = 0.32
LP_MAX_LINKS = 10
HUB_PENALTY = 2.0
CURATED_PLAUSIBILITY = 1.0

DEFAULT_RUBRIC: dict[str, Any] = {
    "criteria": {
        "knowledge_support": {
            "weight": 0.35,
            "desc": "Is each connection grounded in real biochemistry or curated evidence?",
        },
        "scientific_reasoning": {
            "weight": 0.30,
            "desc": "Does the explanation give a mechanism rather than just listing nodes?",
        },
        "biochemical_feasibility": {
            "weight": 0.25,
            "desc": "Is the route chemically plausible and free of meaningless hub shortcuts?",
        },
        "inferred_links_penalty": {
            "weight": -0.20,
            "desc": "Penalty for steps supported only by hypothesized links.",
        },
    },
}

_GRAPH_CACHE: dict[str, dict[str, Any]] = {}


def _canonical_json(raw: dict[str, Any]) -> str:
    return json.dumps(raw, sort_keys=True, separators=(",", ":"))


def _edge_key(source: str, target: str, directed: bool) -> tuple[str, str]:
    if directed:
        return (source, target)
    return tuple(sorted((source, target)))


def _node_text(node: dict[str, Any]) -> str:
    label = node.get("label") or node.get("name") or node.get("description")
    if label:
        return f"{node['id']} ({label})"
    return str(node["id"])


def _component_id(nodes: set[str]) -> str:
    payload = "\n".join(sorted(nodes))
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def _directed_from_raw(raw: dict[str, Any], edges: list[dict[str, Any]]) -> bool:
    if raw.get("directed") is True:
        return True
    return any(edge.get("directed") is True for edge in edges)


def _build_graph(
    graph_path: Path,
    raw: dict[str, Any],
    *,
    content_hash: str | None = None,
) -> dict[str, Any]:
    nodes_list = raw.get("nodes", [])
    edges_list = raw.get("edges", [])
    if not nodes_list:
        raise ValueError(f"{graph_path}: no nodes in graph")

    nodes: dict[str, dict[str, Any]] = {str(n["id"]): dict(n) for n in nodes_list}
    directed = _directed_from_raw(raw, edges_list)
    graph: nx.Graph | nx.DiGraph = nx.DiGraph() if directed else nx.Graph()
    graph.add_nodes_from(nodes.keys())

    edge_records: dict[tuple[str, str], list[dict[str, Any]]] = {}
    adj: dict[str, list[tuple[str, str]]] = {}

    for edge in edges_list:
        source = str(edge["source"])
        target = str(edge["target"])
        label = str(edge.get("label", ""))
        weight = float(edge.get("weight", 1.0))
        inferred = bool(edge.get("inferred", False))
        record = {
            "source": source,
            "target": target,
            "label": label,
            "weight": weight,
            "inferred": inferred,
            "reason": edge.get("reason", ""),
            "confidence": edge.get("confidence"),
            "reaction_id": edge.get("reaction_id"),
            "mechanism": edge.get("mechanism"),
            "evidence_status": edge.get("evidence_status", "hypothesized" if inferred else "curated"),
        }
        key = _edge_key(source, target, directed)
        edge_records.setdefault(key, []).append(record)
        graph.add_edge(source, target)
        adj.setdefault(source, []).append((target, label))
        if not directed:
            adj.setdefault(target, []).append((source, label))

    component_graph = graph.to_undirected() if directed else graph
    components = [set(c) for c in nx.connected_components(component_graph)]
    node_to_component: dict[str, str] = {}
    component_by_id: dict[str, set[str]] = {}
    for component in components:
        stable_id = _component_id(component)
        component_by_id[stable_id] = component
        for node_id in component:
            node_to_component[node_id] = stable_id

    degree = dict(component_graph.degree())
    return {
        "file": graph_path.name,
        "path": graph_path,
        "nodes": nodes,
        "edges": [dict(e) for e in edges_list],
        "directed": directed,
        "nx": graph,
        "adj": adj,
        "edge_records": edge_records,
        "components": components,
        "component_by_id": component_by_id,
        "node_to_component": node_to_component,
        "degree": degree,
        "graph_content_hash": content_hash or hashlib.sha256(_canonical_json(raw).encode()).hexdigest(),
    }


def _load(graph_path: Path) -> dict[str, Any]:
    key = str(graph_path.resolve())
    if key in _GRAPH_CACHE:
        return _GRAPH_CACHE[key]
    if not graph_path.exists():
        raise FileNotFoundError(f"pathway graph not found: {graph_path}")

    raw = json.loads(graph_path.read_text())
    content_hash = hashlib.sha256(_canonical_json(raw).encode()).hexdigest()
    loaded = _build_graph(graph_path, raw, content_hash=content_hash)
    _GRAPH_CACHE[key] = loaded
    return loaded


def _records_for_hop(graph: dict[str, Any], source: str, target: str) -> list[dict[str, Any]]:
    key = _edge_key(source, target, graph["directed"])
    records = graph["edge_records"].get(key, [])
    if records or not graph["directed"]:
        return records
    return graph["edge_records"].get((source, target), [])


def _best_record(records: list[dict[str, Any]]) -> dict[str, Any]:
    curated = [record for record in records if not record.get("inferred")]
    candidates = curated or records
    return min(candidates, key=lambda record: float(record.get("weight", 1.0)))


def _hop_details(graph: dict[str, Any], source: str, target: str) -> dict[str, Any]:
    records = _records_for_hop(graph, source, target)
    if not records:
        return {
            "from": source,
            "to": target,
            "inferred": True,
            "reaction": "",
            "edge_labels": [],
            "weight": 1.0,
            "reason": "missing edge in graph",
        }

    best = _best_record(records)
    labels = [record.get("label", "") for record in records if record.get("label", "")]
    hop = {
        "from": source,
        "to": target,
        "inferred": bool(best.get("inferred")),
        "reaction": labels[0] if labels else "",
        "edge_labels": labels,
        "weight": float(best.get("weight", 1.0)),
    }
    for key in ("reason", "confidence", "reaction_id", "mechanism", "evidence_status"):
        if best.get(key) not in (None, ""):
            hop[key] = best[key]
    return hop


def _path_to_result(
    graph: dict[str, Any],
    nodes: list[str],
    *,
    hub_degree_threshold: int | None = None,
) -> dict[str, Any]:
    hops = [
        _hop_details(graph, nodes[index], nodes[index + 1])
        for index in range(len(nodes) - 1)
    ]
    reactions = [hop.get("reaction", "") for hop in hops]
    return {
        "compounds": nodes,
        "reactions": reactions,
        "n_hops": len(hops),
        "hops": hops,
        "score": score_path(graph, nodes, hub_degree_threshold=hub_degree_threshold),
        "support_ratio": support_ratio(graph, nodes),
        "n_inferred_hops": sum(1 for hop in hops if hop.get("inferred")),
    }


def summary(graph_path: Path) -> dict[str, Any]:
    graph = _load(graph_path)
    top_hubs = sorted(graph["degree"].items(), key=lambda item: (-item[1], item[0]))[:10]
    component_sizes = [len(component) for component in graph["components"]]
    return {
        "file": graph_path.name,
        "n_nodes": len(graph["nodes"]),
        "n_edges": len(graph["edges"]),
        "sample_node_ids": list(graph["nodes"].keys())[:10],
        "n_components": len(component_sizes),
        "largest_component_size": max(component_sizes) if component_sizes else 0,
        "n_singletons": sum(1 for size in component_sizes if size == 1),
        "top_hubs": [{"node": node, "degree": degree} for node, degree in top_hubs],
        "directed": graph["directed"],
        "graph_content_hash": graph["graph_content_hash"],
    }


def neighbors(
    graph_path: Path,
    compound: str,
    max_hops: int = 1,
    limit: int = 200,
) -> dict[str, Any]:
    graph = _load(graph_path)
    if compound not in graph["nodes"]:
        return {
            "file": graph_path.name,
            "compound": compound,
            "found": False,
            "reason": "compound id not in graph",
        }

    visited: dict[str, int] = {compound: 0}
    frontier: deque[tuple[str, int]] = deque([(compound, 0)])
    result: list[dict[str, Any]] = []
    while frontier:
        current, depth = frontier.popleft()
        if depth >= max_hops:
            continue
        for neighbor, label in graph["adj"].get(current, []):
            if neighbor in visited:
                continue
            visited[neighbor] = depth + 1
            hop = _hop_details(graph, current, neighbor)
            result.append({
                "compound": neighbor,
                "hop": depth + 1,
                "via": current,
                "edge_label": label,
                "edge_labels": hop.get("edge_labels", [label]),
                "inferred": hop.get("inferred", False),
            })
            frontier.append((neighbor, depth + 1))
            if len(result) >= limit:
                break
        if len(result) >= limit:
            break

    return {
        "file": graph_path.name,
        "compound": compound,
        "found": True,
        "max_hops": max_hops,
        "n_neighbors": len(result),
        "truncated": len(result) >= limit,
        "neighbors": result,
    }


def score_path(
    graph: dict[str, Any],
    path_nodes: list[str] | dict[str, Any],
    *,
    hub_degree_threshold: int | None = None,
) -> float:
    nodes = path_nodes.get("compounds", []) if isinstance(path_nodes, dict) else path_nodes
    if len(nodes) <= 1:
        return LENGTH_PENALTY * len(nodes)

    cost = 0.0
    for source, target in zip(nodes[:-1], nodes[1:]):
        hop = _hop_details(graph, source, target)
        cost += float(hop.get("weight", 1.0))
        if hop.get("inferred"):
            cost += INFERRED_HOP_PENALTY
        if hub_degree_threshold is not None:
            if graph["degree"].get(target, 0) > hub_degree_threshold:
                cost += HUB_PENALTY
    return cost + LENGTH_PENALTY * len(nodes)


def support_ratio(graph: dict[str, Any], path_nodes: list[str] | dict[str, Any]) -> float:
    nodes = path_nodes.get("compounds", []) if isinstance(path_nodes, dict) else path_nodes
    if len(nodes) <= 1:
        return 1.0
    hops = [_hop_details(graph, source, target) for source, target in zip(nodes[:-1], nodes[1:])]
    curated_hops = sum(1 for hop in hops if not hop.get("inferred"))
    return curated_hops / len(hops)


def _enumerate_path_results(
    graph: dict[str, Any],
    source: str,
    target: str,
    *,
    cutoff: int,
    max_paths: int,
    hub_degree_threshold: int | None = None,
) -> tuple[list[dict[str, Any]], bool]:
    raw_paths = list(nx.all_simple_paths(graph["nx"], source, target, cutoff=cutoff))
    raw_paths.sort(key=lambda nodes: score_path(
        graph,
        list(nodes),
        hub_degree_threshold=hub_degree_threshold,
    ))
    truncated = len(raw_paths) > max_paths
    results = [
        _path_to_result(
            graph,
            list(nodes),
            hub_degree_threshold=hub_degree_threshold,
        )
        for nodes in raw_paths[:max_paths]
    ]
    return results, truncated


def _base_not_found(graph_path: Path, source: str, target: str, reason: str) -> dict[str, Any]:
    return {
        "file": graph_path.name,
        "source": source,
        "target": target,
        "found": False,
        "reason": reason,
        "answer_path": [],
        "paths": [],
        "evidence_level": "none",
        "support_ratio": 0.0,
        "n_inferred_hops": 0,
        "plausibility_score": 0.0,
        "score_basis": "no_path",
        "pending_validation": False,
        "provenance_summary": "No path was found in the curated or augmented graph.",
    }


def _curated_response(
    graph_path: Path,
    source: str,
    target: str,
    paths: list[dict[str, Any]],
    *,
    cutoff: int,
    truncated: bool,
) -> dict[str, Any]:
    best = paths[0]
    return {
        "file": graph_path.name,
        "source": source,
        "target": target,
        "found": True,
        "n_paths": len(paths),
        "cutoff": cutoff,
        "truncated": truncated,
        "answer_path": best["compounds"],
        "paths": paths,
        "evidence_level": "curated",
        "support_ratio": 1.0,
        "n_inferred_hops": 0,
        "plausibility_score": CURATED_PLAUSIBILITY,
        "score_basis": "curated_provenance_default",
        "pending_validation": False,
        "provenance_summary": (
            f"Computed entirely from the curated pathway graph; "
            f"{best['n_hops']}/{best['n_hops']} hops are curated."
        ),
    }


def _mixed_response(
    graph_path: Path,
    source: str,
    target: str,
    paths: list[dict[str, Any]],
    *,
    cutoff: int,
    truncated: bool,
    evaluation: dict[str, Any],
) -> dict[str, Any]:
    best = paths[0]
    total_hops = best["n_hops"]
    inferred_hops = best["n_inferred_hops"]
    curated_hops = total_hops - inferred_hops
    evidence_level = "hypothesized" if curated_hops == 0 else "mixed_curated_and_hypothesized"
    score = evaluation.get("plausibility_score")
    if score is None:
        score = evaluation.get("score", 0.0)
    return {
        "file": graph_path.name,
        "source": source,
        "target": target,
        "found": True,
        "n_paths": len(paths),
        "cutoff": cutoff,
        "truncated": truncated,
        "answer_path": best["compounds"],
        "paths": paths,
        "evidence_level": evidence_level,
        "support_ratio": best["support_ratio"],
        "n_inferred_hops": inferred_hops,
        "plausibility_score": float(score or 0.0),
        "score_basis": "llm_rubric_with_inferred_hops",
        "pending_validation": inferred_hops > 0,
        "provenance_summary": (
            f"Computed from the curated pathway graph plus {inferred_hops} "
            f"hypothesized bridge{'s' if inferred_hops != 1 else ''}; "
            f"{curated_hops}/{total_hops} hops are curated."
        ),
        "evaluation": evaluation,
    }


def _component_context(graph: dict[str, Any], component_id: str, focal: str, *, limit: int = 30) -> list[str]:
    component = sorted(graph["component_by_id"].get(component_id, set()))
    degree = graph["degree"]
    ordered = [focal] + [node for node in component if node != focal]
    ordered = sorted(set(ordered), key=lambda node: (node != focal, -degree.get(node, 0), node))
    lines = []
    for node_id in ordered[:limit]:
        lines.append(_node_text(graph["nodes"][node_id]))
    if len(component) > limit:
        lines.append(f"... {len(component) - limit} additional nodes omitted for prompt budget")
    return lines


def _local_edges(graph: dict[str, Any], component_id: str, *, limit: int = 40) -> list[str]:
    component = graph["component_by_id"].get(component_id, set())
    lines = []
    seen: set[tuple[str, str, str]] = set()
    for edge in graph["edges"]:
        source = str(edge["source"])
        target = str(edge["target"])
        if source not in component or target not in component:
            continue
        label = str(edge.get("label", ""))
        item = (source, target, label)
        if item in seen:
            continue
        seen.add(item)
        lines.append(f"{source} -- {target}: {label}")
        if len(lines) >= limit:
            break
    if len(seen) >= limit:
        lines.append("... additional edges omitted for prompt budget")
    return lines


def _bridge_prompt(graph: dict[str, Any], source: str, target: str) -> str:
    source_component = graph["node_to_component"][source]
    target_component = graph["node_to_component"][target]
    payload = {
        "task": (
            "Propose missing direct biochemical links between existing node ids "
            "that would bridge the source component to the target component."
        ),
        "rules": [
            "Return only JSON.",
            "Use only node ids listed below; do not invent new nodes.",
            "Only propose cross-component links.",
            "Each link needs source, target, confidence, reason, and mechanism or reaction_id.",
        ],
        "source": source,
        "target": target,
        "source_component_nodes": _component_context(graph, source_component, source),
        "target_component_nodes": _component_context(graph, target_component, target),
        "source_component_edges": _local_edges(graph, source_component),
        "target_component_edges": _local_edges(graph, target_component),
        "output_schema": {
            "links": [
                {
                    "source": "existing node id",
                    "target": "existing node id",
                    "confidence": "0..1",
                    "reason": "short biochemical rationale",
                    "mechanism": "named mechanism, if known",
                    "reaction_id": "reaction id, if known",
                    "direction": "optional",
                }
            ]
        },
    }
    return json.dumps(payload, indent=2)


def _parse_llm_json(raw: Any) -> Any:
    if isinstance(raw, (dict, list)):
        return raw
    text = str(raw).strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.startswith("json"):
            text = text[4:].strip()
    return json.loads(text)


def _cache_file(
    graph: dict[str, Any],
    source_component: str,
    target_component: str,
    cache_dir: Path,
    *,
    min_confidence: float,
    max_links: int,
) -> Path:
    key_payload = {
        "graph_content_hash": graph["graph_content_hash"],
        "source_component": source_component,
        "target_component": target_component,
        "min_confidence": min_confidence,
        "max_links": max_links,
    }
    key = hashlib.sha256(_canonical_json(key_payload).encode()).hexdigest()
    return cache_dir / f"bridge_{key}.json"


def _normalize_link_candidates(parsed: Any) -> list[dict[str, Any]]:
    if isinstance(parsed, list):
        return [item for item in parsed if isinstance(item, dict)]
    if isinstance(parsed, dict):
        links = parsed.get("links") or parsed.get("predicted_edges") or parsed.get("edges") or []
        return [item for item in links if isinstance(item, dict)]
    return []


def _valid_predicted_edge(
    graph: dict[str, Any],
    candidate: dict[str, Any],
    source_component: str,
    target_component: str,
    *,
    min_confidence: float,
) -> dict[str, Any] | None:
    source = str(candidate.get("source", ""))
    target = str(candidate.get("target", ""))
    if source not in graph["nodes"] or target not in graph["nodes"]:
        return None
    source_id = graph["node_to_component"].get(source)
    target_id = graph["node_to_component"].get(target)
    if source_id == target_id:
        return None
    if {source_id, target_id} != {source_component, target_component}:
        return None
    if _records_for_hop(graph, source, target):
        return None
    try:
        confidence = float(candidate.get("confidence", 0.0))
    except (TypeError, ValueError):
        return None
    if confidence < min_confidence:
        return None
    reason = str(candidate.get("reason", "")).strip()
    mechanism = str(candidate.get("mechanism", "")).strip()
    reaction_id = str(candidate.get("reaction_id", "")).strip()
    if not reason or (not mechanism and not reaction_id):
        return None
    return {
        "source": source,
        "target": target,
        "confidence": confidence,
        "reason": reason,
        "mechanism": mechanism,
        "reaction_id": reaction_id,
        "direction": candidate.get("direction", ""),
        "evidence_status": "hypothesized",
    }


def predict_links(
    graph: dict[str, Any],
    source: str,
    target: str,
    llm: Callable[..., Any] | None,
    *,
    max_links: int = LP_MAX_LINKS,
    min_confidence: float = LP_MIN_CONFIDENCE,
    cache_dir: Path | str | None = None,
) -> list[dict[str, Any]]:
    if llm is None:
        return []
    source_component = graph["node_to_component"].get(source)
    target_component = graph["node_to_component"].get(target)
    if not source_component or not target_component or source_component == target_component:
        return []

    cache_path: Path | None = None
    if cache_dir is not None:
        cache_root = Path(cache_dir)
        cache_root.mkdir(parents=True, exist_ok=True)
        cache_path = _cache_file(
            graph,
            source_component,
            target_component,
            cache_root,
            min_confidence=min_confidence,
            max_links=max_links,
        )
        if cache_path.exists():
            cached = json.loads(cache_path.read_text())
            return cached.get("accepted_edges", [])

    prompt = _bridge_prompt(graph, source, target)
    raw_result = llm(
        prompt,
        sys_prompt=(
            "You predict missing biochemical graph links. Return strict JSON only. "
            "Use only existing node ids from the prompt."
        ),
        parse_json=True,
        reasoning_effort="medium",
    )
    parsed = _parse_llm_json(raw_result)
    accepted: list[dict[str, Any]] = []
    seen: dict[tuple[str, str], dict[str, Any]] = {}
    for candidate in _normalize_link_candidates(parsed):
        valid = _valid_predicted_edge(
            graph,
            candidate,
            source_component,
            target_component,
            min_confidence=min_confidence,
        )
        if not valid:
            continue
        key = tuple(sorted((valid["source"], valid["target"])))
        if key not in seen or valid["confidence"] > seen[key]["confidence"]:
            seen[key] = valid
    accepted = sorted(seen.values(), key=lambda edge: edge["confidence"], reverse=True)[:max_links]

    if cache_path is not None:
        cache_path.write_text(json.dumps({
            "prompt": prompt,
            "raw_result": raw_result,
            "accepted_edges": accepted,
        }, indent=2, default=str))
    return accepted


def augment_graph(
    graph: dict[str, Any],
    predicted: list[dict[str, Any]],
    *,
    weight_scale: float = LP_WEIGHT_SCALE,
) -> dict[str, Any]:
    edges = [dict(edge) for edge in graph["edges"]]
    best_by_pair: dict[tuple[str, str], dict[str, Any]] = {}
    for edge in predicted:
        key = tuple(sorted((str(edge["source"]), str(edge["target"]))))
        if key not in best_by_pair or float(edge["confidence"]) > float(best_by_pair[key]["confidence"]):
            best_by_pair[key] = edge

    for edge in best_by_pair.values():
        confidence = float(edge["confidence"])
        edges.append({
            "source": edge["source"],
            "target": edge["target"],
            "label": edge.get("reaction_id") or edge.get("mechanism") or "hypothesized bridge",
            "weight": 1.0 / max(confidence * weight_scale, 1e-3),
            "inferred": True,
            "reason": edge.get("reason", ""),
            "confidence": confidence,
            "reaction_id": edge.get("reaction_id", ""),
            "mechanism": edge.get("mechanism", ""),
            "evidence_status": "hypothesized",
        })

    raw = {
        "directed": graph["directed"],
        "nodes": list(graph["nodes"].values()),
        "edges": edges,
    }
    return _build_graph(graph["path"], raw, content_hash=graph["graph_content_hash"])


def explain_path(graph: dict[str, Any], path_data: dict[str, Any] | list[str]) -> str:
    nodes = path_data.get("compounds", []) if isinstance(path_data, dict) else path_data
    if not nodes:
        return "NO_PATH"

    lines: list[str] = []
    for index, node_id in enumerate(nodes):
        lines.append(f"{index}. Node {_node_text(graph['nodes'][node_id])}")
        if index >= len(nodes) - 1:
            continue
        hop = _hop_details(graph, node_id, nodes[index + 1])
        marker = "hypothesized" if hop.get("inferred") else "curated"
        reaction = hop.get("reaction") or hop.get("mechanism") or "no reaction label"
        reason = f" Reason: {hop['reason']}" if hop.get("reason") else ""
        lines.append(f"   {marker} hop to {nodes[index + 1]} via {reaction}.{reason}")
    return "\n".join(lines)


def evaluate_path(
    path_text: str,
    llm: Callable[..., Any] | None,
    *,
    rubric: dict[str, Any] = DEFAULT_RUBRIC,
    context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if llm is None:
        return {
            "plausibility_score": 0.0,
            "subscores": {},
            "diagnostics": {"reason": "no llm supplied for inferred-hop scoring"},
            "explanation": "Path contains hypothesized links and was not LLM-scored.",
        }

    prompt = json.dumps({
        "task": "Score the biological plausibility of this pathway.",
        "path": path_text,
        "context": context or {},
        "rubric": rubric,
        "output_schema": {
            "plausibility_score": "0..1",
            "subscores": "criterion scores",
            "diagnostics": "brief caveats",
            "explanation": "short explanation",
        },
    }, indent=2)
    raw = llm(
        prompt,
        sys_prompt="You are a senior systems-biology reviewer. Return strict JSON only.",
        parse_json=True,
        reasoning_effort="medium",
    )
    parsed = _parse_llm_json(raw)
    if not isinstance(parsed, dict):
        raise ValueError("evaluate_path llm returned non-object JSON")
    score = parsed.get("plausibility_score", parsed.get("score", 0.0))
    try:
        parsed["plausibility_score"] = max(0.0, min(1.0, float(score)))
    except (TypeError, ValueError):
        parsed["plausibility_score"] = 0.0
    parsed.setdefault("subscores", {})
    parsed.setdefault("diagnostics", {})
    parsed.setdefault("explanation", "")
    return parsed


def pathway_path(
    graph_path: Path,
    source: str,
    target: str,
    *,
    cutoff: int = 5,
    max_paths: int = 5,
    hub_degree_threshold: int | None = None,
    llm: Callable[..., Any] | None = None,
    cache_dir: Path | str | None = None,
) -> dict[str, Any]:
    graph = _load(graph_path)
    if source not in graph["nodes"]:
        return _base_not_found(graph_path, source, target, "source compound not in graph")
    if target not in graph["nodes"]:
        return _base_not_found(graph_path, source, target, "target compound not in graph")
    if source == target:
        path_result = _path_to_result(graph, [source], hub_degree_threshold=hub_degree_threshold)
        return _curated_response(
            graph_path,
            source,
            target,
            [path_result],
            cutoff=cutoff,
            truncated=False,
        )

    curated_paths, truncated = _enumerate_path_results(
        graph,
        source,
        target,
        cutoff=cutoff,
        max_paths=max_paths,
        hub_degree_threshold=hub_degree_threshold,
    )
    if curated_paths:
        return _curated_response(
            graph_path,
            source,
            target,
            curated_paths,
            cutoff=cutoff,
            truncated=truncated,
        )

    source_component = graph["node_to_component"].get(source)
    target_component = graph["node_to_component"].get(target)
    if source_component == target_component:
        result = _base_not_found(
            graph_path,
            source,
            target,
            "connected_but_no_path_within_search_budget",
        )
        result["cutoff"] = cutoff
        result["message"] = f"no simple path within {cutoff} hops"
        result["provenance_summary"] = (
            "The endpoints are in the same curated component, but no path was "
            "found within the search budget; no bridge was hypothesized."
        )
        return result

    predicted = predict_links(
        graph,
        source,
        target,
        llm,
        cache_dir=cache_dir,
    )
    if not predicted:
        result = _base_not_found(
            graph_path,
            source,
            target,
            f"no simple path within {cutoff} hops and no bridge predicted",
        )
        result["cutoff"] = cutoff
        result["bridge_attempted"] = llm is not None
        return result

    augmented = augment_graph(graph, predicted)
    bridged_paths, bridged_truncated = _enumerate_path_results(
        augmented,
        source,
        target,
        cutoff=cutoff,
        max_paths=max_paths,
        hub_degree_threshold=hub_degree_threshold,
    )
    if not bridged_paths:
        result = _base_not_found(
            graph_path,
            source,
            target,
            f"bridges predicted but no simple path within {cutoff} hops",
        )
        result["predicted_edges"] = predicted
        return result

    evaluation = evaluate_path(
        explain_path(augmented, bridged_paths[0]),
        llm,
        context={
            "source": source,
            "target": target,
            "n_inferred_hops": bridged_paths[0]["n_inferred_hops"],
            "support_ratio": bridged_paths[0]["support_ratio"],
        },
    )
    response = _mixed_response(
        graph_path,
        source,
        target,
        bridged_paths,
        cutoff=cutoff,
        truncated=bridged_truncated,
        evaluation=evaluation,
    )
    response["predicted_edges"] = predicted
    return response


def path(
    graph_path: Path,
    source: str,
    target: str,
    cutoff: int = 5,
    max_paths: int = 5,
) -> dict[str, Any]:
    """Compatibility wrapper for the original PathwaySeeker path primitive."""
    result = pathway_path(
        graph_path,
        source,
        target,
        cutoff=cutoff,
        max_paths=max_paths,
        llm=None,
    )
    if not result["found"] and result.get("reason") == "connected_but_no_path_within_search_budget":
        result["reason"] = f"no simple path within {cutoff} hops"
    return result
