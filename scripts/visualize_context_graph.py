"""Render the context graph defined in docs/issues/context-graph.md (commit a1be50d)
over a real workspace's knowledge_store + session logs, lightly enriched with
imagined narrative edges (Entity mentions, surfaced_to, addresses, Pipeline) so
every node/edge type in the spec is exercised. Writes interactive HTML + PNG.

Usage: python scripts/visualize_context_graph.py
"""
from __future__ import annotations

import json
import os
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from glob import glob
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
from pyvis.network import Network

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT / "store" / "prod"
OUT_DIR = ROOT / "store" / "cli" / "context_graph_viz"

# Node-type palette. Mirrors the spec's entity table.
TYPE_COLORS = {
    "User":        "#e74c3c",
    "Session":     "#34495e",
    "Dataset":     "#16a085",
    "Statement":   "#3498db",
    "Observation": "#9b59b6",
    "ToolCall":    "#7f8c8d",
    "TaskScope":   "#f39c12",
    "Entity":      "#2ecc71",
    "Condition":   "#d35400",
    "Timepoint":   "#c0392b",
    "Pipeline":    "#1abc9c",
}

EDGE_COLORS = {
    "authored":        "#e74c3c",
    "participates_in": "#34495e",
    "produced_in":     "#34495e",
    "derived_from":    "#8e44ad",
    "produced_by":     "#7f8c8d",
    "executed_in":     "#7f8c8d",
    "about":           "#16a085",
    "mentions":        "#2ecc71",
    "references":      "#d35400",
    "addresses":       "#f39c12",
    "produced":        "#f39c12",
    "queued_for":      "#f39c12",
    "surfaced_to":     "#e67e22",
    "applies_to":      "#1abc9c",
}


@dataclass
class Node:
    id: str
    kind: str
    label: str
    title: str  # tooltip
    imagined: bool = False


@dataclass
class Edge:
    src: str
    dst: str
    rel: str
    title: str = ""
    imagined: bool = False


@dataclass
class Graph:
    nodes: dict[str, Node] = field(default_factory=dict)
    edges: list[Edge] = field(default_factory=list)

    def add_node(self, node: Node) -> None:
        # Allow overwrite only for User nodes (we may upgrade label).
        if node.id in self.nodes and self.nodes[node.id].kind != node.kind:
            raise ValueError(f"node {node.id} kind conflict: {self.nodes[node.id].kind} vs {node.kind}")
        self.nodes[node.id] = node

    def add_edge(self, edge: Edge) -> None:
        if edge.src not in self.nodes:
            raise ValueError(f"edge src missing: {edge.src} (rel={edge.rel})")
        if edge.dst not in self.nodes:
            raise ValueError(f"edge dst missing: {edge.dst} (rel={edge.rel})")
        self.edges.append(edge)


def _truncate(s: str, n: int = 220) -> str:
    s = s.replace("\n", " ")
    return s if len(s) <= n else s[: n - 3] + "..."


def _content_text(entry: dict) -> str:
    c = entry.get("content", "")
    # Some entries store JSON-as-string; pretty-print the question if so.
    if isinstance(c, str) and c.startswith("{") and "question" in c:
        try:
            return json.loads(c).get("question", c)
        except Exception:
            return c
    return c


def load_entries() -> list[dict]:
    path = WORKSPACE / "knowledge_store.jsonl"
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def load_sessions() -> list[dict]:
    sessions = []
    for f in sorted(glob(str(WORKSPACE / "sessions" / "*" / "*.jsonl"))):
        rel = Path(f).relative_to(WORKSPACE / "sessions")
        user_id = rel.parts[0]
        session_id = rel.parts[1].replace(".jsonl", "")
        events = [json.loads(l) for l in Path(f).read_text().splitlines() if l.strip()]
        sessions.append(
            {
                "user_id": user_id,
                "session_id": session_id,
                "path": f,
                "events": events,
                "n_turns": sum(1 for e in events if e.get("event") == "turn"),
                "started_at": next((e.get("timestamp") for e in events if e.get("event") == "session_start"), None),
                "ended_at": next((e.get("timestamp") for e in reversed(events) if e.get("event") == "session_end"), None),
            }
        )
    return sessions


def build_graph(entries: list[dict], sessions: list[dict]) -> Graph:
    g = Graph()

    # ---- Users (from observed source_user values) ----
    users = sorted({e.get("source_user", "system") for e in entries})
    for u in users:
        role = {"jeff": "experimentalist (proteomics)",
                "lummy": "computational biologist (lipidomics+metabolomics)",
                "system": "AI agent"}[u]
        g.add_node(Node(id=f"user::{u}", kind="User", label=u, title=f"User: {u}\nRole: {role}"))

    # ---- Sessions ----
    for s in sessions:
        sid = s["session_id"]
        g.add_node(
            Node(
                id=f"session::{sid}",
                kind="Session",
                label=sid[5:13],  # MM-DDTHH
                title=(
                    f"Session {sid}\n"
                    f"User: {s['user_id']}\n"
                    f"Turns: {s['n_turns']}\n"
                    f"Started: {s['started_at']}"
                ),
            )
        )
        g.add_edge(Edge(src=f"user::{s['user_id']}", dst=f"session::{sid}", rel="participates_in"))

    # ---- Conditions + Timepoints (collected from dataset entries) ----
    conditions, timepoints = set(), set()
    for e in entries:
        meta = e.get("metadata", {}) or {}
        for c in meta.get("conditions", []) or []:
            conditions.add(str(c))
        for t in meta.get("timepoints", []) or []:
            timepoints.add(str(t))
    for c in sorted(conditions):
        g.add_node(Node(id=f"cond::{c}", kind="Condition", label=c, title=f"Condition: {c}"))
    for t in sorted(timepoints, key=lambda x: float(x)):
        g.add_node(Node(id=f"tp::{t}", kind="Timepoint", label=f"{t}h", title=f"Timepoint: {t} hours"))

    # ---- Entries: Datasets, Observations+ToolCalls, Statements, TaskScopes ----
    # Heuristic for matching an entry to a session: (user, nearest-by-timestamp).
    sessions_by_user: dict[str, list[dict]] = defaultdict(list)
    for s in sessions:
        sessions_by_user[s["user_id"]].append(s)

    def session_for(entry: dict) -> str | None:
        u = entry.get("source_user")
        ts = entry.get("timestamp")
        cands = sessions_by_user.get(u, [])
        if not cands or not ts:
            return None
        # Pick the session whose started_at <= ts and ts < started_at + ~4h, else nearest.
        best, best_dt = None, None
        for s in cands:
            if not s["started_at"]:
                continue
            dt = abs((_iso(ts) - _iso(s["started_at"])).total_seconds())
            if best_dt is None or dt < best_dt:
                best, best_dt = s, dt
        return f"session::{best['session_id']}" if best else None

    for e in entries:
        et = e["entry_type"]
        eid = e["entry_id"]
        u = e.get("source_user", "system")
        meta = e.get("metadata", {}) or {}
        content = _content_text(e)

        if et == "dataset":
            file_ref = meta.get("file", eid)
            short = file_ref.rsplit("/", 1)[-1]
            g.add_node(
                Node(
                    id=f"ds::{eid}",
                    kind="Dataset",
                    label=short.replace(".csv", "").replace("PPI_", "")[:28],
                    title=f"Dataset: {file_ref}\n{_truncate(content, 300)}",
                )
            )
            for c in meta.get("conditions", []) or []:
                g.add_edge(Edge(src=f"ds::{eid}", dst=f"cond::{c}", rel="references"))
            for t in meta.get("timepoints", []) or []:
                g.add_edge(Edge(src=f"ds::{eid}", dst=f"tp::{t}", rel="references"))
            continue

        if et == "observation":
            tool = (meta.get("computation") or {}).get("tool", meta.get("analysis_type", "tool"))
            tc_id = f"tc::{eid}"
            obs_id = f"obs::{eid}"
            g.add_node(
                Node(
                    id=tc_id,
                    kind="ToolCall",
                    label=tool,
                    title=f"ToolCall: {tool}\nInputs: {_truncate(json.dumps((meta.get('computation') or {}).get('inputs', {})), 200)}",
                )
            )
            g.add_node(
                Node(
                    id=obs_id,
                    kind="Observation",
                    label=f"obs/{tool}",
                    title=f"Observation by {u}\n{_truncate(content, 300)}",
                )
            )
            g.add_edge(Edge(src=f"user::{u}", dst=obs_id, rel="authored"))
            g.add_edge(Edge(src=obs_id, dst=tc_id, rel="produced_by"))
            sess = session_for(e)
            if sess:
                g.add_edge(Edge(src=tc_id, dst=sess, rel="executed_in"))
                g.add_edge(Edge(src=obs_id, dst=sess, rel="produced_in"))
            for ds_path in meta.get("dataset_refs", []) or []:
                ds_id = _dataset_node_id_for_path(ds_path, entries)
                if ds_id:
                    g.add_edge(Edge(src=obs_id, dst=ds_id, rel="about"))
            continue

        if et == "background_task":
            ts_id = f"task::{eid}"
            consumer = meta.get("consumer", u)
            g.add_node(
                Node(
                    id=ts_id,
                    kind="TaskScope",
                    label=meta.get("title", "background task")[:28],
                    title=f"TaskScope (consumer={consumer})\n{_truncate(content, 300)}",
                )
            )
            if f"user::{consumer}" in g.nodes:
                g.add_edge(Edge(src=ts_id, dst=f"user::{consumer}", rel="queued_for"))
            continue

        # Remaining types: human-authored statements (or system findings).
        # Spec: Statement = human-authored. System findings are Observations.
        if u == "system":
            obs_id = f"obs::{eid}"
            g.add_node(
                Node(
                    id=obs_id,
                    kind="Observation",
                    label=f"system::{et}",
                    title=f"System {et}\n{_truncate(content, 300)}",
                )
            )
            g.add_edge(Edge(src=f"user::system", dst=obs_id, rel="authored"))
            for df in e.get("derived_from", []) or []:
                ref = _resolve_entry_node(df, entries)
                if ref and ref in g.nodes:
                    g.add_edge(Edge(src=obs_id, dst=ref, rel="derived_from"))
        else:
            st_id = f"stmt::{eid}"
            # entry_type → canonical user-facing hashtag label.
            # Note: entry_type=hypothesis maps to #idea (user-tag);
            # entry_type=open_question maps to #question.
            tag_map = {
                "finding":        "#result",
                "hypothesis":     "#idea",
                "interpretation": "#idea",
                "open_question":  "#question",
            }
            tag = tag_map.get(et, "#note")
            g.add_node(
                Node(
                    id=st_id,
                    kind="Statement",
                    label=f"{tag} ({u})",
                    title=f"Statement {tag} by {u}\n{_truncate(content, 300)}",
                )
            )
            g.add_edge(Edge(src=f"user::{u}", dst=st_id, rel="authored"))
            sess = session_for(e)
            if sess:
                g.add_edge(Edge(src=st_id, dst=sess, rel="produced_in"))
            for df in e.get("derived_from", []) or []:
                ref = _resolve_entry_node(df, entries)
                if ref and ref in g.nodes:
                    g.add_edge(Edge(src=st_id, dst=ref, rel="derived_from"))

    # ---- Enrichment for storytelling (every node clearly marked imagined) ----
    enrich(g, entries)

    return g


def _iso(s: str):
    from datetime import datetime
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def _dataset_node_id_for_path(path: str, entries: list[dict]) -> str | None:
    base = path.rsplit("/", 1)[-1]
    for e in entries:
        if e["entry_type"] == "dataset" and base in (e.get("metadata", {}) or {}).get("file", ""):
            return f"ds::{e['entry_id']}"
    return None


def _resolve_entry_node(eid: str, entries: list[dict]) -> str | None:
    for e in entries:
        if e["entry_id"] == eid:
            et = e["entry_type"]
            if et == "dataset":
                return f"ds::{eid}"
            if et == "observation":
                return f"obs::{eid}"
            if et == "background_task":
                return f"task::{eid}"
            if e.get("source_user") == "system":
                return f"obs::{eid}"
            return f"stmt::{eid}"
    return None


def enrich(g: Graph, entries: list[dict]) -> None:
    """Add Entity nodes, mentions edges, a surfaced_to chain, an addresses edge,
    and a Pipeline registration. Each enriched node carries (imagined) in tooltip.
    """
    # Pick a few real protein/lipid names from the corpus and from common Yarrowia biology.
    entities = [
        ("DGA1",  "protein",    "Diacylglycerol acyltransferase — terminal TAG biosynthesis step in Y. lipolytica."),
        ("ACL1",  "protein",    "ATP-citrate lyase — channels mitochondrial citrate to cytosolic acetyl-CoA for lipid synthesis."),
        ("FAS1",  "protein",    "Fatty acid synthase — committed step of de novo lipogenesis."),
        ("ceramide",        "lipid",   "Sphingolipid class implicated in oxidative-stress signaling."),
        ("phosphatidylcholine", "lipid",   "Major membrane lipid; remodels under nitrogen limitation."),
        ("gluconeogenesis", "pathway", "Carbon-flux reroute observed under DO oscillation."),
    ]
    for name, kind, blurb in entities:
        eid = f"ent::{name}"
        g.add_node(
            Node(
                id=eid,
                kind="Entity",
                label=name,
                title=f"Entity ({kind}): {name}\n{blurb}\n(imagined — entity extraction is Phase 4 work)",
                imagined=True,
            )
        )

    # mentions edges: pick real Statements/Observations and link to plausible Entities.
    # Match by simple keyword presence in entry content.
    keyword_map = {
        "ceramide":             "ent::ceramide",
        "phosphatidylcholine":  "ent::phosphatidylcholine",
        "gluconeogenesis":      "ent::gluconeogenesis",
        "lipid":                "ent::DGA1",
        "TAG":                  "ent::DGA1",
        "fatty acid":           "ent::FAS1",
        "redox":                "ent::ACL1",
        "oxidative":            "ent::ACL1",
    }
    for e in entries:
        text = (_content_text(e) or "").lower()
        node_id = _resolve_entry_node(e["entry_id"], entries)
        if not node_id or node_id not in g.nodes:
            continue
        for kw, ent_id in keyword_map.items():
            if kw in text:
                g.add_edge(Edge(src=node_id, dst=ent_id, rel="mentions",
                                title=f"keyword: '{kw}' (imagined extraction)", imagined=True))
                break  # one per entry to keep the picture readable

    # Pipeline node + applies_to (imagined Lummy registration for lipidomics).
    if "ds::pipe_lipidomics" not in g.nodes:
        g.add_node(
            Node(
                id="pipe::lipidomics_qc",
                kind="Pipeline",
                label="lipidomics_qc",
                title=(
                    "Pipeline: lipidomics_qc\n"
                    "Owner: lummy\n"
                    "Tool chain: load → normalize → differential → enrichment\n"
                    "(imagined — registered via #pipeline statement, Phase 3 work)"
                ),
                imagined=True,
            )
        )
        # Edge from Lummy as author of the registration:
        g.add_edge(Edge(src="user::lummy", dst="pipe::lipidomics_qc", rel="authored", imagined=True))
        # applies_to a lipidomics-flavored dataset if we have one; else any dataset.
        ds_targets = [n for n in g.nodes.values() if n.kind == "Dataset"]
        if ds_targets:
            g.add_edge(Edge(src="pipe::lipidomics_qc", dst=ds_targets[0].id, rel="applies_to", imagined=True))

    # Pick an open_question by Jeff and a system finding to wire surfaced_to + addresses.
    jeff_q = next((e for e in entries if e["entry_type"] == "open_question" and e.get("source_user") == "jeff"), None)
    sys_finding = next((e for e in entries if e["entry_type"] == "finding" and e.get("source_user") == "system"), None)
    any_task = next((e for e in entries if e["entry_type"] == "background_task"), None)

    if jeff_q and any_task:
        q_node = f"stmt::{jeff_q['entry_id']}"
        t_node = f"task::{any_task['entry_id']}"
        if q_node in g.nodes and t_node in g.nodes:
            g.add_edge(Edge(src=t_node, dst=q_node, rel="addresses",
                            title="(imagined wiring)", imagined=True))

    if sys_finding:
        f_node = f"obs::{sys_finding['entry_id']}"
        if f_node in g.nodes and "user::lummy" in g.nodes:
            g.add_edge(Edge(src=f_node, dst="user::lummy", rel="surfaced_to",
                            title="surfaced via greeter (imagined)", imagined=True))


def render_pyvis(g: Graph, out_html: Path) -> None:
    net = Network(height="900px", width="100%", directed=True, bgcolor="#0e1117", font_color="white")
    net.barnes_hut(gravity=-12000, central_gravity=0.3, spring_length=160, spring_strength=0.02)

    for n in g.nodes.values():
        color = TYPE_COLORS.get(n.kind, "#888")
        title = n.title + ("\n[imagined enrichment]" if n.imagined else "")
        # User nodes bigger; Sessions, Datasets next.
        size = {"User": 32, "Dataset": 26, "Session": 22, "TaskScope": 22}.get(n.kind, 18)
        shape = {"User": "star", "Dataset": "box", "Session": "ellipse", "Pipeline": "diamond",
                 "Entity": "dot", "Condition": "triangle", "Timepoint": "triangleDown"}.get(n.kind, "dot")
        net.add_node(
            n.id,
            label=n.label,
            title=title,
            color=color,
            size=size,
            shape=shape,
            borderWidth=3 if n.imagined else 1,
            borderWidthSelected=4,
        )

    for e in g.edges:
        color = EDGE_COLORS.get(e.rel, "#aaa")
        dashes = e.imagined
        net.add_edge(
            e.src,
            e.dst,
            label=e.rel,
            title=(e.title or e.rel) + ("\n[imagined]" if e.imagined else ""),
            color=color,
            dashes=dashes,
            arrows="to",
            font={"size": 9, "color": "#cccccc", "strokeWidth": 0},
            smooth={"type": "continuous"},
        )

    # Disable physics buttons but keep stabilization for first render.
    net.set_options("""
    {
      "interaction": {"hover": true, "tooltipDelay": 100},
      "physics": {"stabilization": {"iterations": 200}}
    }
    """)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    net.write_html(str(out_html), notebook=False, open_browser=False)
    _inject_legend(out_html)


def _inject_legend(html_path: Path) -> None:
    legend_items = "".join(
        f'<div><span style="display:inline-block;width:14px;height:14px;background:{c};'
        f'margin-right:6px;border-radius:3px;vertical-align:middle"></span>{k}</div>'
        for k, c in TYPE_COLORS.items()
    )
    legend = f"""
    <div style="position:fixed;top:14px;left:14px;background:rgba(20,22,28,0.92);
                color:#eee;padding:12px 16px;border-radius:8px;font-family:system-ui,sans-serif;
                font-size:12px;line-height:1.6;z-index:9999;max-width:240px;">
      <div style="font-weight:600;margin-bottom:6px;">OPAL Context Graph</div>
      <div style="margin-bottom:6px;font-size:11px;color:#aaa;">
        Real Yarrowia workspace, with imagined entities &amp; cross-user wiring shown as dashed edges.
      </div>
      {legend_items}
    </div>
    """
    text = html_path.read_text()
    html_path.write_text(text.replace("<body>", "<body>" + legend))


def render_png(g: Graph, out_png: Path) -> None:
    G = nx.MultiDiGraph()
    for n in g.nodes.values():
        G.add_node(n.id, kind=n.kind, label=n.label, imagined=n.imagined)
    for e in g.edges:
        G.add_edge(e.src, e.dst, rel=e.rel, imagined=e.imagined)

    pos = nx.spring_layout(G, seed=42, k=1.6, iterations=120)
    fig, ax = plt.subplots(figsize=(20, 14), facecolor="#0e1117")
    ax.set_facecolor("#0e1117")
    ax.set_axis_off()

    # Group nodes by kind for legend + sizing.
    for kind, color in TYPE_COLORS.items():
        ids = [nid for nid, d in G.nodes(data=True) if d["kind"] == kind]
        if not ids:
            continue
        size = {"User": 1400, "Dataset": 900, "Session": 700, "TaskScope": 800}.get(kind, 400)
        nx.draw_networkx_nodes(
            G, pos, nodelist=ids, node_color=color, node_size=size,
            edgecolors="#fff", linewidths=[2.0 if G.nodes[n]["imagined"] else 0.5 for n in ids],
            ax=ax, label=kind,
        )

    # Edges: solid for real, dashed for imagined.
    real = [(u, v) for u, v, d in G.edges(data=True) if not d["imagined"]]
    imag = [(u, v) for u, v, d in G.edges(data=True) if d["imagined"]]
    nx.draw_networkx_edges(G, pos, edgelist=real, edge_color="#888", width=0.7,
                           arrows=True, arrowsize=8, ax=ax, alpha=0.6)
    nx.draw_networkx_edges(G, pos, edgelist=imag, edge_color="#f39c12", width=1.0,
                           arrows=True, arrowsize=10, ax=ax, alpha=0.85, style="dashed")

    # Labels: only for the prominent nodes to avoid clutter.
    label_kinds = {"User", "Dataset", "Session", "TaskScope", "Entity", "Pipeline", "Condition"}
    labels = {nid: d["label"] for nid, d in G.nodes(data=True) if d["kind"] in label_kinds}
    nx.draw_networkx_labels(G, pos, labels=labels, font_size=8, font_color="#eee", ax=ax)

    ax.legend(scatterpoints=1, loc="upper left", fontsize=9, frameon=True,
              facecolor="#1a1d24", edgecolor="#444", labelcolor="#eee")
    ax.set_title("OPAL Context Graph — Yarrowia workspace (real entries) + storytelling enrichment (dashed)",
                 color="#eee", fontsize=13, pad=18)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=140, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def dump_json(g: Graph, out_json: Path) -> None:
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(
        {
            "nodes": [n.__dict__ for n in g.nodes.values()],
            "edges": [e.__dict__ for e in g.edges],
        },
        indent=2,
    ))


def main() -> None:
    entries = load_entries()
    sessions = load_sessions()
    print(f"loaded {len(entries)} entries, {len(sessions)} sessions from {WORKSPACE}")

    g = build_graph(entries, sessions)

    # Referential-integrity sanity check.
    missing = [(e.src, e.rel, e.dst) for e in g.edges if e.src not in g.nodes or e.dst not in g.nodes]
    assert not missing, f"dangling edges: {missing[:5]}"

    by_kind = Counter(n.kind for n in g.nodes.values())
    by_rel = Counter(e.rel for e in g.edges)
    imagined_n = sum(1 for n in g.nodes.values() if n.imagined)
    imagined_e = sum(1 for e in g.edges if e.imagined)
    print(f"\nNodes ({len(g.nodes)}, {imagined_n} imagined): " +
          ", ".join(f"{k}={v}" for k, v in sorted(by_kind.items())))
    print(f"Edges ({len(g.edges)}, {imagined_e} imagined): " +
          ", ".join(f"{k}={v}" for k, v in sorted(by_rel.items())))

    render_pyvis(g, OUT_DIR / "graph.html")
    render_png(g, OUT_DIR / "graph.png")
    dump_json(g, OUT_DIR / "graph.json")
    print(f"\nWrote:\n  {OUT_DIR / 'graph.html'}\n  {OUT_DIR / 'graph.png'}\n  {OUT_DIR / 'graph.json'}")


if __name__ == "__main__":
    main()
