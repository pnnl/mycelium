"""Declare OPAL capabilities, runtime audiences, and specialist packs.

The registry separates the stable cross-domain Mycelium kernel and routine
analysis tools from capabilities that belong only to an installed specialist
pack. Public clients see the kernel, direct cross-domain analysis, and one
generic investigation entry point; investigators receive the specialist tools
selected for their workspace. Definitions and implementations remain in
``tool_executors`` while this module owns membership and pack policy.

Use ``capabilities_for`` for fixed runtime surfaces and
``background_capabilities`` for a workspace-resolved investigator surface.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable


MCP_PUBLIC = "mcp_public"
BACKGROUND = "background"
CHAT = "chat"

SHARED_SPECIALIST = "shared_specialist"
TABULAR_ANALYSIS = "tabular_analysis"
PATHWAY_GRAPH = "pathway_graph"
BIOCYC = "biocyc"
GENOME_SCALE_MODELING = "genome_scale_modeling"
AFM_PFM = "afm_pfm"

SPECIALIST_PACKS = frozenset(
    {TABULAR_ANALYSIS, PATHWAY_GRAPH, BIOCYC, GENOME_SCALE_MODELING, AFM_PFM}
)
DEFAULT_SPECIALIST_PACKS = frozenset({TABULAR_ANALYSIS, PATHWAY_GRAPH, BIOCYC})

_SPECIALIST_INSTRUCTIONS: dict[str, tuple[str, ...]] = {
    TABULAR_ANALYSIS: (
        "Call get_schema before an analysis tool reads a tabular file and report draft-role uncertainty.",
        "For signed differential results, analyze enrichment separately by direction before any combined overview.",
        "For a large enrichment feature set, write the JSON ID list to a file and pass protein_ids_file; never omit both protein_ids_json and protein_ids_file, and do not repeat an invalid call.",
        "If enrichment returns too few concrete terms, try another defensible annotation vocabulary and label the evidence precisely; spell out Gene Ontology (GO) when reporting GO evidence.",
    ),
    PATHWAY_GRAPH: (
        "Treat curated workspace graphs as authoritative inputs; never rebuild or repair them unless explicitly requested.",
        "Label every inferred pathway hop as a hypothesis pending validation and preserve the returned provenance summary.",
    ),
    BIOCYC: (
        "When BioCyc is the requested source, preserve its source links and distinguish an absent record from an access limitation.",
    ),
    GENOME_SCALE_MODELING: (
        "Use genome_scale_modeling for every quantitative FBA, pFBA, FVA, or MICOM claim; never substitute run_python heuristics for a solver receipt.",
        "Resolve the requested catalog model exactly before execution and report missing or ambiguous model names instead of selecting a neighbor.",
        "A pFBA zero belongs to one parsimonious solution; call FVA and require both returned bounds to be zero before saying a reaction is forced to zero.",
    ),
    AFM_PFM: (
        "Use afm_pfm for every value read from a raw .ibw PFM image; never parse .ibw files with run_python.",
        "Identify a frame by date folder plus file name, and use the frame maps to learn what a frame shows before reading it.",
        "To see a frame, ask afm_pfm for its orientation or height-difference figure, then open the returned outputs/afm_pfm/figures/ path with inspect_image op='vision'.",
    ),
}


@dataclass(frozen=True)
class CapabilitySpec:
    """Runtime audiences and optional specialist pack for one capability."""

    audiences: frozenset[str]
    specialist_pack: str | None = None


def _spec(*audiences: str, specialist_pack: str | None = None) -> CapabilitySpec:
    return CapabilitySpec(frozenset(audiences), specialist_pack)


_CAPABILITIES: dict[str, CapabilitySpec] = {
    # Stable cross-domain public kernel.
    "get_upload_link": _spec(MCP_PUBLIC),
    "get_download_link": _spec(MCP_PUBLIC),
    "get_file_explorer_link": _spec(MCP_PUBLIC),
    "confirm_schema": _spec(MCP_PUBLIC),
    "file_profile": _spec(MCP_PUBLIC),
    "store_write": _spec(MCP_PUBLIC, BACKGROUND),
    "store_read": _spec(MCP_PUBLIC, BACKGROUND),
    "store_summary": _spec(MCP_PUBLIC, CHAT),
    "search_findings": _spec(MCP_PUBLIC, CHAT),
    "get_finding": _spec(MCP_PUBLIC, CHAT),
    "get_project_memory": _spec(MCP_PUBLIC, CHAT),
    "get_scientific_model": _spec(MCP_PUBLIC, BACKGROUND, CHAT),
    "get_context": _spec(MCP_PUBLIC, CHAT),
    "discover": _spec(MCP_PUBLIC, BACKGROUND, CHAT),
    "read_entries": _spec(MCP_PUBLIC, BACKGROUND, CHAT),
    "get_network_context": _spec(MCP_PUBLIC, BACKGROUND, CHAT),
    "get_context_evidence": _spec(MCP_PUBLIC, CHAT),
    "workspace_files": _spec(MCP_PUBLIC),
    "inspect_image": _spec(MCP_PUBLIC, BACKGROUND),
    "inspect_document": _spec(MCP_PUBLIC, BACKGROUND),
    "tag_entry": _spec(MCP_PUBLIC),
    "review_entry": _spec(MCP_PUBLIC),
    "run_pollinate": _spec(MCP_PUBLIC),
    "literature_search": _spec(MCP_PUBLIC, BACKGROUND),
    "run_investigation": _spec(MCP_PUBLIC),
    "session_start": _spec(MCP_PUBLIC),
    "session_end": _spec(MCP_PUBLIC),
    "session_mark_idle": _spec(MCP_PUBLIC),
    "session_record_turn": _spec(MCP_PUBLIC),

    # Shared investigator primitives. These are never advertised directly to
    # the outer client, but every selected specialist pack may rely on them.
    "get_schema": _spec(BACKGROUND, specialist_pack=SHARED_SPECIALIST),
    "run_python": _spec(BACKGROUND, specialist_pack=SHARED_SPECIALIST),
    "store_get": _spec(BACKGROUND, CHAT, specialist_pack=SHARED_SPECIALIST),

    # Cross-domain deterministic analysis remains direct so routine work does
    # not pay for a nested investigator loop. The investigator receives the
    # same tools when a larger workflow needs to compose them.
    "analyze_schema": _spec(
        MCP_PUBLIC, BACKGROUND, specialist_pack=TABULAR_ANALYSIS,
    ),
    "run_pca": _spec(MCP_PUBLIC, BACKGROUND, specialist_pack=TABULAR_ANALYSIS),
    "run_differential": _spec(
        MCP_PUBLIC, BACKGROUND, specialist_pack=TABULAR_ANALYSIS,
    ),
    "run_enrichment": _spec(BACKGROUND, specialist_pack=TABULAR_ANALYSIS),
    "find_features_by_annotation": _spec(
        BACKGROUND,
        specialist_pack=TABULAR_ANALYSIS,
    ),
    "run_correlation": _spec(
        MCP_PUBLIC, BACKGROUND, specialist_pack=TABULAR_ANALYSIS,
    ),
    "run_temporal_clustering": _spec(
        MCP_PUBLIC,
        BACKGROUND,
        specialist_pack=TABULAR_ANALYSIS,
    ),
    "pathway_summary": _spec(BACKGROUND, specialist_pack=PATHWAY_GRAPH),
    "pathway_neighbors": _spec(BACKGROUND, specialist_pack=PATHWAY_GRAPH),
    "pathway_path": _spec(BACKGROUND, specialist_pack=PATHWAY_GRAPH),
    "biocyc_query": _spec(BACKGROUND, specialist_pack=BIOCYC),
    "genome_scale_modeling": _spec(
        BACKGROUND,
        specialist_pack=GENOME_SCALE_MODELING,
    ),
    "afm_pfm": _spec(BACKGROUND, specialist_pack=AFM_PFM),
}


def capabilities_for(audience: str) -> frozenset[str]:
    """Return every capability assigned to one fixed runtime audience."""
    return frozenset(
        name
        for name, spec in _CAPABILITIES.items()
        if audience in spec.audiences
    )


def background_capabilities(
    enabled_specialist_packs: Iterable[str] | None = None,
) -> frozenset[str]:
    """Resolve investigator tools for selected packs plus shared primitives.

    ``None`` preserves the legacy tabular, pathway-graph, and BioCyc selection;
    genome-scale modeling requires an explicit opt-in.
    An explicit iterable is validated and may be empty for a workspace whose
    investigator should receive only shared storage/schema primitives.
    """
    enabled = (
        DEFAULT_SPECIALIST_PACKS
        if enabled_specialist_packs is None
        else frozenset(enabled_specialist_packs)
    )
    unknown = enabled - SPECIALIST_PACKS
    if unknown:
        raise ValueError(f"Unknown specialist capability pack(s): {sorted(unknown)}")

    allowed_packs = enabled | {SHARED_SPECIALIST}
    return frozenset(
        name
        for name, spec in _CAPABILITIES.items()
        if BACKGROUND in spec.audiences
        and (
            spec.specialist_pack is None
            or spec.specialist_pack in allowed_packs
        )
    )


def specialist_pack_for(capability_name: str) -> str | None:
    """Return the installed specialist pack owning a capability, if any."""
    return _CAPABILITIES[capability_name].specialist_pack


def specialist_instructions(
    enabled_specialist_packs: Iterable[str] | None = None,
) -> tuple[str, ...]:
    """Return ordered prompt constraints owned by the selected packs."""
    enabled = (
        DEFAULT_SPECIALIST_PACKS
        if enabled_specialist_packs is None
        else frozenset(enabled_specialist_packs)
    )
    unknown = enabled - SPECIALIST_PACKS
    if unknown:
        raise ValueError(f"Unknown specialist capability pack(s): {sorted(unknown)}")
    instructions: list[str] = []
    for pack in sorted(enabled):
        instructions.extend(_SPECIALIST_INSTRUCTIONS.get(pack, ()))
    return tuple(instructions)


def normalize_specialist_finding(
    content: str,
    enabled_specialist_packs: Iterable[str] | None = None,
) -> str:
    """Apply selected packs' deterministic terminology contracts."""
    enabled = (
        DEFAULT_SPECIALIST_PACKS
        if enabled_specialist_packs is None
        else frozenset(enabled_specialist_packs)
    )
    if TABULAR_ANALYSIS not in enabled or "Gene Ontology" in content:
        return content
    return re.sub(
        r"\bGO\b(?=\s+(?:enrichment|term|terms)\b)",
        "Gene Ontology (GO)",
        content,
        count=1,
    )
