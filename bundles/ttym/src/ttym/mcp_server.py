"""
MCP server exposing the BioCyc client as tools.

Thin wrapper: one shared authenticated session, the four Tier-1 tools,
and not-found converted to a structured signal (never an exception) so the
agent can report absence rather than confabulate.

Run:  uv run mcp_server.py
"""

from __future__ import annotations

from pathlib import Path

from dotenv import load_dotenv
from fastmcp import FastMCP

from ttym.biocyc_client import (
    _VALID_XMLQUERY_FNS,
    VALID_RELATIONS,
    BioCycClient,
    BioCycError,
    ObjectNotFoundError,
)

load_dotenv(Path(__file__).resolve().parents[2] / ".env")

mcp = FastMCP("biocyc")

# one shared client for the life of the server (login is lazy, reused)
_client: BioCycClient | None = None


def _get_client() -> BioCycClient:
    """Return the singleton BioCyc client, creating it on first access."""
    global _client
    if _client is None:
        _client = BioCycClient()
    return _client


@mcp.tool()
def search_biocyc(
    query: str, orgid: str = "ECOLI", object_class: str = "Genes"
) -> dict:
    """Resolve a name, gene symbol, or accession to BioCyc frame IDs.

    Use this FIRST to find an object's frame_id before retrieving details.
    object_class is one of: Genes, Proteins, Compounds, Pathways, Reactions.
    An empty results list means the object is NOT PRESENT in this database.
    """
    try:
        results = _get_client().search_biocyc(
            query, orgid=orgid, object_class=object_class
        )
    except BioCycError as e:
        return {"error": str(e), "results": []}
    return {"results": results, "found": bool(results)}


@mcp.tool()
def get_biocyc_object(
    frame_id: str, orgid: str = "ECOLI", detail: str = "full"
) -> dict:
    """Retrieve the full annotation of one BioCyc object by frame_id.

    Returns name, synonyms, function comment, references (PMIDs/DOIs),
    EC number, cellular locations, chemical formula, and a citation url.
    If the frame does not exist, returns {"found": false}.
    """
    try:
        obj = _get_client().get_biocyc_object(frame_id, orgid=orgid, detail=detail)
    except ObjectNotFoundError:
        return {"found": False, "frame_id": frame_id, "orgid": orgid}
    except BioCycError as e:
        return {"error": str(e)}
    return {"found": True, **obj}


@mcp.tool()
def get_related_objects(frame_id: str, relation: str, orgid: str = "ECOLI") -> dict:
    """Traverse a relationship from one object to a set of related objects.

    Use for multi-hop questions, e.g. pathway->genes, complex->subunits,
    reaction->enzymes. `relation` must be one of the allowed values below.
    Returns lightweight refs (frame_id, name, synonyms, url) for each member;
    an empty list means the relation has no members.

    Allowed relations:
      gene:     all-products-of-gene (returns translation monomer, distinct from gene-to-proteins)
      complex:  monomers-of-protein
      operon:   transcription-unit-genes, transcription-units-of-gene

    For metabolic/regulatory traversals use query_biovelo instead.
    """
    if relation not in VALID_RELATIONS:
        return {
            "error": f"invalid relation {relation!r}; "
            f"allowed: {sorted(VALID_RELATIONS)}",
            "results": [],
        }
    try:
        results = _get_client().get_related_objects(
            frame_id, relation=relation, orgid=orgid
        )
    except ObjectNotFoundError:
        return {"found": False, "frame_id": frame_id, "results": []}
    except BioCycError as e:
        return {"error": str(e), "results": []}
    return {"results": results, "found": bool(results)}


@mcp.tool()
def query_biovelo(
    fn: str,
    frame_id: str,
    orgid: str = "ECOLI",
    detail: str = "low",
) -> dict:
    """Query a BioCyc object's biological relationships using the BioVelo xmlquery endpoint.

    `fn` must be one of the 20 allowed traversal functions:
      gene-to-reactions, gene-to-proteins, gene-to-pathways, gene-to-compounds,
      genes-in-same-operon, genes-regulating-gene, genes-regulated-by-gene,
      pathway-to-reactions, pathway-to-genes, pathway-to-proteins, pathway-to-compounds,
      reaction-to-genes, reaction-to-proteins, reaction-to-pathways, reaction-to-compounds,
      protein-to-genes, protein-to-reactions, protein-to-pathways, protein-to-compounds,
      containers-of.

    Use detail='full' for *-to-reactions to get EC numbers and substrate lists.
    Returns {"results": [...], "found": bool, "warnings": [...]}.
    """
    if fn not in _VALID_XMLQUERY_FNS:
        return {
            "error": f"fn {fn!r} not allowed; use one of: {sorted(_VALID_XMLQUERY_FNS)}",
            "results": [],
        }
    if detail not in {"low", "full"}:
        return {"error": "detail must be 'low' or 'full'", "results": []}
    try:
        results, warnings = _get_client()._xmlquery(fn, orgid, frame_id, detail=detail)
        return {"results": results, "found": bool(results), "warnings": warnings}
    except (BioCycError, ValueError) as e:
        return {"error": str(e), "results": []}


@mcp.tool()
def get_kb_version(orgid: str = "ECOLI") -> dict:
    """Return the BioCyc knowledge-base version for a database (provenance/health check)."""
    try:
        return {"kb_version": _get_client().get_kb_version(orgid=orgid)}
    except BioCycError as e:
        return {"error": str(e)}


if __name__ == "__main__":
    mcp.run()
