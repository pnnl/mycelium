"""Offline tests for the ptools-xml parser. Run: uv run pytest test_ptools_xml.py"""

from pathlib import Path

import pytest

from ttym.ptools_parser import (
    _TAG_RE,
    ObjectNotFoundError,
    PToolsXMLError,
    _clean,
    _extract_object,
    parse_object,
    parse_object_list,
    parse_reaction_detail_full,
    parse_xmlquery_response,
)

FIXTURES = Path(__file__).parent / "fixtures"


def load(name: str) -> str:
    return (FIXTURES / f"{name}.xml").read_text()


# --- real fixtures: gene -------------------------------------------------


def test_parse_gene_acnb():
    obj = parse_object(load("gene"))
    assert obj["frame_id"] == "EG12316"
    assert obj["orgid"] == "ECOLI"
    assert obj["object_class"] == "Gene"
    assert obj["common_name"] == "acnB"
    assert set(obj["synonyms"]) >= {"yacJ", "yacI"}
    assert obj["ec_number"] is None
    assert obj["locations"] == []
    assert obj["chemical_formula"] is None
    assert obj["url"] == "https://biocyc.org/ECOLI/NEW-IMAGE?object=EG12316"


def test_gene_comment_does_not_leak_nested():
    """Gene has no direct comment; nested Regulation comments must NOT leak."""
    obj = parse_object(load("gene"))
    assert obj["comment"] == ""


# --- real fixtures: reaction ---------------------------------------------


def test_parse_reaction():
    obj = parse_object(load("reaction"))
    assert obj["frame_id"] == "ACONITATEDEHYDR-RXN"
    assert obj["object_class"] == "Reaction"
    assert obj["url"] == "https://biocyc.org/ECOLI/NEW-IMAGE?object=ACONITATEDEHYDR-RXN"


def test_reaction_comment_html_stripped():
    obj = parse_object(load("reaction"))
    assert obj["comment"]  # has a direct comment
    assert "<" not in obj["comment"]  # tags stripped
    assert ">" not in obj["comment"]
    assert "href" not in obj["comment"]


# --- real fixtures: pathway ----------------------------------------------


def test_parse_pathway():
    obj = parse_object(load("pathway"))
    assert obj["frame_id"] == "ARO-PWY"
    assert obj["object_class"] == "Pathway"
    assert obj["common_name"] == "chorismate biosynthesis I"
    assert "aromatic amino acid biosynthesis" in obj["synonyms"]
    assert obj["url"] == "https://biocyc.org/ECOLI/NEW-IMAGE?object=ARO-PWY"


# --- real fixtures: compound ---------------------------------------------


def test_parse_compound_formula_and_synonyms():
    obj = parse_object(load("compound"))
    assert obj["frame_id"] == "TRP"
    assert obj["orgid"] == "META"
    assert obj["object_class"] == "Compound"
    assert obj["common_name"] == "L-tryptophan"
    assert "tryptophan" in obj["synonyms"]
    assert obj["chemical_formula"] == "C 11 H 12 N 2 O 2"
    assert obj["url"] == "https://biocyc.org/META/NEW-IMAGE?object=TRP"


def test_compound_synonyms_do_not_leak_nested():
    """Nested enzrxn/regulation synonyms must NOT appear in direct synonyms."""
    obj = parse_object(load("compound"))
    assert "DHAP synthase" not in obj["synonyms"]
    assert "anthranilate synthetase" not in obj["synonyms"]


# --- real fixtures: protein ----------------------------------------------


def test_parse_protein_trpb():
    obj = parse_object(load("protein"))
    assert obj["frame_id"] == "TRYPSYN-BPROTEIN"
    assert obj["object_class"] == "Protein"
    assert "TrpB" in obj["synonyms"]
    assert obj["url"] == "https://biocyc.org/ECOLI/NEW-IMAGE?object=TRYPSYN-BPROTEIN"


def test_protein_location_extracted():
    obj = parse_object(load("protein"))
    assert "CCI-CYTOSOL-GN" in obj["locations"]


def test_protein_entity_decoded_in_name():
    """&beta; entity should decode; no raw entities or tags remain."""
    obj = parse_object(load("protein"))
    assert "β" in obj["common_name"] or "beta" in obj["common_name"].lower()
    assert "&" not in obj["common_name"]
    assert "<" not in obj["common_name"]


# --- real fixtures: complex (returned as Protein) ------------------------


def test_parse_complex_is_protein():
    obj = parse_object(load("complex"))
    assert obj["frame_id"] == "CPLX0-1721"
    assert obj["object_class"] == "Protein"  # complexes come back as Protein
    assert obj["common_name"] == "copper/silver export system"
    assert "CusCFBA" in obj["synonyms"]


def test_complex_synonyms_do_not_leak_nested():
    """CusCFBA fixture has many nested synonyms; only direct ones should appear."""
    obj = parse_object(load("complex"))
    assert obj["synonyms"] == ["CusCFBA"]


# --- output shape (applies to every object) ------------------------------

EXPECTED_KEYS = {
    "frame_id",
    "orgid",
    "object_class",
    "common_name",
    "synonyms",
    "comment",
    "references",
    "ec_number",
    "locations",
    "chemical_formula",
    "url",
}


@pytest.mark.parametrize(
    "name", ["gene", "reaction", "pathway", "compound", "protein", "complex"]
)
def test_output_shape_and_types(name):
    obj = parse_object(load(name))
    assert set(obj) == EXPECTED_KEYS
    assert isinstance(obj["synonyms"], list)
    assert all(isinstance(s, str) for s in obj["synonyms"])
    assert isinstance(obj["locations"], list)
    assert isinstance(obj["frame_id"], str) and obj["frame_id"]
    assert isinstance(obj["object_class"], str) and obj["object_class"]


# --- error / malformed ---------------------------------------------------

ERROR_XML = (
    "<?xml version='1.0'?>"
    "<ptools-xml ptools-version='29.5'>"
    "<metadata><num_results>1</num_results></metadata>"
    "<Error orgid='ECOLI' frameid='EG10005'/>"
    "</ptools-xml>"
)

NO_RESULT_XML = (
    "<?xml version='1.0'?>"
    "<ptools-xml><metadata><num_results>0</num_results></metadata></ptools-xml>"
)


def test_error_element_raises_not_found():
    with pytest.raises(ObjectNotFoundError):
        parse_object(ERROR_XML)


def test_no_result_raises():
    with pytest.raises(PToolsXMLError):
        parse_object(NO_RESULT_XML)


def test_malformed_xml_raises():
    with pytest.raises(PToolsXMLError):
        parse_object("<ptools-xml><Gene oops")


# --- _clean helper -------------------------------------------------------


def test_clean_strips_tags():
    assert _clean("Activation of <i>acnB</i> by Cra") == "Activation of acnB by Cra"


def test_clean_decodes_entities():
    assert _clean("subunit &beta;") == "subunit β"
    assert _clean("Cu &amp; Ag") == "Cu & Ag"


def test_clean_collapses_whitespace():
    assert _clean("a\n  b\t c") == "a b c"


# --- references and comments -------------------------------------------------------


def test_reaction_references_extracted():
    """Reaction comment cites Blank 2002 / Gruer 1997 -> PMIDs captured."""
    obj = parse_object(load("reaction"))
    assert "PMID:11782506" in obj["references"]
    assert "PMID:9202458" in obj["references"]


def test_complex_references_extracted():
    """CusCFBA comment is dense with PMIDs -> several captured, deduped, sorted."""
    obj = parse_object(load("complex"))
    assert "PMID:11283292" in obj["references"]
    assert len(obj["references"]) > 5  # comment cites many papers
    assert obj["references"] == sorted(obj["references"])  # sorted
    assert len(obj["references"]) == len(set(obj["references"]))  # deduped


def test_gene_no_direct_comment_no_references():
    """Gene has no direct comment -> empty references (nested ones ignored)."""
    obj = parse_object(load("gene"))
    assert obj["references"] == []


def test_extract_references_pmid_and_doi():
    raw = (
        'see [<a href="http://www.ncbi.nlm.nih.gov/pubmed/29394395">Kim 2018</a>] '
        "doi 10.1093/nar/gky069"
    )
    from ttym.ptools_parser import _extract_references

    refs = _extract_references(raw)
    assert "PMID:29394395" in refs
    assert "DOI:10.1093/nar/gky069" in refs


def test_extract_references_empty():
    from ttym.ptools_parser import _extract_references

    assert _extract_references("") == []
    assert _extract_references("no refs here") == []


# --- traversal / list parsing --------------------------------------------


def test_parse_genes_of_pathway():
    refs = parse_object_list(load("api_genes_of_pathway"))
    assert len(refs) == 10
    ids = {r["frame_id"] for r in refs}
    assert {"EG10074", "EG10078", "EG10079"} <= ids  # aroB, aroF, aroG
    names = {r["common_name"] for r in refs}
    assert "aroB" in names
    # every ref is a well-formed gene ref
    r = refs[0]
    assert r["object_class"] == "Gene"
    assert (
        r["url"] == f"https://biocyc.org/{r['orgid']}/NEW-IMAGE?object={r['frame_id']}"
    )


def test_parse_components_synonyms_present():
    """Complex subunits: the answer (CusC/CusB/CusF) lives in synonyms, and each
    subunit carries its own names only."""
    refs = parse_object_list(load("api_components_of_complex"))
    assert len(refs) == 4
    synonyms = {r["frame_id"]: set(r["synonyms"]) for r in refs}
    assert synonyms == {
        "G6320-MONOMER": {"IbeB", "CusC", "YlcB"},
        "G6322-MONOMER": {"CusB", "YlcD"},
        "G6321-MONOMER": {"CusX", "CusF", "YlcC", "ORF110"},
        "YBDE-MONOMER": {"YbdE"},
    }


def test_parse_enzymes_no_nested_synonym_leak():
    """enzymes-of-reaction returns complexes with nested <catalyzes> synonyms;
    only DIRECT synonyms should appear in each ref."""
    refs = parse_object_list(load("api_enzymes_of_reaction"))
    assert len(refs) == 2
    ids = {r["frame_id"] for r in refs}
    assert {"CPLX0-7761", "CPLX0-7760"} == ids
    # CPLX0-7761's direct synonym is the long bifunctional name;
    # the nested enzrxn synonym "aconitase B" must NOT be in its ref
    cplx = next(r for r in refs if r["frame_id"] == "CPLX0-7761")
    assert "aconitase B" not in cplx["synonyms"]
    assert any("bifunctional" in s for s in cplx["synonyms"])


def test_list_output_shape():
    refs = parse_object_list(load("api_genes_of_pathway"))
    for r in refs:
        assert set(r) == {
            "frame_id",
            "orgid",
            "object_class",
            "common_name",
            "synonyms",
            "url",
        }
        assert isinstance(r["synonyms"], list)


# --- empty / error -------------------------------------------------------

EMPTY_LIST_XML = (
    "<?xml version='1.0'?>"
    "<ptools-xml><metadata><num_results>0</num_results></metadata></ptools-xml>"
)

LIST_ERROR_XML = (
    "<?xml version='1.0'?>"
    "<ptools-xml><metadata><num_results>1</num_results></metadata>"
    "<Error orgid='ECOLI' frameid='EG10005'/></ptools-xml>"
)


def test_parse_list_empty_returns_empty():
    assert parse_object_list(EMPTY_LIST_XML) == []


def test_parse_list_error_raises():
    with pytest.raises(ObjectNotFoundError):
        parse_object_list(LIST_ERROR_XML)


def test_parse_list_malformed_raises():
    with pytest.raises(PToolsXMLError):
        parse_object_list("<ptools-xml><Gene oops")


# --- parse_reaction_detail_full ------------------------------------------


def _first_reaction_el(xml_text: str):
    from defusedxml import ElementTree as ET

    root = ET.fromstring(xml_text)
    return next(c for c in root if c.tag != "metadata")


def test_parse_reaction_detail_full_ec_number():
    el = _first_reaction_el(load("xmlquery_gene_to_reactions"))
    result = parse_reaction_detail_full(el)
    assert result["ec_number"] is not None
    assert result["ec_number"].startswith("EC-")
    assert "\n" not in result["ec_number"]
    assert result["ec_number"] == result["ec_number"].strip()


def _substrate_sides(reaction: dict) -> list[tuple[str, str]]:
    """List every substrate as (side, frame ID), sorted so order does not matter."""
    return sorted((s["side"], s["frame_id"]) for s in reaction["substrate_ids"])


def test_parse_reaction_detail_full_substrate_ids():
    """Tryptophan synthase: every substrate is listed once, on its own side."""
    el = _first_reaction_el(load("xmlquery_gene_to_reactions"))
    result = parse_reaction_detail_full(el)
    assert _substrate_sides(result) == [
        ("left", "INDOLE-3-GLYCEROL-P"),
        ("left", "SER"),
        ("right", "GAP"),
        ("right", "TRP"),
        ("right", "WATER"),
    ]
    assert {s["orgid"] for s in result["substrate_ids"]} == {"ECOLI"}


def test_parse_reaction_detail_full_direction():
    """The direction is the one BioCyc states, with its physiological qualifier."""
    el = _first_reaction_el(load("xmlquery_gene_to_reactions"))
    result = parse_reaction_detail_full(el)
    assert result["direction"] == "PHYSIOL-LEFT-TO-RIGHT"


# --- parse_xmlquery_response ----------------------------------------------


def test_parse_xmlquery_response_reactions():
    """Each of the three reactions keeps its own EC number, direction and sides."""
    results, warnings = parse_xmlquery_response(load("xmlquery_gene_to_reactions"))
    assert len(results) == 3
    reactions = {r["frame_id"]: r for r in results}
    annotation = {r["frame_id"]: (r["ec_number"], r["direction"]) for r in results}
    assert annotation == {
        "TRYPSYN-RXN": ("EC-4.2.1.20", "PHYSIOL-LEFT-TO-RIGHT"),
        "RXN0-2381": ("EC-4.1.2.8", "REVERSIBLE"),
        "RXN0-2382": ("EC-4.2.1.122", "LEFT-TO-RIGHT"),
    }
    # indole is made by the first half reaction and used by the second
    assert _substrate_sides(reactions["RXN0-2381"]) == [
        ("left", "INDOLE-3-GLYCEROL-P"),
        ("right", "GAP"),
        ("right", "INDOLE"),
    ]
    assert _substrate_sides(reactions["RXN0-2382"]) == [
        ("left", "INDOLE"),
        ("left", "SER"),
        ("right", "TRP"),
        ("right", "WATER"),
    ]


def test_parse_xmlquery_response_protein_full():
    """Both proteins come back as full objects, each with its own comment."""
    results, warnings = parse_xmlquery_response(load("xmlquery_gene_to_proteins"))
    assert len(results) == 2
    comments = {r["frame_id"]: r["comment"] for r in results}
    assert set(comments) == {"TRYPSYN", "CPLX0-2401"}
    assert comments["TRYPSYN"].startswith("The physiologically active form")
    assert comments["CPLX0-2401"].startswith("The TrpB polypeptide functions")


def test_parse_xmlquery_response_stubs():
    """The six trp operon genes come back as stubs with their own ID, name and link."""
    results, warnings = parse_xmlquery_response(load("xmlquery_genes_in_same_operon"))
    assert len(results) == 6
    names = {r["frame_id"]: r["common_name"] for r in results}
    assert names == {
        "EG11024": "trpA",
        "EG11025": "trpB",
        "EG11026": "trpC",
        "EG11027": "trpD",
        "EG11028": "trpE",
        "EG11274": "trpL",
    }
    for r in results:
        assert r["url"] == f"https://biocyc.org/ECOLI/NEW-IMAGE?object={r['frame_id']}"
        assert "comment" not in r  # low-detail stub


def test_parse_xmlquery_response_error():
    """The raised error carries the cause that BioCyc reported."""
    from ttym.biocyc_client import BioCycError

    with pytest.raises(BioCycError, match="is not a bound variable at this point"):
        parse_xmlquery_response(load("xmlquery_error"))


def test_parse_xmlquery_response_empty():
    """A valid query with no matches is an empty result with nothing to warn about."""
    results, warnings = parse_xmlquery_response(load("xmlquery_empty"))
    assert results == []
    assert warnings == []
