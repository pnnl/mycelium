"""
Parser for BioCyc ptools-xml single-object and xmlquery responses.

Pure functions, no network. Extracts core annotation fields from a
getxml or xmlquery response body.
"""

from __future__ import annotations

import html
import re

from defusedxml import ElementTree as ET

_TAG_RE = re.compile(r"<[^>]+>")  # strip embedded HTML (from decoded &lt;i&gt; etc.)
_WS_RE = re.compile(r"\s+")
_PMID_RE = re.compile(r"pubmed/(\d+)", re.IGNORECASE)
_DOI_RE = re.compile(r"\b(10\.\d{4,}/[^\s\"'<>]+)")


class PToolsXMLError(RuntimeError):
    """Malformed or unparseable ptools-xml."""


class ObjectNotFoundError(PToolsXMLError):
    """Response indicates the frame does not exist (<Error> element)."""


def parse_object(xml_text: str) -> dict:
    """
    Parse a ptools-xml single-object response into a flat dict.

      {frame_id, orgid, object_class, common_name, synonyms,
       comment, ec_number, locations, chemical_formula, url}

    Raises:
                ObjectNotFoundError: If an <Error> element is present.
                PToolsXMLError: If malformed or no usable object.
    """
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as e:
        raise PToolsXMLError(f"Could not parse ptools-xml: {e}") from e

    obj = _first_result_element(root)
    if obj is None:
        raise PToolsXMLError("No result element found in ptools-xml.")
    if obj.tag == "Error":
        raise ObjectNotFoundError(
            f"Object not found: orgid={obj.get('orgid')} frameid={obj.get('frameid')}"
        )
    return _extract_object(obj)


def parse_object_list(xml_text: str) -> list[dict]:
    """
    Parse an apixml (traversal) response into a list of lightweight refs.

    Returns [] when the result set is empty.

    Raises:
                ObjectNotFoundError: If the response is an <Error> element.
                PToolsXMLError: If malformed.
    """
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as e:
        raise PToolsXMLError(f"Could not parse ptools-xml: {e}") from e

    children = [c for c in root if c.tag != "metadata"]
    if not children:
        return []  # empty result set (valid absence signal)
    if children[0].tag == "Error":
        err = children[0]
        raise ObjectNotFoundError(
            f"Object not found: orgid={err.get('orgid')} frameid={err.get('frameid')}"
        )
    return [_object_ref(c) for c in children]


# --- internals -----------------------------------------------------------


def _first_result_element(root: ET.Element) -> ET.Element | None:
    """Return the first non-metadata element from a ptools-xml response."""
    for child in root:
        if child.tag != "metadata":
            return child
    return None


def _extract_object(el: ET.Element) -> dict:
    """Extract normalized annotation fields from a single BioCyc object element."""
    object_class = el.tag
    frame_id = el.get("frameid", "")
    orgid = el.get("orgid", "")

    # direct-child synonyms only (ignores nested regulation/enzrxn synonyms)
    synonyms = [
        _clean(s.text) for s in el.findall("synonym") if s.text and s.text.strip()
    ]

    # cellular location(s): <location><cco frameid='...'/></location>
    locations = [
        cco.get("frameid")
        for loc in el.findall("location")
        for cco in loc.findall("cco")
        if cco.get("frameid")
    ]

    # compound chemical formula lives in <cml><molecule><formula concise=...>
    chemical_formula = None
    formula_el = el.find("cml/molecule/formula")
    if formula_el is not None:
        chemical_formula = formula_el.get("concise")

    # comment: extract references from raw text, then clean for prose
    comment_raw = _raw_text(el, "comment")
    references = _extract_references(comment_raw)

    url = _build_url(orgid, frame_id, object_class)

    return {
        "frame_id": frame_id,
        "orgid": orgid,
        "object_class": object_class,
        "common_name": _direct_text(el, "common-name"),
        "synonyms": synonyms,
        "comment": _clean(comment_raw),
        "references": references,
        "ec_number": _direct_text(el, "ec-number") or None,
        "locations": locations,
        "chemical_formula": chemical_formula,
        "url": url,
    }


def _direct_text(el: ET.Element, tag: str) -> str:
    """Stripped, HTML-cleaned text of the first *direct-child* `tag`, or ''."""
    child = el.find(tag)  # find() = direct children only
    if child is None or not child.text:
        return ""
    return _clean(child.text)


def _clean(text: str) -> str:
    """Strip embedded HTML tags, decode HTML entities, collapse whitespace."""
    no_tags = _TAG_RE.sub("", text)
    unescaped = html.unescape(no_tags)  # &beta; -> β, &amp; -> &, etc.
    return _WS_RE.sub(" ", unescaped).strip()


def _raw_text(el: ET.Element, tag: str) -> str:
    """Raw (un-cleaned) text of the first direct-child `tag`, or ''."""
    child = el.find(tag)
    return child.text or "" if child is not None else ""


def _extract_references(comment_raw: str) -> list[str]:
    """Pull PMIDs and DOIs out of a comment's raw text.

    Returns e.g. ["PMID:29394395", "DOI:10.1093/nar/gky069"], deduped, sorted.
    """
    refs = {f"PMID:{p}" for p in _PMID_RE.findall(comment_raw)}
    refs |= {f"DOI:{d}" for d in _DOI_RE.findall(comment_raw)}
    return sorted(refs)


def _build_url(orgid: str, frame_id: str, object_class: str) -> str | None:
    """Build a citation URL using class routes, with NEW-IMAGE as fallback."""
    if not (orgid and frame_id):
        return None
    return f"https://biocyc.org/{orgid}/NEW-IMAGE?object={frame_id}"


def _object_ref(el: ET.Element) -> dict:
    """Lightweight reference to one object (for traversal results).

    {frame_id, orgid, object_class, common_name, synonyms, url}
    Only DIRECT children are read, so nested synonyms/names (e.g. inside
    <catalyzes>) do not leak.
    """
    object_class = el.tag
    frame_id = el.get("frameid", "")
    orgid = el.get("orgid", "")
    synonyms = [
        _clean(s.text) for s in el.findall("synonym") if s.text and s.text.strip()
    ]
    return {
        "frame_id": frame_id,
        "orgid": orgid,
        "object_class": object_class,
        "common_name": _direct_text(el, "common-name"),
        "synonyms": synonyms,
        "url": _build_url(orgid, frame_id, object_class),
    }


# --- xmlquery response parsing -------------------------------------------

_KNOWN_XMLQUERY_TAGS: frozenset[str] = frozenset(
    {"Reaction", "Protein", "Gene", "Pathway", "Compound"}
)


def parse_reaction_detail_full(el: ET.Element) -> dict:
    """Parse a <Reaction detail='full'> element into a dict with substrate_ids and direction."""
    result = _extract_object(el)
    substrate_ids = []
    for side in ("left", "right"):
        for child in el.findall(side):
            for compound in child:
                fid = compound.get("frameid")
                oid = compound.get("orgid")
                if fid:
                    substrate_ids.append({"frame_id": fid, "orgid": oid, "side": side})
    result["substrate_ids"] = substrate_ids
    direction = _direct_text(el, "reaction-direction")
    result["direction"] = direction or None
    return result


def parse_xmlquery_response(xml_text: str) -> tuple[list[dict], list[str]]:
    """Parse a BioVelo xmlquery response.

    Returns (results, warnings).

    Raises:
        BioCycError: If the response metadata contains an <error> element.
        PToolsXMLError: If the XML is malformed.
    """
    from ttym.biocyc_client import BioCycError  # avoid circular at module level

    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as e:
        raise PToolsXMLError(f"Could not parse ptools-xml: {e}") from e

    error_el = root.find("metadata/error")
    if error_el is not None and error_el.text:
        raise BioCycError(error_el.text.strip())

    children = [c for c in root if c.tag != "metadata"]
    if not children:
        return [], []

    results: list[dict] = []
    warnings: list[str] = []
    for child in children:
        tag = child.tag
        detail = child.get("detail", "low")
        if tag == "Reaction" and detail == "full":
            results.append(parse_reaction_detail_full(child))
        elif tag == "Protein" and detail == "full":
            results.append(_extract_object(child))
        elif tag in _KNOWN_XMLQUERY_TAGS:
            results.append(_object_ref(child))
        else:
            warnings.append(f"unknown element type {tag!r} skipped")
    return results, warnings
