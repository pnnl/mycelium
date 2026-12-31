"""
Tests for BioCycClient.

- Offline tests always run (credential handling + close semantics, no network).
- Live tests hit the real API and are skipped unless credentials are present.

Run:  uv run pytest test_biocyc_client.py -v
Live: requires BIOCYC_USERNAME / BIOCYC_PASSWORD in env or .env
"""

import os
from pathlib import Path
from unittest.mock import Mock

import pytest
from dotenv import load_dotenv

from ttym.biocyc_client import (
    _CLASS_ROUTE,
    _VALID_XMLQUERY_FNS,
    VALID_RELATIONS,
    BioCycClient,
    BioCycError,
    ObjectNotFoundError,
)

load_dotenv()

_HAS_CREDS = bool(os.getenv("BIOCYC_USERNAME") and os.getenv("BIOCYC_PASSWORD"))
requires_creds = pytest.mark.skipif(
    not _HAS_CREDS, reason="no BioCyc credentials in environment"
)

FIXTURES = Path(__file__).parent / "fixtures"

# --- offline -------------------------------------------------------------


def test_missing_credentials_raises(monkeypatch):
    monkeypatch.delenv("BIOCYC_USERNAME", raising=False)
    monkeypatch.delenv("BIOCYC_PASSWORD", raising=False)
    with pytest.raises(BioCycError):
        BioCycClient(username=None, password=None)


def test_close_clears_session(monkeypatch):
    """close() should drop the session and cookies without needing network."""
    client = BioCycClient(username="x@example.com", password="pw")

    # fake a logged-in session so we can test close() offline
    import requests

    client._session = requests.Session()
    client._session.cookies.set("PTools-session", "dummy")
    assert client._session is not None

    client.close()

    assert client._session is None


def test_close_is_safe_when_never_opened():
    """close() on a fresh client (no session) must not error."""
    client = BioCycClient(username="x@example.com", password="pw")
    client.close()  # should be a no-op
    assert client._session is None


### biocyc search ###
# input validation
def test_search_rejects_empty_query():
    client = BioCycClient(username="x@example.com", password="pw")
    with pytest.raises(AssertionError):
        client.search_biocyc("")


def test_search_rejects_whitespace_query():
    client = BioCycClient(username="x@example.com", password="pw")
    with pytest.raises(AssertionError):
        client.search_biocyc("   ")


def test_search_rejects_bad_class():
    client = BioCycClient(username="x@example.com", password="pw")
    with pytest.raises(AssertionError):
        client.search_biocyc("trpA", object_class="Widgets")


def test_search_rejects_empty_orgid():
    client = BioCycClient(username="x@example.com", password="pw")
    with pytest.raises(AssertionError):
        client.search_biocyc("trpA", orgid="")


# object URL routing
def test_object_url_is_class_correct():
    """URL format is consistent regardless of class (always NEW-IMAGE)."""
    for cls in _CLASS_ROUTE.keys():
        url = BioCycClient._object_url("ECOLI", "EG12316", cls)
        # All classes now use the same NEW-IMAGE format
        assert url == "https://biocyc.org/ECOLI/NEW-IMAGE?object=EG12316"


def test_object_url_honors_orgid():
    url = BioCycClient._object_url("META", "TRP", "Compounds")
    assert url == "https://biocyc.org/META/NEW-IMAGE?object=TRP"


def test_object_url_accepts_any_class():
    # Since URL format is now independent of class, any class is accepted
    url = BioCycClient._object_url("ECOLI", "EG12316", "Widgets")
    assert url == "https://biocyc.org/ECOLI/NEW-IMAGE?object=EG12316"


### get biocyc object ###
def test_get_object_rejects_empty_frame_id():
    client = BioCycClient(username="x@example.com", password="pw")
    with pytest.raises(AssertionError):
        client.get_biocyc_object("")


def test_get_object_rejects_bad_detail():
    client = BioCycClient(username="x@example.com", password="pw")
    with pytest.raises(AssertionError):
        client.get_biocyc_object("EG12316", detail="everything")


def test_get_object_rejects_empty_orgid():
    client = BioCycClient(username="x@example.com", password="pw")
    with pytest.raises(AssertionError):
        client.get_biocyc_object("EG12316", orgid="")


### biocyc object relations ###
def test_related_rejects_empty_frame_id():
    client = BioCycClient(username="x@example.com", password="pw")
    with pytest.raises(AssertionError):
        client.get_related_objects("", relation="all-products-of-gene")


def test_related_rejects_bad_relation():
    client = BioCycClient(username="x@example.com", password="pw")
    with pytest.raises(AssertionError):
        client.get_related_objects("ARO-PWY", relation="genes-of-galaxy")


def test_related_rejects_empty_orgid():
    client = BioCycClient(username="x@example.com", password="pw")
    with pytest.raises(AssertionError):
        client.get_related_objects("ARO-PWY", relation="all-products-of-gene", orgid="")


def test_related_rejects_bad_detail():
    client = BioCycClient(username="x@example.com", password="pw")
    with pytest.raises(AssertionError):
        client.get_related_objects(
            "ARO-PWY", relation="all-products-of-gene", detail="everything"
        )


# --- live (skipped without creds) ----------------------------------------
@requires_creds
def test_login_establishes_session():
    client = BioCycClient()
    client.login()
    assert client._session is not None
    assert len(client._session.cookies) > 0
    client.close()


@requires_creds
def test_context_manager_opens_and_closes():
    """`with` should log in on enter and sever the session on exit."""
    with BioCycClient() as client:
        assert client._session is not None
        version = client.get_kb_version("ECOLI")
        assert version

    # after the block, session is closed and cookies cleared
    assert client._session is None


### biocyc connection health check ###
@requires_creds
def test_kb_version_returns_string():
    client = BioCycClient()
    version = client.get_kb_version("ECOLI")
    assert isinstance(version, str)
    assert version
    client.close()


### biocyc search ###
@requires_creds
def test_search_gene_resolves_and_shapes_output():
    with BioCycClient() as client:
        results = client.search_biocyc("acnB", object_class="Genes")
    assert results, "expected at least one hit for acnB"
    ids = {r["frame_id"] for r in results}
    assert "EG12316" in ids  # verified acnB frame (not EG10005)

    r = next(x for x in results if x["frame_id"] == "EG12316")
    # shape / type
    assert set(r) == {"frame_id", "common_name", "url"}
    assert all(isinstance(r[k], str) for k in r)
    # class-correct, query-param URL form
    assert r["url"] == "https://biocyc.org/ECOLI/NEW-IMAGE?object=EG12316"
    assert r["common_name"].lower() == "acnb"


@requires_creds
def test_search_by_accession():
    """b-number accession should resolve the gene."""
    with BioCycClient() as client:
        results = client.search_biocyc("b0118", object_class="Genes")  # acnB
    ids = {r["frame_id"] for r in results}
    assert "EG12316" in ids


@requires_creds
def test_search_pathway_class_uses_pathway_url():
    with BioCycClient() as client:
        results = client.search_biocyc(
            "aromatic amino acid biosynthesis", object_class="Pathways"
        )
    assert isinstance(results, list)
    assert results
    # All results use NEW-IMAGE format
    assert "NEW-IMAGE?object=" in results[0]["url"]


@requires_creds
def test_search_no_results():
    with BioCycClient() as client:
        results = client.search_biocyc("nonexistentgene", object_class="Genes")
    assert results == []


### get biocyc object ###
@requires_creds
def test_get_object_live_gene():
    with BioCycClient() as client:
        obj = client.get_biocyc_object("EG12316")  # verified acnB
    assert obj["frame_id"] == "EG12316"
    assert obj["object_class"] == "Gene"
    assert obj["common_name"].lower() == "acnb"
    assert obj["url"] == "https://biocyc.org/ECOLI/NEW-IMAGE?object=EG12316"


@requires_creds
def test_get_object_live_compound_metacyc():
    """orgid honored; compound parsed from MetaCyc."""
    with BioCycClient() as client:
        try:
            obj = client.get_biocyc_object("TRP", orgid="META")
        except BioCycError as e:
            if "requires subscription access" in str(e):
                pytest.skip(
                    "MetaCyc object access is subscription-gated for this account"
                )
            raise
    assert obj["object_class"] == "Compound"
    assert obj["common_name"] == "L-tryptophan"
    assert obj["chemical_formula"] == "C 11 H 12 N 2 O 2"


@requires_creds
def test_get_object_stale_id_raises_not_found():
    """The stale benchmark frame EG10005 should raise ObjectNotFoundError."""
    with BioCycClient() as client:
        with pytest.raises(ObjectNotFoundError):
            client.get_biocyc_object("EG10005")


### get biocyc object relations ###
@requires_creds
def test_related_all_products_of_gene():
    with BioCycClient() as client:
        products = client.get_related_objects(
            "EG11025", relation="all-products-of-gene"
        )
    assert isinstance(products, list)
    assert len(products) >= 1
    ids = {p["frame_id"] for p in products}
    assert "TRYPSYN-BPROTEIN" in ids
    p = products[0]
    assert set(p) == {
        "frame_id",
        "orgid",
        "object_class",
        "common_name",
        "synonyms",
        "url",
    }


@requires_creds
def test_related_monomers_of_protein():
    """CusCFBA subunits; answer (CusC/CusB/CusF) lives in synonyms."""
    with BioCycClient() as client:
        subs = client.get_related_objects("CPLX0-1721", relation="monomers-of-protein")
    all_syn = {s for r in subs for s in r["synonyms"]}
    assert {"CusC", "CusB", "CusF"} <= all_syn


@requires_creds
def test_related_stale_id_raises_not_found():
    with BioCycClient() as client:
        with pytest.raises(ObjectNotFoundError):
            client.get_related_objects("EG10005", relation="all-products-of-gene")


### Mock HTTP responses ###FIXTURES = Path(__file__).parent / "fixtures"


def _fake_resp(status=200, text=""):
    r = Mock()
    r.status_code = status
    r.text = text
    return r


def test_get_object_wires_parser(monkeypatch):
    client = BioCycClient(username="x@example.com", password="pw")
    xml = (FIXTURES / "gene.xml").read_text()
    monkeypatch.setattr(client, "_get", lambda *a, **k: _fake_resp(200, xml))

    obj = client.get_biocyc_object("EG12316")
    assert obj["frame_id"] == "EG12316"
    assert obj["object_class"] == "Gene"


def test_get_object_404_raises_not_found(monkeypatch):
    client = BioCycClient(username="x@example.com", password="pw")
    monkeypatch.setattr(client, "_get", lambda *a, **k: _fake_resp(404, ""))
    with pytest.raises(ObjectNotFoundError):
        client.get_biocyc_object("EG10005")


def test_get_object_500_raises_biocyc_error(monkeypatch):
    client = BioCycClient(username="x@example.com", password="pw")
    monkeypatch.setattr(client, "_get", lambda *a, **k: _fake_resp(500, ""))
    with pytest.raises(BioCycError):
        client.get_biocyc_object("EG12316")


def test_get_related_wires_list_parser(monkeypatch):
    client = BioCycClient(username="x@example.com", password="pw")
    xml = (FIXTURES / "api_genes_of_pathway.xml").read_text()
    monkeypatch.setattr(client, "_get", lambda *a, **k: _fake_resp(200, xml))

    products = client.get_related_objects("EG11025", relation="all-products-of-gene")
    assert len(products) == 10
    assert "aroB" in {g["common_name"] for g in products}


def test_get_related_404_raises_not_found(monkeypatch):
    client = BioCycClient(username="x@example.com", password="pw")
    monkeypatch.setattr(client, "_get", lambda *a, **k: _fake_resp(404, ""))
    with pytest.raises(ObjectNotFoundError):
        client.get_related_objects("EG10005", relation="all-products-of-gene")


# --- _xmlquery -----------------------------------------------------------


def test_xmlquery_invalid_fn_raises():
    client = BioCycClient(username="x@example.com", password="pw")
    with pytest.raises(ValueError, match="not in allowed set"):
        client._xmlquery("reactions-of-gene", "ECOLI", "EG11025")


def test_xmlquery_invalid_frame_id_raises():
    client = BioCycClient(username="x@example.com", password="pw")
    with pytest.raises(ValueError, match="invalid characters"):
        client._xmlquery("gene-to-reactions", "ECOLI", "EG11025~bad[input")


def test_xmlquery_builds_correct_query_string(monkeypatch):
    client = BioCycClient(username="x@example.com", password="pw")
    xml = (FIXTURES / "xmlquery_gene_to_reactions.xml").read_text()
    captured = {}

    def fake_get(path, params=None):
        captured["path"] = path
        captured["params"] = params
        return _fake_resp(200, xml)

    monkeypatch.setattr(client, "_get", fake_get)
    client._xmlquery("gene-to-reactions", "ECOLI", "EG11025", detail="full")
    assert captured["params"]["query"] == "[x:x<-gene-to-reactions(ecoli~EG11025)]"
    assert captured["params"]["detail"] == "full"


def test_xmlquery_error_response_raises(monkeypatch):
    client = BioCycClient(username="x@example.com", password="pw")
    xml = (FIXTURES / "xmlquery_error.xml").read_text()
    monkeypatch.setattr(client, "_get", lambda *a, **k: _fake_resp(200, xml))
    with pytest.raises(BioCycError):
        client._xmlquery("gene-to-reactions", "ECOLI", "EG11025")


def test_get_related_objects_rejects_removed_relation():
    client = BioCycClient(username="x@example.com", password="pw")
    with pytest.raises(AssertionError):
        client.get_related_objects("EG11025", relation="reactions-of-gene")
