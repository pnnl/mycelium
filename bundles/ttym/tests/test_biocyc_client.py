"""
Tests for BioCycClient.

- Offline tests always run (credentials, session handling, the requests sent and
  how hand-written or recorded replies are read, no network).
- Live tests hit the real API. They carry the integration marker, so
  `-m "not integration"` leaves them out, and skip without credentials. A live
  failure with the offline tests green points to BioCyc rather than the client.

Run:  uv run pytest test_biocyc_client.py -v
Live: requires BIOCYC_USERNAME / BIOCYC_PASSWORD in env or .env
"""

import json
import os
from pathlib import Path
from unittest.mock import Mock

import pytest
import requests
from dotenv import load_dotenv

from ttym.biocyc_client import (
    _VALID_XMLQUERY_FNS,
    VALID_CLASSES,
    VALID_RELATIONS,
    BioCycClient,
    BioCycError,
    ObjectNotFoundError,
)

load_dotenv()

_HAS_CREDS = bool(os.getenv("BIOCYC_USERNAME") and os.getenv("BIOCYC_PASSWORD"))


def requires_creds(test):
    """Mark a live test as integration, and skip it when there are no credentials."""
    skip_without_creds = pytest.mark.skipif(
        not _HAS_CREDS, reason="no BioCyc credentials in environment"
    )
    return pytest.mark.integration(skip_without_creds(test))


FIXTURES = Path(__file__).parent / "fixtures"

# --- offline -------------------------------------------------------------


def test_missing_credentials_raises(monkeypatch):
    monkeypatch.delenv("BIOCYC_USERNAME", raising=False)
    monkeypatch.delenv("BIOCYC_PASSWORD", raising=False)
    with pytest.raises(BioCycError):
        BioCycClient(username=None, password=None)


def test_close_clears_session(monkeypatch):
    """close() should close the session and drop it and every cookie, offline."""
    client = BioCycClient(username="x@example.com", password="pw")

    # fake a logged-in session so we can test close() offline
    session = requests.Session()
    session.cookies.set("PTools-session", "dummy")
    session.cookies.set("second-login-cookie", "dummy")
    close_session = Mock(wraps=session.close)
    monkeypatch.setattr(session, "close", close_session)
    client._session = session

    client.close()

    assert client._session is None
    assert close_session.called
    assert len(session.cookies) == 0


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
    """Every documented class is supported and gets the same NEW-IMAGE URL."""
    for cls in ("Genes", "Proteins", "Compounds", "Pathways", "Reactions"):
        assert cls in VALID_CLASSES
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
    r.json = lambda: json.loads(text)
    return r


def _capture_request(monkeypatch, client, text, status=200):
    """Answer the client with a fixed reply and record the path and params it sent."""
    captured = {}

    def fake_get(path, params=None):
        captured["path"] = path
        captured["params"] = params
        return _fake_resp(status, text)

    monkeypatch.setattr(client, "_get", fake_get)
    return captured


def test_context_manager_logs_in_and_drops_the_login(monkeypatch):
    """`with` posts the credentials, keeps the login cookie, and clears it on exit."""
    posted = {}

    def accept_login(session, url, data=None, **kwargs):
        posted["url"] = url
        posted["data"] = data
        session.cookies.set("PTools-session", "dummy")
        return _fake_resp(200)

    monkeypatch.setattr(requests.Session, "post", accept_login)

    with BioCycClient(username="x@example.com", password="pw") as client:
        session = client._session
        assert session is not None
        assert session.cookies.get("PTools-session") == "dummy"

    assert posted["url"] == "https://websvc.biocyc.org/credentials/login/"
    assert posted["data"] == {"email": "x@example.com", "password": "pw"}
    assert client._session is None
    assert len(session.cookies) == 0


def test_kb_version_is_read_from_the_requested_database(monkeypatch):
    """The health check asks about the named database and returns only its version."""
    client = BioCycClient(username="x@example.com", password="pw")
    captured = _capture_request(monkeypatch, client, '{"kb-version": "30.0"}')

    assert client.get_kb_version("META") == "30.0"
    assert captured["path"] == "kb-version"
    assert captured["params"]["orgid"] == "META"


@pytest.mark.parametrize(
    ("query", "object_class", "frame_id", "common_name"),
    [
        ("acnB", "Genes", "EG12316", "acnB"),
        ("b0118", "Genes", "EG12316", "acnB"),
        ("chorismate", "Pathways", "ARO-PWY", "chorismate biosynthesis I"),
    ],
)
def test_search_sends_the_query_and_returns_each_match(
    monkeypatch, query, object_class, frame_id, common_name
):
    """The query and class go out unchanged, whether the query is a name or an
    accession, and each match keeps its own ID, name and link."""
    client = BioCycClient(username="x@example.com", password="pw")
    rows = [
        {"OBJECT-ID": "OTHER-FRAME", "COMMON-NAME": "another match"},
        {"OBJECT-ID": frame_id, "COMMON-NAME": common_name},
    ]
    captured = _capture_request(monkeypatch, client, json.dumps({"RESULTS": rows}))

    results = client.search_biocyc(query, object_class=object_class)

    assert captured["path"] == "ECOLI/name-search"
    assert captured["params"]["object"] == query
    assert captured["params"]["class"] == object_class
    assert len(results) == 2
    assert {
        "frame_id": "OTHER-FRAME",
        "common_name": "another match",
        "url": "https://biocyc.org/ECOLI/NEW-IMAGE?object=OTHER-FRAME",
    } in results
    assert {
        "frame_id": frame_id,
        "common_name": common_name,
        "url": f"https://biocyc.org/ECOLI/NEW-IMAGE?object={frame_id}",
    } in results


@pytest.mark.parametrize("reply", ["EMPTY-RESULT", '{"RESULTS": null}'])
def test_search_without_matches_returns_an_empty_list(monkeypatch, reply):
    """Both replies that mean "no match" give an empty list, not an error."""
    client = BioCycClient(username="x@example.com", password="pw")
    _capture_request(monkeypatch, client, reply)
    assert client.search_biocyc("nonexistentgene") == []


def test_get_object_wires_parser(monkeypatch):
    """The request names the frame in the default database; the reply is parsed."""
    client = BioCycClient(username="x@example.com", password="pw")
    xml = (FIXTURES / "gene.xml").read_text()
    captured = _capture_request(monkeypatch, client, xml)

    obj = client.get_biocyc_object("EG12316")
    assert captured["path"] == "getxml"
    assert captured["params"]["id"] == "ECOLI:EG12316"
    assert obj["frame_id"] == "EG12316"
    assert obj["object_class"] == "Gene"


def test_get_object_honors_orgid(monkeypatch):
    """A MetaCyc compound is requested from META and parsed as a META compound."""
    client = BioCycClient(username="x@example.com", password="pw")
    xml = (FIXTURES / "compound.xml").read_text()
    captured = _capture_request(monkeypatch, client, xml)

    obj = client.get_biocyc_object("TRP", orgid="META")
    assert captured["params"]["id"] == "META:TRP"
    assert obj["orgid"] == "META"
    assert obj["common_name"] == "L-tryptophan"
    assert obj["chemical_formula"] == "C 11 H 12 N 2 O 2"


def test_get_object_404_raises_not_found(monkeypatch):
    """A 404 for the frame that was asked for is reported as not found."""
    client = BioCycClient(username="x@example.com", password="pw")
    captured = _capture_request(monkeypatch, client, "", status=404)
    with pytest.raises(ObjectNotFoundError):
        client.get_biocyc_object("EG10005")
    assert captured["params"]["id"] == "ECOLI:EG10005"


def test_get_object_500_raises_biocyc_error(monkeypatch):
    client = BioCycClient(username="x@example.com", password="pw")
    monkeypatch.setattr(client, "_get", lambda *a, **k: _fake_resp(500, ""))
    with pytest.raises(BioCycError):
        client.get_biocyc_object("EG12316")


def test_get_related_wires_list_parser(monkeypatch):
    """The request names the relation and frame of the recorded reply, and all four
    subunits in that reply come back."""
    client = BioCycClient(username="x@example.com", password="pw")
    xml = (FIXTURES / "api_components_of_complex.xml").read_text()
    captured = _capture_request(monkeypatch, client, xml)

    subunits = client.get_related_objects("CPLX0-1721", relation="monomers-of-protein")
    assert captured["path"] == "apixml"
    assert captured["params"]["fn"] == "monomers-of-protein"
    assert captured["params"]["id"] == "ECOLI:CPLX0-1721"
    assert len(subunits) == 4
    assert {s["frame_id"] for s in subunits} == {
        "G6320-MONOMER",
        "G6321-MONOMER",
        "G6322-MONOMER",
        "YBDE-MONOMER",
    }


def test_get_related_404_raises_not_found(monkeypatch):
    """A 404 for the relation and frame that were asked for is reported as not found."""
    client = BioCycClient(username="x@example.com", password="pw")
    captured = _capture_request(monkeypatch, client, "", status=404)
    with pytest.raises(ObjectNotFoundError):
        client.get_related_objects("EG10005", relation="all-products-of-gene")
    assert captured["params"]["fn"] == "all-products-of-gene"
    assert captured["params"]["id"] == "ECOLI:EG10005"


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
    captured = _capture_request(monkeypatch, client, xml)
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
