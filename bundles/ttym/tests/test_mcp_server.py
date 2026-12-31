"""Tests for the MCP wrapper. Mocks the client; no network. Run: uv run pytest"""

import pytest

import ttym.mcp_server as mcp_server
from ttym.biocyc_client import BioCycError, ObjectNotFoundError


@pytest.fixture(autouse=True)
def fake_client(monkeypatch):
    class FakeClient:
        pass

    fc = FakeClient()
    monkeypatch.setattr(mcp_server, "_client", fc)
    monkeypatch.setattr(mcp_server, "_get_client", lambda: fc)
    return fc


# --- search --------------------------------------------------------------


def test_search_returns_results(fake_client):
    fake_client.search_biocyc = lambda *a, **k: [
        {"frame_id": "EG12316", "common_name": "acnB", "url": "u"}
    ]
    out = mcp_server.search_biocyc("acnB")
    assert out["found"] is True
    assert out["results"][0]["frame_id"] == "EG12316"


def test_search_empty_signals_not_found(fake_client):
    fake_client.search_biocyc = lambda *a, **k: []
    out = mcp_server.search_biocyc("CodY")
    assert out["found"] is False
    assert out["results"] == []


def test_search_error_returned_not_raised(fake_client):
    def boom(*a, **k):
        raise BioCycError("http 500")

    fake_client.search_biocyc = boom
    out = mcp_server.search_biocyc("x")
    assert "error" in out
    assert out["results"] == []


# --- get object ----------------------------------------------------------


def test_get_object_found(fake_client):
    fake_client.get_biocyc_object = lambda *a, **k: {
        "frame_id": "EG12316",
        "common_name": "acnB",
        "object_class": "Gene",
    }
    out = mcp_server.get_biocyc_object("EG12316")
    assert out["found"] is True
    assert out["common_name"] == "acnB"


def test_get_object_not_found_is_clean_signal(fake_client):
    def missing(*a, **k):
        raise ObjectNotFoundError("nope")

    fake_client.get_biocyc_object = missing
    out = mcp_server.get_biocyc_object("EG10005")
    assert out["found"] is False
    assert out["frame_id"] == "EG10005"


# --- get related ---------------------------------------------------------


def test_related_invalid_relation_rejected(fake_client):
    out = mcp_server.get_related_objects("ARO-PWY", relation="genes-of-galaxy")
    assert "error" in out
    assert out["results"] == []


def test_related_returns_members(fake_client):
    fake_client.get_related_objects = lambda *a, **k: [
        {"frame_id": "EG10074", "common_name": "aroB", "synonyms": [], "url": "u"}
    ]
    out = mcp_server.get_related_objects("EG11025", relation="all-products-of-gene")
    assert out["found"] is True
    assert out["results"][0]["common_name"] == "aroB"


def test_related_not_found_is_clean_signal(fake_client):
    def missing(*a, **k):
        raise ObjectNotFoundError("nope")

    fake_client.get_related_objects = missing
    out = mcp_server.get_related_objects("EG10005", relation="all-products-of-gene")
    assert out["found"] is False
    assert out["results"] == []


# --- kb version ----------------------------------------------------------


def test_kb_version(fake_client):
    fake_client.get_kb_version = lambda *a, **k: "29.6"
    assert mcp_server.get_kb_version()["kb_version"] == "29.6"


# --- query_biovelo -------------------------------------------------------


def test_query_biovelo_invalid_fn(fake_client):
    out = mcp_server.query_biovelo("reactions-of-gene", "EG11025")
    assert "error" in out
    assert out["results"] == []


def test_query_biovelo_invalid_detail(fake_client):
    out = mcp_server.query_biovelo("gene-to-reactions", "EG11025", detail="medium")
    assert "error" in out
    assert out["results"] == []


def test_query_biovelo_passes_through_results(fake_client):
    fake_client._xmlquery = lambda *a, **k: ([{"frame_id": "TRYPSYN-RXN"}], [])
    out = mcp_server.query_biovelo("gene-to-reactions", "EG11025", detail="full")
    assert out["found"] is True
    assert out["results"] == [{"frame_id": "TRYPSYN-RXN"}]
    assert out["warnings"] == []


def test_query_biovelo_biocyc_error_returns_error_dict(fake_client):
    def boom(*a, **k):
        raise BioCycError("network failure")

    fake_client._xmlquery = boom
    out = mcp_server.query_biovelo("gene-to-reactions", "EG11025")
    assert "error" in out
    assert out["results"] == []
