"""Test contract: entry share scopes control in-workspace visibility and projection.

How: round-trip scoped entries through a real temporary store and compare owner,
peer, legacy, hub-attribution, and shared Project Memory behavior.
Out of scope: cross-organization federation policy and transport enforcement.
"""

import json

import pytest

pytestmark = pytest.mark.gate

from opal.knowledge.knowledge_store import (
    DEFAULT_HUB_ID,
    DEFAULT_SHARE_SCOPE,
    Entry,
    KnowledgeStore,
    VALID_SHARE_SCOPES,
)
from opal.knowledge.project_memory import build_project_memory_view


@pytest.fixture
def store(tmp_path):
    return KnowledgeStore(str(tmp_path / "store.jsonl"))


# ── Defaults ──────────────────────────────────────────────────────────────

def test_share_scope_defaults_to_workspace(store):
    eid = store.write_entry("observation", "x", "jeff")
    e = store.get_entry(eid)
    assert e.share_scope == "workspace"
    assert DEFAULT_SHARE_SCOPE == "workspace"


def test_source_hub_defaults_to_local(store):
    eid = store.write_entry("observation", "x", "jeff")
    e = store.get_entry(eid)
    assert e.source_hub == "local"
    assert DEFAULT_HUB_ID == "local"


def test_explicit_share_scope_is_persisted(store):
    eid = store.write_entry("finding", "secret", "jeff", share_scope="private")
    e = store.get_entry(eid)
    assert e.share_scope == "private"


def test_private_entry_never_enters_shared_project_memory(store):
    """A private finding stays authoritative but never enters shared routing views."""
    private_id = store.write_entry("finding", "workspace secret", "jeff", share_scope="private")
    shared_id = store.write_entry("finding", "workspace result", "jeff")
    memory_text = json.dumps(build_project_memory_view(store, "lummy"))

    assert store.get_entry(private_id).content == "workspace secret"
    assert private_id not in memory_text
    assert "workspace secret" not in memory_text
    assert shared_id in memory_text


def test_explicit_hub_id_is_stamped(tmp_path):
    s = KnowledgeStore(str(tmp_path / "s.jsonl"), hub_id="pnnl-hub")
    eid = s.write_entry("observation", "x", "jeff")
    assert s.get_entry(eid).source_hub == "pnnl-hub"


# ── Validation ────────────────────────────────────────────────────────────

def test_invalid_share_scope_fails_loudly(store):
    with pytest.raises(ValueError, match="Invalid share_scope"):
        store.write_entry("observation", "x", "jeff", share_scope="secret")


def test_all_documented_scopes_accepted(store):
    """The five scopes the record schema documents are the only valid ones, and an entry written with each is still
    in the store under that scope when the file is reopened."""
    documented = ("private", "workspace", "org", "federation", "public")
    assert VALID_SHARE_SCOPES == set(documented)

    for scope in documented:
        store.write_entry("observation", f"e-{scope}", "jeff", share_scope=scope)

    reopened = KnowledgeStore(str(store.store_path)).read_entries()
    assert sorted((e.content, e.share_scope) for e in reopened) == sorted((f"e-{s}", s) for s in documented)


# ── Backward compatibility ────────────────────────────────────────────────

def test_legacy_entry_without_fields_reads_with_defaults(tmp_path):
    """Entries written before share_scope/source_hub existed must still load."""
    path = tmp_path / "legacy.jsonl"
    legacy = {
        "entry_id": "abc",
        "entry_type": "observation",
        "content": "old",
        "source_user": "jeff",
        "derived_from": [],
        "timestamp": "2026-01-01T00:00:00+00:00",
        "metadata": {},
        "stale": False,
    }
    path.write_text(json.dumps(legacy) + "\n")
    s = KnowledgeStore(str(path))
    e = s.get_entry("abc")
    assert e.share_scope == "workspace"
    assert e.source_hub == "local"


def test_to_dict_round_trip_preserves_new_fields():
    e = Entry(
        entry_type="finding",
        content="x",
        source_user="lummy",
        derived_from=[],
        entry_id="id1",
        timestamp="2026-04-28T00:00:00+00:00",
        metadata={},
        share_scope="org",
        source_hub="hub-b",
    )
    d = e.to_dict()
    assert d["share_scope"] == "org"
    assert d["source_hub"] == "hub-b"
    e2 = Entry.from_dict(d)
    assert e2.share_scope == "org"
    assert e2.source_hub == "hub-b"


# ── Viewer-scoped read filtering ──────────────────────────────────────────

def test_viewer_none_returns_everything(store):
    """Default behavior (no viewer) must be unchanged: no scope filtering."""
    store.write_entry("observation", "jeff-priv", "jeff", share_scope="private")
    store.write_entry("observation", "lummy-priv", "lummy", share_scope="private")
    store.write_entry("observation", "shared", "jeff", share_scope="workspace")
    assert len(store.read_entries()) == 3


def test_viewer_hides_peer_private_entries(store):
    store.write_entry("observation", "jeff-priv", "jeff", share_scope="private")
    store.write_entry("observation", "lummy-priv", "lummy", share_scope="private")
    store.write_entry("observation", "shared", "jeff", share_scope="workspace")

    seen_by_lummy = store.read_entries(viewer="lummy")
    contents = {e.content for e in seen_by_lummy}
    assert "jeff-priv" not in contents      # peer's private hidden
    assert "lummy-priv" in contents         # own private visible
    assert "shared" in contents             # workspace-scope visible to all


def test_viewer_does_not_filter_non_private_scopes(store):
    """Only 'private' is gated at the read layer; broader scopes are open
    within a workspace until federation gating is added."""
    for scope in ("workspace", "org", "federation", "public"):
        store.write_entry("observation", f"j-{scope}", "jeff", share_scope=scope)

    seen_by_lummy = store.read_entries(viewer="lummy")
    assert {e.content for e in seen_by_lummy} == {
        "j-workspace", "j-org", "j-federation", "j-public",
    }


def test_viewer_owns_own_private_entries(store):
    eid = store.write_entry("observation", "mine", "jeff", share_scope="private")
    seen = store.read_entries(viewer="jeff")
    assert any(e.entry_id == eid for e in seen)


def test_exact_visible_lookup_allows_owner_and_hides_peer(store):
    """Viewer-scoped exact lookup returns an owner's private entry but not a peer's."""
    eid = store.write_entry("observation", "mine", "jeff", share_scope="private")

    owner_result = store.get_visible_entry(eid, "jeff")
    peer_result = store.get_visible_entry(eid, "lummy")

    assert owner_result is not None
    assert owner_result.entry_id == eid
    assert peer_result is None


def test_exact_visible_lookup_hides_missing_and_private_the_same_way(store):
    """Missing and peer-private exact lookups both return ``None`` without detail."""
    eid = store.write_entry("finding", "secret", "jeff", share_scope="private")

    hidden = store.get_visible_entry(eid, "lummy")
    missing = store.get_visible_entry("missing", "lummy")

    assert hidden is missing is None


def test_viewer_filter_composes_with_other_filters(store):
    """Filtering by type, author, parent record or time narrows what the viewer may see and never widens it. Jeff may
    see his own two private entries and Lummy's shared finding, but neither of Lummy's private entries. Each filter
    drops at least one entry Jeff may see and would admit at least one of Lummy's private ones."""
    store.write_entry("finding", "j-priv", "jeff", share_scope="private")
    shared = store.write_entry("finding", "l-shared", "lummy")
    j_obs = store.write_entry("observation", "j-obs", "jeff", share_scope="private", derived_from=[shared])
    store.write_entry("finding", "l-priv", "lummy", share_scope="private")
    store.write_entry("observation", "l-obs", "lummy", share_scope="private", derived_from=[shared])
    visible_by_filter = [
        ({"entry_type": "finding"}, ["j-priv", "l-shared"]),
        ({"user": "lummy"}, ["l-shared"]),
        ({"related_to": shared}, ["j-obs"]),
        ({"since": store.get_entry(j_obs).timestamp}, ["j-obs"]),
    ]

    for filters, visible in visible_by_filter:
        seen = store.read_entries(viewer="jeff", **filters)
        assert sorted(e.content for e in seen) == visible, filters
