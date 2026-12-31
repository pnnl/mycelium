"""Test current readership for a received edition and the local work that cites it.

Exercise ordinary Knowledge Store, context, project memory and search readers as
route membership changes. Git projections and remote identity are tested at
their respective service boundaries.
"""
import time
from datetime import datetime, timezone

import pytest

from opal.knowledge.context_visibility import ContextEligibility
from opal.distributed.federation_access import bind_route, remove_route, replace_grants
from opal.knowledge.knowledge_store import KnowledgeStore
from opal.knowledge.project_memory import build_project_memory_view, context_id_for_entry

pytestmark = pytest.mark.gate
EDITION = ["enterprise", "pnnl", "instruments", "method", "1" * 64]


def records(root):
    store = KnowledgeStore(str(root / "knowledge_store.jsonl"), hub_id="utk")
    mirror, = store.publish("verified-import", [dict(
        output_id="mirror", entry_type="finding", content="Released instrument calibration.",
        metadata={"federation_edition": EDITION},
    )], source_user="remote_import")
    bind_route(root, EDITION, "instruments")
    return store, mirror


def replace(root, subjects, observed, feed="instruments"):
    replace_grants(root, "enterprise", feed, {feed: subjects}, observed_at=observed)


def visible_ids(store, viewer):
    return {entry.entry_id for entry in store.read_entries(viewer=viewer)}


def test_audience_change_invalidates_existing_views_and_dependents(tmp_path):
    """Removing the only route hides a prior mirror and its local citation from every reader that returned both."""
    store, mirror = records(tmp_path)
    now = time.time()
    replace(tmp_path, ["sergei"], now - 2)
    dependent = store.write_entry("finding", "Calibration follow-up.", source_user="sergei", derived_from=[mirror])
    reader = ContextEligibility(store, "sergei", "network", None, 20)
    assert reader.read(dependent) and store.get_visible_entry(mirror, "sergei")
    assert {mirror, dependent} <= visible_ids(store, "sergei")
    assert {mirror, dependent} <= {row["id"] for row in store._index.search("calibration", viewer="sergei")}
    remembered = build_project_memory_view(store=store, viewer="sergei")
    remembered_ids = {row["context_id"] for row in remembered["records"]}
    assert {context_id_for_entry(mirror), context_id_for_entry(dependent)} <= remembered_ids
    assert "calibration" in str(remembered).lower()
    assert {mirror, dependent}.isdisjoint(visible_ids(store, "other"))
    assert {mirror, dependent}.isdisjoint(visible_ids(store, None))

    replace(tmp_path, [], now - 1)
    assert reader.read(dependent) is None
    assert store.get_visible_entry(mirror, "sergei") is None
    assert not store._index.search("calibration", viewer="sergei")
    assert "calibration" not in str(build_project_memory_view(store=store, viewer="sergei")).lower()
    assert {mirror, dependent}.isdisjoint(visible_ids(store, "sergei"))


def test_independent_routes_and_expired_grants(tmp_path):
    """An expired protected route closes on restart while an independent public delivery remains readable until withdrawn."""
    store, mirror = records(tmp_path)
    now = time.time()
    replace(tmp_path, ["sergei"], now - 301)
    assert not store.get_visible_entry(mirror, "sergei")
    replace(tmp_path, None, now - 3600, "public")
    bind_route(tmp_path, EDITION, "public")
    reopened = KnowledgeStore(str(store.store_path), hub_id="utk")
    assert reopened.get_visible_entry(mirror, "other")
    remove_route(tmp_path, EDITION, "public")
    bind_route(tmp_path, EDITION, "public")
    assert not reopened.get_visible_entry(mirror, "other")
    assert not reopened.get_visible_entry(mirror, "sergei")


def test_delayed_observation_cannot_restore_removed_membership(tmp_path):
    """A late refresh is refused and leaves the received edition hidden after revocation."""
    store, mirror = records(tmp_path)
    now = time.time()
    replace(tmp_path, ["sergei"], now - 10)
    assert store.get_visible_entry(mirror, "sergei")
    replace(tmp_path, [], now)
    with pytest.raises(ValueError, match="Out-of-order"):
        replace(tmp_path, ["sergei"], now - 5)
    assert store.get_visible_entry(mirror, "sergei") is None


def test_uncited_worker_input_cannot_displace_authorized_work(tmp_path):
    """An uncited project-only input restricts the task, leaving the first independent task eligible."""
    store, mirror = records(tmp_path)
    replace(tmp_path, ["sergei"], time.time())
    body = '{"pending_investigation":true}'
    restricted = store.write_entry("background_task", body, "sergei", metadata={"federation_input_ids": [mirror]})
    independent = store.write_entry("background_task", body, "sergei")
    assert store.get_visible_entry(restricted, "sergei").derived_from == []
    assert store.get_visible_entry(restricted, "other") is None
    queue = store.read_work_queue("investigation", ("pending",), limit=1)
    assert [item.entry_id for item in queue] == [independent]
    assert store.next_investigation(now=datetime.now(timezone.utc).isoformat()).entry_id == independent


def test_adoption_holds_opaque_synthesis_and_preserves_reviewed_seed(tmp_path):
    """An old synthesis lacks a complete audience trail, while an independently reviewed seed remains readable."""
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"), hub_id="utk")
    synthesis, = store.publish("pollinate-prepared:old", [
        dict(output_id="result", entry_type="finding", content="Historical synthesized guidance.")], source_user="system")
    seed, = store.publish("mycelium-model:run:setup", [
        dict(output_id="seed:calibration", entry_type="concept", content="Calibration.")], source_user="system")
    assert store.get_visible_entry(synthesis, "sergei")
    replace(tmp_path, ["sergei"], time.time())
    assert store.get_visible_entry(synthesis, "sergei") is None
    assert store.get_visible_entry(seed, "sergei")


def test_old_mirror_keeps_id_and_grants_change_in_place(tmp_path):
    """Migration resolves an existing mirror by its historical ID and current feed without rewriting its record."""
    from opal.distributed.federation_access import bind_aliases, migrated_entry_id

    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"), hub_id="utk")
    mirror = store.write_entry("finding", "Historical measure.", "remote_import")
    original_bytes = store.store_path.read_bytes()
    assert store.get_visible_entry(mirror, "sergei")
    replace(tmp_path, ["sergei"], time.time())
    assert store.get_visible_entry(mirror, "sergei") is None
    alias = dict(entry_id=mirror, edition=EDITION, route=["enterprise", "instruments", "a" * 40, 1, "b" * 64])
    bind_aliases(tmp_path, [alias])
    bind_aliases(tmp_path, [alias])
    assert store.get_visible_entry(mirror, "sergei").entry_id == migrated_entry_id(tmp_path, EDITION)
    assert store.get_visible_entry(mirror, "other") is None
    assert store.store_path.read_bytes() == original_bytes
    remove_route(tmp_path, EDITION, "instruments")
    bind_aliases(tmp_path, [alias])
    assert store.get_visible_entry(mirror, "sergei") is None


def test_unverified_viewer_and_missing_cache_hold_migrated_editions(tmp_path):
    """An unauthenticated caller cannot assert Sergei's identity, and a missing grant cache cannot reopen a legacy mirror."""
    from opal.distributed.federation_access import bind_aliases, unverified_caller

    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"), hub_id="utk")
    mirror = store.write_entry("finding", "Historical measure.", "remote_import")
    replace(tmp_path, ["sergei"], time.time())
    bind_aliases(tmp_path, [dict(entry_id=mirror, edition=EDITION, route=["enterprise", "instruments", "a" * 40, 1, "b" * 64])])
    assert store.get_visible_entry(mirror, "sergei")
    with unverified_caller():
        assert store.get_visible_entry(mirror, "sergei") is None
    (tmp_path / "federation").rename(tmp_path / "unavailable")
    assert KnowledgeStore(str(store.store_path)).get_visible_entry(mirror, "sergei") is None
