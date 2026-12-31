"""Verify that an offline legacy relay checkpoint preserves exact scientific and recovery state.

The fixture publishes and receives through real bare Git feeds, then interrupts a
push after the remote write. The checks cover the archived copies and a local restart.
Deployment ACLs and model-driven scientific behavior require separate evidence.
"""

import json
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

from evals.multisite.upgrade import checkpoint, verify_checkpoint
from opal.knowledge.context_retrieval import get_context
from opal.distributed.git_relay_service import Relay
from opal.knowledge.knowledge_store import KnowledgeStore
from opal.distributed.origin_method import method_page
from opal.distributed.relay_git import BareFeed
from opal.distributed.relay_protocol import ADDRESS, InvalidFeed, canonical, digest
from opal.distributed.relay_receiver import receive_workspace_pages
from opal.distributed.relay_release import confirmed_local_releases, publish_workspace_changes
from opal.session_integration import SessionManager
from opal.distributed.transport_ipc import TransportError
from tests.components.distributed.git_relay.test_relay_exchange import Network, Repo, URL, push


pytestmark = pytest.mark.gate
DATA = b"row,before,after\na,10,13\nb,12,22\nc,4,20\n"
ROUTE = dict(network="network", site="b", workspace="ws-b")
DESTINATION = "lab"


def _workspace(root, *, create=False):
    route = dict(enabled=True, **ROUTE)
    receive = dict(route, destination=DESTINATION, file_inputs=["pairs"])
    offset = 2
    fingerprint = digest(DATA)
    method = method_page(offset, [fingerprint])
    spec = dict(template="paired-median-method-v1", beneficiary="member", role="scientist", input_id="pairs",
                input_sha256=fingerprint, released_file_hashes=[fingerprint], audience=DESTINATION,
                network=ROUTE["network"], after_offset=offset, edition_sha256=digest(canonical(method)))
    policy = dict(approval_id="local-test", actors=["member"], inputs=[], git_feed=route, origin_methods=[spec])
    config = SimpleNamespace(users={"member": {"role": "scientist"}}, project_objectives=[],
                             datasets={"pairs": {"file": "readings.csv"}},
                             raw=dict(release_destinations={DESTINATION: policy}, relay_import=receive))
    if create:
        (root / "data").mkdir(parents=True)
        (root / "data/readings.csv").write_bytes(DATA)
    store = KnowledgeStore(str(root / "knowledge_store.jsonl"), hub_id="b", browser_config=lambda: config)
    return SimpleNamespace(root=root, workspace_id="ws-b", store=store, data_dir=root / "data", project_config=config)


def _withdraw(network, prior):
    address = {field: prior[field] for field in ADDRESS}
    event = dict(protocol=1, network="network", kind="withdrawn", reason="withdrawn", **address)
    proposal = network.sender.request("publish", dict(action="prepare", publication_id="remove-old", event=event))
    assert network.sender.request("publish", push(proposal))["status"] == "confirmed"


def _bindings(network):
    feeds = []
    for site in ("a", "b"):
        feeds.append(dict(site=site, workspace="ws-" + site, url=URL + site + ".git", organization_id="org-" + site,
                          workspace_id="research-" + site, feed_id="feed-" + site))
    directory_pin = network.receiver.request("directory", {})["commit"]
    return dict(registry_id="enterprise", network="network", directory_commit=directory_pin,
                directory_url=URL + "directory.git", local_site="b", local_workspace="ws-b",
                own_feed_url=URL + "b.git", feeds=feeds)


def _lose_in_transport(monkeypatch, ctx, relay):
    original = BareFeed.push

    def after_remote_write(feed, parent, commit):
        original(feed, parent, commit)
        raise TransportError("lost_after_remote_write")

    with monkeypatch.context() as patch:
        patch.setattr(BareFeed, "push", after_remote_write)
        publish_workspace_changes(ctx, client=relay)


@pytest.fixture
def legacy_archive(tmp_path, monkeypatch):
    network = Network(tmp_path.resolve())
    ctx = _workspace(network.root / "workspace-live", create=True)
    for page, marker in (("old", DATA), ("current", DATA), ("unmatched", b"different bytes")):
        network.submit(page=page, text="Released measurement " + page, fingerprints=[digest(marker)])
    original = network.receiver.request("scan", {"site": "a"})["events"][0]["event"]
    _withdraw(network, original)
    assert receive_workspace_pages(ctx, client=network.receiver)
    mirrors = {entry.metadata["remote"]["page"]: entry.entry_id for entry in ctx.store.read_entries(user="remote_import")}
    citation = ctx.store.write_entry("finding", "Local reading of the current methods.", "member",
                                     derived_from=[mirrors["current"]])
    session = SessionManager(ctx.store, {}, [], ctx.root / "sessions", ctx.project_config)
    session.start_session("member")
    session.record_user_turn("member", "Inspect ctx:" + mirrors["current"])
    _lose_in_transport(monkeypatch, ctx, network.receiver)
    return SimpleNamespace(network=network, ctx=ctx, mirrors=mirrors, citation=citation, bindings=_bindings(network))


def _restore_copy(archive, saved, target):
    shutil.copytree(saved / "workspace", target / "workspace")
    shutil.copytree(saved / "transport", target / "transport")
    routes = {}
    for url, original in archive.network.routes.items():
        restored = target / original.name
        shutil.copytree(original, restored)
        routes[url] = restored
    config = dict(ROUTE, allowed_hosts=["relay.example"], directory_url=archive.bindings["directory_url"],
                  own_feed_url=archive.bindings["own_feed_url"])
    return _workspace(target / "workspace"), Relay(target / "transport", config, local_routes=routes)


def test_checkpoint_preserves_old_citations_and_recovers_the_pending_push(tmp_path, legacy_archive):
    """The restored copy resolves both mirror IDs, reuses its exact push attempt, and keeps the saved archive valid."""
    archive = legacy_archive
    saved = tmp_path / "checkpoint"
    report = checkpoint(archive.ctx.root, archive.network.receiver.root, archive.bindings, saved)
    restore_root = tmp_path.resolve() / "restored"
    restored, relay = _restore_copy(archive, saved, restore_root)
    publish_workspace_changes(restored, client=relay)

    aliases = {item["edition"][3]: item for item in report["workspace"]["aliases"]}
    current = aliases["current"]
    pending, = report["workspace"]["pending_pushes"]
    release, = confirmed_local_releases(restored, DESTINATION, ROUTE)
    context = get_context(restored.store, "member", current["context_id"], include_provenance=True)
    assert report == verify_checkpoint(saved)
    assert report["workspace"]["counts"] == dict(entries=4, mirrors=2, prepared_imports=0, stale_mirrors=1,
                                                mirror_citations=1, receiver_cursors=1, publication_cursors=1,
                                                publication_receipts=0, pending_pushes=1, replacements=0,
                                                premise_notices=1, session_logs=1, inbox_logs=0)
    assert report["transport"]["statuses"] == dict(actions={"uncertain": 1}, events={"applied": 3, "skipped": 1},
                                                    dispositions={"applied": 3, "pending": 4, "selected": 2, "skipped": 1})
    assert report["transport"]["counts"] == dict(site_state=2, members=2, checkpoint_bindings=0, feeds=2,
                                                  anchors=6, events=4, dispositions=10, actions=1, attempts=1)
    cursor, = report["workspace"]["receiver_cursors"]
    assert cursor["cursor"]["through"] == 4 and cursor["cursor"]["complete_commit"] == current["route"][2]
    assert current["entry_id"] == archive.mirrors["current"] == context["entry"]["entry_id"]
    assert current["edition"][:4] == ["enterprise", "org-a", "research-a", "current"]
    assert current["route"][:2] == ["enterprise", "feed-a"]
    assert context["provenance"]["children"][0]["context_id"] == "ctx:" + archive.citation
    assert restored.store.get_entry(aliases["old"]["entry_id"]).stale
    assert pending["transport_state"] == "uncertain"
    assert relay.request("status", {"publication_id": pending["publication_id"]}) == dict(
        status="confirmed", commit=pending["commit"], seq=pending["seq"])
    restored_feed = restore_root / archive.network.b.path.name
    assert archive.network.b.git("--git-dir", str(restored_feed), "rev-parse", "main").strip().decode() == pending["commit"]
    assert release["version"] == archive.ctx.project_config.raw["release_destinations"][DESTINATION]["origin_methods"][0]["edition_sha256"]
    assert not list(restored.root.glob("relay-publications/*/*.pending"))
    assert list(archive.ctx.root.glob("relay-publications/*/*.pending"))


def test_checkpoint_rejects_another_edition_selected_at_the_same_commit(tmp_path, legacy_archive):
    """Even a valid receipt pin cannot be used as the upgrade route of a different mirror."""
    archive = legacy_archive
    first, second = sorted(archive.ctx.root.glob("relay-imports/*.json"))
    target = json.loads(first.read_bytes())
    other = json.loads(second.read_bytes())
    target.update({field: other[field] for field in ("commit", "seq", "digest")})
    first.write_bytes(canonical(target))
    with pytest.raises(InvalidFeed, match="changed_import_pin"):
        checkpoint(archive.ctx.root, archive.network.receiver.root, archive.bindings, tmp_path / "refused")


def test_checkpoint_rejects_unreviewed_bindings_and_changed_copies(tmp_path, legacy_archive):
    """Removing a reviewed binding or changing a saved cursor causes the comparison to fail."""
    archive = legacy_archive
    incomplete = dict(archive.bindings, feeds=archive.bindings["feeds"][1:])
    with pytest.raises(InvalidFeed, match="unmapped_directory_member"):
        checkpoint(archive.ctx.root, archive.network.receiver.root, incomplete, tmp_path / "refused")

    saved = tmp_path / "checkpoint"
    checkpoint(archive.ctx.root, archive.network.receiver.root, archive.bindings, saved)
    cursor, = (saved / "workspace/relay-receiver").glob("*/feeds.json")
    cursor.write_bytes(b"{}")
    with pytest.raises(InvalidFeed, match="checkpoint_bytes_changed"):
        verify_checkpoint(saved)


def test_command_verifies_the_same_checkpoint_in_another_process(tmp_path, legacy_archive, monkeypatch):
    """A separate command with its own hash seed verifies a report with two receiver cursors."""
    archive = legacy_archive
    network = archive.network
    third = Repo(network.root, "c", {"released.jsonl": b""})
    url = URL + "c.git"
    network.routes[url] = third.path
    network.directory.save({"members.txt": network.members + f"c ws-c {url}\n".encode()})
    receive_workspace_pages(archive.ctx, client=network.receiver)
    assert receive_workspace_pages(archive.ctx, client=network.receiver)
    archive.bindings["directory_commit"] = network.receiver.request("directory", {})["commit"]
    archive.bindings["feeds"].append(dict(site="c", workspace="ws-c", url=url, organization_id="org-c",
                                          workspace_id="research-c", feed_id="feed-c"))
    saved = tmp_path / "checkpoint"
    report = checkpoint(archive.ctx.root, network.receiver.root, archive.bindings, saved)
    monkeypatch.setenv("PYTHONHASHSEED", "17")
    monkeypatch.setenv("PYTHONPATH", "src")
    result = subprocess.run([sys.executable, "-m", "evals.multisite.upgrade", "verify", str(saved)],
                            capture_output=True, text=True, check=True)
    assert json.loads(result.stdout) == dict(workspace=report["workspace"]["counts"],
                                             transport=report["transport"]["counts"])
    assert report["workspace"]["counts"]["receiver_cursors"] == 2


def test_checkpoint_detects_changes_to_reviewed_bindings_with_no_mirror(tmp_path, legacy_archive):
    """Changing even the outgoing-only organization's mapping invalidates the checkpoint."""
    archive = legacy_archive
    saved = tmp_path / "checkpoint"
    checkpoint(archive.ctx.root, archive.network.receiver.root, archive.bindings, saved)
    path = saved / "bindings.json"
    bindings = json.loads(path.read_bytes())
    bindings["feeds"][1]["organization_id"] = "changed"
    path.write_bytes(canonical(bindings))
    with pytest.raises(InvalidFeed, match="checkpoint_bindings_changed"):
        verify_checkpoint(saved)
