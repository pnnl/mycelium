"""Verify changed-premise propagation across independently stored exact relay mirrors.

Isolated receivers import canonical measurement pages and process exact notices
before and after body selection. Transport and model selection have separate coverage.
"""

import base64
import json
from types import SimpleNamespace

import pytest

from opal.networking.inbox import InboxStore
from opal.knowledge.knowledge_store import KnowledgeStore
from opal.distributed.relay_import import import_selected_page
from opal.distributed.relay_premises import reconcile_import, record_notice
from opal.distributed.relay_protocol import ADDRESS, canonical, digest
from opal.knowledge.scientific_premises import premise_state
from opal.session_integration import SessionManager


pytestmark = pytest.mark.gate


def workspace(root, site):
    path = root / site
    store = KnowledgeStore(str(path / "knowledge_store.jsonl"), hub_id=site)
    config = SimpleNamespace(users={"author": {}, "peer": {}}, project_objectives=[])
    return SimpleNamespace(root=path, store=store, workspace_id="ws-" + site, project_config=config)


def page(site, name, text, *, deps=(), result=None):
    data = dict(
        type="finding",
        author="author",
        text=text,
        condition="",
        limitations="One instrument.",
        result=result,
        method=None,
        decision=None,
        file_hashes=[],
        deps=list(deps),
        links=[],
    )
    raw = canonical(data)
    ref = dict(site=site, workspace="ws-" + site, page=name, version=digest(raw))
    event = dict(
        protocol=1,
        network="network",
        seq=1,
        kind="page",
        **ref,
        review="pending",
        file_hashes=[],
        deps=list(deps),
        links=[],
    )
    row = dict(event=event, commit="1" * 40, seq=1, digest=digest(canonical(event)))
    return (
        ref,
        row,
        dict(**row, body_b64=base64.b64encode(raw).decode(), reasons=["dependency"], status="selected"),
    )


def acquire(ctx, item, releases=()):
    ref, row, selected = item
    member = dict(site=ref["site"], workspace=ref["workspace"])
    mirror = import_selected_page(ctx, "network", member, row, selected, confirmed_releases=list(releases))
    reconcile_import(ctx, mirror)
    return mirror


def notice(ref, seq, kind, **extra):
    return dict(protocol=1, network="network", seq=seq, kind=kind, **ref, **extra)


@pytest.mark.parametrize("kind", ["withdrawn", "superseded"])
def test_three_site_correction_and_exact_receipt(tmp_path, kind):
    """C qualifies its held B result from A while B is offline and a later review and replay preserve one correction receipt."""
    a, b, c = (workspace(tmp_path, s) for s in "abc")
    method_key = a.store.write_entry("finding", "First sensor procedure", "author")
    method = page("a", method_key, "First procedure")
    held = acquire(b, method)
    trial = b.store.write_entry("finding", "Computed 3", "author", [held], metadata=dict(system_generated=True))
    result = dict(
        outcome="reproduced",
        quantity="temperature difference",
        value=3,
        reference_value=3,
        unit="C",
        reason=None,
    )
    publication = page("b", trial, "Computed 3", deps=[method[0]], result=result)
    returned = acquire(a, publication, [method[0]])
    copy = acquire(c, publication)
    note = c.store.write_entry("finding", "Laboratory note", "author", [copy])
    control = acquire(
        c, page("b", "unrelated", "Independent result", deps=[{**method[0], "version": "f" * 64}])
    )
    cause = notice(
        method[0],
        3,
        kind,
        **(
            dict(reason="withdrawn")
            if kind == "withdrawn"
            else dict(replacement={**method[0], "version": "2" * 64})
        ),
    )
    record_notice(c, cause)
    record_notice(a, cause)
    assert not premise_state(b.store).affected
    assert set(premise_state(c.store).affected) == {copy, note}
    assert set(premise_state(a.store).affected) == {returned}
    assert not premise_state(c.store).is_affected(control)
    record_notice(b, cause)
    reconcile_import(b, held)
    assert b.store.get_entry(held).stale
    assert set(premise_state(b.store).affected) == {held, trial}

    approved = notice(publication[0], 5, "qualified", reason="review_updated", review="approved")
    changed = notice(publication[0], 4, "qualified", reason="basis_changed", review="pending")
    for event in (approved, changed, approved, changed, cause):
        record_notice(a, event)
        reconcile_import(a, returned)
    a.store._index.path.unlink()
    a = workspace(tmp_path, "a")
    entry = a.store.get_entry(returned)
    assert entry.metadata["remote"]["review"] == "approved" and not entry.metadata["pending_review"]
    assert premise_state(a.store).qualification(returned, "author") == dict(
        basis_changed=True, reasons=[dict(kind="released_premise_changed")]
    )
    inbox = InboxStore(a.root)
    assert len(inbox.unread("author")) == 1 and not inbox.unread("peer")
    manager = SessionManager(a.store, {}, [], a.root / "sessions", workspace_root=a.root)
    assert "Reconsider the result" in manager.start_session("author")
    again = SessionManager(a.store, {}, [], a.root / "sessions", workspace_root=a.root)
    assert "Reconsider the result" not in again.start_session("author")
    assert len(inbox.surfaced_delivery_ids("author")) == 1


def test_notice_beats_copy_without_fetching_replacement(tmp_path):
    """A previously received supersession qualifies a late dependent without fetching the missing replacement."""
    c = workspace(tmp_path, "c")
    source = page("a", "sensor", "Original method")
    correction = notice(source[0], 2, "superseded", replacement={**source[0], "version": "a" * 64})
    record_notice(c, correction)
    record_notice(c, correction)
    late = acquire(c, page("b", "result", "Later copy", deps=[source[0]]))
    held = acquire(c, source)
    assert c.store.get_entry(held).stale
    assert set(premise_state(c.store).affected) == {held, late}
    assert len(list((c.root / "relay-imports").glob("*.json"))) == 2


def test_authored_local_edition_requires_exact_protected_confirmation(tmp_path):
    """A remote challenge reaches a local author only through the confirmed network, content hash and scientific version.
    A well-formed receipt that names another network, edition or local version leaves the local records unaffected.
    """
    from opal.knowledge.authoritative_changes import effective_version
    from opal.distributed.relay_premises import confirmed_premise

    ctx = workspace(tmp_path, "a")
    route = dict(network="network", site="a", workspace="ws-a")
    ctx.project_config.raw = {"release_destinations": {"demo": {"git_feed": dict(**route, enabled=True)}}}
    ctx.store._browser_config = lambda: ctx.project_config
    local = ctx.store.write_entry("finding", "Initial transfer estimate", "author")
    child = ctx.store.write_entry("finding", "Local conclusion", "author", [local])
    target = page("a", local, "Initial transfer estimate")[0]

    def challenged(ref):
        source = page("b", "independent", "Reference calibration")
        data = json.loads(base64.b64decode(source[2]["body_b64"]))
        data["links"] = [dict(relation="challenges", target=ref)]
        raw = canonical(data)
        event = dict(source[1]["event"], links=data["links"], version=digest(raw))
        row = dict(source[1], event=event, digest=digest(canonical(event)))
        acquire(
            ctx,
            (
                {k: event[k] for k in ADDRESS},
                row,
                dict(**row, body_b64=base64.b64encode(raw).decode(), status="selected", reasons=["held_link"]),
            ),
        )

    challenged(target)
    assert not premise_state(ctx.store).affected
    root = ctx.root / "relay-publications" / digest(canonical(["demo", route]))
    root.mkdir(parents=True)
    receipt = root / (digest(local.encode()) + ".json")
    local_version = effective_version(ctx.store.get_entry(local))
    state = dict(
        address=target, version=target["version"], kind="page", seq=1, commit="c" * 40, network="network"
    )
    receipt.write_bytes(canonical(state))
    assert confirmed_premise(ctx.store, "network", target) is None
    from opal.knowledge.browser_basis import atomic_write

    exact = dict(state, local_version=local_version)
    other = "e" * 64
    for mismatch in (
        dict(network="other-network"),
        dict(address={**target, "version": other}),
        dict(version=other),
        dict(local_version="lv1:" + other),
    ):
        atomic_write(receipt, canonical({**exact, **mismatch}))
        assert not premise_state(ctx.store).affected, mismatch
    atomic_write(receipt, canonical(exact))
    assert confirmed_premise(ctx.store, "other-network", target) is None
    assert confirmed_premise(ctx.store, "network", {**target, "version": other}) is None
    assert confirmed_premise(ctx.store, "network", target) == (local, local_version)
    assert set(premise_state(ctx.store).affected) == {local, child}
