"""Verify that hidden decision responses disappear from scientific representations.

Compare an independently copied store with and without a dependent response.
Freeze the read clock and compare complete authenticated HTTP responses alongside
the memory, direct context, and statement-release readers.
"""
from datetime import datetime, timezone
import shutil

import pytest

from opal.optimization import browser_reader
from opal.knowledge.context_retrieval import get_context
from opal.optimization.impact_projection import counts
from opal.knowledge.project_memory import build_project_memory_view
from opal.distributed.statement_release import eligibility_for_statement
from tests.components.optimization.browser_commands.test_discovery_responses import example
from tests.components.optimization.browser_http.test_decision_feed import BASE, Team, create, respond

pytestmark = pytest.mark.gate
SENTINEL = "Restricted ruling 7fde"
NOW = datetime(2026, 1, 15, 12, tzinfo=timezone.utc)


class FixedTime(datetime):
    @classmethod
    def now(cls, tz=None):
        return NOW


def _worlds(root, *, independent_source=False):
    a = Team(root / "present")
    decision = create(a.noor)
    evidence = a.ctx.store.write_entry("observation", "Source of the local assessment.", "alex")
    if independent_source:
        output = dict(output_id="source", entry_type="observation", content="Published maintenance schedule.")
        a.ctx.store.publish("independent-source", [output], source_user="alex")
    control = root / "absent"
    control.mkdir()
    shutil.copyfile(a.ctx.store.store_path, control / "knowledge_store.jsonl")
    b = Team(control)
    for world in (a, b):
        world.ctx.project_config.raw["science_demo"] = True
        world.ctx.sessions_dir = world.ctx.root / "sessions"
    command = respond(a.noor, decision, evidence, "change", "dependent-review")
    command.update(rationale=SENTINEL, text=SENTINEL)
    result = a.noor.post(BASE + "commands", json=command)
    assert result.status_code == 200, result.text
    return a, b, decision, evidence


def _narrow(world, evidence, mechanism):
    store = world.ctx.store
    if mechanism == "revocation":
        store.update_entry_metadata_fields(evidence, {"revoked": True})
    elif mechanism == "membership":
        del world.ctx.project_config.users["alex"]
    elif mechanism == "narrow_replacement":
        replacement = store.publish("narrow-correction", [dict(output_id="revision", entry_type="finding",
                                    content="Narrow replacement.", share_scope="private")], source_user="noor")[0]
        store.update_entry_metadata(evidence, "replaced_by", replacement)
        store.flag_stale(evidence, "Corrected observation.", replacement)
    elif mechanism == "private":
        entry = store.get_entry(evidence)
        entry.share_scope = "private"
        entry.source_user = "noor"
        with store.locked():
            store._replace_entry(entry)
    else:
        raise AssertionError(mechanism)


def _read_http(world, decision):
    routes = ["main-view", "records/" + decision, "overview", "feed?view=impact", "feed?view=following",
              "search?q=Restricted", "chat/context?q=Restricted", "search?q=Keep", "chat/context?q=Keep"]
    results = {}
    for route in routes:
        response = world.alex.get(BASE + route)
        headers = {k: v for k, v in response.headers.items() if k.lower() != "date"}
        assert response.status_code == (200 if world.member("east", "alex") else 404), (route, response.text)
        assert SENTINEL.encode() not in response.content, route
        results[route] = (response.status_code, response.content, headers)
    return results


def _scientific_reads(world, decision):
    store = world.ctx.store
    from opal.tool_executors import build_tool_executors
    tools = build_tool_executors(store, data_dir=str(world.ctx.root), schema_dir=str(world.ctx.root))
    return dict(memory=build_project_memory_view(store, "alex"), context=get_context(store, "alex", "ctx:" + decision, True),
                memory_tool=tools["get_project_memory"](user_id="alex"),
                context_tool=tools["get_context"]("ctx:" + decision, "alex", include_provenance=True),
                store_read=tools["store_read"](user_id="alex"), store_get=tools["store_get"](decision, user_id="alex"),
                store_summary=tools["store_summary"](user_id="alex"),
                search=tools["search_findings"](user_id="alex", entry_type="decision", contains=SENTINEL),
                direct=store.get_visible_entry(decision, "alex").to_dict(),
                export=eligibility_for_statement(world.ctx, "alex", decision, "partner"))


@pytest.mark.parametrize("mechanism", ["revocation", "private", "narrow_replacement", "membership"])
def test_hidden_response_matches_an_absent_response(tmp_path, monkeypatch, mechanism):
    """An inaccessible citation must leave the same wording, tokens, counts and headers as no response."""
    monkeypatch.setattr(browser_reader, "datetime", FixedTime)
    a, b, decision, evidence = _worlds(tmp_path)
    for world in (a, b):
        _narrow(world, evidence, mechanism)
    expected = _read_http(b, decision)
    assert _read_http(a, decision) == expected
    if mechanism != "membership":
        assert _scientific_reads(a, decision) == _scientific_reads(b, decision)
    a.ctx.store.write_entry("interpretation", "Unrelated private note.", "noor", share_scope="private")
    assert _read_http(a, decision) == expected
    if mechanism != "membership":
        assert _scientific_reads(a, decision) == _scientific_reads(b, decision)


def test_counts_use_latest_eligible_disposition_per_decision():
    """Count two decisions once each while preserving distinct kept and changed dispositions on each discovery."""
    def row(key, version, discovery, disposition, flagged):
        return dict(id=f"{key}-{version}", record_id=key, decision_version=version, discovery_id=discovery, discovery_ref={"id": discovery},
                    disposition=disposition, needs_reassessment=flagged)
    rows = [row("D1", 2, "T2", "keep", True), row("D1", 3, "T3", "change", False), row("D2", 2, "T2", "keep", True)]
    discovery = counts([rows[0], rows[2]], "discovery")
    objective = counts(rows, "objective")
    assert (discovery["reviewed"], discovery["kept"], discovery["changed"], discovery["needs_reassessment"]) == (2, 2, 0, 2)
    assert (objective["reviewed"], objective["kept"], objective["changed"], objective["needs_reassessment"]) == (2, 1, 1, 2)


@pytest.mark.parametrize("action", ["decision.revise", "decision.resolve"])
def test_separately_authorized_update_survives_a_hidden_response(tmp_path, monkeypatch, action):
    """A public wording or disposition update after the hidden response, with its rationale, reaches a peer in both worlds
    and must look identical in them."""
    from opal.optimization import browser_command_records
    monkeypatch.setattr(browser_reader, "datetime", FixedTime)
    monkeypatch.setattr(browser_command_records, "datetime", FixedTime)
    a, b, decision, evidence = _worlds(tmp_path)
    for world in (a, b):
        doc = world.noor.get(BASE + "records/" + decision).json()["record"]
        payload = dict(action=action, request_id="public", target_id=decision, record_token=doc["record_token"],
                       rationale="Published maintenance schedule.")
        if action == "decision.revise":
            payload.update(text="Resume the scheduled review.", audience="workspace", scope="workspace",
                           condition="All teams have the published schedule.")
        response = world.noor.post(BASE + "commands", json=payload)
        assert response.status_code == 200, response.text
        _narrow(world, evidence, "revocation")
        shown = world.alex.get(BASE + "records/" + decision).json()["record"]
        assert shown["decision"]["rationale"] == payload["rationale"]
        if action == "decision.revise":
            assert (shown["text"], shown["decision"]["condition"]) == (payload["text"], payload["condition"])
        else:
            assert (shown["text"], shown["decision"]["state"]) == ("Keep 09:00.", "resolved")
    assert _read_http(a, decision) == _read_http(b, decision)
    assert _scientific_reads(a, decision) == _scientific_reads(b, decision)


@pytest.mark.parametrize("keep_after_change", (False, True))
def test_independently_supported_response_survives_a_hidden_response(tmp_path, monkeypatch, keep_after_change):
    """A new attributable change and a subsequent keep must match an independently identical public history."""
    from opal.optimization import browser_command_records
    monkeypatch.setattr(browser_reader, "datetime", FixedTime)
    monkeypatch.setattr(browser_command_records, "datetime", FixedTime)
    a, b, decision, first_source = _worlds(tmp_path, independent_source=True)
    for world in (a, b):
        source = world.ctx.store.publication_entry_id("independent-source", "source", source_user="alex")
        change = respond(world.noor, decision, source, "change", "public-owner-response")
        change.update(text="Use the published schedule.", rationale="The public booking specifies this schedule.")
        assert world.noor.post(BASE + "commands", json=change).status_code == 200
        if keep_after_change:
            keep = respond(world.noor, decision, source, "keep", "public-keep")
            assert world.noor.post(BASE + "commands", json=keep).status_code == 200
        _narrow(world, first_source, "revocation")
    record = a.alex.get(BASE + "records/" + decision).json()["record"]
    assert record["text"] == "Use the published schedule."
    assert record["latest_response"]["decision_version"] == (3 if keep_after_change else 2)
    assert _read_http(a, decision) == _read_http(b, decision)
    assert _scientific_reads(a, decision) == _scientific_reads(b, decision)


def test_keep_cannot_repeat_inaccessible_previous_wording(tmp_path, monkeypatch):
    """A later keep that copied the hidden response's wording must also disappear after revocation."""
    from opal.optimization import browser_command_records
    monkeypatch.setattr(browser_reader, "datetime", FixedTime)
    monkeypatch.setattr(browser_command_records, "datetime", FixedTime)
    a, b, decision, first_source = _worlds(tmp_path, independent_source=True)
    source = a.ctx.store.publication_entry_id("independent-source", "source", source_user="alex")
    keep = respond(a.noor, decision, source, "keep", "inherited-keep")
    assert a.noor.post(BASE + "commands", json=keep).status_code == 200
    for world in (a, b):
        _narrow(world, first_source, "revocation")
    assert _read_http(a, decision) == _read_http(b, decision)
    assert _scientific_reads(a, decision) == _scientific_reads(b, decision)


def _test_step(ctx, decision, thread, finding):
    import json
    from opal.networking.germinate_history import JOURNAL_OPERATION
    from tests.components.optimization.browser_commands.test_discovery_responses import _reference
    step = dict(actor="alice", decision_id=decision, decision_ref=_reference(ctx, decision),
                thread_id="test-thread", thread_entry_id=thread, discovery_ref=_reference(ctx, thread),
                operator_mode="replay", step="Review this decision.", reason="Check the recorded observation.",
                record_ids=[finding], result_for=None)
    output = dict(output_id="decision", entry_type="relationship", content=json.dumps({"steps": [step]}),
                  share_scope="workspace", derived_from=[thread], metadata=dict(origin="germinate_decision"))
    return ctx.store.publish(JOURNAL_OPERATION + decision, [output], source_user="system")[0]


def test_response_projection_keeps_historical_counts_through_correction(example):
    """Genuine owner commands over two replay-labelled proposals must count two distinct decisions through correction."""
    from opal.optimization.browser_commands import apply_browser_command
    from opal.optimization.impact_projection import main_view
    from tests.components.optimization.browser_commands.test_discovery_responses import _reference, _response
    ctx, first, thread, finding = example
    second = ctx.store.write_entry("decision", "Check instrument drift.", "alice",
                                   metadata=dict(objective_id="redox", decision_version=1, decision_state="active"))
    for decision in (first, second):
        _test_step(ctx, decision, thread, finding)
        keep = _response(ctx, decision, finding, discovery_ref=_reference(ctx, thread))
        status, _ = apply_browser_command(ctx, "alice", {**keep, "request_id": decision + "-keep"})
        assert status == 200
    change = _response(ctx, first, finding, discovery_ref=_reference(ctx, thread))
    change.update(disposition="change", text="Use the new calibration.", request_id="change")
    applied = apply_browser_command(ctx, "alice", change)
    assert applied[0] == 200 and apply_browser_command(ctx, "alice", change) == applied
    snapshot = ctx.store.store_path.read_bytes()
    current = main_view(ctx, "bob", decision_id=first)
    assert ctx.store.store_path.read_bytes() == snapshot
    assert (current["impact"]["reviewed"], current["impact"]["kept"], current["impact"]["changed"]) == (2, 1, 1)
    assert len(current["responses"]) == 2 and current["latency"] is None
    for viewer in ("alice", "bob"):
        feed = browser_reader.BrowserReader(ctx, viewer).feed("impact")["counts"]
        assert (feed["reviewed"], feed["kept"], feed["changed"], feed["basis"]) == (
            2, 1, 1, current["impact"]["basis"])
    ctx.store.flag_stale(finding, "Calibration corrected.", thread)
    history = main_view(ctx, "bob", decision_id=first)
    assert (history["impact"]["reviewed"], history["impact"]["needs_reassessment"], history["step"]) == (2, 2, None)


def _independent_context(ctx, root):
    from copy import copy
    from opal.knowledge.knowledge_store import KnowledgeStore
    result = copy(ctx)
    result.root = root
    root.mkdir()
    shutil.copyfile(ctx.store.store_path, root / "knowledge_store.jsonl")
    result.store = KnowledgeStore(root / "knowledge_store.jsonl")
    result.sessions_dir = root / "sessions"
    result.session_mgr = None
    return result


def _credit_readback(ctx, decision):
    from opal.optimization.browser_http import PREFIX, create_browser_app
    from opal.optimization.browser_http_auth import LocalSessions, Principal
    from opal.tool_executors import build_tool_executors
    from starlette.testclient import TestClient
    from types import SimpleNamespace
    origin = "http://127.0.0.1:8791"
    sessions = LocalSessions(ctx.root / "auth", origin)
    registry = SimpleNamespace(context=lambda _: ctx, member=lambda ws, user: ws == ctx.workspace_id and user in ctx.project_config.users)
    client = TestClient(create_browser_app(sessions, registry), base_url=origin, headers={"Origin": origin})
    token = sessions.issue(Principal("bob", ctx.workspace_id))
    assert client.post(PREFIX + "/session/exchange", data={"grant": token}, follow_redirects=False).status_code == 303
    outputs = {}
    for route in ["main-view", "records/" + decision, "feed?view=impact", "overview", "chat/context?q=schedule"]:
        result = client.get(PREFIX + "/workspaces/team/" + route)
        assert result.status_code == 200 and SENTINEL.encode() not in result.content
        outputs[route] = (result.content, {k: v for k, v in result.headers.items() if k.lower() != "date"})
    tools = build_tool_executors(ctx.store, data_dir=str(ctx.root), schema_dir=str(ctx.root))
    outputs["raw"] = tools["store_read"](user_id="bob")
    return outputs


def test_credited_response_inherits_the_edition_seen_by_its_journal(example, tmp_path, monkeypatch):
    """A journal made before the hidden response preserves an independent attributable review through a cold rebuild."""
    import json
    from opal.optimization import browser_command_records
    from opal.optimization.browser_commands import apply_browser_command
    from tests.components.optimization.browser_commands.test_discovery_responses import _offer, _reference, _response
    monkeypatch.setattr(browser_reader, "datetime", FixedTime)
    monkeypatch.setattr(browser_command_records, "datetime", FixedTime)
    ctx, decision, thread, finding = example
    ctx.session_mgr = None
    _offer(ctx, decision, thread, finding)
    secret = ctx.store.write_entry("observation", "Restricted meeting record.", "alice")
    control = _independent_context(ctx, tmp_path / "absent")
    hidden = dict(_response(ctx, decision, secret), text=SENTINEL, disposition="change", request_id="hidden")
    assert apply_browser_command(ctx, "alice", hidden)[0] == 200
    for world in (ctx, control):
        public = _response(world, decision, finding, discovery_ref=_reference(world, thread))
        public.update(text="Use the scheduled reference.", disposition="change", request_id="independent")
        assert apply_browser_command(world, "alice", public)[0] == 200
        world.store.update_entry_metadata(secret, "revoked", True)
    expected = _credit_readback(control, decision)
    for source in (ctx, _independent_context(ctx, tmp_path / "rebuilt")):
        actual = _credit_readback(source, decision)
        assert actual == expected
        view = json.loads(actual["main-view"][0])
        assert view["decision"]["text"] == "Use the scheduled reference."
        assert view["impact"]["reviewed"] == view["impact"]["changed"] == 1
        assert view["step"]["journal_id"] == view["responses"][0]["eligibility"]["id"]


def test_journal_bound_to_hidden_wording_still_inherits_its_basis(example):
    """An exact binding made after the dependent response must still hide the journal when its source is revoked."""
    from opal.optimization.browser_commands import apply_browser_command
    from opal.networking.germinate_history import JOURNAL_OPERATION
    from tests.components.optimization.browser_commands.test_discovery_responses import _offer, _response
    ctx, decision, thread, finding = example
    secret = ctx.store.write_entry("observation", "Restricted source of instructions.", "alice")
    hidden = dict(_response(ctx, decision, secret), text=SENTINEL, disposition="change", request_id="hidden")
    assert apply_browser_command(ctx, "alice", hidden)[0] == 200
    _offer(ctx, decision, thread, finding)
    journal = ctx.store.publication_entry_id(JOURNAL_OPERATION + "fixture", "decision")
    assert ctx.store.get_visible_entry(journal, "bob")
    # A subsequent revision records the exact historical token to exercise the pinned edition path.
    public = _response(ctx, decision, finding)
    public.update(text="Use the scheduled reference.", disposition="change", request_id="independent")
    assert apply_browser_command(ctx, "alice", public)[0] == 200
    ctx.store.update_entry_metadata(secret, "revoked", True)
    assert ctx.store.get_visible_entry(journal, "bob") is None


def test_cold_read_tracks_only_its_saved_estimate_and_governing_revision(example, tmp_path):
    """Rebuild from copied JSONL, revise assumptions, then revise the objective and preserve the original estimate basis."""
    from copy import copy
    from opal.optimization.impact_economics import apply_action
    from opal.optimization.impact_projection import main_view
    from opal.knowledge.knowledge_store import KnowledgeStore
    from opal.knowledge.workspace_objectives import publish_configured_objectives
    from tests.components.optimization.browser_commands.test_impact_economics import _save
    ctx, decision, _, _ = example
    ctx.store.update_entry_metadata(decision, "selected_option", "pool")
    initial = main_view(ctx, "bob", decision_id=decision)
    first = _save(ctx, decision)
    first["objective"] = initial["objective"]["ref"]
    assert apply_action(ctx, "alice", first)[0] == 200
    stored = main_view(ctx, "bob", decision_id=decision)
    cold = copy(ctx)
    cold.root = tmp_path / "cold"
    cold.root.mkdir()
    path = cold.root / "knowledge_store.jsonl"
    shutil.copyfile(ctx.store.store_path, path)
    cold.store = KnowledgeStore(path)
    cold.sessions_dir = cold.root / "sessions"
    assert main_view(cold, "bob", decision_id=decision) == stored
    next_estimate = _save(cold, decision, chance=0.5, request="revised", previous=stored["economics"]["estimate_ref"])
    next_estimate["objective"] = initial["objective"]["ref"]
    assert apply_action(cold, "alice", next_estimate)[0] == 200
    revised = main_view(cold, "bob", decision_id=decision)
    spec = dict(cold.project_config.project_objectives[0], outcome="Assess the revised measurement objective.")
    cold.project_config.project_objectives = [spec]
    cold.project_config.raw["project"]["objectives"] = [spec]
    publish_configured_objectives(cold.store, "team", cold.project_config)
    final = main_view(cold, "bob", decision_id=decision)
    assert initial["economics"] is None and revised["economics"]["forecast_change"]["delta_hours"] == 4.8
    assert revised["economics"]["plan_comparison"]["delta_expected_labor_cost"] == -200
    assert final["objective"]["revision"] != revised["objective"]["revision"] and final["step"] is None
    assert final["economics"]["estimate_ref"] == revised["economics"]["estimate_ref"]
    assert final["trust"]["headline"] == "Basis changed" and final["discovery"]["needs_reassessment"]
