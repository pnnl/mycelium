"""Test contract: a planned investigation has the approved tools, readership and report attribution.

How: script the loop or provider response on a temporary store and inspect actual requests, tools and writes.
Out of scope: model judgment, provider behavior and external specialist services.
"""

import json
from types import SimpleNamespace

import pytest

from opal import core_utils
from opal.agentic_analysis import adaptive_investigator, background_investigator, context_execution
from opal.agentic_analysis.investigation_factory import make_investigator
from opal.agentic_analysis.investigation_loop import LoopResult
from opal.knowledge.planning import source_pins
from opal.tool_executors import BACKGROUND_TOOL_DEFS, build_tool_executors
from tests.components.networking.germination.test_planning_effects import (
    _EMPTY, _queue, _save, _settings, _wait_target, jobs, site,
)


pytestmark = pytest.mark.gate
_TOOLS = {"read_entries", "literature_search", "store_write"}


def _admit(site, monkeypatch, *, capability="read_entries", explicit=False):
    plan, question, _ = _wait_target(site)
    task = dict(owner="agent", beneficiary="lee", reviewer="pat", questions=[question], inputs=[],
                output="Index", check="Verified", reason="Allow lookup.", origin="inferred")
    if capability:
        task["capability"] = capability
    if explicit:
        task.update(origin="explicit", requester="pat")
    key = plan.propose("pat" if explicit else "system", "index", task, source_pins(site.store, [question]))
    (journal, step), = _save(site, monkeypatch, dict(_EMPTY, queue=[key]))
    _settings(site, agent_jobs={"lee": [capability or "investigate"]})
    site.drain()
    entry, = _queue(site)
    assert step.get("capability") == capability
    return entry, question


def _investigator(site, mode, calls, tools=_TOOLS):
    executors = build_tool_executors(site.store, data_dir=str(site.root), schema_dir=str(site.root / "schemas"))

    def search(**kwargs):
        calls.append("literature_search")
        return "{}"

    executors["literature_search"] = search
    definitions = [row for row in BACKGROUND_TOOL_DEFS if row["function"]["name"] in tools]
    return make_investigator(mode, tool_executors=executors, tool_definitions=definitions, knowledge_store=site.store)


def _report(**changes):
    metadata = dict(tldr="An index.", outcome=dict(resolution="complete", remaining_work=[]))
    return dict(entry_type="finding", content="An index.", source_user="system",
                metadata_json=json.dumps(metadata)) | changes


def _script(monkeypatch, mode, run, calls):
    def context(store, user_id, task, *, mode, workspace_id):
        if mode != "none":
            calls.append("prefetch")
        return dict(status="skipped", entries=[], routes=[], trace=dict(retrieved=[], injected=[], used=[]))

    def loop(*, tools, messages, tool_executor, **kwargs):
        transcript = []

        def call(name, **args):
            result = tool_executor(name, args)
            transcript.append(dict(name=name, arguments=args, result=result))
            return json.loads(result)

        run({row["function"]["name"]: row["function"] for row in tools}, call)
        messages.append(dict(role="assistant", tool_calls=transcript))
        return "Done" if mode == "baseline" else LoopResult(answer="Done")

    monkeypatch.setattr(context_execution, "get_network_context", context)
    if mode == "baseline":
        monkeypatch.setattr(background_investigator, "agent_loop", loop)
    else:
        monkeypatch.setattr(adaptive_investigator, "run_loop", loop)


def _execute(site, investigator, entry):
    worker = site.worker()
    worker._build_investigator = lambda ctx: investigator
    return jobs.execute(worker, site, site.config, entry)


@pytest.mark.parametrize("mode", ["baseline", "adaptive"])
@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize("capability", ["read_entries", None])
def test_scope_controls_both_advertisement_and_execution(site, monkeypatch, mode, explicit, capability):
    """A named grant allows only lookup and reporting. A generic one retains normal tools. Neither can read
    personal notes or confuse an explicit requester with the beneficiary of inferred work.
    """
    entry, question = _admit(site, monkeypatch, capability=capability, explicit=explicit)
    hidden = [site.store.write_entry("observation", "Private.", person, share_scope="private")
              for person in ("pat", "lee", "system")]
    calls = []
    seen = {}
    investigator = _investigator(site, mode, calls)

    def run(tools, call):
        seen["tools"] = tools
        seen["search"] = call("literature_search")
        seen["read"] = call("read_entries", context_ids=[question, *hidden], user_id="pat", mode="none")
        seen["write"] = call("store_write", **_report(derived_from="ctx:" + question))

    _script(monkeypatch, mode, run, calls)
    completed = _execute(site, investigator, entry)
    assert completed and investigator._allowed_tool_names == _TOOLS
    assert set(seen["tools"]) == (_TOOLS if capability is None else {"read_entries", "store_write"})
    assert calls == (["prefetch", "literature_search"] if capability is None else [])
    assert ("error" in seen["search"]) == (capability is not None)
    assert [row["entry_id"] for row in seen["read"]["entries"]] == [question]
    fields = seen["tools"]["store_write"]["parameters"]["properties"]
    assert fields["entry_type"]["enum"] == ["finding"] and fields["source_user"]["enum"] == ["system"]
    report = site.store.get_entry(seen["write"]["entry_id"])
    assert report.source_user == ("pat" if explicit else "system")
    assert report.metadata.get("requester") == ("pat" if explicit else None)
    assert ("requester" in report.metadata) == explicit
    assert report.metadata.get("pending_review", False) == (not explicit)
    assert report.metadata["derived_from_user"] == "lee" and report.metadata["tldr"] == "An index."
    assert report.metadata["delivery"]["recipient_user_ids"] == ["lee"] and question in report.derived_from


@pytest.mark.parametrize("mode", ["baseline", "adaptive"])
def test_report_sink_rejects_untrusted_instructions(site, monkeypatch, mode):
    """Forged record types, actors, routing and review fields must leave no writes before a valid finding."""
    entry, _ = _admit(site, monkeypatch)
    calls = []
    outcomes = []
    investigator = _investigator(site, mode, calls)

    def run(tools, call):
        metadata = json.loads(_report()["metadata_json"])
        before = site.store.count()
        for override in (dict(entry_type="task"), dict(source_user="pat"),
                         dict(metadata_json=json.dumps(dict(metadata, requester="pat"))),
                         dict(metadata_json=json.dumps(dict(metadata, delivery={"recipient_user_ids": ["pat"]}))),
                         dict(metadata_json=json.dumps(dict(metadata, pending_review=False)))):
            outcomes.append(call("store_write", **_report(**override)))
        calls.append(site.store.count() - before)
        call("store_write", **_report())

    _script(monkeypatch, mode, run, calls)
    completed = _execute(site, investigator, entry)
    assert completed and len(outcomes) == 5 and all("error" in outcome for outcome in outcomes)
    assert calls == [0] and len(site.store.read_entries(entry_type="finding")) == 1


@pytest.mark.parametrize("mode", ["baseline", "adaptive"])
@pytest.mark.parametrize("drift", ["requester", "beneficiary", "source", "capability"])
def test_live_authority_precedes_the_tool_effect(site, monkeypatch, mode, drift):
    """Removing either person, changing the premise or revoking the tool during generation stops dispatch and publication."""
    entry, question = _admit(site, monkeypatch, capability="literature_search", explicit=True)
    calls = []
    investigator = _investigator(site, mode, calls)

    def run(tools, call):
        calls.append("started")
        if drift == "source":
            site.store.update_entry_metadata(question, "condition", "Superseded.")
        elif drift == "capability":
            site.config.raw["planning"]["agent_jobs"].clear()
        else:
            site.config.users.pop("pat" if drift == "requester" else "lee")
        call("literature_search")
        call("store_write", **_report())

    _script(monkeypatch, mode, run, calls)
    completed = _execute(site, investigator, entry)
    assert not completed and calls == ["started"] and not site.store.read_entries(entry_type="finding")


@pytest.mark.parametrize("missing", ["definition", "executor"])
def test_unavailable_approved_tool_never_falls_back(site, monkeypatch, missing):
    """Neither an executable hidden tool nor an advertised uninstalled tool authorizes a generic investigation."""
    entry, _ = _admit(site, monkeypatch)
    calls = []
    investigator = _investigator(site, "baseline", calls)
    if missing == "executor":
        del investigator._executors["read_entries"]
    else:
        investigator._tool_defs = [row for row in investigator._tool_defs if row["function"]["name"] != "read_entries"]
        investigator._allowed_tool_names = frozenset(_TOOLS - {"read_entries"})

    def run(tools, call):
        calls.append("started")
        call("store_write", **_report())

    _script(monkeypatch, "baseline", run, calls)
    completed = _execute(site, investigator, entry)
    assert not completed and not calls and not site.store.read_entries(entry_type="finding")


@pytest.mark.parametrize("mode", ["baseline", "adaptive"])
def test_revoked_extra_citation_cannot_reenter_a_report(site, monkeypatch, mode):
    """A citation added by the investigator must be shareable and current even when absent from the job itself."""
    entry, _ = _admit(site, monkeypatch)
    revoked = site.store.write_entry("observation", "Withdrawn.", "pat", metadata={"revoked": True})
    calls = []
    investigator = _investigator(site, mode, calls)

    def run(tools, call):
        calls.append(call("store_write", **_report(derived_from=revoked)))
        call("store_write", **_report())

    _script(monkeypatch, mode, run, calls)
    completed = _execute(site, investigator, entry)
    assert completed and len(calls) == 1 and "error" in calls[0]
    assert len(site.store.read_entries(entry_type="finding")) == 1


@pytest.mark.parametrize("mode", ["baseline", "adaptive"])
@pytest.mark.parametrize("lose_grant", ["write", "finalize"])
def test_live_grant_is_checked_under_lock_at_each_mutation(site, monkeypatch, mode, lose_grant):
    """A lost grant during normalization stops insertion. Losing it after insertion prevents any finalization,
    so the inserted record stays exactly as it was when the grant expired.
    """
    checks = []
    calls = []
    inserted = []
    investigator = _investigator(site, mode, calls)
    scope = background_investigator.TaskScope("Make index", "lee", "Check coverage", [], "unknown", "inferred")

    def check():
        checks.append(site.store.locked()._is_owned())
        if lose_grant in calls:
            raise PermissionError("Expired claim")

    def normalize(content):
        calls.append("write")
        return content

    def run(tools, call):
        saved = call("store_write", **_report())
        inserted.append(site.store.get_entry(saved["entry_id"]).to_dict())
        calls.append("finalize")

    investigator._finding_content_normalizer = normalize
    _script(monkeypatch, mode, run, calls)
    scoped = investigator.for_planning("read_entries", check)
    with pytest.raises(PermissionError, match="Expired claim"):
        scoped.investigate(scope)
    findings = site.store.read_entries(entry_type="finding")
    assert checks and all(checks)
    if lose_grant == "write":
        assert not findings
    else:
        report, = findings
        assert report.metadata["pending_review"] and report.metadata["derived_from_user"] == "lee"
        assert "notebook_path" not in report.metadata and "requester" not in report.metadata
        assert [report.to_dict()] == inserted


def _reply(block, reason="tool_use"):
    return SimpleNamespace(content=[block], stop_reason=reason, usage=SimpleNamespace(input_tokens=8, output_tokens=4))


def _replayed_result(request, tool_id):
    for message in request["messages"]:
        if isinstance(message["content"], list):
            for block in message["content"]:
                if block.get("tool_use_id") == tool_id:
                    return json.loads(block["content"])
    pytest.fail("Missing replayed tool result")


@pytest.mark.parametrize("mode", ["baseline", "adaptive"])
@pytest.mark.parametrize("revoke", [False, True])
def test_provider_replay_requires_a_current_grant(site, monkeypatch, mode, revoke):
    """Script lookup, finding and wrap-up through the real loop. Revocation after lookup must stop the second request."""
    entry, question = _admit(site, monkeypatch)
    site.store.write_entry("decision", "Private reminder.", "lee", share_scope="private")
    site.store.write_entry("decision", "Common reminder.", "pat")
    investigator = _investigator(site, mode, [])
    read = investigator._executors["read_entries"]
    responses = iter([
        _reply(SimpleNamespace(type="tool_use", id="lookup", name="read_entries", input={"context_ids": [question]})),
        _reply(SimpleNamespace(type="tool_use", id="save", name="store_write", input=_report(derived_from=question))),
        _reply(SimpleNamespace(type="text", text="Done."), reason="end_turn"),
    ])
    requests = []

    def after_lookup(**kwargs):
        result = read(**kwargs)
        if revoke:
            site.config.raw["planning"]["agent_jobs"].clear()
        return result

    def send(client, request):
        requests.append(request)
        return next(responses)

    investigator._executors["read_entries"] = after_lookup
    monkeypatch.setattr(core_utils, "_get_client", lambda: object())
    monkeypatch.setattr(core_utils, "_send_message", send)
    monkeypatch.setattr(core_utils, "_record_call_usage", lambda *args, **kwargs: None)
    completed = _execute(site, investigator, entry)
    assert len(requests) == (1 if revoke else 3) and completed == (not revoke)
    assert "Common reminder." in json.dumps(requests[0]) and "Private reminder." not in json.dumps(requests)
    assert "get_network_context" not in json.dumps(requests[0]["messages"])
    for request in requests:
        assert {tool["name"] for tool in request["tools"]} == {"read_entries", "store_write"}
    if revoke:
        assert not site.store.read_entries(entry_type="finding")
    else:
        record, = _replayed_result(requests[1], "lookup")["entries"]
        finding = site.store.get_entry(_replayed_result(requests[2], "save")["entry_id"])
        assert record["entry_id"] == question and record["content"] == site.store.get_entry(question).content
        assert finding.metadata["planning_request"] == entry.metadata["planning_request"]
        assert entry.metadata["planning_journal"] in finding.derived_from


def _extra_read(site, channel, question, extra, supplied, monkeypatch):
    from opal.knowledge import network_context

    if channel == "packet":
        record = network_context._preview(site.store.get_entry(extra))
        packet = dict(status="completed", entries=[record], routes=[], trace=dict(retrieved=[extra]))
        monkeypatch.setattr(context_execution, "get_network_context", lambda *a, **kw: packet)
    if channel == "selector":
        def select(**arguments):
            supplied.append(arguments["task_prompt"])
            return {"selected": []}
        monkeypatch.setattr(network_context, "llm_call", select)
    if channel == "store_read":
        return channel, dict(entry_type="observation", limit=1)
    if channel == "store_get":
        return channel, dict(entry_id=extra)
    if channel == "get_scientific_model":
        return channel, dict(topic=extra, format="markdown")
    return "read_entries", dict(context_ids=[question, extra] if channel == "lookup" else [question])


def _report_view(site, finding, text, sessions_dir):
    from opal.optimization.browser_reader import BrowserReader
    from opal.session_integration import SessionManager

    try:
        in_browser = text in str(BrowserReader(site, "lee").record(finding.entry_id))
    except KeyError:
        in_browser = False
    sessions = SessionManager(site.store, {}, [], sessions_dir, workspace_id=site.workspace_id,
                              workspace_root=site.root, project_config=site.config)
    return in_browser, text in sessions.start_session("lee")


@pytest.mark.parametrize("mode", ["baseline", "adaptive"])
@pytest.mark.parametrize("channel", ["lookup", "packet", "selector", "guidance", "store_get", "store_read",
                                     "get_scientific_model"])
@pytest.mark.parametrize("revoke", ["during", "after"])
def test_uncited_reads_restrict_replay_and_visibility(site, monkeypatch, mode, channel, revoke):
    """Revoke a supplementary tool result, selected or previewed context, or guidance. Before replay only the
    first turn is allowed. After publication the report disappears, without crediting the extra item as evidence.
    The tool result, first request or selector prompt that disclosed the extra item is checked after the run,
    because the investigator turns an exception raised inside a tool or selection into an ordinary failure.
    """
    from tests.components.networking.pollination.test_pollinate_publication import _restart

    tool = channel if channel in {"store_get", "store_read", "get_scientific_model"} else "read_entries"
    capability = None if channel in {"packet", "selector"} else tool
    entry, question = _admit(site, monkeypatch, capability=capability, explicit=True)
    other = site.store.write_entry("observation", "Unrelated.", "pat")
    text = "Archive index reading 492."
    kind = {"guidance": "decision", "get_scientific_model": "open_question"}.get(channel, "observation")
    extra = site.store.write_entry(kind, text, "pat")
    supplied = []
    name, arguments = _extra_read(site, channel, question, extra, supplied, monkeypatch)
    investigator = _investigator(site, mode, [], _TOOLS | {name})
    read = investigator._executors[name]
    requests = []
    replies = iter([
        _reply(SimpleNamespace(type="tool_use", id="lookup", name=name, input=arguments)),
        _reply(SimpleNamespace(type="tool_use", id="save", name="store_write",
                               input=_report(content=text, derived_from=question))),
        _reply(SimpleNamespace(type="text", text="Done."), reason="end_turn"),
    ])

    def after_read(**kwargs):
        answer = read(**kwargs)
        if channel != "selector":
            supplied.append(answer + json.dumps(requests[0]))
        if revoke == "during":
            site.store.update_entry_metadata(extra, "revoked", True)
        return answer

    def send(client, request):
        requests.append(request)
        return next(replies)

    investigator._executors[name] = after_read
    monkeypatch.setattr(core_utils, "_get_client", lambda: object())
    monkeypatch.setattr(core_utils, "_send_message", send)
    monkeypatch.setattr(core_utils, "_record_call_usage", lambda *args, **kwargs: None)
    completed = _execute(site, investigator, entry)
    disclosure, = supplied
    assert text in disclosure
    if revoke == "during":
        assert site.store.get_visible_entry(extra, "lee") is None
        assert len(requests) == 1 and not completed and not site.store.read_entries(entry_type="finding")
        return
    assert completed and len(requests) == 3
    report, = site.store.read_entries(entry_type="finding")
    assert extra not in report.derived_from and question in report.derived_from
    assert report.metadata["network_context_status"] != "failed"
    site.store.update_entry_metadata(other, "revoked", True)
    assert site.store.get_visible_entry(report.entry_id, "lee") is not None
    assert _report_view(site, report, text, site.root / "before-revocation") == (True, True)
    site.store.update_entry_metadata(extra, "revoked", True)
    site.store = _restart(site.store)
    assert _report_view(site, report, text, site.sessions_dir) == (False, False)
    assert site.store.get_visible_entry(report.entry_id, "lee") is None
