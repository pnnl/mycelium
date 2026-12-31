"""Test contract: public MCP registration is authoritative and behavior-preserving.

How: build the registry with recording dependencies, exercise standard and
exceptional adapters, compare bound handlers to raw workspace executors, and pin
the complete FastMCP surface to its documented fingerprint. The tests pass
when schemas, bindings, routing, logging, and runtime lanes cannot drift.
Out of scope: web-route transport, background-worker execution, and live providers.
"""

import hashlib
import inspect
import io
import json
from types import SimpleNamespace
from urllib.error import HTTPError, URLError
from urllib.parse import unquote, urlsplit
from urllib.response import addinfourl

from mcp.server.fastmcp import FastMCP
import pytest

from opal.agentic_analysis import file_profiles
from opal.capability_registry import MCP_PUBLIC, capabilities_for
from opal.knowledge.knowledge_store import KnowledgeStore
from opal.mcp_registration import (
    PUBLIC_CAPABILITY_DECLARATIONS,
    CapabilityDeclaration,
    McpDependencies,
    build_public_capability_registry,
    register_public_capabilities,
)
from opal.networking.pollinate_batch import build_evidence_batch
from opal.tool_executors import (
    TOOL_DEFINITIONS,
    build_tool_executors,
)
from opal.tool_runtime import AGENTIC, CPU_HEAVY, LIGHTWEIGHT, LONG_RUNNING
from opal.web_companion import (
    verify_download_token,
    verify_file_explorer_token,
    verify_upload_token,
)


pytestmark = pytest.mark.gate


def _dependencies(
    *,
    execute=None,
    log=None,
    capture=None,
    workspaces=None,
    resolve_data_path=None,
    root_project_config=None,
    reload_workspace_config=None,
    run_pollinate=None,
) -> McpDependencies:
    workspace_map = workspaces or {}
    return McpDependencies(
        get_workspace=lambda workspace_id: workspace_map[workspace_id],
        execute_workspace_tool=execute or (lambda *_args, **_kwargs: "{}"),
        log_tool=log or (lambda *_args, **_kwargs: None),
        auto_capture=capture or (lambda *_args, **_kwargs: None),
        resolve_data_path=resolve_data_path or (
            lambda file_path, _data_dir: file_path
        ),
        public_base_url=lambda: "https://example.test",
        upload_token_secret="test-secret",
        root_project_config=root_project_config or (
            lambda: SimpleNamespace(
                background_worker={"pollinate_enabled": False}
            )
        ),
        reload_workspace_config=reload_workspace_config or (
            lambda workspace_id: SimpleNamespace(
                pollinate={"enabled": False},
                workspace_id=workspace_id,
            )
        ),
        run_pollinate=run_pollinate or (lambda **_kwargs: {}),
    )


def _definition_names() -> set[str]:
    return {
        definition["function"]["name"]
        for definition in TOOL_DEFINITIONS
    }


class _LifecycleSessionManager:
    def __init__(self):
        self.events = []

    def start_session(self, user_id):
        self.events.append(("start", user_id))
        return "prepared update"

    def end_session(self, user_id):
        self.events.append(("end", user_id))
        return True

    def mark_idle(self, user_id):
        self.events.append(("idle", user_id))

    def record_user_turn(self, user_id, content):
        self.events.append(("user", user_id, content))

    def record_assistant_turn(self, user_id, content, tool_calls):
        self.events.append(("assistant", user_id, content, tool_calls))

    def active_session_id(self, user_id):
        return f"session-{user_id}"


def _install_compatibility_executor_stubs(monkeypatch):
    """Replace the scientific functions with stand-ins that return the arguments they received."""

    def ingest(file_path, data_dir, read_plan):
        return {"file": file_path, "sheets": [{"sheet": "abundance"}, {"sheet": "metadata"}]}

    def sheet_summary(sheet):
        return {"sheet": sheet["sheet"]}

    def pca(file_path, n_components, schema_dir, sheet):
        return {
            "file": file_path,
            "n_components": n_components,
            "schema_dir": schema_dir,
            "sheet": sheet,
        }

    def differential(file_path, condition_a, condition_b, schema_dir, sheet):
        comparison = {
            "file": file_path,
            "conditions": [condition_a, condition_b],
            "schema_dir": schema_dir,
            "sheet": sheet,
        }
        return [{**comparison, "rank": rank} for rank in range(55)]

    def temporal(file_path, condition, n_clusters, schema_dir, sheet):
        return {
            "file": file_path,
            "condition": condition,
            "n_clusters": n_clusters,
            "schema_dir": schema_dir,
            "sheet": sheet,
        }

    monkeypatch.setattr("opal.tool_executors.ingest_file", ingest)
    monkeypatch.setattr("opal.mcp_registration._project_sheet_summary", sheet_summary)
    monkeypatch.setattr("opal.tool_executors._project_sheet_summary", sheet_summary)
    monkeypatch.setattr("opal.mcp_registration.pca_analysis", pca)
    monkeypatch.setattr("opal.tool_executors.pca_analysis", pca)
    monkeypatch.setattr("opal.mcp_registration.differential_abundance", differential)
    monkeypatch.setattr("opal.tool_executors.differential_abundance", differential)
    monkeypatch.setattr("opal.mcp_registration.temporal_clustering", temporal)
    monkeypatch.setattr("opal.tool_executors.temporal_clustering", temporal)


def _call_raw_compatibility_executors(handlers, file_path):
    return {
        "analyze_schema": handlers["analyze_schema"](file_path),
        "run_pca": handlers["run_pca"](file_path, 3, "abundance"),
        "run_differential": handlers["run_differential"](
            file_path,
            "control",
            "treated",
            "abundance",
        ),
        "run_temporal_clustering": handlers["run_temporal_clustering"](
            file_path,
            "treated",
            4,
            "abundance",
        ),
    }


def _call_registered_compatibility_executors(handlers, file_path):
    return {
        "analyze_schema": handlers["analyze_schema"]("pilot", "jeff", file_path),
        "run_pca": handlers["run_pca"](
            "pilot",
            "jeff",
            file_path,
            3,
            "abundance",
        ),
        "run_differential": handlers["run_differential"](
            "pilot",
            "jeff",
            file_path,
            "control",
            "treated",
            "abundance",
        ),
        "run_temporal_clustering": handlers["run_temporal_clustering"](
            "pilot",
            "jeff",
            file_path,
            "treated",
            4,
            "abundance",
        ),
    }

def test_registry_constructs_the_complete_public_surface():
    """Construction binds each declared public name exactly once and no others."""
    registry = build_public_capability_registry(_dependencies())

    names = set(registry.handlers)

    assert names == capabilities_for(MCP_PUBLIC) == _definition_names()
    assert len(registry.bindings) == len(names) == 34


def test_registry_rejects_duplicate_capability_names():
    """Construction fails before binding when two declarations share one name."""
    duplicate = CapabilityDeclaration(
        PUBLIC_CAPABILITY_DECLARATIONS[0].interface,
    )
    declarations = PUBLIC_CAPABILITY_DECLARATIONS + (duplicate,)

    with pytest.raises(ValueError, match="Duplicate MCP capability"):
        build_public_capability_registry(_dependencies(), declarations)


def test_registry_rejects_wire_and_internal_schema_type_drift(monkeypatch):
    """Construction fails when a shared parameter changes type on only one surface."""
    store_read_definition = next(
        definition
        for definition in TOOL_DEFINITIONS
        if definition["function"]["name"] == "store_read"
    )
    limit_schema = store_read_definition["function"]["parameters"]["properties"]["limit"]
    monkeypatch.setitem(limit_schema, "type", "string")

    with pytest.raises(
        RuntimeError,
        match="Schema constraint mismatch for store_read.limit.type",
    ):
        build_public_capability_registry(_dependencies())


def test_registry_rejects_bounded_schema_constraint_drift(monkeypatch):
    """Construction fails when an internal bound diverges from its wire annotation."""
    definition = next(
        candidate
        for candidate in TOOL_DEFINITIONS
        if candidate["function"]["name"] == "literature_search"
    )
    question = definition["function"]["parameters"]["properties"]["question"]
    monkeypatch.setitem(question, "maxLength", 501)

    with pytest.raises(
        RuntimeError,
        match="literature_search.question.maxLength",
    ):
        build_public_capability_registry(_dependencies())


def test_registry_rejects_requiredness_drift(monkeypatch):
    """Construction fails when an optional wire parameter becomes internally required."""
    definition = next(
        candidate
        for candidate in TOOL_DEFINITIONS
        if candidate["function"]["name"] == "store_read"
    )
    parameters = definition["function"]["parameters"]
    monkeypatch.setitem(parameters, "required", ["limit"])

    with pytest.raises(
        RuntimeError,
        match="Schema requiredness mismatch for store_read.limit",
    ):
        build_public_capability_registry(_dependencies())


def test_declarations_bind_exact_wire_signatures_and_raw_executor_names(tmp_path):
    """Every standard declaration keeps its interface and names an installed raw executor."""
    registry = build_public_capability_registry(_dependencies())
    raw = build_tool_executors(
        KnowledgeStore(str(tmp_path / "knowledge_store.jsonl")),
        data_dir=str(tmp_path / "data"),
        schema_dir=str(tmp_path / "schemas"),
    )

    bindings_match = all(
        inspect.signature(binding.handler)
        == inspect.signature(binding.declaration.interface)
        for binding in registry.bindings
    )
    standard_executor_names = {
        binding.declaration.executor_name or binding.name
        for binding in registry.bindings
        if binding.declaration.is_standard
    }

    assert bindings_match
    assert standard_executor_names <= set(raw)


def test_capacity_policy_is_selected_from_each_authoritative_declaration():
    """Registration gives the runtime each tool's declared lane. The listed
    tools use a heavier lane and every other public tool stays lightweight."""
    registry = build_public_capability_registry(_dependencies())
    lanes = {}

    def record_lane(name, handler, *, capacity_class):
        lanes[name] = capacity_class
        return handler

    register_public_capabilities(FastMCP("lanes"), SimpleNamespace(wrap=record_lane), registry)

    heavier_lanes = {name: lane for name, lane in lanes.items() if lane != LIGHTWEIGHT}
    assert heavier_lanes == {
        "run_investigation": AGENTIC,
        "get_network_context": AGENTIC,
        "analyze_schema": LONG_RUNNING,
        "confirm_schema": LONG_RUNNING,
        "literature_search": LONG_RUNNING,
        "workspace_files": LONG_RUNNING,
        "file_profile": CPU_HEAVY,
        "run_pca": CPU_HEAVY,
        "run_differential": CPU_HEAVY,
        "run_correlation": CPU_HEAVY,
        "run_temporal_clustering": CPU_HEAVY,
        "inspect_image": CPU_HEAVY,
        "inspect_document": CPU_HEAVY,
    }
    assert lanes == {name: registry.capacity_for(name) for name in registry.handlers}


def test_standard_adapter_routes_executes_captures_and_logs_once(tmp_path):
    """A normal analysis call preserves workspace routing, capture metadata, and one full log event."""
    executions = []
    captures = []
    logs = []

    def execute(workspace_id, tool_name, **arguments):
        executions.append((workspace_id, tool_name, arguments))
        return '{"pairs": 3}'

    def capture(*arguments):
        captures.append(arguments)
        return "observation-1"

    registry = build_public_capability_registry(_dependencies(
        execute=execute,
        capture=capture,
        log=lambda *arguments: logs.append(arguments),
        workspaces={'pilot-a': SimpleNamespace(data_dir=tmp_path)},
    ))

    result = registry.handlers["run_correlation"](
        "pilot-a",
        "jeff",
        "proteomics.csv",
        "lipidomics.csv",
        "links.csv",
        sheet_a="proteins",
    )

    expected_arguments = {
        "file_a": "proteomics.csv",
        "file_b": "lipidomics.csv",
        "sample_links_file": "links.csv",
        "col_a": "prot_redox_id",
        "col_b": "lipidomics_id",
        "sheet_a": "proteins",
        "sheet_b": "",
    }
    assert result == '{"pairs": 3}'
    assert executions == [("pilot-a", "run_correlation", expected_arguments)]
    assert captures == [(
        "pilot-a",
        "jeff",
        "analyze_correlation",
        expected_arguments,
        result,
    )]
    assert [event[:5] for event in logs] == [(
        "pilot-a",
        "jeff",
        "run_correlation",
        {**expected_arguments, "_captured_observation_id": "observation-1"},
        result,
    )]


def test_standard_adapter_logs_execution_errors_before_reraising(tmp_path):
    """A failing standard tool records its error result before preserving the raised exception."""
    captures = []
    logs = []

    def execute(_workspace_id, _tool_name, **_arguments):
        raise RuntimeError("schema reconciliation required")

    def log(*arguments, **keywords):
        logs.append((arguments, keywords))

    registry = build_public_capability_registry(_dependencies(
        execute=execute,
        capture=lambda *arguments: captures.append(arguments),
        log=log,
        workspaces={'pilot-a': SimpleNamespace(data_dir=tmp_path)},
    ))

    error = "RuntimeError: schema reconciliation required"

    with pytest.raises(RuntimeError, match="schema reconciliation required"):
        registry.handlers["run_correlation"](
            "pilot-a",
            "jeff",
            "proteomics.csv",
            "lipidomics.csv",
            "links.csv",
        )

    assert captures == []
    assert len(logs) == 1
    assert logs[0][0][0:3] == ("pilot-a", "jeff", "run_correlation")
    assert json.loads(logs[0][0][4]) == {"error": error}
    assert logs[0][1] == {"error": error}


def test_standard_analysis_preserves_existing_absolute_path_behavior(
    tmp_path,
    monkeypatch,
):
    """An absolute analysis path reaches the scientific function and log unchanged."""
    data_dir = tmp_path / "selected" / "data"
    schema_dir = tmp_path / "selected" / "schemas"
    data_dir.mkdir(parents=True)
    schema_dir.mkdir(parents=True)
    outside_file = tmp_path / "other" / "measurements.csv"
    outside_file.parent.mkdir()
    outside_file.write_text("id,a\np1,1\n")
    context = SimpleNamespace(data_dir=data_dir, schema_dir=schema_dir)
    scientific_calls = []
    logs = []
    monkeypatch.setattr(
        "opal.mcp_registration.pca_analysis",
        lambda *args, **kwargs: (
            scientific_calls.append((args, kwargs)) or {"ok": True}
        ),
    )

    registry = build_public_capability_registry(_dependencies(
        execute=lambda *_args, **_kwargs: pytest.fail("raw executor was called"),
        log=lambda *arguments: logs.append(arguments),
        workspaces={"selected": context},
        resolve_data_path=lambda file_path, _data_dir: str(file_path),
    ))

    result = registry.handlers["run_pca"](
        "selected",
        "jeff",
        str(outside_file),
    )

    assert result == json.dumps({"ok": True}, indent=2)
    assert scientific_calls == [(
        (str(outside_file), 2),
        {"schema_dir": str(schema_dir), "sheet": None},
    )]
    assert logs[0][3] == {
        "file_path": str(outside_file),
        "n_components": 2,
        "sheet": "",
    }


def test_mcp_capture_qualifies_changed_relative_inputs_and_returns_an_error(tmp_path):
    """The MCP boundary rejects a result whose source changed during execution.

    It retains one observation that names the bytes present before the run,
    says that the inputs changed, and never becomes Pollinate evidence.
    """
    from opal.agentic_analysis.analysis_capture import capture_analysis
    from opal.knowledge.knowledge_store import KnowledgeStore
    store = KnowledgeStore(str(tmp_path / 'knowledge.jsonl'))
    starting_bytes = {'a.csv': b'value\n1\n', 'b.csv': b'value\n3\n', 'links.csv': b'value\n5\n'}
    for name, content in starting_bytes.items():
        (tmp_path / name).write_bytes(content)
    logs = []

    def execute(*args, **kwargs):
        (tmp_path / 'links.csv').write_text('value\n2\n')
        return json.dumps([dict(feature_a='a', feature_b='b', correlation=0.9)])

    def capture(workspace, user, name, arguments, result):
        return capture_analysis(store, name, arguments, result, user_id=user)

    registry = build_public_capability_registry(_dependencies(
        execute=execute, capture=capture, workspaces={'pilot-a': SimpleNamespace(data_dir=tmp_path)},
        log=lambda *args, **kwargs: logs.append((args, kwargs))))
    with pytest.raises(RuntimeError, match='Input files changed during analysis'):
        registry.handlers['run_correlation']('pilot-a', 'alice', 'a.csv', 'b.csv', 'links.csv')
    observations = store.read_entries(entry_type='observation')

    assert len(observations) == len(logs) == 1
    assert observations[0].metadata['pending_review'] is True
    assert observations[0].metadata['resource_consistency']['links.csv'] == 'changed_during_analysis'
    assert observations[0].metadata['resource_versions'] == {
        name: hashlib.sha256(content).hexdigest() for name, content in starting_bytes.items()
    }
    assert 'changed during analysis' in observations[0].content
    assert build_evidence_batch(observations) == ()
    assert 'Input files changed' in json.loads(logs[0][0][4])['error']


def test_resolved_path_executors_match_raw_analysis_serialization(
    tmp_path,
    monkeypatch,
):
    """All four compatibility executors pass the requested file, sheet and
    options to the analysis and serialize its answer exactly like their raw
    peers. The differential result keeps the first 50 of 55 ranked rows."""
    data_dir = tmp_path / "data"
    schema_dir = tmp_path / "schemas"
    data_dir.mkdir()
    schema_dir.mkdir()
    data_file = data_dir / "measurements.csv"
    data_file.write_text("id,a\np1,1\n")
    _install_compatibility_executor_stubs(monkeypatch)
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    raw = build_tool_executors(
        store,
        data_dir=str(data_dir),
        schema_dir=str(schema_dir),
    )
    context = SimpleNamespace(data_dir=data_dir, schema_dir=schema_dir)
    registry = build_public_capability_registry(_dependencies(
        workspaces={"pilot": context},
        resolve_data_path=lambda file_path, _data_dir: file_path,
    ))

    raw_results = _call_raw_compatibility_executors(raw, str(data_file))
    registered_results = _call_registered_compatibility_executors(
        registry.handlers,
        str(data_file),
    )

    selection = {
        "file": str(data_file),
        "schema_dir": str(schema_dir),
        "sheet": "abundance",
    }
    comparison = {**selection, "conditions": ["control", "treated"]}
    assert {name: json.loads(text) for name, text in registered_results.items()} == {
        "analyze_schema": {
            "file": str(data_file),
            "sheets": [{"sheet": "abundance"}, {"sheet": "metadata"}],
        },
        "run_pca": {**selection, "n_components": 3},
        "run_differential": [{**comparison, "rank": rank} for rank in range(50)],
        "run_temporal_clustering": {**selection, "condition": "treated", "n_clusters": 4},
    }
    assert registered_results == raw_results


def _link_token(url, route):
    """Return the token from a browser link to the named route on the configured host."""
    prefix = f"https://example.test/{route}?t="
    assert url.startswith(prefix)
    return unquote(url.removeprefix(prefix))


def test_link_adapters_preserve_payloads_and_logging():
    """Each browser link carries a token that the companion verifies for the
    calling workspace, user and requested file. Each call logs its established
    argument shape under that workspace and user."""
    logs = []
    registry = build_public_capability_registry(_dependencies(
        log=lambda *arguments: logs.append(arguments),
    ))

    upload = json.loads(registry.handlers["get_upload_link"]("pilot", "jeff"))
    download = json.loads(registry.handlers["get_download_link"](
        "pilot",
        "jeff",
        "result.csv",
    ))
    explorer = json.loads(registry.handlers["get_file_explorer_link"](
        "pilot",
        "jeff",
    ))

    upload_scope = verify_upload_token(
        _link_token(upload["upload_url"], "upload"),
        secret="test-secret",
    )
    download_scope = verify_download_token(
        _link_token(download["download_url"], "download"),
        secret="test-secret",
    )
    explorer_scope = verify_file_explorer_token(
        _link_token(explorer["file_explorer_url"], "files"),
        secret="test-secret",
    )

    for scope in (upload_scope, download_scope, explorer_scope):
        assert (scope.workspace_id, scope.user_id) == ("pilot", "jeff")
    assert download_scope.filename == "result.csv"
    assert f"({explorer['file_explorer_url']})" in explorer["markdown_link"]
    assert [event[:2] for event in logs] == [("pilot", "jeff")] * 3
    assert [event[2] for event in logs] == [
        "get_upload_link",
        "get_download_link",
        "get_file_explorer_link",
    ]
    assert [event[3] for event in logs] == [
        {},
        {"filename": "result.csv"},
        {},
    ]


def test_file_adapters_return_error_envelopes_and_safe_log_arguments(tmp_path, monkeypatch):
    """The file adapters turn the refused profiles, corrections, writes, links
    and downloads listed here into logged error envelopes. The size limit is
    lowered to 1,000 bytes. The stand-in site fails in each named way, and its
    text file is also refused without a filename, for a type that downloads do
    not accept, for a name in use, and for each format it does not have.
    No logged argument or error repeats a listed document or file body, or the
    path or query of a listed URL."""
    data_dir = tmp_path / "data"
    schema_dir = tmp_path / "schemas"
    data_dir.mkdir()
    schema_dir.mkdir()
    (data_dir / "notes.csv").write_text("id\n1\n")
    (data_dir / "profiled.csv").write_text("id\n2\n")

    accepted_profile = {
        "profile_version": 1,
        "observed_structure": {},
        "semantic_summary": "private body",
        "semantic_details": {},
        "read_guidance": {
            "method": "generated_python", "requirements": [], "instructions": "private body",
        },
        "uncertainties": [],
        "validation": {"task": "private body", "evidence": "private body", "result": "private body"},
    }
    profiled_path = str(data_dir / "profiled.csv")
    file_profiles.save_draft(profiled_path, accepted_profile, schema_dir=str(schema_dir))
    file_profiles.confirm(profiled_path, {}, "jeff", schema_dir=str(schema_dir))
    refused_documents = (
        '{"semantic_summary": "private body"',
        '{"semantic_summary": "private body"}',
        '{"profile_version": 2, "semantic_summary": "private body"}',
        '{"profile_version": 1, "semantic_summary": "private body"}',
        json.dumps({**accepted_profile, "read_guidance": {"instructions": "private body"}}),
        json.dumps({**accepted_profile, "read_guidance": {
            "method": "unsupported", "requirements": [], "instructions": "private body",
        }}),
        json.dumps({**accepted_profile, "validation": {"task": "private body"}}),
    )

    failing_downloads = {
        "forbidden": (403, {}, b"private body"),
        "redirect-without-target": (302, {}, b"private body"),
        "redirect-loop": (302, {"Location": "redirect-loop?secret=query"}, b"private body"),
        "redirect-elsewhere": (
            302, {"Location": "https://login.example.test/shared-path?secret=query"}, b"private body",
        ),
        "web-page": (200, {"Content-Type": "text/html"}, b"<html>private body</html>"),
        "empty": (200, {}, b""),
        "declared-too-large": (200, {"Content-Length": "2000"}, b"private body"),
        "sent-too-large": (200, {}, b"private body" * 200),
        "not-utf8": (200, {}, b"private body\xff"),
        "text-file": (200, {}, b"private body"),
    }

    def answer_download(request, timeout):
        """Answer in the way that the last part of the requested path names."""
        name = urlsplit(request.full_url).path.rsplit("/", 1)[-1]
        if name == "unreachable":
            raise URLError("connection refused")
        status, headers, body = failing_downloads[name]
        if status != 200:
            raise HTTPError(request.full_url, status, "Refused", headers, io.BytesIO(body))
        return addinfourl(io.BytesIO(body), headers, request.full_url, status)

    monkeypatch.setattr("opal.tool_executors._WORKSPACE_FILES_SIZE_LIMIT", 1_000)
    monkeypatch.setattr("opal.tool_executors._validate_public_hostname", lambda *_args: None)
    monkeypatch.setattr("opal.tool_executors._open_url_no_redirect", answer_download)
    context = SimpleNamespace(data_dir=data_dir, schema_dir=schema_dir)
    logs = []
    registry = build_public_capability_registry(_dependencies(
        log=lambda *arguments: logs.append(arguments),
        workspaces={"pilot": context},
    ))

    profile = registry.handlers["file_profile"](
        "pilot",
        "jeff",
        "unsupported",
        "missing.csv",
        profile_json="private body",
        corrections_json="private body",
    )
    files = registry.handlers["workspace_files"](
        "pilot",
        "jeff",
        "unsupported",
        content="private body",
        url="https://docs.google.com/document/d/public/edit?secret=query",
        expected_sha256="abc123",
    )
    results = [profile, files]
    for document in refused_documents:
        for op in ("save_draft", "confirm", "unsupported"):
            results.append(registry.handlers["file_profile"](
                "pilot", "jeff", op, "notes.csv",
                profile_json=document, corrections_json=document,
            ))
    results.append(registry.handlers["file_profile"](
        "pilot", "jeff", "save_draft", "profiled.csv", profile_json=json.dumps(accepted_profile),
    ))
    for corrections in (
        '{"state": "confirmed", "semantic_summary": "private body"}',
        '{"read_guidance": {"instructions": "private body"}}',
    ):
        results.append(registry.handlers["file_profile"](
            "pilot", "jeff", "confirm", "profiled.csv", corrections_json=corrections,
        ))
    for filename, encoding, content in (
        ("new.csv", "", "private body"),
        ("notes.exe", "utf8", "private body"),
        ("new.csv", "base64", "private body"),
        ("notes.csv", "utf8", "private body"),
        ("new.csv", "utf8", "private body" * 200),
    ):
        results.append(registry.handlers["workspace_files"](
            "pilot", "jeff", "write", filename, content=content, encoding=encoding,
        ))
    for filename, url in (
        ("table.csv", "https://files.example.test/shared-path/table?secret=query"),
        ("table.csv", "http://drive.google.com/shared-path/table?secret=query"),
        ("table.csv", "https://reader@drive.google.com/shared-path/table?secret=query"),
        ("table.csv", "https:///shared-path/table?secret=query"),
        ("table.csv", "https://[drive.google.com/shared-path/table?secret=query"),
        ("table.csv", "https://docs.google.com/document/d/shared-path/edit?secret=query"),
        ("table.docx", "https://docs.google.com/spreadsheets/d/shared-path/edit?secret=query"),
    ):
        results.append(registry.handlers["workspace_files"](
            "pilot", "jeff", "fetch_url", filename, url=url,
        ))
    for filename in (
        "", "table.exe", "notes.csv", "table.json", "table.xls", "table.xlsx", "table.docx",
        "table.pdf", "table.tif",
    ):
        results.append(registry.handlers["workspace_files"](
            "pilot", "jeff", "fetch_url", filename,
            url="https://drive.google.com/shared-path/text-file?secret=query",
        ))
    for name in ("unreachable", *failing_downloads):
        results.append(registry.handlers["workspace_files"](
            "pilot", "jeff", "fetch_url", "table.csv",
            url=f"https://drive.google.com/shared-path/{name}?secret=query",
            expected_sha256="0" * 64,
        ))

    assert all("error" in json.loads(result) for result in results)
    assert len(logs) == len(results)
    assert logs[0][3] == {"op": "unsupported", "file_path": "missing.csv"}
    assert list(logs[1][3]) == ["op", "url", "expected_sha256"]
    assert "private body" not in json.dumps(logs)
    assert "secret=query" not in json.dumps(logs)
    assert "shared-path" not in json.dumps(logs)
    assert all(len(event) == 6 for event in logs)


def test_store_write_adapter_preserves_enrichment_and_default_attribution(tmp_path):
    """The exceptional write path enriches a finding and logs the resolved source user once."""
    data_dir = tmp_path / "data"
    schema_dir = tmp_path / "schemas"
    data_dir.mkdir()
    schema_dir.mkdir()
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    config = SimpleNamespace(datasets={
        "proteomics_results": {
            "file": "proteomics.csv",
            "type": "proteomics_results",
        }
    })
    context = SimpleNamespace(
        store=store,
        data_dir=data_dir,
        schema_dir=schema_dir,
        project_config=config,
    )
    logs = []
    registry = build_public_capability_registry(_dependencies(
        log=lambda *arguments: logs.append(arguments),
        workspaces={"pilot": context},
    ))

    result = registry.handlers["store_write"](
        "pilot",
        "jeff",
        "finding",
        "The proteomics_results comparison supports oxidative stress.",
    )
    entry = store.get_entry(json.loads(result)["entry_id"])

    assert entry.source_user == "jeff"
    assert entry.metadata["dataset_refs"] == ["proteomics_results"]
    assert logs[0][3]['source_user'] == 'jeff'
    assert logs[0][3]['entry_type'] == 'finding'
    assert logs[0][3]['content'] == entry.content
    assert logs[0][3]['workspace_id'] == 'pilot'


@pytest.mark.parametrize("surface", ["raw", "public"])
def test_store_write_rejects_scheduler_owned_tasks(tmp_path, surface):
    """Both tool surfaces reject direct queue writes without persisting an invalid task."""
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    context = SimpleNamespace(store=store, data_dir=tmp_path, schema_dir=tmp_path,
                              project_config=None)
    raw = build_tool_executors(store, data_dir=str(tmp_path), schema_dir=str(tmp_path))
    registry = build_public_capability_registry(_dependencies(workspaces={"pilot": context}))
    arguments = dict(entry_type="background_task", content="Analyze this after I leave.",
                     source_user="jeff")
    handler = raw["store_write"]
    if surface == "public":
        handler = registry.handlers["store_write"]
        arguments.update(workspace_id="pilot", user_id="jeff")

    with pytest.raises(ValueError, match="reserved for the scheduler"):
        handler(**arguments)

    assert not store.read_entries()


def test_lifecycle_adapters_preserve_events_without_tool_call_logging():
    """All lifecycle handlers write their dedicated events and never emit a tool_call event."""
    session_manager = _LifecycleSessionManager()
    context = SimpleNamespace(session_mgr=session_manager)
    logs = []
    registry = build_public_capability_registry(_dependencies(
        log=lambda *arguments: logs.append(arguments),
        workspaces={"pilot": context},
    ))

    started = json.loads(registry.handlers["session_start"]("pilot", "jeff"))
    recorded_user = json.loads(registry.handlers["session_record_turn"](
        "pilot",
        "jeff",
        "user",
        "question",
    ))
    recorded_assistant = json.loads(registry.handlers["session_record_turn"](
        "pilot",
        "jeff",
        "assistant",
        "answer",
        "store_read, get_context",
    ))
    idle = json.loads(registry.handlers["session_mark_idle"]("pilot", "jeff"))
    ended = json.loads(registry.handlers["session_end"]("pilot", "jeff"))

    assert started == {"greeting": "prepared update"}
    assert recorded_user == recorded_assistant == {"recorded": True}
    assert idle == {"status": "idle", "review": "dispatched_async"}
    assert ended == {"status": "closed", "review": "dispatched_async"}
    assert session_manager.events == [
        ("start", "jeff"),
        ("user", "jeff", "question"),
        (
            "assistant",
            "jeff",
            "answer",
            [{"name": "store_read"}, {"name": "get_context"}],
        ),
        ("idle", "jeff"),
        ("end", "jeff"),
    ]
    assert logs == []


def test_enabled_pollinate_adapter_queues_with_active_session_and_logs(tmp_path):
    """The enabled adapter reaches the real enqueuer, persists its exact source frontier, and logs the acknowledgement without running an LLM."""
    from opal.networking.pollinate import run_pollinate_impl

    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    source = store.write_entry("finding", "The sample identifiers match across the two assays.", "jeff")
    schema_dir = tmp_path / "schemas"
    schema_dir.mkdir()
    session_manager = _LifecycleSessionManager()
    context = SimpleNamespace(
        store=store,
        schema_dir=schema_dir,
        session_mgr=session_manager,
    )
    calls = []
    logs = []

    def enqueue(**arguments):
        calls.append(arguments)
        return run_pollinate_impl(**arguments)

    registry = build_public_capability_registry(_dependencies(
        log=lambda *arguments: logs.append(arguments),
        workspaces={"pilot": context},
        root_project_config=lambda: SimpleNamespace(
            background_worker={"pollinate_enabled": True}
        ),
        reload_workspace_config=lambda _workspace_id: SimpleNamespace(
            pollinate={"enabled": True}
        ),
        run_pollinate=enqueue,
    ))

    result = json.loads(registry.handlers["run_pollinate"]("pilot", "jeff"))

    task = store.get_entry(result["task_entry_id"])
    assert result["queued"] is True and result["candidates"] == 1
    assert task.entry_type == "background_task"
    assert json.loads(task.content)["candidate_entry_ids"] == [source]
    assert calls == [{
        "store": store,
        "workspace_root": tmp_path,
        "triggered_by": "jeff",
        "session_id": "session-jeff",
    }]
    assert logs[0][0:4] == ("pilot", "jeff", "run_pollinate", {})


def test_raw_and_registered_context_calls_match_and_isolate_workspaces(tmp_path):
    """Independent raw and registered calls serialize equally. The owning
    workspace returns its entry and the other workspace does not find it."""
    data_dir = tmp_path / "data"
    schema_dir = tmp_path / "schemas"
    data_dir.mkdir()
    schema_dir.mkdir()
    first_store = KnowledgeStore(str(tmp_path / "first" / "knowledge_store.jsonl"))
    second_store = KnowledgeStore(str(tmp_path / "second" / "knowledge_store.jsonl"))
    entry_id = first_store.write_entry("finding", "first only", "jeff")
    raw = {
        "first": build_tool_executors(
            first_store,
            data_dir=str(data_dir),
            schema_dir=str(schema_dir),
        ),
        "second": build_tool_executors(
            second_store,
            data_dir=str(data_dir),
            schema_dir=str(schema_dir),
        ),
    }
    contexts = {
        "first": SimpleNamespace(store=first_store),
        "second": SimpleNamespace(store=second_store),
    }
    logs = []

    def execute(workspace_id, tool_name, **arguments):
        return raw[workspace_id][tool_name](**arguments)

    registry = build_public_capability_registry(_dependencies(
        execute=execute,
        log=lambda *arguments: logs.append(arguments),
        workspaces=contexts,
    ))

    raw_visible = raw["first"]["get_context"](
        context_id=entry_id,
        user_id="jeff",
    )
    registered_visible = registry.handlers["get_context"](
        "first",
        "jeff",
        entry_id,
    )
    raw_isolated = raw["second"]["get_context"](
        context_id=entry_id,
        user_id="jeff",
    )
    registered_isolated = registry.handlers["get_context"](
        "second",
        "jeff",
        entry_id,
    )

    visible = json.loads(registered_visible)
    assert "error" not in visible
    assert (visible["entry"]["entry_id"], visible["entry"]["content"]) == (entry_id, "first only")
    assert registered_visible == raw_visible
    assert registered_isolated == raw_isolated
    assert json.loads(registered_isolated)["error"]["code"] == "not_found"
    assert [event[0] for event in logs] == ["first", "second"]


def _without_generated_titles(schema):
    """Drop the `title` keys pydantic derives from parameter names; their
    wording changes between library versions without changing the contract."""
    if isinstance(schema, dict):
        return {
            key: _without_generated_titles(value)
            for key, value in schema.items()
            if key != "title"
        }
    if isinstance(schema, list):
        return [_without_generated_titles(item) for item in schema]
    return schema


def test_fastmcp_surface_matches_the_documented_fingerprint():
    """Names, schemas, signatures, async flags, and read-plan guidance remain
    exact. Schema titles are excluded because pydantic generates them from the
    parameter names, so a library upgrade alone must not change the hash."""
    import server

    surface = {
        name: {
            "description": tool.description,
            "parameters": _without_generated_titles(tool.parameters),
            "signature": str(inspect.signature(tool.fn)),
            "is_async": tool.is_async,
        }
        for name, tool in server.mcp._tool_manager._tools.items()
    }
    encoded = json.dumps(
        surface,
        sort_keys=True,
        separators=(",", ":"),
    ).encode()

    # Includes adaptive outcomes, requester attribution, variable investigation runtime,
    # the scientific-model read tool, the concept entry type in store_write, the
    # `revised` wording that search_findings and read_entries return, the
    # `qualified_by` links that get_context and get_finding return, and the
    # `qualified` flag on get_project_memory and search_findings rows, and the
    # `prepared_updates` that session_record_turn may return at the first user
    # turn of a sitting.
    assert hashlib.sha256(encoded).hexdigest() == (
        "7d4f8254d35b543a5b007cd8be2dbbb9013cb96c5fd2fef5f27622efe6f1fded"
    )
