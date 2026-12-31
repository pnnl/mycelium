"""Test contract: provider MCP bundles can run behind one composite OPAL skill tool.

How: build temporary skill bundles and fake MCP results, then verify skill
loading, deployment resolution, tool-schema conversion, result serialization,
and workspace-bound executor delegation without an LLM or network.
Out of scope: live BioCyc authentication, Bedrock-driven skill execution, and
the external afm_pfm bundle's own tools, which are tested inside that bundle.
"""

from __future__ import annotations

import asyncio
import builtins
import contextlib
import io
import json
import threading
from pathlib import Path
from types import SimpleNamespace

import anyio
import pytest

from opal.agentic_analysis import external_skill
from opal.agentic_analysis.external_skill import (
    _declared_provider_environment,
    _manifest_secret_environment,
    _openai_tool_definition,
    _serialize_tool_result,
    _validate_discovered_tools,
    load_stdio_skill_bundle,
    load_skill_document,
)
from opal.knowledge.knowledge_store import KnowledgeStore
from opal.capability_registry import AFM_PFM, GENOME_SCALE_MODELING
from opal.tool_executors import (
    BACKGROUND_TOOL_DEFS,
    TOOL_DEFINITIONS,
    background_tool_definitions,
    build_tool_executors,
)
from opal.tool_runtime import AGENTIC, CAPACITY_CLASSES
from bundles.install import bundle_python, discover_python_packages, install_packages


pytestmark = pytest.mark.gate


def _write_bundle(root: Path, bundle_id: str | None = None) -> Path:
    skill_path = root / "SKILL.md"
    skill_path.parent.mkdir(parents=True, exist_ok=True)
    skill_path.write_text(
        "---\n"
        "name: biocyc-query\n"
        "description: Query curated BioCyc records.\n"
        "---\n\n"
        "Search before retrieving an object.\n"
    )
    (root / "pyproject.toml").write_text("[project]\nname='test-bundle'\nversion='0.0.0'\n")
    isolated_python = root / ".venv/bin/python"
    isolated_python.parent.mkdir(parents=True)
    isolated_python.write_text("")
    (root / "bundle.yaml").write_text(
        "schema_version: 1\n"
        f"id: {bundle_id or root.name}\n"
        "runtime:\n"
        "  kind: python-mcp-stdio\n"
        "  package: .\n"
        "  module: ttym.mcp_server\n"
        "  skill: SKILL.md\n"
        "  allowed_tools:\n"
        "    - search_biocyc\n"
    )
    return skill_path


def _investigator_tool_names(specialist_packs: tuple[str, ...] | None) -> set[str]:
    config = SimpleNamespace(specialist_capability_packs=specialist_packs)
    return {tool["function"]["name"] for tool in background_tool_definitions(config)}


async def _lane_threads(runtime, capacity_class: str) -> set[int]:
    """Identify every worker of one lane by filling it, so that each worker has to answer once."""
    worker_count = runtime.limits[capacity_class]
    all_workers_busy = threading.Barrier(worker_count)

    def report_thread() -> int:
        all_workers_busy.wait(timeout=10)
        return threading.get_ident()

    probe = runtime.wrap("lane_probe", report_thread, capacity_class=capacity_class)
    return set(await asyncio.gather(*[probe() for _ in range(worker_count)]))


def test_skill_document_separates_frontmatter_from_agent_instructions(tmp_path):
    """Loading a reviewed skill returns its public identity and complete prompt body."""
    skill_path = _write_bundle(tmp_path)

    document = load_skill_document(skill_path)

    assert document.name == "biocyc-query"
    assert document.description == "Query curated BioCyc records."
    assert document.system_prompt == "Search before retrieving an object."


def test_bundle_resolves_only_from_repository_bundles_root(monkeypatch, tmp_path):
    """A bundle ID resolves its validated manifest, skill, module, and tool allowlist.

    Three bundles that would otherwise load are refused: one linked in from a
    sibling directory, one named by a parent-directory ID, and one whose skill
    path leads into another bundle.
    """
    bundles_root = tmp_path / "bundles"
    bundle_root = bundles_root / "ttym"
    _write_bundle(bundle_root)
    outside_root = tmp_path / "bundles-unreviewed"
    _write_bundle(outside_root / "linked")
    (bundles_root / "linked").symlink_to(outside_root / "linked")
    _write_bundle(outside_root / "parent", bundle_id="../bundles-unreviewed/parent")
    _write_bundle(bundles_root / "borrowed")
    borrowed_manifest = bundles_root / "borrowed/bundle.yaml"
    borrowed_manifest.write_text(
        borrowed_manifest.read_text().replace("skill: SKILL.md", "skill: ../ttym/SKILL.md")
    )
    monkeypatch.setattr(external_skill, "_BUNDLES_ROOT", bundles_root)

    bundle = load_stdio_skill_bundle("ttym")

    assert bundle.root == bundle_root
    assert bundle.python == bundle_root / ".venv/bin/python"
    assert bundle.module == "ttym.mcp_server"
    assert bundle.skill.name == "biocyc-query"
    assert bundle.allowed_tools == ("search_biocyc",)
    assert bundle.secret_environment == ()
    assert bundle.context_environment == ()
    for escaping_id in ("linked", "../bundles-unreviewed/parent", "borrowed"):
        with pytest.raises(ValueError):
            load_stdio_skill_bundle(escaping_id)


def test_biocyc_release_discovery_matches_the_reviewed_manifest(monkeypatch):
    """The BioCyc manifest allows exactly the five tools its reviewed skill names.

    A provider that lacks any one of them, or offers a sixth, is refused.
    """
    reviewed_tools = [
        "search_biocyc",
        "get_biocyc_object",
        "get_related_objects",
        "query_biovelo",
        "get_kb_version",
    ]
    monkeypatch.setattr(
        external_skill,
        "_bundle_python",
        lambda root: root / ".venv" / "bin" / "python",
    )
    bundle = load_stdio_skill_bundle("ttym")
    discovered = [SimpleNamespace(name=name) for name in reviewed_tools]
    unreviewed_tool = SimpleNamespace(name="delete_biocyc_object")

    assert sorted(bundle.allowed_tools) == sorted(reviewed_tools)
    _validate_discovered_tools(bundle, discovered)

    assert bundle.secret_environment == (
        "BIOCYC_USERNAME",
        "BIOCYC_PASSWORD",
    )
    for missing_tool in discovered:
        incomplete_release = [tool for tool in discovered if tool is not missing_tool]
        with pytest.raises(RuntimeError, match="bundle.yaml allows"):
            _validate_discovered_tools(bundle, incomplete_release)
    with pytest.raises(RuntimeError, match="bundle.yaml allows"):
        _validate_discovered_tools(bundle, [*discovered, unreviewed_tool])


def test_genome_modeling_release_declares_workspace_context_and_exact_tools(monkeypatch):
    """The modeling manifest exposes five tools plus bounded data and solver context."""
    monkeypatch.setattr(
        external_skill,
        "_bundle_python",
        lambda root: root / ".venv" / "bin" / "python",
    )

    bundle = load_stdio_skill_bundle("genome_scale_modeling")

    assert bundle.allowed_tools == (
        "list_models",
        "inspect_model",
        "run_cobra_task",
        "list_micom_presets",
        "run_micom_tradeoff",
    )
    assert bundle.secret_environment == ()
    assert bundle.context_environment == (
        "OPAL_WORKSPACE_DATA_DIR",
        "PYTHONHASHSEED",
    )


def test_provider_process_receives_only_manifest_declared_secrets(monkeypatch):
    """The stdio child receives declared BioCyc credentials without broad inheritance."""
    monkeypatch.setenv("BIOCYC_USERNAME", "reviewed-user")
    monkeypatch.setenv("BIOCYC_PASSWORD", "reviewed-password")
    monkeypatch.setenv("UNDECLARED_SECRET", "must-not-cross-boundary")
    bundle = SimpleNamespace(
        secret_environment=("BIOCYC_USERNAME", "BIOCYC_PASSWORD"),
    )

    environment = _declared_provider_environment(bundle)

    assert environment == {
        "BIOCYC_USERNAME": "reviewed-user",
        "BIOCYC_PASSWORD": "reviewed-password",
    }


def test_provider_context_must_match_the_manifest_allowlist(monkeypatch, tmp_path):
    """Trusted workspace paths cross the child boundary only under declared names.

    The recorded launch receives exactly the declared path. A missing path, an
    undeclared one, or an undeclared one beside the declared one is refused by
    name before any provider process starts.
    """
    bundle = SimpleNamespace(
        root=tmp_path,
        python=tmp_path / "python",
        module="provider.mcp_server",
        skill=SimpleNamespace(name="genome-scale-modeling"),
        secret_environment=(),
        context_environment=("OPAL_WORKSPACE_DATA_DIR",),
    )
    declared = {"OPAL_WORKSPACE_DATA_DIR": "/workspace/data"}
    undeclared = {"UNREVIEWED_PATH": "/tmp"}
    launched_environments = []

    def record_launch(server, **options):
        launched_environments.append(server.env)
        raise ConnectionRefusedError("this test starts no provider")

    def launch(context_environment):
        with contextlib.suppress(ConnectionRefusedError):
            asyncio.run(external_skill._run_stdio_skill(
                bundle,
                "Run FVA on GND.",
                None,
                provider_model="provider-model",
                context_environment=context_environment,
            ))

    monkeypatch.setattr(external_skill, "stdio_client", record_launch)

    launch(declared)
    with pytest.raises(ValueError, match="OPAL_WORKSPACE_DATA_DIR"):
        launch({})
    with pytest.raises(ValueError, match="UNREVIEWED_PATH"):
        launch(undeclared)
    with pytest.raises(ValueError, match="UNREVIEWED_PATH"):
        launch({**declared, **undeclared})

    assert launched_environments == [declared]


def test_bundle_rejects_scalar_secret_environment():
    """A scalar secret name cannot masquerade as a manifest variable-name list."""
    manifest = {"secrets": {"environment": "BIOCYC_USERNAME"}}

    with pytest.raises(ValueError, match="secrets.environment must be a list"):
        _manifest_secret_environment(manifest, Path("bundle.yaml"))


def test_bundle_installer_discovers_manifest_package_without_secret_files(
    monkeypatch,
    tmp_path,
):
    """The installer finds the manifest's local Python package and never opens its secret file.

    Every file opened during discovery and installation is recorded. The
    manifest must be among them, which shows the recorder sees the installer's
    reads, and the bundle's .env file must not. No install command runs.
    """
    bundle_root = tmp_path / "ttym"
    _write_bundle(bundle_root)
    (bundle_root / ".env").write_text("SHOULD_NOT_BE_READ=1\n")
    real_open = open
    opened_names = []
    command_programs = []

    def recording_open(file, *args, **kwargs):
        opened_names.append(Path(str(file)).name)
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", recording_open)
    monkeypatch.setattr(io, "open", recording_open)
    monkeypatch.setattr(
        "bundles.install.subprocess.run",
        lambda command, **kwargs: command_programs.append(command[0]),
    )

    packages = discover_python_packages(tmp_path)
    install_packages(packages)

    assert packages == [bundle_root]
    assert bundle_python(packages[0]) == bundle_root / ".venv/bin/python"
    assert str(bundle_root / ".venv/bin/python") in command_programs
    assert "bundle.yaml" in opened_names
    assert ".env" not in opened_names


def test_bundle_installer_can_select_one_provider(tmp_path):
    """A targeted install does not recreate unrelated provider environments."""
    selected = tmp_path / "genome_scale_modeling"
    unrelated = tmp_path / "ttym"
    _write_bundle(selected)
    _write_bundle(unrelated)

    packages = discover_python_packages(
        tmp_path,
        bundle_ids={"genome_scale_modeling"},
    )

    assert packages == [selected]


def test_mcp_tool_schema_is_converted_for_agent_loop():
    """An MCP tool becomes the OpenAI-format function definition expected by agent_loop.

    Its name, description and complete input schema carry over unchanged.
    """
    tool = SimpleNamespace(
        name="search_biocyc",
        description="Resolve a biological name.",
        inputSchema={
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    )

    definition = _openai_tool_definition(tool)

    assert definition["type"] == "function"
    assert definition["function"]["name"] == "search_biocyc"
    assert definition["function"]["description"] == "Resolve a biological name."
    assert definition["function"]["parameters"] == {
        "type": "object",
        "properties": {"query": {"type": "string"}},
        "required": ["query"],
    }


@pytest.mark.eval_domain
def test_biocyc_skill_passes_its_configured_model_to_agent_loop(monkeypatch):
    """The composite BioCyc adapter gives agent_loop the model its caller selected.

    The selected name differs from every module default, so a default used in
    its place fails.
    """
    received = {}

    def fake_agent_loop(**kwargs):
        received.update(kwargs)
        return "grounded answer"

    monkeypatch.setattr(external_skill, "agent_loop", fake_agent_loop)
    bundle = SimpleNamespace(
        skill=SimpleNamespace(system_prompt="Search BioCyc before answering."),
    )
    run = external_skill._skill_agent_call(
        bundle=bundle,
        question="What does acnB encode?",
        tool_definitions=[],
        execute_tool=lambda _name, _args: "{}",
        tool_log_path=None,
        provider_model="provider-selected-model",
    )

    answer = run()

    assert answer == "grounded answer"
    assert received["model"] == "provider-selected-model"
    assert received["max_output_tokens"] == 64_000
    assert external_skill._DEFAULT_BIOCYC_MODEL == (
        "us.anthropic.claude-haiku-4-5-20251001-v1:0"
    )


@pytest.mark.eval_domain
def test_empty_biocyc_model_override_fails_loudly(monkeypatch):
    """An explicitly empty BioCyc override is rejected instead of falling back to Opus."""
    monkeypatch.setenv("OPAL_BIOCYC_MODEL", "   ")

    with pytest.raises(ValueError, match="OPAL_BIOCYC_MODEL must name a model"):
        external_skill._configured_model(
            "OPAL_BIOCYC_MODEL",
            external_skill._DEFAULT_BIOCYC_MODEL,
        )


@pytest.mark.eval_core
def test_structured_mcp_result_is_preserved_as_json():
    """Structured provider output reaches the inner agent as an equivalent JSON object."""
    result = SimpleNamespace(
        structuredContent={"found": True, "frame_id": "EG12316"},
        content=[],
        isError=False,
    )

    serialized = _serialize_tool_result("get_biocyc_object", result)

    assert json.loads(serialized) == {"found": True, "frame_id": "EG12316"}


@pytest.mark.eval_core
def test_provider_error_becomes_recoverable_agent_tool_result():
    """An MCP error is returned in the error envelope agent_loop uses for recovery."""
    block = SimpleNamespace(type="text", text="subscription required")
    result = SimpleNamespace(
        structuredContent=None,
        content=[block],
        isError=True,
    )

    serialized = _serialize_tool_result("get_biocyc_object", result)

    assert json.loads(serialized) == {"error": "subscription required"}


def test_biocyc_entrypoint_runs_from_an_anyio_worker_context(monkeypatch):
    """The synchronous BioCyc adapter starts inside the public gateway's AnyIO worker with its configured model."""
    bundle = SimpleNamespace(skill=SimpleNamespace(name="biocyc-query"))

    async def fake_run(received_bundle, question, tool_log_path, **kwargs):
        assert received_bundle is bundle
        assert question == "What does acnB encode?"
        assert tool_log_path is None
        assert kwargs["provider_model"] == "configured-biocyc-model"
        return "grounded answer"

    monkeypatch.setattr(external_skill, "_BIOCYC_MODEL", "configured-biocyc-model")
    monkeypatch.setattr(external_skill, "resolve_biocyc_bundle", lambda: bundle)
    monkeypatch.setattr(external_skill, "_run_stdio_skill", fake_run)

    async def call_from_public_worker():
        return await anyio.to_thread.run_sync(
            lambda: external_skill.run_biocyc_query("What does acnB encode?")
        )

    answer = anyio.run(call_from_public_worker)

    assert answer == "grounded answer"


def test_genome_modeling_entrypoint_fixes_hash_seed_for_repeatable_micom(
    monkeypatch,
    tmp_path,
):
    """The isolated provider starts with a fixed hash seed and its workspace root."""
    bundle = SimpleNamespace(skill=SimpleNamespace(name="genome-scale-modeling"))
    data_dir = tmp_path / "data"
    data_dir.mkdir()

    async def fake_run(received_bundle, question, tool_log_path, **kwargs):
        assert received_bundle is bundle
        assert question == "Run the LANL default at alpha 0.5."
        assert tool_log_path is None
        assert kwargs["context_environment"] == {
            "OPAL_WORKSPACE_DATA_DIR": str(data_dir),
            "PYTHONHASHSEED": "0",
        }
        return "repeatable solver answer"

    monkeypatch.setattr(
        external_skill,
        "resolve_genome_scale_modeling_bundle",
        lambda: bundle,
    )
    monkeypatch.setattr(external_skill, "_run_stdio_skill", fake_run)

    answer = external_skill.run_genome_scale_modeling(
        "Run the LANL default at alpha 0.5.",
        data_dir=data_dir,
    )

    assert answer == "repeatable solver answer"


def test_afm_pfm_entrypoint_passes_only_the_workspace_data_root(monkeypatch, tmp_path):
    """The PFM provider receives the workspace data folder and nothing else as context."""
    bundle = SimpleNamespace(skill=SimpleNamespace(name="afm-pfm-campaign-tools"))
    data_dir = tmp_path / "data"
    data_dir.mkdir()

    async def fake_run(received_bundle, question, tool_log_path, **kwargs):
        assert received_bundle is bundle
        assert question == "Read raw_data/260924/PZTO_LDART_0063.ibw."
        assert kwargs["context_environment"] == {
            "OPAL_WORKSPACE_DATA_DIR": str(data_dir),
        }
        return "header summary"

    monkeypatch.setattr(external_skill, "resolve_afm_pfm_bundle", lambda: bundle)
    monkeypatch.setattr(external_skill, "_run_stdio_skill", fake_run)

    answer = external_skill.run_afm_pfm(
        "Read raw_data/260924/PZTO_LDART_0063.ibw.",
        data_dir=data_dir,
    )

    assert answer == "header summary"


def test_missing_external_afm_pfm_bundle_fails_with_its_location(monkeypatch, tmp_path):
    """The ATHENA bundle is git-ignored, so a server without it gets a clear
    'Bundle not found' error naming where it should be installed, not a crash
    deeper in the provider launch."""
    monkeypatch.setattr(external_skill, "_BUNDLES_ROOT", tmp_path)
    data_dir = tmp_path / "data"
    data_dir.mkdir()

    with pytest.raises(FileNotFoundError, match="Bundle not found at .*afm_pfm"):
        external_skill.run_afm_pfm("Read one frame.", data_dir=data_dir)


@pytest.mark.eval_domain
def test_workspace_executor_delegates_to_composite_biocyc_skill(monkeypatch, tmp_path):
    """Every workspace gets one BioCyc executor that passes its question and nested log path."""
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    seen = {}

    def fake_query(question, *, tool_log_path):
        seen.update(question=question, tool_log_path=tool_log_path)
        return "grounded answer"

    monkeypatch.setattr(external_skill, "run_biocyc_query", fake_query)
    executors = build_tool_executors(
        store,
        data_dir=str(tmp_path / "data"),
        schema_dir=str(tmp_path / "schemas"),
    )

    answer = executors["biocyc_query"](question="What does acnB encode?")

    public_names = {tool["function"]["name"] for tool in TOOL_DEFINITIONS}
    specialist_names = {tool["function"]["name"] for tool in BACKGROUND_TOOL_DEFS}
    assert answer == "grounded answer"
    assert seen == {
        "question": "What does acnB encode?",
        "tool_log_path": tmp_path / "external_tools" / "biocyc.jsonl",
    }
    assert "biocyc_query" not in public_names
    assert "biocyc_query" in specialist_names


@pytest.mark.eval_domain
def test_workspace_executor_delegates_to_genome_modeling_bundle(monkeypatch, tmp_path):
    """The hidden modeling executor passes its question, workspace root and
    nested trace path, and appears only for workspaces that select it."""
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    seen = {}

    def fake_modeling(question, *, data_dir, tool_log_path):
        seen.update(
            question=question,
            data_dir=data_dir,
            tool_log_path=tool_log_path,
        )
        return "solver-backed answer"

    monkeypatch.setattr(
        external_skill,
        "run_genome_scale_modeling",
        fake_modeling,
    )
    executors = build_tool_executors(
        store,
        data_dir=str(data_dir),
        schema_dir=str(tmp_path / "schemas"),
    )

    answer = executors["genome_scale_modeling"](
        question="Run FVA on GND in WT_Cit."
    )

    public_names = {tool["function"]["name"] for tool in TOOL_DEFINITIONS}
    assert answer == "solver-backed answer"
    assert seen == {
        "question": "Run FVA on GND in WT_Cit.",
        "data_dir": str(data_dir),
        "tool_log_path": tmp_path / "external_tools/genome_scale_modeling.jsonl",
    }
    assert "genome_scale_modeling" not in public_names
    assert "genome_scale_modeling" in _investigator_tool_names((GENOME_SCALE_MODELING,))
    for other_selection in (None, (), (AFM_PFM,)):
        assert "genome_scale_modeling" not in _investigator_tool_names(other_selection)


@pytest.mark.eval_domain
def test_workspace_executor_delegates_to_afm_pfm_bundle(monkeypatch, tmp_path):
    """The hidden PFM executor passes its question, workspace data folder and
    nested trace path, and appears only for workspaces that select afm_pfm."""
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    seen = {}

    def fake_pfm(question, *, data_dir, tool_log_path):
        seen.update(question=question, data_dir=data_dir, tool_log_path=tool_log_path)
        return "header summary"

    monkeypatch.setattr(external_skill, "run_afm_pfm", fake_pfm)
    executors = build_tool_executors(
        store,
        data_dir=str(data_dir),
        schema_dir=str(tmp_path / "schemas"),
    )

    answer = executors["afm_pfm"](question="Read raw_data/260924/PZTO_LDART_0063.ibw.")

    public_names = {tool["function"]["name"] for tool in TOOL_DEFINITIONS}
    assert answer == "header summary"
    assert seen == {
        "question": "Read raw_data/260924/PZTO_LDART_0063.ibw.",
        "data_dir": str(data_dir),
        "tool_log_path": tmp_path / "external_tools/afm_pfm.jsonl",
    }
    assert "afm_pfm" not in public_names
    assert "afm_pfm" in _investigator_tool_names((AFM_PFM,))
    for other_selection in (None, (), (GENOME_SCALE_MODELING,)):
        assert "afm_pfm" not in _investigator_tool_names(other_selection)


def test_public_investigator_runs_specialist_work_outside_server_event_loop(monkeypatch):
    """The generic public gateway runs blocking specialist work on a worker of the
    agentic lane, so it cannot use the capacity of any other lane."""
    import server

    seen = {}
    investigation_threads = []

    def fake_execute(workspace_id, tool_name, **arguments):
        seen.update(
            workspace_id=workspace_id,
            tool_name=tool_name,
            arguments=arguments,
        )
        investigation_threads.append(threading.get_ident())
        with pytest.raises(RuntimeError, match="no running event loop"):
            asyncio.get_running_loop()
        return "grounded MCP answer"

    monkeypatch.setattr(server, "_execute_workspace_tool", fake_execute)
    monkeypatch.setattr(server, "_log_tool", lambda *args, **kwargs: None)

    async def call_public_tool():
        result = await server.mcp.call_tool(
            "run_investigation",
            {
                "workspace_id": "test-pilot",
                "user_id": "claude-user",
                "question": "What does acnB encode?",
            },
        )
        lanes = {
            capacity_class: await _lane_threads(server.tool_runtime, capacity_class)
            for capacity_class in CAPACITY_CLASSES
        }
        return result, lanes

    result, lanes = anyio.run(call_public_tool)
    lanes_used = [lane for lane, threads in lanes.items() if threads & set(investigation_threads)]

    assert result[0][0].text == "grounded MCP answer"
    assert seen == {
        "workspace_id": "test-pilot",
        "tool_name": "run_investigation",
        "arguments": {
            "question": "What does acnB encode?",
            "user_id": "claude-user",
        },
    }
    assert lanes_used == [AGENTIC]
