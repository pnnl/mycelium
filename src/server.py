"""Construct and host the Mycelium MCP server.

The module builds the workspace registry and bounded runtime, owns the browser
companion routes, and registers the assembled public capability set. Tool wire
contracts and workspace adapters live in ``opal.mcp_registration``; scientific
implementations remain in their focused production modules.

Use ``main`` to run SSE or stdio transport. Import ``mcp`` for deterministic
surface inspection or in-process transport tests.
"""

import os
import secrets
from pathlib import Path

from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings
from starlette.requests import Request
from starlette.responses import FileResponse, RedirectResponse, Response

from opal.agentic_analysis.analysis_capture import capture_analysis
from opal.core_utils import workspace_llm_scope
from opal.knowledge.knowledge_store import KnowledgeStore
from opal.mcp_registration import (
    McpDependencies,
    build_public_capability_registry,
    register_public_capabilities,
)
from opal.networking.pollinate import run_pollinate_impl
from opal.project_config import ProjectConfig
from opal.tool_executors import (
    BACKGROUND_TOOL_DEFS,
    background_finding_normalizer,
    background_tool_definitions,
    background_tool_instructions,
    build_tool_executors as _build_tool_executors_shared,
)
from opal.tool_runtime import ToolRuntime
from opal.workspace import WorkspaceRegistry
from opal.web_companion import (
    LOGO_PATH,
    build_join_url,
    handle_download_get,
    handle_files_delete_post,
    handle_files_download_get,
    handle_files_list_get,
    handle_files_rename_post,
    handle_files_upload_post,
    handle_upload_post,
    render_file_explorer_page,
    render_join_page,
    render_upload_page,
)


PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))
DATA_DIR = os.environ.get("OPAL_DATA_DIR", os.path.join(PROJECT_ROOT, "data"))
SCHEMA_DIR = os.environ.get("OPAL_SCHEMA_DIR", os.path.join(PROJECT_ROOT, "schemas"))
DISTROS_DIR = os.environ.get("OPAL_DISTROS_DIR", os.path.join(PROJECT_ROOT, "distros"))
URL_FILE = Path(PROJECT_ROOT) / "store" / "opal-server.url"
UPLOAD_TOKEN_SECRET = os.environ.get("OPAL_UPLOAD_TOKEN_SECRET") or secrets.token_urlsafe(32)


def _resolve_data_path(file_path: str, data_dir: str) -> str:
    """Resolve the existing server-facing path contract for adapter logging."""
    if os.path.isabs(file_path):
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Data file not found: {file_path}")
        return file_path
    resolved = os.path.join(data_dir, file_path)
    if not os.path.exists(resolved):
        raise FileNotFoundError(
            f"Data file not found. Looked for {resolved!r} (input: {file_path!r}). "
            f"Use workspace_files(op='list') to see available files."
        )
    return resolved


def _build_tool_executors(
    store: KnowledgeStore,
    *,
    data_dir: str,
    schema_dir: str,
    project_config=None,
) -> dict:
    """Build raw workspace executors for investigators and MCP adapters."""
    return _build_tool_executors_shared(
        store,
        data_dir=data_dir,
        schema_dir=schema_dir,
        project_config=project_config,
    )


project_config = ProjectConfig(PROJECT_ROOT)

workspaces = WorkspaceRegistry(
    data_root=project_config.data_root,
    build_tool_executors=_build_tool_executors,
    tool_definitions=BACKGROUND_TOOL_DEFS,
    project_config=project_config,
    distros_dir=Path(DISTROS_DIR),
    data_inputs_root=Path(DATA_DIR),
    schema_inputs_root=Path(SCHEMA_DIR),
)


def _general_workspace(workspace_id: str):
    """Resolve a general MCP or companion request whose claimed local identity is unverified."""
    ctx = workspaces.get(workspace_id)
    with ctx.store.locked():
        if ctx.store._index.has_protected_editions():
            raise PermissionError("Workspace unavailable on this transport")
    return ctx


def _execute_workspace_tool(workspace_id: str, tool_name: str, **arguments) -> str:
    """Delegate one MCP call to the selected workspace's raw executor."""
    workspace = workspaces.get(workspace_id)
    executors = _build_tool_executors(
        workspace.store,
        data_dir=str(workspace.data_dir),
        schema_dir=str(workspace.schema_dir),
        project_config=workspace.project_config,
    )
    return executors[tool_name](**arguments)


def _active_session_id(workspace_id: str, user_id: str) -> str | None:
    """Resolve telemetry attribution without constructing a workspace."""
    workspace = workspaces.get_cached(workspace_id)
    if workspace is None:
        return None
    return workspace.session_mgr.active_session_id(user_id)


def _workspace_llm_scope(workspace_id: str | None):
    """Bill one MCP call's LLM work to its workspace's own credential (ADR-022)."""
    if workspace_id is None:
        return workspace_llm_scope(None, None)
    try:
        config = workspaces.reload_project_config(workspace_id)
    except ValueError:
        # The tool itself rejects a malformed or retired workspace id.
        return workspace_llm_scope(None, None)
    return workspace_llm_scope(workspace_id, config)


tool_runtime = ToolRuntime.from_environment(
    session_id_resolver=_active_session_id,
    llm_scope=_workspace_llm_scope,
)


def _log_tool(
    workspace_id: str,
    user_id: str,
    tool_name: str,
    arguments: dict,
    result: str,
    duration_ms: int,
    error: str | None = None,
) -> None:
    """Write one non-lifecycle call into the caller's unified session log."""
    workspace = workspaces.get(workspace_id)
    workspace.session_mgr.log_tool_call(
        user_id=user_id,
        tool_name=tool_name,
        arguments=arguments,
        result=result,
        duration_ms=duration_ms,
        error=error,
    )


def _auto_capture(
    workspace_id: str,
    user_id: str,
    tool_name: str,
    arguments: dict,
    result_json: str,
) -> str | None:
    """Persist a deduplicated observation for a successful analysis call."""
    workspace = workspaces.get(workspace_id)
    return capture_analysis(workspace.store, tool_name, arguments, result_json, user_id=user_id)


mcp = FastMCP(
    "Mycelium",
    instructions=(
        "Workspace-scoped AI data scientist. "
        "Maintains shared project memory across researchers. "
        "Tools cover data ingestion, statistical analysis, PubMed literature "
        "retrieval, and knowledge management. "
        "Every stateful tool requires workspace_id and user_id — see "
        "project_instructions.md for setup. "
        f"Data directory: {DATA_DIR}"
    ),
    transport_security=TransportSecuritySettings(
        enable_dns_rebinding_protection=False,
    ),
)


def _public_base_url() -> str:
    configured = os.environ.get("OPAL_PUBLIC_BASE_URL", "").strip()
    if configured:
        return configured.rstrip("/")
    if URL_FILE.exists():
        url = URL_FILE.read_text().strip()
        for suffix in ("/sse", "/mcp"):
            if url.endswith(suffix):
                url = url[: -len(suffix)]
        if url:
            return url.rstrip("/")
    host = "localhost" if mcp.settings.host in {"0.0.0.0", "::"} else mcp.settings.host
    return f"http://{host}:{mcp.settings.port}"


@mcp.custom_route(LOGO_PATH, methods=["GET"], include_in_schema=False)
async def logo_asset_route(_request: Request) -> Response:
    return FileResponse(Path(PROJECT_ROOT) / "src" / "opal" / "static" / "mycelium_logo.png")


@mcp.custom_route("/join", methods=["GET"], include_in_schema=False)
async def join_query_route(request: Request) -> Response:
    workspace_id = request.query_params.get("workspace_id", "")
    if not workspace_id:
        return Response("workspace_id query parameter is required", status_code=400)
    user_id = request.query_params.get("user_id", "")
    return RedirectResponse(build_join_url(_public_base_url(), workspace_id, user_id))


@mcp.custom_route("/join/{workspace_id:path}", methods=["GET"], include_in_schema=False)
async def join_workspace_route(request: Request) -> Response:
    workspace_id = request.path_params["workspace_id"]
    user_id = request.query_params.get("user_id", "")
    try:
        context = _general_workspace(workspace_id)
    except PermissionError:
        return Response("Workspace unavailable", status_code=404)
    return render_join_page(
        ctx=context,
        base_url=_public_base_url(),
        user_id=user_id,
        distros_dir=Path(DISTROS_DIR),
    )


@mcp.custom_route("/upload", methods=["GET"], include_in_schema=False)
async def upload_page_route(request: Request) -> Response:
    return render_upload_page(
        token=request.query_params.get("t", ""),
        secret=UPLOAD_TOKEN_SECRET,
    )


@mcp.custom_route("/upload", methods=["POST"], include_in_schema=False)
async def upload_post_route(request: Request) -> Response:
    return await handle_upload_post(
        request,
        secret=UPLOAD_TOKEN_SECRET,
        get_workspace=_general_workspace,
    )


@mcp.custom_route("/download", methods=["GET"], include_in_schema=False)
async def download_route(request: Request) -> Response:
    return await handle_download_get(
        request,
        secret=UPLOAD_TOKEN_SECRET,
        get_workspace=_general_workspace,
    )


@mcp.custom_route("/files", methods=["GET"], include_in_schema=False)
async def files_page_route(request: Request) -> Response:
    return render_file_explorer_page(
        token=request.query_params.get("t", ""),
        secret=UPLOAD_TOKEN_SECRET,
    )


@mcp.custom_route("/files/list", methods=["GET"], include_in_schema=False)
async def files_list_route(request: Request) -> Response:
    return await handle_files_list_get(
        request,
        secret=UPLOAD_TOKEN_SECRET,
        get_workspace=_general_workspace,
    )


@mcp.custom_route("/files/upload", methods=["POST"], include_in_schema=False)
async def files_upload_route(request: Request) -> Response:
    return await handle_files_upload_post(
        request,
        secret=UPLOAD_TOKEN_SECRET,
        get_workspace=_general_workspace,
    )


@mcp.custom_route("/files/rename", methods=["POST"], include_in_schema=False)
async def files_rename_route(request: Request) -> Response:
    return await handle_files_rename_post(
        request,
        secret=UPLOAD_TOKEN_SECRET,
        get_workspace=_general_workspace,
    )


@mcp.custom_route("/files/delete", methods=["POST"], include_in_schema=False)
async def files_delete_route(request: Request) -> Response:
    return await handle_files_delete_post(
        request,
        secret=UPLOAD_TOKEN_SECRET,
        get_workspace=_general_workspace,
    )


@mcp.custom_route("/files/download", methods=["GET"], include_in_schema=False)
async def files_download_route(request: Request) -> Response:
    return await handle_files_download_get(
        request,
        secret=UPLOAD_TOKEN_SECRET,
        get_workspace=_general_workspace,
    )


mcp_dependencies = McpDependencies(
    authorize_unverified_workspace=_general_workspace,
    get_workspace=lambda workspace_id: workspaces.get(workspace_id),
    execute_workspace_tool=lambda workspace_id, tool_name, **arguments: (
        _execute_workspace_tool(workspace_id, tool_name, **arguments)
    ),
    log_tool=lambda *args, **kwargs: _log_tool(*args, **kwargs),
    auto_capture=lambda *args, **kwargs: _auto_capture(*args, **kwargs),
    resolve_data_path=_resolve_data_path,
    public_base_url=_public_base_url,
    upload_token_secret=UPLOAD_TOKEN_SECRET,
    root_project_config=lambda: (
        workspaces.reload_root_project_config()
        if hasattr(workspaces, "reload_root_project_config")
        else project_config
    ),
    reload_workspace_config=lambda workspace_id: (
        workspaces.reload_project_config(workspace_id)
    ),
    run_pollinate=lambda **kwargs: run_pollinate_impl(**kwargs),
)
public_capabilities = build_public_capability_registry(mcp_dependencies)
PUBLIC_CAPABILITY_HANDLERS = public_capabilities.handlers
CAPABILITY_HANDLERS = PUBLIC_CAPABILITY_HANDLERS
CAPACITY_OVERRIDES = public_capabilities.capacity_overrides


def _capacity_class(tool_name: str) -> str:
    """Return the runtime lane declared for one public capability."""
    return public_capabilities.capacity_for(tool_name)


# Preserve the existing import-level callables without hiding their origin.
get_upload_link = PUBLIC_CAPABILITY_HANDLERS["get_upload_link"]
get_download_link = PUBLIC_CAPABILITY_HANDLERS["get_download_link"]
get_file_explorer_link = PUBLIC_CAPABILITY_HANDLERS["get_file_explorer_link"]
analyze_schema = PUBLIC_CAPABILITY_HANDLERS["analyze_schema"]
confirm_schema = PUBLIC_CAPABILITY_HANDLERS["confirm_schema"]
file_profile = PUBLIC_CAPABILITY_HANDLERS["file_profile"]
run_pca = PUBLIC_CAPABILITY_HANDLERS["run_pca"]
run_differential = PUBLIC_CAPABILITY_HANDLERS["run_differential"]
run_correlation = PUBLIC_CAPABILITY_HANDLERS["run_correlation"]
run_temporal_clustering = PUBLIC_CAPABILITY_HANDLERS["run_temporal_clustering"]
store_write = PUBLIC_CAPABILITY_HANDLERS["store_write"]
store_read = PUBLIC_CAPABILITY_HANDLERS["store_read"]
store_summary = PUBLIC_CAPABILITY_HANDLERS["store_summary"]
search_findings = PUBLIC_CAPABILITY_HANDLERS["search_findings"]
get_finding = PUBLIC_CAPABILITY_HANDLERS["get_finding"]
get_project_memory = PUBLIC_CAPABILITY_HANDLERS["get_project_memory"]
get_context = PUBLIC_CAPABILITY_HANDLERS["get_context"]
get_context_evidence = PUBLIC_CAPABILITY_HANDLERS["get_context_evidence"]
workspace_files = PUBLIC_CAPABILITY_HANDLERS["workspace_files"]
inspect_image = PUBLIC_CAPABILITY_HANDLERS["inspect_image"]
tag_entry = PUBLIC_CAPABILITY_HANDLERS["tag_entry"]
review_entry = PUBLIC_CAPABILITY_HANDLERS["review_entry"]
run_pollinate = PUBLIC_CAPABILITY_HANDLERS["run_pollinate"]
literature_search = PUBLIC_CAPABILITY_HANDLERS["literature_search"]
run_investigation = PUBLIC_CAPABILITY_HANDLERS["run_investigation"]
session_start = PUBLIC_CAPABILITY_HANDLERS["session_start"]
session_end = PUBLIC_CAPABILITY_HANDLERS["session_end"]
session_mark_idle = PUBLIC_CAPABILITY_HANDLERS["session_mark_idle"]
session_record_turn = PUBLIC_CAPABILITY_HANDLERS["session_record_turn"]
register_public_capabilities(mcp, tool_runtime, public_capabilities)


def list_data_files(workspace_id: str, user_id: str) -> str:
    """Retain the former Python alias for workspace_files(op='list')."""
    return PUBLIC_CAPABILITY_HANDLERS["workspace_files"](
        workspace_id=workspace_id,
        user_id=user_id,
        op="list",
    )


def main() -> None:
    """Run the MCP transport and its co-located background worker."""
    import argparse
    import logging

    parser = argparse.ArgumentParser(description="Mycelium MCP Server")
    parser.add_argument("--transport", choices=["stdio", "sse"], default="sse")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )

    mcp.settings.host = args.host
    mcp.settings.port = args.port
    print(f"Mycelium MCP server starting on {args.host}:{args.port}")
    print(f"Data: {DATA_DIR}, workspace data_root: {project_config.data_root}")
    print(
        f"MCP tool runtime: offload={tool_runtime.offload_enabled}, "
        f"limits={tool_runtime.limits}"
    )

    from opal.agentic_analysis.investigation_factory import investigator_mode, make_investigator
    from opal.background_worker import BackgroundWorker

    print(f"Investigator mode: {investigator_mode()}", flush=True)

    def _build_investigator(context):
        investigator_config = (
            getattr(context.project_config, "background_investigator", {}) or {}
        )
        workspace_instructions = background_tool_instructions(context.project_config)
        workspace_instructions.extend(investigator_config.get("instructions", []))
        return make_investigator(
            tool_executors=_build_tool_executors(
                context.store,
                data_dir=str(context.data_dir),
                schema_dir=str(context.schema_dir),
                project_config=context.project_config,
            ),
            tool_definitions=background_tool_definitions(context.project_config),
            knowledge_store=context.store,
            workspace_instructions=workspace_instructions,
            finding_content_normalizer=background_finding_normalizer(
                context.project_config
            ),
        )

    worker_config = getattr(project_config, "background_worker", {}) or {}
    worker = BackgroundWorker(
        workspaces,
        _build_investigator,
        config=worker_config,
    )
    worker.start()
    print(
        f"Background worker: enabled={worker._enabled}, "
        f"pollinate_enabled={worker._pollinate_enabled}, "
        f"poll={worker._poll_interval}s, "
        f"stale_threshold={worker._stale_threshold}s"
    )

    try:
        mcp.run(transport=args.transport)
    finally:
        worker.stop(timeout=5.0)
        tool_runtime.shutdown(wait=True)


if __name__ == "__main__":
    main()
