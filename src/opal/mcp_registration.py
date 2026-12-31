"""Assemble and register the public FastMCP capability surface.

Standard workspace-bound capabilities share one adapter that selects the
workspace executor, injects viewer identity where required, preserves analysis
capture, and writes the existing session tool-call event. Small explicit
adapters retain the exceptional contracts for browser links, file-operation
error envelopes, Pollinate configuration, store writes, and session lifecycle.

Use ``build_public_capability_registry`` to validate and bind the authoritative
declarations, then ``register_public_capabilities`` to attach them to FastMCP.
Audience membership remains owned by ``capability_registry``. Four analysis
bindings retain their pre-refactor existing-absolute-path contract through
small direct executors; all other standard bindings use the raw workspace
executor map.
"""

import base64
import inspect
import json
import time
from opal.agentic_analysis.analysis_capture import analysis_input_scope, analysis_inputs_changed
from dataclasses import dataclass
from functools import wraps
from pathlib import Path
from typing import Annotated, Any, Callable, Literal

from mcp.types import ImageContent, TextContent
from pydantic import Field, TypeAdapter

from opal.capability_registry import MCP_PUBLIC, capabilities_for
from opal.agentic_analysis.literature_search import MAX_QUERY_CHARACTERS, MAX_RESULTS
from opal.agentic_analysis.image_inspection import MAX_THUMBNAIL_SIZE, MAX_VISION_IMAGE_SIZE
from opal.knowledge.reference_enrichment import (
    enrich_reference_metadata,
    infer_dataset_derived_from,
    should_enrich_entry_type,
)
from opal.agentic_analysis.task_executor import (
    differential_abundance,
    pca_analysis,
    temporal_clustering,
)
from opal.tool_executors import (
    TOOL_DEFINITIONS,
    ImageBearingToolResult,
    _project_sheet_summary,
    file_profile_op,
    ingest_tabular_file,
    reconcile_confirmed_tabular_schema,
    workspace_files_op,
    validate_store_write_type,
)
from opal.tool_runtime import AGENTIC, CPU_HEAVY, LIGHTWEIGHT, LONG_RUNNING
from opal.web_companion import (
    UPLOAD_TOKEN_TTL_SECONDS,
    build_download_url,
    build_file_explorer_url,
    build_upload_url,
    make_download_token,
    make_file_explorer_token,
    make_upload_token,
)


Handler = Callable[..., str]
ArgumentAdapter = Callable[["McpDependencies", str, str, dict[str, Any]], dict[str, Any]]
LogAdapter = Callable[[dict[str, Any], dict[str, Any], str], dict[str, Any]]
ExceptionalAdapter = Callable[["McpDependencies", dict[str, Any]], str]
WorkspaceExecutor = Callable[["McpDependencies", str, dict[str, Any]], str]


@dataclass
class McpDependencies:
    """Server-owned operations required to bind capability declarations."""

    get_workspace: Callable[[str], Any]
    execute_workspace_tool: Callable[..., str]
    log_tool: Callable[..., None]
    auto_capture: Callable[..., str | None]
    resolve_data_path: Callable[[str, str], str]
    public_base_url: Callable[[], str]
    upload_token_secret: str
    root_project_config: Callable[[], Any]
    reload_workspace_config: Callable[[str], Any]
    run_pollinate: Callable[..., dict]
    authorize_unverified_workspace: Callable[[str], Any] | None = None


@dataclass(frozen=True)
class CapabilityDeclaration:
    """Wire interface, execution binding, and capacity for one public tool."""

    interface: Handler
    capacity_class: str = LIGHTWEIGHT
    executor_name: str | None = None
    executor_arguments: ArgumentAdapter | None = None
    log_arguments: LogAdapter | None = None
    capture_name: str | None = None
    workspace_executor: WorkspaceExecutor | None = None
    exceptional_adapter: ExceptionalAdapter | None = None
    default_differences: frozenset[str] = frozenset()
    requiredness_differences: frozenset[str] = frozenset()

    @property
    def name(self) -> str:
        return self.interface.__name__

    @property
    def is_standard(self) -> bool:
        return self.exceptional_adapter is None


@dataclass(frozen=True)
class BoundCapability:
    """Validated declaration paired with its synchronous transport handler."""

    declaration: CapabilityDeclaration
    handler: Handler

    @property
    def name(self) -> str:
        return self.declaration.name

    @property
    def capacity_class(self) -> str:
        return self.declaration.capacity_class


class PublicCapabilityRegistry:
    """Validated, ordered public capability bindings."""

    def __init__(
        self,
        declarations: tuple[CapabilityDeclaration, ...],
        dependencies: McpDependencies,
    ):
        _reject_duplicate_names(declarations)
        _validate_public_membership(declarations)
        _validate_definition_bindings(declarations)
        self._bindings = tuple(
            BoundCapability(declaration, _bind_handler(declaration, dependencies))
            for declaration in declarations
        )

    @property
    def bindings(self) -> tuple[BoundCapability, ...]:
        return self._bindings

    @property
    def handlers(self) -> dict[str, Handler]:
        return {binding.name: binding.handler for binding in self._bindings}

    @property
    def capacity_overrides(self) -> dict[str, str]:
        return {
            binding.name: binding.capacity_class
            for binding in self._bindings
            if binding.capacity_class != LIGHTWEIGHT
        }

    def capacity_for(self, name: str) -> str:
        for binding in self._bindings:
            if binding.name == name:
                return binding.capacity_class
        raise KeyError(name)


def _reject_duplicate_names(
    declarations: tuple[CapabilityDeclaration, ...],
) -> None:
    seen: set[str] = set()
    duplicates: set[str] = set()
    for declaration in declarations:
        if declaration.name in seen:
            duplicates.add(declaration.name)
        seen.add(declaration.name)
    if duplicates:
        raise ValueError(f"Duplicate MCP capability declaration(s): {sorted(duplicates)}")


def _validate_public_membership(
    declarations: tuple[CapabilityDeclaration, ...],
) -> None:
    expected = capabilities_for(MCP_PUBLIC)
    actual = frozenset(declaration.name for declaration in declarations)
    if actual == expected:
        return
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    raise RuntimeError(
        f"MCP capability registry mismatch: missing={missing}, extra={extra}"
    )


def _validate_definition_bindings(
    declarations: tuple[CapabilityDeclaration, ...],
) -> None:
    definition_names = [
        definition["function"]["name"] for definition in TOOL_DEFINITIONS
    ]
    duplicate_definitions = sorted({
        name for name in definition_names if definition_names.count(name) > 1
    })
    if duplicate_definitions:
        raise ValueError(
            "Duplicate public tool definition(s): "
            f"{duplicate_definitions}"
        )

    declared_names = {declaration.name for declaration in declarations}
    if set(definition_names) != declared_names:
        missing = sorted(declared_names - set(definition_names))
        extra = sorted(set(definition_names) - declared_names)
        raise RuntimeError(
            "MCP declarations and TOOL_DEFINITIONS diverge: "
            f"missing_definitions={missing}, extra_definitions={extra}"
        )

    definition_by_name = {
        definition["function"]["name"]: definition["function"]
        for definition in TOOL_DEFINITIONS
    }
    for declaration in declarations:
        _validate_shared_parameter_schemas(
            declaration,
            definition_by_name[declaration.name]["parameters"],
        )


_SHARED_SCHEMA_KEYS = (
    "type",
    "enum",
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "multipleOf",
    "minLength",
    "maxLength",
    "pattern",
    "minItems",
    "maxItems",
    "uniqueItems",
)


def _validate_shared_parameter_schemas(
    declaration: CapabilityDeclaration,
    internal_schema: dict[str, Any],
) -> None:
    """Require internal schemas to preserve every wire-declared constraint.

    Internal-only constraints remain valid because several broad wire strings
    intentionally defer enum validation to their operation adapters.
    """
    wire_signature = inspect.signature(declaration.interface)
    wire_parameters = {
        name: parameter
        for name, parameter in wire_signature.parameters.items()
        if name not in {"workspace_id", "user_id"}
    }
    internal_properties = internal_schema.get("properties", {})
    missing_internal_parameters = sorted(
        set(wire_parameters) - set(internal_properties)
    )
    if missing_internal_parameters:
        raise RuntimeError(
            f"Internal schema for {declaration.name} is missing wire parameter(s): "
            f"{missing_internal_parameters}"
        )

    internal_required = set(internal_schema.get("required", []))
    for name, parameter in wire_parameters.items():
        wire_property = TypeAdapter(parameter.annotation).json_schema()
        internal_property = internal_properties[name]
        for key in _SHARED_SCHEMA_KEYS:
            if key not in wire_property:
                continue
            wire_value = wire_property[key]
            internal_value = internal_property.get(key)
            if wire_value == internal_value:
                continue
            raise RuntimeError(
                f"Schema constraint mismatch for {declaration.name}.{name}.{key}: "
                f"wire={wire_value!r}, internal={internal_value!r}"
            )

        wire_default = parameter.default
        internal_default = internal_property.get(
            "default",
            inspect.Parameter.empty,
        )
        if wire_default is not inspect.Parameter.empty:
            if (
                internal_default is inspect.Parameter.empty
                and name not in declaration.default_differences
            ):
                raise RuntimeError(
                    f"Internal schema for {declaration.name}.{name} omits "
                    f"wire default {wire_default!r}"
                )
            if (
                internal_default is not inspect.Parameter.empty
                and wire_default != internal_default
            ):
                raise RuntimeError(
                    f"Schema default mismatch for {declaration.name}.{name}: "
                    f"wire={wire_default!r}, internal={internal_default!r}"
                )

        wire_is_required = wire_default is inspect.Parameter.empty
        internal_is_required = name in internal_required
        if (
            wire_is_required != internal_is_required
            and name not in declaration.requiredness_differences
        ):
            raise RuntimeError(
                f"Schema requiredness mismatch for {declaration.name}.{name}: "
                f"wire={wire_is_required}, internal={internal_is_required}"
            )


def _bind_handler(
    declaration: CapabilityDeclaration,
    dependencies: McpDependencies,
) -> Handler:
    bind = _bind_exceptional_handler if declaration.exceptional_adapter is not None else _bind_standard_handler
    handler = bind(declaration, dependencies)
    if dependencies.authorize_unverified_workspace is None:
        return handler

    @wraps(declaration.interface)
    def public_handler(*args, **kwargs):
        from opal.distributed.federation_access import unverified_caller
        arguments = _bound_arguments(declaration.interface, args, kwargs)
        with unverified_caller():
            dependencies.authorize_unverified_workspace(arguments["workspace_id"])
            return handler(*args, **kwargs)

    return public_handler


def _bound_arguments(interface: Handler, args: tuple, kwargs: dict) -> dict[str, Any]:
    signature = inspect.signature(interface)
    bound = signature.bind(*args, **kwargs)
    bound.apply_defaults()
    return dict(bound.arguments)


def _bind_standard_handler(
    declaration: CapabilityDeclaration,
    dependencies: McpDependencies,
) -> Handler:
    executor_name = declaration.executor_name or declaration.name
    adapt_executor = declaration.executor_arguments or _default_executor_arguments
    adapt_log = declaration.log_arguments or _default_log_arguments

    @wraps(declaration.interface)
    def handler(*args, **kwargs) -> str:
        arguments = _bound_arguments(declaration.interface, args, kwargs)
        workspace_id = arguments.pop("workspace_id")
        user_id = arguments.pop("user_id")
        started = time.monotonic()
        executor_arguments = dict(arguments)
        try:
            executor_arguments = adapt_executor(
                dependencies,
                workspace_id,
                user_id,
                arguments,
            )
            capture_data_dir = None
            if declaration.capture_name is not None:
                capture_data_dir = getattr(dependencies.get_workspace(workspace_id), 'data_dir', None)
            with analysis_input_scope(declaration.capture_name, executor_arguments, data_dir=capture_data_dir):
                if declaration.workspace_executor is None:
                    result = dependencies.execute_workspace_tool(
                        workspace_id,
                        executor_name,
                        **executor_arguments,
                    )
                else:
                    result = declaration.workspace_executor(
                        dependencies,
                        workspace_id,
                        executor_arguments,
                    )
                # inspect_image(op='vision') is the one executor that returns real
                # image bytes instead of a plain str. log_result is what gets
                # logged/auto-captured (the safe JSON text, never raw pixels);
                # the wire value built below carries the actual bytes to the model.
                image_result = result if isinstance(result, ImageBearingToolResult) else None
                log_result = image_result.log_text if image_result else result
                log_arguments = adapt_log(arguments, executor_arguments, log_result)
                captured_id = None
                if declaration.capture_name is not None:
                    captured_id = dependencies.auto_capture(
                        workspace_id,
                        user_id,
                        declaration.capture_name,
                        executor_arguments,
                        log_result,
                    )
                if analysis_inputs_changed():
                    raise RuntimeError('Input files changed during analysis; rerun against stable inputs')
        except Exception as exception:
            error = f"{type(exception).__name__}: {exception}"
            error_result = json.dumps({"error": error})
            try:
                log_arguments = adapt_log(
                    arguments,
                    executor_arguments,
                    error_result,
                )
            except Exception:
                log_arguments = dict(arguments)
            dependencies.log_tool(
                workspace_id,
                user_id,
                declaration.name,
                log_arguments,
                error_result,
                int((time.monotonic() - started) * 1000),
                error=error,
            )
            raise

        if captured_id is not None:
            log_arguments["_captured_observation_id"] = captured_id
        dependencies.log_tool(
            workspace_id,
            user_id,
            declaration.name,
            log_arguments,
            log_result,
            int((time.monotonic() - started) * 1000),
        )
        if image_result is None:
            return result
        return _mcp_content_blocks(image_result)

    return handler


def _mcp_content_blocks(image_result: ImageBearingToolResult) -> list[TextContent | ImageContent]:
    """MCP wire shape for a vision-bearing result: the same safe JSON that
    gets logged, plus the real image bytes as a proper ImageContent block."""
    return [
        TextContent(type="text", text=image_result.log_text),
        ImageContent(
            type="image",
            data=base64.b64encode(image_result.image_bytes).decode("ascii"),
            mimeType=image_result.mime_type,
        ),
    ]


def _bind_exceptional_handler(
    declaration: CapabilityDeclaration,
    dependencies: McpDependencies,
) -> Handler:
    adapter = declaration.exceptional_adapter
    assert adapter is not None

    @wraps(declaration.interface)
    def handler(*args, **kwargs) -> str:
        arguments = _bound_arguments(declaration.interface, args, kwargs)
        return adapter(dependencies, arguments)

    return handler


def _default_executor_arguments(
    _dependencies: McpDependencies,
    _workspace_id: str,
    _user_id: str,
    arguments: dict[str, Any],
) -> dict[str, Any]:
    return dict(arguments)


def _inject_user_id(
    _dependencies: McpDependencies,
    _workspace_id: str,
    user_id: str,
    arguments: dict[str, Any],
) -> dict[str, Any]:
    return {**arguments, "user_id": user_id}


def _resolve_file_path(
    dependencies: McpDependencies,
    workspace_id: str,
    _user_id: str,
    arguments: dict[str, Any],
) -> dict[str, Any]:
    workspace = dependencies.get_workspace(workspace_id)
    resolved = dependencies.resolve_data_path(
        arguments["file_path"],
        str(workspace.data_dir),
    )
    return {**arguments, "file_path": resolved}


# These four operations historically consumed the server-resolved path
# directly. Keeping that small execution seam avoids silently adding the raw
# executor's stricter absolute-path validation during this registration refactor.
def _analyze_schema_with_resolved_path(
    dependencies: McpDependencies,
    workspace_id: str,
    arguments: dict[str, Any],
) -> str:
    workspace = dependencies.get_workspace(workspace_id)
    schema = ingest_tabular_file(
        arguments["file_path"],
        schema_dir=str(workspace.schema_dir),
    )
    return json.dumps({
        "file": schema["file"],
        "sheets": [_project_sheet_summary(sheet) for sheet in schema["sheets"]],
    }, indent=2)


def _run_pca_with_resolved_path(
    dependencies: McpDependencies,
    workspace_id: str,
    arguments: dict[str, Any],
) -> str:
    workspace = dependencies.get_workspace(workspace_id)
    reconcile_confirmed_tabular_schema(
        arguments["file_path"],
        schema_dir=str(workspace.schema_dir),
    )
    result = pca_analysis(
        arguments["file_path"],
        arguments["n_components"],
        schema_dir=str(workspace.schema_dir),
        sheet=arguments["sheet"] or None,
    )
    return json.dumps(result, indent=2)


def _run_differential_with_resolved_path(
    dependencies: McpDependencies,
    workspace_id: str,
    arguments: dict[str, Any],
) -> str:
    workspace = dependencies.get_workspace(workspace_id)
    reconcile_confirmed_tabular_schema(
        arguments["file_path"],
        schema_dir=str(workspace.schema_dir),
    )
    result = differential_abundance(
        arguments["file_path"],
        arguments["condition_a"],
        arguments["condition_b"],
        schema_dir=str(workspace.schema_dir),
        sheet=arguments["sheet"] or None,
    )
    return json.dumps(result[:50], indent=2)


def _run_temporal_with_resolved_path(
    dependencies: McpDependencies,
    workspace_id: str,
    arguments: dict[str, Any],
) -> str:
    workspace = dependencies.get_workspace(workspace_id)
    reconcile_confirmed_tabular_schema(
        arguments["file_path"],
        schema_dir=str(workspace.schema_dir),
    )
    result = temporal_clustering(
        arguments["file_path"],
        arguments["condition"],
        arguments["n_clusters"],
        schema_dir=str(workspace.schema_dir),
        sheet=arguments["sheet"] or None,
    )
    return json.dumps(result, indent=2)


def _default_log_arguments(
    arguments: dict[str, Any],
    _executor_arguments: dict[str, Any],
    _result: str,
) -> dict[str, Any]:
    return dict(arguments)


def _executor_log_arguments(
    _arguments: dict[str, Any],
    executor_arguments: dict[str, Any],
    _result: str,
) -> dict[str, Any]:
    return {
        key: value
        for key, value in executor_arguments.items()
        if key != "user_id"
    }


def _empty_log_arguments(
    _arguments: dict[str, Any],
    _executor_arguments: dict[str, Any],
    _result: str,
) -> dict[str, Any]:
    return {}


def _confirm_schema_log_arguments(
    arguments: dict[str, Any],
    _executor_arguments: dict[str, Any],
    _result: str,
) -> dict[str, Any]:
    overrides_text = arguments["column_role_overrides"]
    overrides = json.loads(overrides_text) if overrides_text else {}
    return {
        "file_path": arguments["file_path"],
        "overrides": overrides,
        "sheet": arguments["sheet"],
    }


def _tag_entry_log_arguments(
    arguments: dict[str, Any],
    _executor_arguments: dict[str, Any],
    _result: str,
) -> dict[str, Any]:
    return {
        "tag": arguments["tag"],
        "entry_id": arguments["entry_id"],
        "content": arguments["content"],
    }


def _link_result(
    dependencies: McpDependencies,
    arguments: dict[str, Any],
    *,
    tool_name: str,
    payload: dict[str, Any],
    log_arguments: dict[str, Any],
    started: float,
) -> str:
    workspace_id = arguments["workspace_id"]
    user_id = arguments["user_id"]
    result = json.dumps(payload, indent=2)
    dependencies.log_tool(
        workspace_id,
        user_id,
        tool_name,
        log_arguments,
        result,
        int((time.monotonic() - started) * 1000),
    )
    return result


def _get_upload_link(
    dependencies: McpDependencies,
    arguments: dict[str, Any],
) -> str:
    started = time.monotonic()
    workspace_id = arguments["workspace_id"]
    user_id = arguments["user_id"]
    token = make_upload_token(
        secret=dependencies.upload_token_secret,
        workspace_id=workspace_id,
        user_id=user_id,
    )
    payload = {
        "upload_url": build_upload_url(dependencies.public_base_url(), token),
        "expires_in_seconds": UPLOAD_TOKEN_TTL_SECONDS,
        "workspace_id": workspace_id,
        "user_id": user_id,
        "message": (
            "Send this URL to the user. Tell them to click Visit Site if an "
            "ngrok warning appears, upload the file, close the upload tab "
            "after success, and return to chat. When they return, call "
            "workspace_files(op='list') and use modified_at to identify the "
            "latest upload instead of asking for the filename."
        ),
    }
    return _link_result(
        dependencies,
        arguments,
        tool_name="get_upload_link",
        payload=payload,
        log_arguments={},
        started=started,
    )


def _get_download_link(
    dependencies: McpDependencies,
    arguments: dict[str, Any],
) -> str:
    started = time.monotonic()
    workspace_id = arguments["workspace_id"]
    user_id = arguments["user_id"]
    filename = arguments["filename"]
    token = make_download_token(
        secret=dependencies.upload_token_secret,
        workspace_id=workspace_id,
        user_id=user_id,
        filename=filename,
    )
    payload = {
        "download_url": build_download_url(dependencies.public_base_url(), token),
        "expires_in_seconds": UPLOAD_TOKEN_TTL_SECONDS,
        "workspace_id": workspace_id,
        "user_id": user_id,
        "filename": filename,
        "message": (
            "Send this URL to the user. Tell them to click Visit Site if an "
            "ngrok warning appears. The browser will download the file directly."
        ),
    }
    return _link_result(
        dependencies,
        arguments,
        tool_name="get_download_link",
        payload=payload,
        log_arguments={"filename": filename},
        started=started,
    )


def _get_file_explorer_link(
    dependencies: McpDependencies,
    arguments: dict[str, Any],
) -> str:
    started = time.monotonic()
    workspace_id = arguments["workspace_id"]
    user_id = arguments["user_id"]
    token = make_file_explorer_token(
        secret=dependencies.upload_token_secret,
        workspace_id=workspace_id,
        user_id=user_id,
    )
    url = build_file_explorer_url(dependencies.public_base_url(), token)
    payload = {
        "file_explorer_url": url,
        "markdown_link": f"[Open Mycelium file explorer]({url})",
        "expires_in_seconds": UPLOAD_TOKEN_TTL_SECONDS,
        "workspace_id": workspace_id,
        "user_id": user_id,
        "message": (
            "Send markdown_link to the user exactly as returned. Do not "
            "shorten, rewrite, or strip the /files?t= token from the URL. "
            "Tell them to click Visit Site if an ngrok warning appears. "
            "They can upload, browse, download, rename, and delete workspace "
            "files in the browser."
        ),
    }
    return _link_result(
        dependencies,
        arguments,
        tool_name="get_file_explorer_link",
        payload=payload,
        log_arguments={},
        started=started,
    )


def _file_profile(
    dependencies: McpDependencies,
    arguments: dict[str, Any],
) -> str:
    started = time.monotonic()
    workspace_id = arguments["workspace_id"]
    user_id = arguments["user_id"]
    workspace = dependencies.get_workspace(workspace_id)
    try:
        result = file_profile_op(
            arguments["op"],
            arguments["file_path"],
            data_dir=str(workspace.data_dir),
            schema_dir=str(workspace.schema_dir),
            profile_json=arguments["profile_json"] or None,
            corrections_json=arguments["corrections_json"] or None,
            user_id=user_id,
        )
    except Exception as exception:
        result = json.dumps({
            "error": f"{type(exception).__name__}: {exception}"
        })
    dependencies.log_tool(
        workspace_id,
        user_id,
        "file_profile",
        {"op": arguments["op"], "file_path": arguments["file_path"]},
        result,
        int((time.monotonic() - started) * 1000),
    )
    return result


def _store_write(
    dependencies: McpDependencies,
    arguments: dict[str, Any],
) -> str:
    validate_store_write_type(arguments["entry_type"])
    started = time.monotonic()
    workspace_id = arguments["workspace_id"]
    user_id = arguments["user_id"]
    source_user = arguments["source_user"] or user_id
    workspace = dependencies.get_workspace(workspace_id)
    refs = [
        ref.strip()
        for ref in arguments["derived_from"].split(",")
        if ref.strip()
    ]
    metadata_text = arguments["metadata_json"]
    metadata = json.loads(metadata_text) if metadata_text else {}
    if should_enrich_entry_type(arguments["entry_type"]):
        metadata = enrich_reference_metadata(
            content=arguments["content"],
            metadata=metadata,
            project_config=workspace.project_config,
            schema_dir=workspace.schema_dir,
        )
        refs = infer_dataset_derived_from(
            store=workspace.store,
            refs=refs,
            metadata=metadata,
            project_config=workspace.project_config,
        )
    entry_id = workspace.store.write_entry(
        entry_type=arguments["entry_type"],
        content=arguments["content"],
        source_user=source_user,
        viewer=user_id,
        derived_from=refs,
        metadata=metadata,
    )
    result = json.dumps({
        "entry_id": entry_id,
        "status": "stored",
        "derived_from": refs,
    })
    dependencies.log_tool(
        workspace_id,
        user_id,
        "store_write",
        {**arguments, "source_user": source_user},
        result,
        int((time.monotonic() - started) * 1000),
    )
    return result


def _workspace_files_log_arguments(arguments: dict[str, Any]) -> dict[str, Any]:
    logged: dict[str, Any] = {"op": arguments["op"]}
    for name in (
        "filename",
        "new_filename",
        "encoding",
    ):
        if arguments[name]:
            logged[name] = arguments[name]
    if arguments["url"]:
        from opal.tool_executors import _redact_url_for_log

        logged["url"] = _redact_url_for_log(arguments["url"])
    if arguments["expected_sha256"]:
        logged["expected_sha256"] = arguments["expected_sha256"]
    return logged


def _workspace_files(
    dependencies: McpDependencies,
    arguments: dict[str, Any],
) -> str:
    started = time.monotonic()
    workspace_id = arguments["workspace_id"]
    user_id = arguments["user_id"]
    workspace = dependencies.get_workspace(workspace_id)
    logged = _workspace_files_log_arguments(arguments)
    try:
        result = workspace_files_op(
            arguments["op"],
            data_dir=str(workspace.data_dir),
            schema_dir=str(workspace.schema_dir),
            filename=arguments["filename"] or None,
            new_filename=arguments["new_filename"] or None,
            content=arguments["content"] if arguments["content"] else None,
            encoding=arguments["encoding"] or None,
            url=arguments["url"] or None,
            expected_sha256=arguments["expected_sha256"] or None,
            user_id=user_id,
        )
    except Exception as exception:
        result = json.dumps({
            "error": f"{type(exception).__name__}: {exception}"
        })
    dependencies.log_tool(
        workspace_id,
        user_id,
        "workspace_files",
        logged,
        result,
        int((time.monotonic() - started) * 1000),
    )
    return result


def _manual_pollinate_result(scope: str) -> str:
    return json.dumps({
        "queued": False,
        "task_entry_id": None,
        "candidates": 0,
        "message": (
            f"Automatic Pollinate is disabled {scope}. An operator can run "
            "one workspace with scripts/run_pollinate_once.py."
        ),
    })


def _run_pollinate(
    dependencies: McpDependencies,
    arguments: dict[str, Any],
) -> str:
    started = time.monotonic()
    workspace_id = arguments["workspace_id"]
    user_id = arguments["user_id"]
    root_config = dependencies.root_project_config()
    if root_config.background_worker.get("pollinate_enabled") is not True:
        result = _manual_pollinate_result("globally")
    else:
        workspace = dependencies.get_workspace(workspace_id)
        workspace_config = dependencies.reload_workspace_config(workspace_id)
        if workspace_config.pollinate.get("enabled") is not True:
            result = _manual_pollinate_result(f"for workspace {workspace_id!r}")
        else:
            session_id = workspace.session_mgr.active_session_id(user_id) or ""
            ack = dependencies.run_pollinate(
                store=workspace.store,
                workspace_root=Path(workspace.store.store_path).parent,
                triggered_by=user_id,
                session_id=session_id or None,
            )
            result = json.dumps(ack)
    dependencies.log_tool(
        workspace_id,
        user_id,
        "run_pollinate",
        {},
        result,
        int((time.monotonic() - started) * 1000),
    )
    return result


def _session_start(
    dependencies: McpDependencies,
    arguments: dict[str, Any],
) -> str:
    workspace = dependencies.get_workspace(arguments["workspace_id"])
    greeting = workspace.session_mgr.start_session(arguments["user_id"], **(
        {} if arguments["conversation_id"] == "default" else {"conversation_id": arguments["conversation_id"]}))
    if greeting:
        return json.dumps({"greeting": greeting})
    return json.dumps({
        "greeting": None,
        "message": "Session started. No prior session history.",
    })


def _session_end(
    dependencies: McpDependencies,
    arguments: dict[str, Any],
) -> str:
    workspace = dependencies.get_workspace(arguments["workspace_id"])
    dispatched = workspace.session_mgr.end_session(arguments["user_id"], **(
        {} if arguments["conversation_id"] == "default" else {"conversation_id": arguments["conversation_id"]}))
    review = "dispatched_async" if dispatched else "not_dispatched"
    return json.dumps({"status": "closed", "review": review})


def _session_mark_idle(
    dependencies: McpDependencies,
    arguments: dict[str, Any],
) -> str:
    workspace = dependencies.get_workspace(arguments["workspace_id"])
    workspace.session_mgr.mark_idle(arguments["user_id"], **(
        {} if arguments["conversation_id"] == "default" else {"conversation_id": arguments["conversation_id"]}))
    return json.dumps({"status": "idle", "review": "dispatched_async"})


def _session_record_turn(
    dependencies: McpDependencies,
    arguments: dict[str, Any],
) -> str:
    workspace = dependencies.get_workspace(arguments["workspace_id"])
    tool_names = arguments["tool_names"]
    tool_calls = [
        {"name": name.strip()}
        for name in tool_names.split(",")
        if name.strip()
    ]
    if arguments['role'] not in ('user', 'assistant'):
        raise ValueError('role must be user or assistant')
    if arguments.get('event_id'):
        return json.dumps(workspace.session_mgr.record_host_turn(
            arguments['user_id'], arguments['role'], arguments['content'],
            event_id=arguments['event_id'], conversation_id=arguments['conversation_id'],
            tool_calls=tool_calls))
    conversation = {} if arguments.get('conversation_id', 'default') == 'default' else {
        'conversation_id': arguments['conversation_id']}
    if arguments["role"] == "user":
        prepared_updates = workspace.session_mgr.record_user_turn(
            arguments["user_id"],
            arguments["content"],
            **conversation,
        )
        if prepared_updates:
            return json.dumps({"recorded": True, "prepared_updates": prepared_updates})
    else:
        workspace.session_mgr.record_assistant_turn(
            arguments["user_id"],
            arguments["content"],
            tool_calls,
            **conversation,
        )
    return json.dumps({"recorded": True})


# These interface functions are the exact FastMCP wire contract. Their bodies
# are supplied by the standard or explicit adapter selected in the declaration
# table below.


def get_upload_link(workspace_id: str, user_id: str) -> str:
    """Return a short-lived browser upload URL scoped to this workspace and user.

    Use this when a user needs to upload a local file that is not already
    available as a public Google Docs, Google Sheets, or Google Drive URL.
    The browser sends bytes to Mycelium over HTTP; the chat only carries the
    link. After the user returns, call workspace_files(op='list') to identify
    the most recent upload instead of asking the user for the filename.
    """
    raise NotImplementedError


def get_download_link(workspace_id: str, user_id: str, filename: str) -> str:
    """Return a short-lived browser download URL scoped to one workspace file.

    Use this after resolving the target file with workspace_files(op='list').
    The browser receives bytes over HTTP; chat only carries the link.
    """
    raise NotImplementedError


def get_file_explorer_link(workspace_id: str, user_id: str) -> str:
    """Return a short-lived browser file explorer URL scoped to this workspace and user.

    Use this for routine workspace file management: upload, browse, download,
    rename, or delete. The browser handles the restricted action surface while
    chat carries only the URL.
    """
    raise NotImplementedError


def analyze_schema(workspace_id: str, user_id: str, file_path: str) -> str:
    """Ingest a data file and return its per-sheet schema summary.

    A confirmed exact-hash profile's sheet_header_rows controls the read and
    replaces a contradictory cached schema; otherwise physical row 1 remains
    the compatibility default.

    Returns `{file, sheets: [...]}`. For multi-sheet xlsx files EVERY sheet
    is included — do not summarize a single sheet as if it were the whole
    file. Call this first on any new data file."""
    raise NotImplementedError


def confirm_schema(
    workspace_id: str,
    user_id: str,
    file_path: str,
    column_role_overrides: str = "",
    sheet: str = "",
) -> str:
    """Confirm the schema for a data file as reviewed by the dataset owner.

    Marks the schema as confirmed (`confirmed=true`, `confirmed_by=user_id`).
    Optionally apply role overrides if the LLM-inferred roles need correction.

    column_role_overrides: JSON string mapping column name -> role
      (one of: "feature_id", "sample_value", "annotation"). Empty for
      no overrides (just confirm what was inferred).
    sheet: Sheet name to target for the role overrides. Required for
      multi-sheet xlsx files when overrides are non-empty; ignored otherwise.
      Single-sheet files (CSV, single-sheet xlsx) infer the sheet
      automatically.
    """
    raise NotImplementedError


def file_profile(
    workspace_id: str,
    user_id: str,
    op: str,
    file_path: str,
    profile_json: str = "",
    corrections_json: str = "",
) -> str:
    """Domain-neutral inspect→infer→validate→confirm→reuse lifecycle for
    ANY workspace file, not just CSV/XLSX — the broader reading-strategy
    layer that get_schema/analyze_schema don't cover.

    `op` selects the operation:
      op='get'        → loads the profile keyed to the file's CURRENT
                    content hash. Returns {status: 'uninspected'} if none
                    exists — including a file that changed since it was
                    last profiled.
      op='save_draft' → persists your inferred reading strategy
                    (profile_json, the full envelope) as a draft. Can never
                    self-confirm.
      op='confirm'    → applies user corrections (corrections_json, a
                    partial subset of the envelope's agent-owned fields;
                    may be empty to confirm as inferred) and records
                    confirmation provenance under the calling user_id. Only
                    call after the owner has reviewed and, ideally, a real
                    task has validated the reading strategy.
      op='candidates' → confirmed profiles from other similarly-typed
                    files, as SUGGESTIONS ONLY — never treat a candidate as
                    confirmed for the file actually being inspected.

    Spreadsheet read_guidance may include a bounded sheet_header_rows mapping
    from sheet name to one-based physical row. It becomes effective only after
    exact-hash confirmation. CSV files use the literal sheet key ``default``;
    a confirmed single-entry CSV map is canonicalized to that key.

    Error messages are written to be surfaced to the user verbatim.
    """
    raise NotImplementedError


def run_pca(
    workspace_id: str,
    user_id: str,
    file_path: str,
    n_components: int = 2,
    sheet: str = "",
) -> str:
    """PCA analysis. Shows how samples group by condition.

    For multi-sheet xlsx, set `sheet` to one of the sheet names from
    get_schema — PCA cannot pick automatically when multiple sheets are
    valid PCA inputs."""
    raise NotImplementedError


def run_differential(
    workspace_id: str,
    user_id: str,
    file_path: str,
    condition_a: str,
    condition_b: str,
    sheet: str = "",
) -> str:
    """Differential abundance between two conditions. Returns top 50 by p-value.

    For multi-sheet xlsx the sheet is auto-picked when exactly one sheet's
    conditions contain both names; pass `sheet=` if auto-resolution is
    ambiguous."""
    raise NotImplementedError


def run_correlation(
    workspace_id: str,
    user_id: str,
    file_a: str,
    file_b: str,
    sample_links_file: str,
    col_a: str = "prot_redox_id",
    col_b: str = "lipidomics_id",
    sheet_a: str = "",
    sheet_b: str = "",
) -> str:
    """Run cross-omics correlation using an explicit sample-linkage file.

    The two data files and linkage file are resolved inside the selected
    workspace. Set sheet_a or sheet_b for multi-sheet inputs.
    """
    raise NotImplementedError


def run_temporal_clustering(
    workspace_id: str,
    user_id: str,
    file_path: str,
    condition: str,
    n_clusters: int = 3,
    sheet: str = "",
) -> str:
    """Cluster features by temporal profile within a condition.

    For multi-sheet xlsx the sheet is auto-picked when exactly one sheet has
    this condition and non-empty timepoints; pass `sheet=` if ambiguous."""
    raise NotImplementedError


def store_write(
    workspace_id: str,
    user_id: str,
    entry_type: str,
    content: str,
    source_user: str = "",
    derived_from: str = "",
    metadata_json: str = "{}",
) -> str:
    """Write a typed entry to the shared project knowledge store.
    entry_type: dataset, observation, interpretation, hypothesis, finding,
    open_question, recommendation, task, relationship. Executable background_task
    records are owned by the scheduler; retain deferred requests as recorded
    turns or open_question entries instead.

    source_user: who created this entry. Defaults to user_id.
    Only set to 'system' for automated background findings not initiated by a user.

    derived_from: comma-separated entry IDs that this entry was derived from.
    IMPORTANT: Always set this when the new entry builds on prior analyses or
    findings. This creates the provenance graph — e.g. an enrichment finding
    should reference the differential analysis entry it was derived from."""
    raise NotImplementedError


def discover(workspace_id: str, user_id: str, task: str) -> str:
    """Find bounded relevant thread routes and source previews for the original task."""
    raise NotImplementedError


def read_entries(workspace_id: str, user_id: str, context_ids: list[str]) -> str:
    """Read bounded authoritative context by known source IDs, with explicit budget outcomes.

    A hypothesis or question its author reworded carries `revised`, its current
    wording, beside the original content.
    """
    raise NotImplementedError


def get_network_context(workspace_id: str, user_id: str, task: str) -> str:
    """Select a bounded supplementary packet from own and peer knowledge for the original task."""
    raise NotImplementedError


def store_read(
    workspace_id: str,
    user_id: str,
    user: str = "",
    entry_type: str = "",
    since: str = "",
    related_to: str = "",
    limit: int = 100,
) -> str:
    """Read a bounded newest-first visible slice with optional filters."""
    raise NotImplementedError


def store_summary(workspace_id: str, user_id: str) -> str:
    """Summarize entries visible to the current user."""
    raise NotImplementedError


def search_findings(
    workspace_id: str,
    user_id: str,
    contains: str = "",
    entry_type: str = "finding",
    source_user: str = "",
    since: str = "",
    limit: int = 50,
) -> str:
    """Discover candidate entries through structured filters without ranking.

    Returned TLDRs are routing clues. The client selects relevant candidates
    and resolves them through get_context before relying on their content.
    A hypothesis or question its author reworded carries `revised`, its
    current wording, which supersedes its TLDR. A row carries
    ``qualified: true`` when later evidence challenges or refines its record;
    open it before relying on it.
    """
    raise NotImplementedError


def get_finding(workspace_id: str, user_id: str, entry_id: str) -> str:
    """Return one full finding in the legacy compatibility shape.

    For candidates from search_findings, resolve ``ctx:<entry_id>`` through
    get_context so current visibility, staleness, and provenance remain linked.
    When later evidence challenges or refines the record, ``qualified_by``
    lists up to three of the newest such links, each with its source ctx key,
    and ``more`` says whether there are others; check them before presenting
    the record as current.
    """
    raise NotImplementedError


def get_project_memory(
    workspace_id: str,
    user_id: str,
    limit: int = 200,
) -> str:
    """Return current routing records plus a bounded latest Pollinate thread frontier.

    A row carries ``qualified: true`` when later evidence challenges or refines
    its record; open it with get_context before relying on it.
    """
    raise NotImplementedError


def get_scientific_model(
    workspace_id: str,
    user_id: str,
    format: str = "json",
    topic: str = "",
) -> str:
    """Return the viewer-scoped scientific model as JSON or Markdown.

    Pass ``topic`` (a concept, question or thread entry ID or ``ctx:`` key) for
    that topic's direct connections. Resolve listed ``ctx:`` keys with
    get_context to read original evidence. Read-only; no LLM call.
    """
    raise NotImplementedError


def get_context(
    workspace_id: str,
    user_id: str,
    context_id: str,
    include_provenance: bool = False,
) -> str:
    """Resolve a Project Memory key to visible entry context.

    Accepts ``ctx:<entry_id>`` or the raw entry ID and returns the current full
    entry plus bounded one-hop parent and child provenance. This read-only tool
    does not retrieve notebook contents; call ``get_context_evidence``
    when ``available_details`` advertises ``investigation_notebook``.
    When later evidence challenges or refines the record, ``qualified_by``
    lists up to three of the newest such links, each with its source ctx key,
    and ``more`` says whether there are others; check them before presenting
    the record as current.
    """
    raise NotImplementedError


def get_context_evidence(
    workspace_id: str,
    user_id: str,
    context_id: str,
    cells: str = "",
) -> str:
    """Read stored notebook evidence authorized by a visible context entry.

    The default returns a bounded table of contents. Pass unique zero-based
    indices for selected stored cells, or ``all`` to explicitly audit the full
    notebook. The authoritative path comes only from visible entry metadata.
    """
    raise NotImplementedError


def workspace_files(
    workspace_id: str,
    user_id: str,
    op: str,
    filename: str = "",
    new_filename: str = "",
    content: str = "",
    encoding: str = "",
    url: str = "",
    expected_sha256: str = "",
) -> str:
    """All data-file operations on the workspace's data dir.

    `op` selects the operation. Required extra args vary:
      op='list'   → no other args. Returns every data file or uploaded artifact
                    with kind (including image for TIFF/OME-TIFF), byte size,
                    SHA-256 hash, and a flag for whether tabular files have a
                    generated schema.
      op='write'  → filename (bare name), content (string body), encoding
                    ('utf8'). Use only for exact small text, not chat
                    attachments or binary files.
      op='fetch_url' → filename, url, optional expected_sha256. Fetches a
                    public Google Docs, Google Sheets, or Google Drive HTTPS
                    URL server-side, validates type/size/hash (including TIFF
                    container structure), and writes the resulting exact bytes.
      op='rename' → filename, new_filename. Refuses missing sources, unsafe
                    names, and destination overwrite.
      op='delete' → filename. Raises if the file does not exist.

    Error messages are written to be surfaced to the user verbatim.
    """
    raise NotImplementedError


def inspect_image(
    workspace_id: str,
    user_id: str,
    file_path: str,
    op: Annotated[
        Literal["metadata", "plane_summary", "thumbnail", "vision"],
        Field(description="Bounded image operation to perform."),
    ] = "metadata",
    series_index: Annotated[
        int,
        Field(ge=0, description="Zero-based TIFF series index."),
    ] = 0,
    plane_index: Annotated[
        int,
        Field(ge=0, description="Zero-based flattened page index within the series."),
    ] = 0,
    thumbnail_size: Annotated[
        int,
        Field(
            ge=1,
            le=MAX_THUMBNAIL_SIZE,
            description="Maximum thumbnail width and height in pixels.",
        ),
    ] = MAX_THUMBNAIL_SIZE,
    image_size: Annotated[
        int,
        Field(
            ge=1,
            le=MAX_VISION_IMAGE_SIZE,
            description="Maximum width and height in pixels for op='vision', "
            "bounded to Claude's effective vision resolution.",
        ),
    ] = MAX_VISION_IMAGE_SIZE,
) -> str | list[TextContent | ImageContent]:
    """Inspect bounded TIFF/OME-TIFF/PNG/JPEG metadata or one selected pixel
    plane. op='vision' returns the real image pixels (downscaled only if
    larger than image_size) as an image content block so the model can look
    at it directly, alongside the same metadata text every other op returns.
    """
    raise NotImplementedError


def inspect_document(
    workspace_id: str,
    user_id: str,
    file_path: str,
    op: Annotated[
        Literal["metadata", "text"],
        Field(description="Bounded document operation to perform."),
    ] = "metadata",
    page_start: Annotated[
        int,
        Field(ge=1, description="1-based PDF page to start the text selection from."),
    ] = 1,
    page_end: Annotated[
        int,
        Field(ge=0, description="1-based PDF page to end at; 0 auto-selects a bounded range."),
    ] = 0,
    element_start: Annotated[
        int,
        Field(ge=0, description="0-based DOCX body-order element to start the text selection from."),
    ] = 0,
    element_end: Annotated[
        int,
        Field(ge=0, description="0-based DOCX body-order element to end at; 0 auto-selects a bounded range."),
    ] = 0,
) -> str:
    """Inspect bounded PDF/DOCX metadata or one selected page/element text range."""
    raise NotImplementedError


def tag_entry(
    workspace_id: str,
    user_id: str,
    tag: str,
    content: str = "",
    entry_id: str = "",
    context: str = "",
    derived_from: str = "",
) -> str:
    """Tag content into the knowledge store using hashtag commands.

    Tags: #idea (scientific claim worth testing), #question (open problem),
    #result (key finding), #note (observation/context), #share
    (recommendation for the team).

    Two modes:
    - New entry: provide tag + content (+ optional context)
    - Tag existing: provide tag + entry_id (adds tag to existing entry)

    derived_from: comma-separated entry IDs this entry was derived from.
    IMPORTANT: Always set this when the entry builds on prior analyses or
    findings, to maintain the provenance graph."""
    raise NotImplementedError


def review_entry(
    workspace_id: str,
    user_id: str,
    entry_id: str,
    note: str = "",
) -> str:
    """Acknowledge a system-generated entry as reviewed (ADR-008).

    System-synthesized artifacts (run_python file outputs, implicit-source
    investigation findings) are stamped `metadata.pending_review=True` so
    the user is aware before downstream agents consume them. This tool
    clears that flag and stamps `reviewed_by` + `reviewed_at`, optionally
    a short `note`.

    No-op on entries that are not pending review. Rejection uses the
    existing `flag_stale` path, not this tool. Call when the user says
    'I've reviewed X', 'cleared X', 'accept X', or similar."""
    raise NotImplementedError


def run_pollinate(workspace_id: str, user_id: str) -> str:
    """Explicit user trigger to run pollinate over the workspace ("push my
    ideas to the network"). Issue #9 Mode 1.

    When automatic Pollinate is enabled, scans the knowledge store for
    hypothesis/finding/open_question/
    interpretation/observation entries newer than the completed Pollinate
    cursor and enqueues a single background_task entry to process them.
    Returns immediately with a queued ack. When automatic Pollinate is disabled,
    returns the operator command instead and does not queue. Results from enabled
    mode appear after the worker drains the task; latency depends on model load.

    Call this when the user types or asks to "run pollinate"."""
    raise NotImplementedError


def literature_search(
    workspace_id: str,
    user_id: str,
    question: Annotated[
        str,
        Field(
            min_length=1,
            max_length=MAX_QUERY_CHARACTERS,
            description=(
                "Concise PubMed search expression, not the user's complete "
                "prose question. Use a few distinctive biological terms, "
                "group synonyms in parentheses with OR, and combine concept "
                "groups with AND."
            ),
        ),
    ],
    max_results: Annotated[
        int,
        Field(
            ge=1,
            le=MAX_RESULTS,
            description="Maximum PubMed records to return.",
        ),
    ] = 5,
) -> str:
    """Search PubMed directly for bounded, attributable literature records.

    Use this for requests about papers, publications, or prior literature even
    when the user does not name PubMed or this tool. It is not unrestricted web
    search. Translate the request into a concise PubMed expression rather than
    passing complete prose. Parenthesize synonyms joined with OR before joining
    concept groups with AND. Preserve returned PMID/DOI identifiers and canonical
    URLs, and report no-results or provider-error statuses without inventing
    citations.
    """
    raise NotImplementedError


def run_investigation(workspace_id: str, user_id: str, question: str) -> str:
    """Run an agentic multi-step investigation in the foreground and return
    the finding inline.

    Use this for workspace-specific scientific analysis, pathway, non-literature
    provider, raw-file, custom-computation, or multi-step questions. A request
    only for papers or citations goes directly to literature_search instead.
    The investigator receives the specialist capability packs enabled for this
    workspace.

    Execution runs in a worker thread and may take several minutes. Returns
    the finding entry_id, content, notebook_path, tool_chain, runtime_seconds,
    and outcome. Adaptive reports distinguish complete, partial, and blocked
    work; inspect remaining_work before treating a report as finished.
    The workspace store retains requester attribution and source provenance,
    with an audit notebook at store/<ws>/notebooks/<task_id>.ipynb.

    Lifecycle, file management, and knowledge retrieval remain direct public
    tools and should not be routed through this agent."""
    raise NotImplementedError


def session_start(workspace_id: str, user_id: str, conversation_id: str = 'default') -> str:
    """Open the session log and return already-prepared recipient updates.

    Selection is deterministic and never executes queued work or calls an LLM.
    """
    raise NotImplementedError


def session_end(workspace_id: str, user_id: str, conversation_id: str = 'default') -> str:
    """End the current session. Call this when the user is fully done with
    this conversation thread. The server writes a session_end event and
    dispatches intent review (Statements, resolutions, implicit intents)
    asynchronously — results land in the knowledge store when the worker
    finishes. This call returns immediately."""
    raise NotImplementedError


def session_mark_idle(workspace_id: str, user_id: str, conversation_id: str = 'default') -> str:
    """Signal that the user is stepping away without closing the thread.
    Call this when the user says they will be back later, are taking a
    break, etc. The session stays open (next user turn resumes seamlessly);
    the server dispatches intent review asynchronously so background work
    can run while the user is away."""
    raise NotImplementedError


def session_record_turn(
    workspace_id: str,
    user_id: str,
    role: str,
    content: str,
    tool_names: str = "",
    conversation_id: str = 'default',
    event_id: str = '',

) -> str:
    """Record a conversation turn for session tracking. Call after each
    exchange so the system can build an accurate session summary.
    role: 'user' or 'assistant'. tool_names: comma-separated tool names
    used in this turn (if any). A user turn recorded without an event_id
    may return prepared_updates when it starts a sitting: the first such
    turn of a session not opened with session_start, or one six hours or
    more after the session's last pull or its previous user turn recorded
    without an event_id. prepared_updates are the
    updates prepared for this user, the same text session_start returns as
    its greeting. Present them to the user."""
    raise NotImplementedError


PUBLIC_CAPABILITY_DECLARATIONS = (
    CapabilityDeclaration(get_upload_link, exceptional_adapter=_get_upload_link),
    CapabilityDeclaration(get_download_link, exceptional_adapter=_get_download_link),
    CapabilityDeclaration(
        get_file_explorer_link,
        exceptional_adapter=_get_file_explorer_link,
    ),
    CapabilityDeclaration(
        analyze_schema,
        capacity_class=LONG_RUNNING,
        executor_arguments=_resolve_file_path,
        log_arguments=_executor_log_arguments,
        workspace_executor=_analyze_schema_with_resolved_path,
    ),
    CapabilityDeclaration(
        confirm_schema,
        capacity_class=LONG_RUNNING,
        executor_arguments=_inject_user_id,
        log_arguments=_confirm_schema_log_arguments,
    ),
    CapabilityDeclaration(
        file_profile,
        capacity_class=CPU_HEAVY,
        exceptional_adapter=_file_profile,
    ),
    CapabilityDeclaration(
        run_pca,
        capacity_class=CPU_HEAVY,
        executor_arguments=_resolve_file_path,
        log_arguments=_executor_log_arguments,
        capture_name="analyze_pca",
        workspace_executor=_run_pca_with_resolved_path,
        default_differences=frozenset({"sheet"}),
    ),
    CapabilityDeclaration(
        run_differential,
        capacity_class=CPU_HEAVY,
        executor_arguments=_resolve_file_path,
        log_arguments=_executor_log_arguments,
        capture_name="analyze_differential",
        workspace_executor=_run_differential_with_resolved_path,
        default_differences=frozenset({"sheet"}),
    ),
    CapabilityDeclaration(
        run_correlation,
        capacity_class=CPU_HEAVY,
        capture_name="analyze_correlation",
        default_differences=frozenset({"sheet_a", "sheet_b"}),
    ),
    CapabilityDeclaration(
        run_temporal_clustering,
        capacity_class=CPU_HEAVY,
        executor_arguments=_resolve_file_path,
        log_arguments=_executor_log_arguments,
        capture_name="analyze_temporal",
        workspace_executor=_run_temporal_with_resolved_path,
        default_differences=frozenset({"sheet"}),
    ),
    CapabilityDeclaration(
        store_write,
        exceptional_adapter=_store_write,
        default_differences=frozenset({"source_user"}),
        requiredness_differences=frozenset({"source_user"}),
    ),
    CapabilityDeclaration(discover, executor_arguments=_inject_user_id),
    CapabilityDeclaration(read_entries, executor_arguments=_inject_user_id),
    CapabilityDeclaration(get_network_context, executor_arguments=_inject_user_id, capacity_class=AGENTIC),
    CapabilityDeclaration(store_read, executor_arguments=_inject_user_id),
    CapabilityDeclaration(
        store_summary,
        executor_arguments=_inject_user_id,
        log_arguments=_empty_log_arguments,
    ),
    CapabilityDeclaration(search_findings, executor_arguments=_inject_user_id),
    CapabilityDeclaration(get_finding, executor_arguments=_inject_user_id),
    CapabilityDeclaration(
        get_project_memory,
        executor_arguments=_inject_user_id,
    ),
    CapabilityDeclaration(
        get_scientific_model,
        executor_arguments=_inject_user_id,
    ),
    CapabilityDeclaration(get_context, executor_arguments=_inject_user_id),
    CapabilityDeclaration(
        get_context_evidence,
        executor_arguments=_inject_user_id,
    ),
    CapabilityDeclaration(
        workspace_files,
        capacity_class=LONG_RUNNING,
        exceptional_adapter=_workspace_files,
        default_differences=frozenset({
            "filename",
            "new_filename",
            "content",
            "encoding",
            "url",
            "expected_sha256",
        }),
    ),
    CapabilityDeclaration(
        inspect_image,
        capacity_class=CPU_HEAVY,
    ),
    CapabilityDeclaration(
        inspect_document,
        capacity_class=CPU_HEAVY,
    ),
    CapabilityDeclaration(
        tag_entry,
        executor_arguments=_inject_user_id,
        log_arguments=_tag_entry_log_arguments,
    ),
    CapabilityDeclaration(review_entry, executor_arguments=_inject_user_id),
    CapabilityDeclaration(run_pollinate, exceptional_adapter=_run_pollinate),
    CapabilityDeclaration(
        literature_search,
        capacity_class=LONG_RUNNING,
    ),
    CapabilityDeclaration(
        run_investigation,
        capacity_class=AGENTIC,
        executor_arguments=_inject_user_id,
    ),
    CapabilityDeclaration(session_start, exceptional_adapter=_session_start),
    CapabilityDeclaration(session_end, exceptional_adapter=_session_end),
    CapabilityDeclaration(
        session_mark_idle,
        exceptional_adapter=_session_mark_idle,
    ),
    CapabilityDeclaration(
        session_record_turn,
        exceptional_adapter=_session_record_turn,
    ),
)


def build_public_capability_registry(
    dependencies: McpDependencies,
    declarations: tuple[CapabilityDeclaration, ...] = PUBLIC_CAPABILITY_DECLARATIONS,
) -> PublicCapabilityRegistry:
    """Validate and bind the complete public capability declaration set."""
    return PublicCapabilityRegistry(declarations, dependencies)


def register_public_capabilities(mcp, runtime, registry: PublicCapabilityRegistry) -> None:
    """Register every bound capability through its declared runtime lane."""
    for binding in registry.bindings:
        async_handler = runtime.wrap(
            binding.name,
            binding.handler,
            capacity_class=binding.capacity_class,
        )
        mcp.tool(name=binding.name)(async_handler)
