"""Run provider-owned MCP tool bundles behind composite OPAL skill tools.

The pilot adapter reads a reviewed ``SKILL.md``, discovers the tools exposed by
the bundle's stdio MCP server, and gives both to OPAL's existing ``agent_loop``.
The provider process remains separate from OPAL and receives its credentials
through its own environment or local development configuration.

``run_biocyc_query``, ``run_genome_scale_modeling`` and ``run_afm_pfm`` are the
public entry points. Bundles live only under the repository's ``bundles/``
directory and are described by ``bundle.yaml``; an external bundle such as
``afm_pfm`` is installed there but git-ignored, so its absence is reported as a
missing bundle at call time. Workspace context is passed only through
environment names explicitly declared by each manifest.
"""

from __future__ import annotations

import asyncio
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import anyio
import yaml
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from opal.core_utils import agent_loop


_REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
_BUNDLES_ROOT = _REPOSITORY_ROOT / "bundles"
_DEFAULT_BIOCYC_MODEL = "us.anthropic.claude-haiku-4-5-20251001-v1:0"
_DEFAULT_GENOME_SCALE_MODEL = _DEFAULT_BIOCYC_MODEL
_DEFAULT_AFM_PFM_MODEL = _DEFAULT_BIOCYC_MODEL
_HAIKU_MAX_OUTPUT_TOKENS = 64_000


def _configured_model(env_name: str, default: str) -> str:
    model = os.getenv(env_name, default).strip()
    if not model:
        raise ValueError(f"{env_name} must name a model when it is set")
    return model


_BIOCYC_MODEL = _configured_model(
    "OPAL_BIOCYC_MODEL",
    _DEFAULT_BIOCYC_MODEL,
)
_GENOME_SCALE_MODEL = _configured_model(
    "OPAL_GENOME_SCALE_MODEL",
    _DEFAULT_GENOME_SCALE_MODEL,
)
_AFM_PFM_MODEL = _configured_model(
    "OPAL_AFM_PFM_MODEL",
    _DEFAULT_AFM_PFM_MODEL,
)


@dataclass(frozen=True)
class SkillDocument:
    """A skill's LLM-facing identity and complete instruction body."""

    name: str
    description: str
    system_prompt: str


@dataclass(frozen=True)
class StdioSkillBundle:
    """Everything required to run one skill against a stdio MCP server."""

    root: Path
    python: Path
    module: str
    skill: SkillDocument
    allowed_tools: tuple[str, ...]
    secret_environment: tuple[str, ...]
    context_environment: tuple[str, ...]


def load_skill_document(path: Path) -> SkillDocument:
    """Load required name/description frontmatter and the full skill body."""
    text = path.read_text()
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        raise ValueError(f"{path}: SKILL.md must start with YAML frontmatter")

    closing_index = _find_frontmatter_end(lines, path)
    frontmatter = yaml.safe_load("\n".join(lines[1:closing_index])) or {}
    name = str(frontmatter.get("name") or "").strip()
    description = str(frontmatter.get("description") or "").strip()
    system_prompt = "\n".join(lines[closing_index + 1:]).strip()
    if not name or not description or not system_prompt:
        raise ValueError(
            f"{path}: SKILL.md requires name, description, and a non-empty body"
        )
    return SkillDocument(
        name=name,
        description=description,
        system_prompt=system_prompt,
    )


def _find_frontmatter_end(lines: list[str], path: Path) -> int:
    for index, line in enumerate(lines[1:], start=1):
        if line.strip() == "---":
            return index
    raise ValueError(f"{path}: SKILL.md frontmatter has no closing delimiter")


def resolve_biocyc_bundle() -> StdioSkillBundle:
    """Resolve the repository-local TTYM bundle and its reviewed runtime contract."""
    return load_stdio_skill_bundle("ttym")


def resolve_genome_scale_modeling_bundle() -> StdioSkillBundle:
    """Resolve the isolated COBRApy and MICOM provider bundle."""
    return load_stdio_skill_bundle("genome_scale_modeling")


def resolve_afm_pfm_bundle() -> StdioSkillBundle:
    """Resolve the external ATHENA PFM tool bundle installed under bundles/."""
    return load_stdio_skill_bundle("afm_pfm")


def load_stdio_skill_bundle(bundle_id: str) -> StdioSkillBundle:
    """Load one self-contained Python MCP bundle from ``bundles/<bundle-id>``."""
    root = (_BUNDLES_ROOT / bundle_id).resolve()
    _require_contained_bundle(root, bundle_id)
    manifest_path = root / "bundle.yaml"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Bundle manifest not found at {manifest_path}.")

    manifest = yaml.safe_load(manifest_path.read_text()) or {}
    _validate_manifest_identity(manifest, bundle_id, manifest_path)
    runtime = manifest.get("runtime") or {}
    if runtime.get("kind") != "python-mcp-stdio":
        raise ValueError(
            f"{manifest_path}: runtime.kind must be 'python-mcp-stdio'"
        )

    skill_path = _contained_bundle_path(root, runtime.get("skill"), "runtime.skill")
    module = str(runtime.get("module") or "").strip()
    allowed_tools = tuple(runtime.get("allowed_tools") or ())
    valid_tool_names = allowed_tools and all(
        isinstance(name, str) for name in allowed_tools
    )
    if not module or not valid_tool_names:
        raise ValueError(
            f"{manifest_path}: runtime requires module and string allowed_tools"
        )
    secret_environment = _manifest_secret_environment(manifest, manifest_path)
    context_environment = _manifest_context_environment(runtime, manifest_path)

    return StdioSkillBundle(
        root=root,
        python=_bundle_python(root),
        module=module,
        skill=load_skill_document(skill_path),
        allowed_tools=allowed_tools,
        secret_environment=secret_environment,
        context_environment=context_environment,
    )


def _manifest_context_environment(runtime: dict, path: Path) -> tuple[str, ...]:
    raw_environment = runtime.get("context_environment") or []
    if not isinstance(raw_environment, list):
        raise ValueError(f"{path}: runtime.context_environment must be a list")
    return _validated_environment_names(
        raw_environment,
        path,
        "runtime.context_environment",
    )


def _manifest_secret_environment(manifest: dict, path: Path) -> tuple[str, ...]:
    secrets = manifest.get("secrets") or {}
    if not isinstance(secrets, dict):
        raise ValueError(f"{path}: secrets must be a mapping")
    raw_environment = secrets.get("environment") or []
    if not isinstance(raw_environment, list):
        raise ValueError(f"{path}: secrets.environment must be a list")
    return _validated_environment_names(
        raw_environment,
        path,
        "secrets.environment",
    )


def _validated_environment_names(
    raw_environment: list,
    path: Path,
    field_name: str,
) -> tuple[str, ...]:
    environment = tuple(raw_environment)
    valid_names = all(
        isinstance(name, str) and name.strip() == name and name
        for name in environment
    )
    if not valid_names:
        raise ValueError(f"{path}: {field_name} must contain variable names")
    if len(environment) != len(set(environment)):
        raise ValueError(f"{path}: {field_name} contains duplicates")
    return environment


def _bundle_python(root: Path) -> Path:
    python = root / ".venv" / "bin" / "python"
    if not python.is_file():
        raise FileNotFoundError(
            f"Bundle environment not found at {python}. Run "
            "'venv/bin/python bundles/install.py' before starting OPAL."
        )
    return python


def _require_contained_bundle(root: Path, bundle_id: str) -> None:
    invalid_id = (
        not bundle_id
        or bundle_id in {".", ".."}
        or "/" in bundle_id
        or "\\" in bundle_id
    )
    if invalid_id:
        raise ValueError(f"Invalid bundle id: {bundle_id!r}")
    try:
        root.relative_to(_BUNDLES_ROOT.resolve())
    except ValueError:
        raise ValueError(f"Bundle {bundle_id!r} resolves outside {_BUNDLES_ROOT}")
    if not root.is_dir():
        raise FileNotFoundError(f"Bundle not found at {root}.")


def _validate_manifest_identity(manifest: dict, bundle_id: str, path: Path) -> None:
    if manifest.get("schema_version") != 1:
        raise ValueError(f"{path}: schema_version must be 1")
    if manifest.get("id") != bundle_id:
        raise ValueError(f"{path}: id must match directory name {bundle_id!r}")


def _contained_bundle_path(root: Path, raw_path: Any, field_name: str) -> Path:
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ValueError(f"{root / 'bundle.yaml'}: {field_name} is required")
    path = (root / raw_path).resolve()
    try:
        path.relative_to(root)
    except ValueError:
        raise ValueError(f"{root / 'bundle.yaml'}: {field_name} escapes the bundle")
    if not path.is_file():
        raise FileNotFoundError(f"{field_name} file not found at {path}")
    return path


def run_biocyc_query(
    question: str,
    *,
    tool_log_path: str | Path | None = None,
) -> str:
    """Answer one biological question through the provider's BioCyc skill."""
    if not question.strip():
        raise ValueError("question is required")
    bundle = resolve_biocyc_bundle()
    return asyncio.run(
        _run_stdio_skill(
            bundle,
            question,
            tool_log_path,
            provider_model=_BIOCYC_MODEL,
        )
    )


def run_genome_scale_modeling(
    question: str,
    *,
    data_dir: str | Path,
    tool_log_path: str | Path | None = None,
) -> str:
    """Run one solver-backed modeling request against a workspace model catalog."""
    if not question.strip():
        raise ValueError("question is required")
    workspace_data_dir = Path(data_dir).resolve()
    if not workspace_data_dir.is_dir():
        raise FileNotFoundError(
            f"Workspace data directory not found at {workspace_data_dir}."
        )
    bundle = resolve_genome_scale_modeling_bundle()
    return asyncio.run(
        _run_stdio_skill(
            bundle,
            question,
            tool_log_path,
            provider_model=_GENOME_SCALE_MODEL,
            context_environment={
                "OPAL_WORKSPACE_DATA_DIR": str(workspace_data_dir),
                "PYTHONHASHSEED": "0",
            },
        )
    )


def run_afm_pfm(
    question: str,
    *,
    data_dir: str | Path,
    tool_log_path: str | Path | None = None,
) -> str:
    """Answer one PFM image request with the ATHENA campaign's own tools."""
    if not question.strip():
        raise ValueError("question is required")
    workspace_data_dir = Path(data_dir).resolve()
    if not workspace_data_dir.is_dir():
        raise FileNotFoundError(
            f"Workspace data directory not found at {workspace_data_dir}."
        )
    bundle = resolve_afm_pfm_bundle()
    return asyncio.run(
        _run_stdio_skill(
            bundle,
            question,
            tool_log_path,
            provider_model=_AFM_PFM_MODEL,
            context_environment={
                "OPAL_WORKSPACE_DATA_DIR": str(workspace_data_dir),
            },
        )
    )


async def _run_stdio_skill(
    bundle: StdioSkillBundle,
    question: str,
    tool_log_path: str | Path | None,
    *,
    provider_model: str,
    context_environment: dict[str, str] | None = None,
) -> str:
    environment = _provider_environment(bundle, context_environment or {})
    server = StdioServerParameters(
        command=str(bundle.python),
        args=["-m", bundle.module],
        env=environment,
        cwd=bundle.root,
    )
    async with stdio_client(server) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            listed_tools = await session.list_tools()
            _validate_discovered_tools(bundle, listed_tools.tools)
            tool_definitions = [
                _openai_tool_definition(tool) for tool in listed_tools.tools
            ]

            def execute_tool(name: str, arguments: dict) -> str:
                result = anyio.from_thread.run(session.call_tool, name, arguments)
                return _serialize_tool_result(name, result)

            return await anyio.to_thread.run_sync(
                _skill_agent_call(
                    bundle=bundle,
                    question=question,
                    tool_definitions=tool_definitions,
                    execute_tool=execute_tool,
                    tool_log_path=tool_log_path,
                    provider_model=provider_model,
                )
            )


def _declared_provider_environment(bundle: StdioSkillBundle) -> dict[str, str]:
    """Pass only manifest-declared variables into the isolated provider process."""
    return {
        name: value
        for name in bundle.secret_environment
        if (value := os.getenv(name)) is not None
    }


def _provider_environment(
    bundle: StdioSkillBundle,
    context_environment: dict[str, str],
) -> dict[str, str]:
    """Build the child environment from reviewed secrets and trusted context."""
    unexpected = set(context_environment) - set(bundle.context_environment)
    if unexpected:
        raise ValueError(
            f"Bundle {bundle.skill.name!r} did not declare context environment "
            f"names {sorted(unexpected)}"
        )
    missing = set(bundle.context_environment) - set(context_environment)
    if missing:
        raise ValueError(
            f"Bundle {bundle.skill.name!r} requires context environment "
            f"names {sorted(missing)}"
        )
    environment = _declared_provider_environment(bundle)
    environment.update(context_environment)
    return environment


def _validate_discovered_tools(bundle: StdioSkillBundle, tools: list[Any]) -> None:
    discovered = {tool.name for tool in tools}
    allowed = set(bundle.allowed_tools)
    if discovered != allowed:
        raise RuntimeError(
            f"Bundle {bundle.skill.name!r} exposed tools {sorted(discovered)}; "
            f"bundle.yaml allows {sorted(allowed)}"
        )


def _skill_agent_call(
    *,
    bundle: StdioSkillBundle,
    question: str,
    tool_definitions: list[dict],
    execute_tool: Callable[[str, dict], str],
    tool_log_path: str | Path | None,
    provider_model: str,
) -> Callable[[], str]:
    def run() -> str:
        messages = [{"role": "user", "content": question}]
        return agent_loop(
            system_prompt=bundle.skill.system_prompt,
            messages=messages,
            tools=tool_definitions,
            tool_executor=execute_tool,
            max_iterations=8,
            verbose=False,
            reasoning_effort="medium",
            max_output_tokens=_HAIKU_MAX_OUTPUT_TOKENS,
            tool_log_path=tool_log_path,
            model=provider_model,
        )

    return run


def _openai_tool_definition(tool: Any) -> dict:
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description or "",
            "parameters": tool.inputSchema,
        },
    }


def _serialize_tool_result(tool_name: str, result: Any) -> str:
    structured = getattr(result, "structuredContent", None)
    if structured is not None:
        payload = structured
    else:
        text_blocks = [
            block.text
            for block in result.content
            if getattr(block, "type", None) == "text"
        ]
        payload = "\n".join(text_blocks)

    if getattr(result, "isError", False):
        return json.dumps({"error": payload or f"{tool_name} failed"})
    if isinstance(payload, str):
        return payload
    return json.dumps(payload)
