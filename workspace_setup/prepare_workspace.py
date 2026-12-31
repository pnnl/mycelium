#!/usr/bin/env python3
"""Turn a reviewed workspace definition into a staged, verifiable OPAL workspace.

A `workspace_definition.yaml` is deployment input: the human-reviewed result of
reading a study protocol. This script is the deterministic half that consumes
it — no LLM, no inference. It validates the definition, refuses unsafe archive
members, creates the standard four-directory layout, generates `project.yaml`
(OPAL's runtime configuration), stages approved inputs under `data/<workspace>/`,
renders one instruction file per user, and records a manifest of every input.

An explicit --publish-objectives also imports the reviewed objective list into
the workspace store. Existing sessions are preserved. Any generated file that would change content is
refused rather than overwritten unless `--force` is passed. Running twice on an
unchanged definition changes nothing.

Readiness evidence (the manifest, and later the probe results and deployment
notes) is written under `store/<workspace>/readiness/`, never back into the
reviewed definition.

Entry points:
    load_definition(path)                   -> WorkspaceDefinition
    prepare_workspace(definition, ...)      -> PreparationResult
    python workspace_setup/prepare_workspace.py <definition.yaml> [--dry-run] [--force]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import stat
import sys
import tarfile
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "workspace_setup"))

from opal.project_config import ProjectConfig, normalize_objectives
from opal.workspace import validate_workspace_id              # noqa: E402
from opal.capability_registry import (                          # noqa: E402
    DEFAULT_SPECIALIST_PACKS,
    SPECIALIST_PACKS,
)
from opal.core_utils import _tool_result_is_error             # noqa: E402
from opal.knowledge.mycelium_model import ModelError, validate_seed      # noqa: E402
from opal.llm_credentials import (                              # noqa: E402
    WorkspaceCredentialError,
    resolve_workspace_llm,
    validate_declaration,
)
from render_project_instructions import (                     # noqa: E402
    instruction_path,
    render_instruction_text,
)
from setup_workspace import ensure_layout, workspace_layout   # noqa: E402

DEFINITION_VERSION = 1

TOOL_INTERFACES = {
    "existing_opal", "mcp", "cli", "library_script", "api",
    "unpackaged_computation",
}
TOOL_STATUSES = {
    "ready", "adapter_required", "mcp_wrapper_required", "dynamic_analysis",
    "blocked",
}

# A `tabular` dataset is one the schema path can read (CSV/XLS/XLSX), so it must
# have a generated schema before the workspace is ready. A `reference` dataset is
# material the team reads for context — a dissertation, a slide deck, a rendered
# notebook — which has no schema to generate and only has to be present.
DATASET_TABULAR = "tabular"
DATASET_REFERENCE = "reference"
DATASET_KINDS = {DATASET_TABULAR, DATASET_REFERENCE}

_INSTRUCTION_PLACEHOLDERS = ("FILL_IN_YOUR_WORKSPACE_ID", "FILL_IN_YOUR_USER_ID")


class DefinitionError(ValueError):
    """The reviewed definition is malformed or internally inconsistent."""


class UnsafeArchiveError(ValueError):
    """An archive member could escape the destination directory."""


class ConflictError(ValueError):
    """Disk differs from the plan: a generated or staged file exists with other
    content and --force was not given, or a source changed after it was planned."""


# --------------------------------------------------------------------------
# Reviewed definition
# --------------------------------------------------------------------------


@dataclass
class InputSource:
    """One supplied file, archive, or directory to stage into the workspace data directory."""

    source: Path
    kind: str                      # "file" | "archive" | "directory"
    members: list[str] = field(default_factory=list)   # archive only
    dest: str = ""                 # file: defaults to the source filename;
                                   # directory: defaults to the directory name


@dataclass
class PollinateSettings:
    """Reviewed Pollinate configuration. Disabled unless explicitly approved.

    Pollinate runs scheduled cross-context analysis over a workspace's entries.
    Turning it on is a decision about a pilot's data, not a deployment default,
    so a definition that says nothing about it produces a disabled config.
    """

    enabled: bool = False
    daily_at: str | None = None
    timezone: str | None = None

    def to_project_yaml(self) -> dict:
        if not self.enabled:
            return {"enabled": False}
        return {
            "enabled": True,
            "daily_at": self.daily_at,
            "timezone": self.timezone,
        }


def _parse_pollinate(workspace: dict) -> PollinateSettings:
    """Read workspace.pollinate. Enabling it requires every schedule field."""
    raw = workspace.get("pollinate")
    if raw is None:
        return PollinateSettings(enabled=False)
    if not isinstance(raw, dict):
        raise DefinitionError("workspace.pollinate must be a mapping.")
    if not raw.get("enabled"):
        return PollinateSettings(enabled=False)

    required = ("daily_at", "timezone")
    missing = [key for key in required if raw.get(key) is None]
    if missing:
        raise DefinitionError(
            f"workspace.pollinate.enabled is true but {missing} are unset. "
            f"A scheduled run needs a reviewed time and timezone — "
            f"there are no defaults for them."
        )
    if not workspace.get("objectives"):
        raise DefinitionError(
            "workspace.pollinate.enabled is true but objectives is empty. "
            "Pollinate ranks against project objectives; without them it has "
            "nothing to rank toward."
        )
    return PollinateSettings(
        enabled=True,
        daily_at=str(raw["daily_at"]),
        timezone=str(raw["timezone"]),
    )


_MYCELIUM_MODEL_SETTINGS = ("enabled", "max_threads_per_run", "max_prompt_bytes")


def _parse_mycelium_model(workspace: dict) -> dict | None:
    """Read workspace.mycelium_model; absent means the generated project.yaml omits it (disabled)."""
    raw = workspace.get("mycelium_model")
    if raw is None:
        return None
    if not isinstance(raw, dict) or set(raw) - set(_MYCELIUM_MODEL_SETTINGS):
        raise DefinitionError(
            f"workspace.mycelium_model must be a mapping of {list(_MYCELIUM_MODEL_SETTINGS)}."
        )
    if not isinstance(raw.get("enabled", False), bool):
        raise DefinitionError("workspace.mycelium_model.enabled must be true or false.")
    for key in ("max_threads_per_run", "max_prompt_bytes"):
        value = raw.get(key, 1)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise DefinitionError(f"workspace.mycelium_model.{key} must be a positive integer.")
    return {key: raw[key] for key in _MYCELIUM_MODEL_SETTINGS if key in raw}


def _load_scientific_model_seed(raw: dict, definition_dir: Path) -> str | None:
    """Read and structurally validate the reviewed seed; return its canonical JSON text.

    Store-dependent checks (existing entries, shared scope) run when the seed is applied.
    """
    relative = raw.get("scientific_model_seed")
    if relative is None:
        return None
    if not isinstance(relative, str) or not relative.strip():
        raise DefinitionError("scientific_model_seed must be a path to a reviewed seed JSON file.")
    path = (definition_dir / relative).resolve()
    if not path.is_file():
        raise DefinitionError(f"scientific_model_seed not found: {path}")
    try:
        seed = json.loads(path.read_text())
        validate_seed(seed)
    except (ValueError, ModelError) as error:
        raise DefinitionError(f"scientific_model_seed {path.name} is invalid: {error}") from error
    return json.dumps(seed, indent=2, sort_keys=True) + "\n"


@dataclass
class WorkspaceDefinition:
    workspace_id: str
    name: str
    organism: str
    objective: str
    objectives: list[dict] | None
    pollinate: PollinateSettings
    specialist_capabilities: list[str]
    users: dict[str, dict]
    conditions: list
    timepoints: list
    datasets: dict[str, dict]
    inputs: list[InputSource]
    tools: list[dict]
    probes: list[dict]
    source_path: Path
    mycelium_model: dict | None = None
    scientific_model_seed: str | None = None
    llm: dict | None = None        # the workspace's own credential (ADR-022); None uses the server's

    @property
    def required_tools(self) -> list[dict]:
        return [t for t in self.tools if t.get("required")]

    @property
    def declared_files(self) -> list[str]:
        return [d["file"] for d in self.datasets.values()]


def load_definition(path: str | Path) -> WorkspaceDefinition:
    """Parse and fully validate a reviewed definition. Raises DefinitionError."""
    path = Path(path)
    if not path.exists():
        raise DefinitionError(f"definition not found: {path}")
    raw = yaml.safe_load(path.read_text()) or {}

    version = raw.get("definition_version")
    if version != DEFINITION_VERSION:
        raise DefinitionError(
            f"definition_version must be {DEFINITION_VERSION}, got {version!r}."
        )

    workspace = _require_mapping(raw, "workspace")
    workspace_id = workspace.get("id")
    validate_workspace_id(workspace_id)
    specialist_capabilities = _parse_specialist_capabilities(workspace)
    llm = _parse_llm(workspace, workspace_id)

    users = _require_mapping(raw, "users")
    if not users:
        raise DefinitionError("users must name at least one participant.")

    datasets = _require_mapping(raw, "datasets")
    _validate_datasets(datasets)

    tools = raw.get("tools") or []
    _validate_tools(tools)

    probes = raw.get("probes") or []
    _validate_probes(probes)

    inputs = _parse_inputs(raw.get("inputs") or [], path.parent)

    definition = WorkspaceDefinition(
        workspace_id=workspace_id,
        name=_require_text(workspace, "name", "workspace"),
        organism=workspace.get("organism", ""),
        objective=_require_text(workspace, "objective", "workspace"),
        objectives=_parse_objectives(workspace),
        pollinate=_parse_pollinate(workspace),
        specialist_capabilities=specialist_capabilities,
        users=users,
        conditions=list(raw.get("conditions") or []),
        timepoints=list(raw.get("timepoints") or []),
        datasets=datasets,
        inputs=inputs,
        tools=tools,
        probes=probes,
        source_path=path,
        mycelium_model=_parse_mycelium_model(workspace),
        scientific_model_seed=_load_scientific_model_seed(raw, path.parent),
        llm=llm,
    )
    _validate_dataset_ownership(definition)
    _validate_probe_tool_references(definition)
    return definition


def _parse_objectives(workspace: dict) -> list[dict] | None:
    if "objectives" not in workspace:
        return None
    try:
        return list(normalize_objectives(workspace["objectives"]))
    except ValueError as error:
        raise DefinitionError(str(error)) from error


def _parse_llm(workspace: dict, workspace_id: str) -> dict | None:
    """Validate the optional credential reference; the stored value is checked at readiness."""
    declaration = workspace.get("llm")
    if declaration is None:
        return None
    try:
        return validate_declaration(declaration, f"workspace {workspace_id!r}")
    except WorkspaceCredentialError as error:
        raise DefinitionError(f"workspace.llm: {error}") from error


def _parse_specialist_capabilities(workspace: dict) -> list[str]:
    """Validate the reviewed capability-pack allowlist.

    Omission gives the legacy tabular, pathway-graph and BioCyc selection, the
    same packs a project.yaml without a capabilities section gets, so an opt-in
    pack is never added implicitly. New definitions should state the list
    explicitly, including ``[]`` when the workspace needs only the cross-domain
    kernel.
    """
    raw = workspace.get("specialist_capabilities")
    if raw is None:
        return sorted(DEFAULT_SPECIALIST_PACKS)
    if not isinstance(raw, list) or not all(isinstance(pack, str) for pack in raw):
        raise DefinitionError("workspace.specialist_capabilities must be a list of names.")
    selected = list(dict.fromkeys(pack.strip() for pack in raw if pack.strip()))
    unknown = set(selected) - SPECIALIST_PACKS
    if unknown:
        raise DefinitionError(
            f"workspace.specialist_capabilities contains unknown pack(s): {sorted(unknown)}"
        )
    return selected


def _require_mapping(raw: dict, key: str) -> dict:
    value = raw.get(key)
    if value is None:
        raise DefinitionError(f"definition is missing required section '{key}'.")
    if not isinstance(value, dict):
        raise DefinitionError(f"'{key}' must be a mapping, got {type(value).__name__}.")
    return value


def _require_text(section: dict, key: str, section_name: str) -> str:
    value = section.get(key)
    if not isinstance(value, str) or not value.strip():
        raise DefinitionError(f"{section_name}.{key} must be a non-empty string.")
    return value.strip()


def _validate_datasets(datasets: dict) -> None:
    if not datasets:
        raise DefinitionError("datasets must declare at least one dataset.")
    for key, spec in datasets.items():
        if not isinstance(spec, dict):
            raise DefinitionError(f"datasets.{key} must be a mapping.")
        filename = spec.get("file")
        if not isinstance(filename, str) or not filename.strip():
            raise DefinitionError(f"datasets.{key}.file must be a non-empty string.")
        _reject_unsafe_relative_path(filename, f"datasets.{key}.file")

        kind = spec.setdefault("kind", DATASET_TABULAR)
        if kind not in DATASET_KINDS:
            raise DefinitionError(
                f"datasets.{key}.kind must be one of {sorted(DATASET_KINDS)}, "
                f"got {kind!r}."
            )
        if kind == DATASET_REFERENCE and spec.get("expect"):
            raise DefinitionError(
                f"datasets.{key} is kind '{DATASET_REFERENCE}' but declares "
                f"`expect`. Expectations are checked against a generated schema, "
                f"and reference material has none. Either drop `expect` or "
                f"declare the dataset as '{DATASET_TABULAR}'."
            )


def _validate_tools(tools: list) -> None:
    for index, tool in enumerate(tools):
        where = f"tools[{index}]"
        if not isinstance(tool, dict):
            raise DefinitionError(f"{where} must be a mapping.")
        if not tool.get("name"):
            raise DefinitionError(f"{where}.name is required.")
        interface = tool.get("interface")
        if interface not in TOOL_INTERFACES:
            raise DefinitionError(
                f"{where}.interface must be one of {sorted(TOOL_INTERFACES)}, "
                f"got {interface!r}."
            )
        status = tool.get("status")
        if status not in TOOL_STATUSES:
            raise DefinitionError(
                f"{where}.status must be one of {sorted(TOOL_STATUSES)}, "
                f"got {status!r}."
            )


def _validate_probes(probes: list) -> None:
    seen: set[str] = set()
    for index, probe in enumerate(probes):
        where = f"probes[{index}]"
        if not isinstance(probe, dict):
            raise DefinitionError(f"{where} must be a mapping.")
        probe_id = probe.get("id")
        if not probe_id:
            raise DefinitionError(f"{where}.id is required.")
        if probe_id in seen:
            raise DefinitionError(f"duplicate probe id {probe_id!r}.")
        seen.add(probe_id)
        for required_key in ("question", "pass_criteria"):
            if not probe.get(required_key):
                raise DefinitionError(f"{where}.{required_key} is required.")
        must_call = probe.get("must_call_any")
        if not isinstance(must_call, list) or not must_call:
            raise DefinitionError(
                f"{where}.must_call_any must be a non-empty list of tool names. "
                f"It is the deterministic half of the probe: without it a "
                f"fabricated answer that happens to be correct would pass."
            )


def _validate_dataset_ownership(definition: WorkspaceDefinition) -> None:
    """Every dataset key a user claims must exist. Catches typos in ownership."""
    known = set(definition.datasets)
    for user_id, info in definition.users.items():
        for dataset_key in (info or {}).get("datasets") or []:
            if dataset_key not in known:
                raise DefinitionError(
                    f"users.{user_id}.datasets references unknown dataset "
                    f"{dataset_key!r}. Known datasets: {sorted(known)}."
                )


def _validate_probe_tool_references(definition: WorkspaceDefinition) -> None:
    """`exercised_by` on a tool must name a declared probe."""
    known = {p["id"] for p in definition.probes}
    for tool in definition.tools:
        for probe_id in tool.get("exercised_by") or []:
            if probe_id not in known:
                raise DefinitionError(
                    f"tool {tool['name']!r} is exercised_by unknown probe "
                    f"{probe_id!r}. Known probes: {sorted(known)}."
                )


def _parse_inputs(raw_inputs: list, definition_dir: Path) -> list[InputSource]:
    inputs: list[InputSource] = []
    for index, item in enumerate(raw_inputs):
        where = f"inputs[{index}]"
        if not isinstance(item, dict):
            raise DefinitionError(f"{where} must be a mapping.")
        kind = item.get("kind")
        if kind not in {"file", "archive", "directory"}:
            raise DefinitionError(
                f"{where}.kind must be 'file', 'archive', or 'directory'."
            )
        source_raw = item.get("source")
        if not source_raw:
            raise DefinitionError(f"{where}.source is required.")

        source = Path(str(source_raw)).expanduser()
        if not source.is_absolute():
            source = (definition_dir / source).resolve()

        members = item.get("members") or []
        if kind == "archive":
            if not members:
                raise DefinitionError(
                    f"{where}.members must list the archive entries to stage. "
                    f"Staging a whole archive blind is not supported."
                )
            for member in members:
                _reject_unsafe_relative_path(member, f"{where}.members")
        elif members:
            raise DefinitionError(
                f"{where}.members applies only to archives; a {kind} input "
                f"stages its own contents."
            )
        dest = item.get("dest") or ""
        if dest:
            _reject_unsafe_relative_path(dest, f"{where}.dest")
        inputs.append(
            InputSource(source=source, kind=kind, members=list(members), dest=dest)
        )
    return inputs


def _reject_unsafe_relative_path(candidate: str, where: str) -> None:
    """Reject absolute paths and parent-directory traversal in a declared name."""
    if candidate.startswith("/") or candidate.startswith("\\"):
        raise DefinitionError(f"{where}: '{candidate}' must be relative, not absolute.")
    if len(candidate) > 1 and candidate[1] == ":":
        raise DefinitionError(f"{where}: '{candidate}' looks like an absolute path.")
    if ".." in PurePosixPath(candidate).parts:
        raise DefinitionError(f"{where}: '{candidate}' escapes via '..'.")


# --------------------------------------------------------------------------
# Archive safety
# --------------------------------------------------------------------------


def inspect_archive(archive_path: str | Path) -> list[str]:
    """Return every member name, raising UnsafeArchiveError on any unsafe entry.

    Every member is checked, not only the ones being staged: an archive that
    contains a traversal or an escaping symlink anywhere is treated as unsafe
    input and refused outright.

    Accepts a str because runbook Step 1 calls this directly on an operator-
    supplied path before any definition exists.
    """
    archive_path = Path(archive_path)
    if not archive_path.exists():
        raise UnsafeArchiveError(f"archive not found: {archive_path}")
    if zipfile.is_zipfile(archive_path):
        return _inspect_zip(archive_path)
    if tarfile.is_tarfile(archive_path):
        return _inspect_tar(archive_path)
    raise UnsafeArchiveError(
        f"{archive_path} is not a readable zip or tar archive."
    )


def _inspect_zip(archive_path: Path) -> list[str]:
    names: list[str] = []
    with zipfile.ZipFile(archive_path) as zf:
        for info in zf.infolist():
            _reject_unsafe_member(info.filename, archive_path)
            mode = info.external_attr >> 16
            if stat.S_ISLNK(mode):
                target = zf.read(info.filename).decode("utf8", "replace")
                _reject_escaping_symlink(info.filename, target, archive_path)
            names.append(info.filename)
    return names


def _inspect_tar(archive_path: Path) -> list[str]:
    names: list[str] = []
    with tarfile.open(archive_path) as tf:
        for member in tf.getmembers():
            _reject_unsafe_member(member.name, archive_path)
            if member.issym() or member.islnk():
                _reject_escaping_symlink(member.name, member.linkname, archive_path)
            names.append(member.name)
    return names


def _reject_unsafe_member(name: str, archive_path: Path) -> None:
    if name.startswith("/") or name.startswith("\\"):
        raise UnsafeArchiveError(
            f"{archive_path}: member '{name}' is an absolute path."
        )
    if len(name) > 1 and name[1] == ":":
        raise UnsafeArchiveError(
            f"{archive_path}: member '{name}' is an absolute path."
        )
    if ".." in PurePosixPath(name).parts:
        raise UnsafeArchiveError(
            f"{archive_path}: member '{name}' escapes the destination via '..'."
        )


def _reject_escaping_symlink(name: str, target: str, archive_path: Path) -> None:
    """A symlink may point inside the archive tree, never outside it."""
    if target.startswith("/"):
        raise UnsafeArchiveError(
            f"{archive_path}: member '{name}' is a symlink to absolute path "
            f"'{target}'."
        )
    resolved = (PurePosixPath(name).parent / target)
    depth = 0
    for part in resolved.parts:
        if part == "..":
            depth -= 1
            if depth < 0:
                raise UnsafeArchiveError(
                    f"{archive_path}: member '{name}' is a symlink to '{target}' "
                    f"which escapes the archive root."
                )
        elif part != ".":
            depth += 1


# --------------------------------------------------------------------------
# Staging plan
# --------------------------------------------------------------------------


@dataclass
class PlannedFile:
    """One file to place under data/<workspace>/, resolved but not yet written."""

    relative_name: str
    size_bytes: int
    sha256: str
    origin: str                    # human-readable provenance for the manifest
    _payload: bytes | None = None  # archive members are read into memory
    _copy_from: Path | None = None


def plan_inputs(definition: WorkspaceDefinition) -> list[PlannedFile]:
    """Resolve every declared input to its bytes, hash, and destination name."""
    planned: list[PlannedFile] = []
    for source in definition.inputs:
        if source.kind == "file":
            planned.append(_plan_loose_file(source))
        elif source.kind == "directory":
            planned.extend(_plan_directory_files(source))
        else:
            planned.extend(_plan_archive_members(source))
    _reject_duplicate_destinations(planned)
    return planned


def _plan_loose_file(source: InputSource) -> PlannedFile:
    if not source.source.exists():
        raise DefinitionError(f"input file not found: {source.source}")
    data = source.source.read_bytes()
    return PlannedFile(
        relative_name=source.dest or source.source.name,
        size_bytes=len(data),
        sha256=hashlib.sha256(data).hexdigest(),
        origin=f"file:{source.source.name}",
        _copy_from=source.source,
    )


def _plan_directory_files(source: InputSource) -> list[PlannedFile]:
    """Stage every regular file under a directory, keeping its relative layout.

    Folder structure is preserved because sibling folders can reuse file names
    (instrument exports restarting at _0000 per day). Hidden entries such as
    .DS_Store are not data and are skipped. A symlink anywhere in the tree is
    refused rather than followed, so staging can never read outside the
    reviewed directory.
    """
    root = source.source
    if not root.is_dir():
        raise DefinitionError(f"input directory not found: {root}")
    prefix = PurePosixPath(source.dest or root.name)

    planned = []
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if any(part.startswith(".") for part in relative.parts):
            continue
        if path.is_symlink():
            raise DefinitionError(
                f"{root}: '{relative.as_posix()}' is a symlink; directory inputs "
                f"must contain only regular files."
            )
        if not path.is_file():
            continue
        planned.append(PlannedFile(
            relative_name=str(prefix / relative.as_posix()),
            size_bytes=path.stat().st_size,
            sha256=_sha256_of_file(path),
            origin=f"directory:{root.name}/{relative.as_posix()}",
            _copy_from=path,
        ))
    if not planned:
        raise DefinitionError(f"input directory has no files to stage: {root}")
    return planned


def _sha256_of_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _plan_archive_members(source: InputSource) -> list[PlannedFile]:
    available = set(inspect_archive(source.source))
    missing = [m for m in source.members if m not in available]
    if missing:
        raise DefinitionError(
            f"{source.source}: declared members not present in archive: {missing}"
        )
    planned = []
    for member in source.members:
        data = _read_archive_member(source.source, member)
        planned.append(PlannedFile(
            relative_name=PurePosixPath(member).name,
            size_bytes=len(data),
            sha256=hashlib.sha256(data).hexdigest(),
            origin=f"archive:{source.source.name}!{member}",
            _payload=data,
        ))
    return planned


def _read_archive_member(archive_path: Path, member: str) -> bytes:
    if zipfile.is_zipfile(archive_path):
        with zipfile.ZipFile(archive_path) as zf:
            return zf.read(member)
    with tarfile.open(archive_path) as tf:
        extracted = tf.extractfile(member)
        if extracted is None:
            raise DefinitionError(
                f"{archive_path}: member '{member}' is not a regular file."
            )
        return extracted.read()


def _reject_duplicate_destinations(planned: list[PlannedFile]) -> None:
    seen: dict[str, str] = {}
    for item in planned:
        if item.relative_name in seen:
            raise DefinitionError(
                f"two inputs both stage to '{item.relative_name}': "
                f"{seen[item.relative_name]} and {item.origin}."
            )
        seen[item.relative_name] = item.origin


# --------------------------------------------------------------------------
# project.yaml generation
# --------------------------------------------------------------------------


def render_project_yaml(definition: WorkspaceDefinition) -> str:
    """Build project.yaml text from the definition. Deterministic for a given input."""
    document = {
        "project": {
            "name": definition.name,
            "organism": definition.organism,
            "workspace_id": definition.workspace_id,
            "hub_id": "local",
            "description": definition.objective,
            **({"objectives": definition.objectives} if definition.objectives is not None else {}),
        },
        "paths": {
            "data": "./data",
            "schemas": "./schemas",
            "data_root": "./store",
        },
        "users": {
            user_id: dict(info or {}) for user_id, info in definition.users.items()
        },
        "auth": {"require_bearer_token": True},
        "capabilities": {"specialist": definition.specialist_capabilities},
        "pollinate": definition.pollinate.to_project_yaml(),
        **({"mycelium_model": definition.mycelium_model} if definition.mycelium_model is not None else {}),
        **({"llm": definition.llm} if definition.llm else {}),
        "conditions": definition.conditions,
        "timepoints": definition.timepoints,
        "datasets": {
            key: {"file": spec["file"], "description": spec.get("description", "")}
            for key, spec in definition.datasets.items()
        },
    }
    header = (
        f"# GENERATED from {definition.source_path.name} by "
        f"workspace_setup/prepare_workspace.py.\n"
        f"# Edit the reviewed definition and re-run rather than editing this file;\n"
        f"# prepare_workspace refuses to overwrite divergent content without --force.\n"
    )
    return header + yaml.safe_dump(document, sort_keys=False, allow_unicode=True)


# --------------------------------------------------------------------------
# Preparation
# --------------------------------------------------------------------------


@dataclass
class PreparationResult:
    workspace_id: str
    dry_run: bool
    project_yaml: Path
    data_root: Path
    staged: list[PlannedFile]
    instruction_files: list[Path]
    manifest_path: Path
    actions: list[str]

    def summary(self) -> str:
        mode = "DRY RUN — nothing written" if self.dry_run else "prepared"
        lines = [f"Workspace '{self.workspace_id}' {mode}:"]
        lines.extend(f"  {action}" for action in self.actions)
        return "\n".join(lines)


@dataclass
class PlannedWrite:
    """One generated text file, resolved to its final content before anything runs."""

    path: Path
    text: str
    label: str


def plan_generated_files(
    definition: WorkspaceDefinition, repo_root: Path
) -> list[PlannedWrite]:
    """Resolve every generated text output: project.yaml and one file per user."""
    paths = workspace_layout(definition.workspace_id, repo_root)
    writes = [PlannedWrite(
        path=paths["distro_yaml"],
        text=render_project_yaml(definition),
        label="project.yaml",
    )]
    for user_id in definition.users:
        writes.append(PlannedWrite(
            path=instruction_path(paths["distro_dir"], user_id),
            text=render_instruction_text(definition.workspace_id, user_id),
            label=f"instructions for {user_id}",
        ))
    if definition.scientific_model_seed is not None:
        writes.append(PlannedWrite(
            path=scientific_model_seed_path(definition.workspace_id, repo_root),
            text=definition.scientific_model_seed,
            label="reviewed scientific-model seed (apply with scripts/mycelium_model.py apply-seed)",
        ))
    return writes


def scientific_model_seed_path(workspace_id: str, repo_root: Path) -> Path:
    """Where preparation stages the reviewed seed; applying it is a separate explicit step."""
    return workspace_layout(workspace_id, repo_root)["store_root"] / "readiness" / "scientific_model_seed.json"


def find_stale_instruction_files(
    definition: WorkspaceDefinition, repo_root: Path
) -> list[Path]:
    """Instruction files for users the reviewed definition no longer lists.

    A removed participant's file lingering in the distro is a real hazard: it is
    a working, paste-ready credential for a workspace they are no longer part of.
    """
    distro_dir = workspace_layout(definition.workspace_id, repo_root)["distro_dir"]
    if not distro_dir.exists():
        return []
    return sorted(
        path for path in distro_dir.glob("project_instructions_*.md")
        if path.stem.replace("project_instructions_", "") not in definition.users
    )


def prepare_workspace(
    definition: WorkspaceDefinition,
    *,
    repo_root: Path = REPO_ROOT,
    dry_run: bool = False,
    force: bool = False,
    publish_objectives: bool = False,
) -> PreparationResult:
    """Stage the workspace described by a reviewed definition.

    Runs in two strict phases. Preflight resolves every output — staged inputs
    and generated text alike — and raises on the first conflict, so a refusal
    leaves the workspace exactly as it was. Only once every check has passed does
    the mutation phase touch disk.

    With dry_run=True the preflight runs and the mutation phase is skipped.
    With publish_objectives=True the completed staging also publishes objective revisions.
    """
    paths = workspace_layout(definition.workspace_id, repo_root)
    manifest_path = paths["store_root"] / "readiness" / "manifest.json"

    # --- preflight: resolve everything, write nothing ---
    if publish_objectives and definition.objectives is None:
        raise DefinitionError("Publishing objectives requires an explicit workspace.objectives list.")
    planned_inputs = plan_inputs(definition)
    planned_writes = plan_generated_files(definition, repo_root)
    stale = find_stale_instruction_files(definition, repo_root)

    for item in planned_inputs:
        _check_staged_file_conflict(
            paths["data_root"] / item.relative_name, item, force
        )
    for write in planned_writes:
        _check_generated_file_conflict(write, force)
    if stale and not force:
        raise ConflictError(
            f"instruction file(s) exist for user(s) not in the definition: "
            f"{[p.name for p in stale]}. They are paste-ready access to this "
            f"workspace. Re-run with --force to remove them, or restore the "
            f"user to the reviewed definition."
        )

    actions = _describe_plan(
        planned_inputs, planned_writes, stale, manifest_path, repo_root,
        dry_run=dry_run,
    )
    if publish_objectives:
        actions.append("Publish the reviewed workspace objective list and retire omitted objectives.")
    if dry_run:
        return PreparationResult(
            workspace_id=definition.workspace_id,
            dry_run=True,
            project_yaml=paths["distro_yaml"],
            data_root=paths["data_root"],
            staged=planned_inputs,
            instruction_files=[],
            manifest_path=manifest_path,
            actions=actions,
        )

    # --- mutation: every check above has passed ---
    ensure_layout(definition.workspace_id, repo_root)
    for item in planned_inputs:
        _write_staged_file(paths["data_root"] / item.relative_name, item)
    for write in planned_writes:
        write.path.parent.mkdir(parents=True, exist_ok=True)
        write.path.write_text(write.text)
    for path in stale:
        path.unlink()

    instruction_files = [
        w.path for w in planned_writes if w.path.name.startswith("project_instructions_")
    ]
    _verify_instruction_files(instruction_files, definition)

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(_build_manifest(definition, planned_inputs))
    if publish_objectives:
        from opal.knowledge.knowledge_store import KnowledgeStore
        from opal.knowledge.workspace_objectives import publish_configured_objectives
        config = ProjectConfig(str(paths["distro_dir"]))
        store = KnowledgeStore(str(paths["store_root"] / "knowledge_store.jsonl"), hub_id=config.hub_id)
        publish_configured_objectives(store, definition.workspace_id, config)

    return PreparationResult(
        workspace_id=definition.workspace_id,
        dry_run=False,
        project_yaml=paths["distro_yaml"],
        data_root=paths["data_root"],
        staged=planned_inputs,
        instruction_files=instruction_files,
        manifest_path=manifest_path,
        actions=actions,
    )


def _describe_plan(
    planned_inputs: list[PlannedFile],
    planned_writes: list[PlannedWrite],
    stale: list[Path],
    manifest_path: Path,
    repo_root: Path,
    *,
    dry_run: bool,
) -> list[str]:
    """One line per output. Full hashes so a dry run can be diffed against approval."""
    verb = "would write" if dry_run else "wrote"
    stage_verb = "would stage" if dry_run else "staged"
    remove_verb = "would remove" if dry_run else "removed"

    actions = [
        f"{stage_verb} {item.relative_name} ({item.size_bytes} bytes)\n"
        f"      sha256 {item.sha256}\n"
        f"      from   {item.origin}"
        for item in planned_inputs
    ]
    actions.extend(
        f"{verb} {_rel(write.path, repo_root)} ({write.label})"
        for write in planned_writes
    )
    actions.extend(f"{remove_verb} stale {_rel(p, repo_root)}" for p in stale)
    actions.append(f"{verb} {_rel(manifest_path, repo_root)}")
    return actions


def _check_generated_file_conflict(write: PlannedWrite, force: bool) -> None:
    if not write.path.exists() or force:
        return
    if write.path.read_text() != write.text:
        raise ConflictError(
            f"{write.path} exists with different content than the definition "
            f"generates ({write.label}). Re-run with --force to overwrite, after "
            f"confirming no manual edits need to be folded back into the "
            f"reviewed definition."
        )


def _check_staged_file_conflict(path: Path, item: PlannedFile, force: bool) -> None:
    if not path.exists() or force:
        return
    existing = hashlib.sha256(path.read_bytes()).hexdigest()
    if existing != item.sha256:
        raise ConflictError(
            f"{path} exists with sha256 {existing} but the definition supplies "
            f"{item.sha256} from {item.origin}. Re-run with --force to replace it."
        )


def _write_staged_file(path: Path, item: PlannedFile) -> None:
    """Stage one planned input, refusing bytes other than the planned ones.

    Archive members were read into memory when planned. A loose or directory
    source is read again here, so it is copied to a new temporary file beside its
    destination and hashed first. That name is created exclusively and is short
    whatever the input is called, so no existing file is overwritten and only the
    temporary file is ever cleaned up. A source rewritten since planning raises
    ConflictError and leaves its staged file as it was. The run then writes no
    manifest, but inputs earlier in the plan may already be restaged, so a
    previous manifest can disagree with them until a later run completes.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    if item._payload is not None:
        path.write_bytes(item._payload)
        return
    handle, incoming_name = tempfile.mkstemp(prefix=".incoming-", dir=path.parent)
    os.close(handle)
    incoming = Path(incoming_name)
    try:
        shutil.copy2(item._copy_from, incoming)
        copied = _sha256_of_file(incoming)
        if copied != item.sha256:
            raise ConflictError(
                f"{item._copy_from} changed after preparation planned it: it now has "
                f"sha256 {copied}, not the planned {item.sha256}. Nothing was staged "
                f"from it. Re-run once the source is stable and review the new hash."
            )
        incoming.replace(path)
    finally:
        incoming.unlink(missing_ok=True)


def _verify_instruction_files(
    files: list[Path], definition: WorkspaceDefinition
) -> None:
    """Confirm one file per user, each carrying the exact ids and no placeholders."""
    rendered = {p.stem.replace("project_instructions_", "") for p in files}
    missing = set(definition.users) - rendered
    if missing:
        raise DefinitionError(
            f"no instruction file rendered for user(s): {sorted(missing)}"
        )
    for path in files:
        text = path.read_text()
        user_id = path.stem.replace("project_instructions_", "")
        for placeholder in _INSTRUCTION_PLACEHOLDERS:
            if placeholder in text:
                raise DefinitionError(
                    f"{path} still contains the placeholder {placeholder}."
                )
        if definition.workspace_id not in text:
            raise DefinitionError(f"{path} does not carry the workspace id.")
        if user_id not in text:
            raise DefinitionError(f"{path} does not carry its user id {user_id!r}.")


def _is_staged(declared: str, staged_names: set[str]) -> bool:
    """A declared file is staged by name; a declared folder by any file under it."""
    folder = declared.rstrip("/") + "/"
    return declared in staged_names or any(n.startswith(folder) for n in staged_names)


def _build_manifest(
    definition: WorkspaceDefinition, planned: list[PlannedFile]
) -> str:
    """Readiness evidence: what was staged, and which declared data is missing."""
    staged_names = {item.relative_name for item in planned}
    return json.dumps(
        {
            "workspace_id": definition.workspace_id,
            "definition": definition.source_path.name,
            "inputs": [
                {
                    "relative_name": item.relative_name,
                    "size_bytes": item.size_bytes,
                    "sha256": item.sha256,
                    "origin": item.origin,
                }
                for item in sorted(planned, key=lambda i: i.relative_name)
            ],
            "declared_datasets_not_staged": sorted(
                name for name in definition.declared_files
                if not _is_staged(name, staged_names)
            ),
            "scientific_model_seed": _seed_manifest_entry(definition),
            "tool_status": {
                tool["name"]: {
                    "status": tool["status"],
                    "interface": tool["interface"],
                    "required": bool(tool.get("required")),
                }
                for tool in definition.tools
            },
        },
        indent=2,
    ) + "\n"


def _seed_manifest_entry(definition: WorkspaceDefinition) -> dict | None:
    if definition.scientific_model_seed is None:
        return None
    payload = definition.scientific_model_seed.encode()
    return {
        "relative_name": "readiness/scientific_model_seed.json",
        "size_bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "items": len(json.loads(payload)["items"]),
    }


# --------------------------------------------------------------------------
# Readiness
# --------------------------------------------------------------------------


@dataclass
class ReadinessReport:
    """What is present on disk versus what the reviewed definition declared.

    `recommendation` never reaches "ready_for_pilot" here — that requires the
    acceptance probes and the EC2 smoke, and is a human decision.
    """

    workspace_id: str
    missing_data: list[str]
    missing_schemas: list[str]
    missing_instructions: list[str]
    expectation_mismatches: list[str]
    unready_required_tools: dict[str, str]
    unproven_required_tools: dict[str, str]
    tool_status: dict[str, str]
    unusable_credential: str | None = None

    @property
    def is_ready_for_staging(self) -> bool:
        """Every declared thing must be present, matching, and proven.

        Schemas count: #100 makes a missing or ambiguous required schema a stop
        condition, so a workspace whose data has never been ingested is not
        ready no matter how clean the rest of it looks.
        """
        return not (
            self.missing_data
            or self.missing_schemas
            or self.missing_instructions
            or self.expectation_mismatches
            or self.unready_required_tools
            or self.unproven_required_tools
            or self.unusable_credential
        )

    @property
    def recommendation(self) -> str:
        return "ready_for_staging" if self.is_ready_for_staging else "not_ready"

    def blockers(self) -> list[str]:
        """Every reason this workspace is not ready, phrased for the report."""
        reasons = []
        for name in self.missing_data:
            reasons.append(f"declared dataset not present in workspace: {name}")
        for name in self.missing_schemas:
            reasons.append(f"no generated schema for: {name}")
        for user_id in self.missing_instructions:
            reasons.append(f"no instruction file for user: {user_id}")
        reasons.extend(self.expectation_mismatches)
        for name, status in sorted(self.unready_required_tools.items()):
            reasons.append(f"required tool {name!r} is {status}")
        for name, reason in sorted(self.unproven_required_tools.items()):
            reasons.append(f"required tool {name!r} unproven: {reason}")
        if self.unusable_credential:
            reasons.append(f"LLM credential unusable: {self.unusable_credential}")
        return reasons


def _credential_problem(definition: WorkspaceDefinition) -> str | None:
    """Read the workspace's stored credential the way the server will; no provider call."""
    try:
        resolve_workspace_llm(definition.workspace_id, definition.llm)
    except WorkspaceCredentialError as error:
        return str(error)
    return None


# A required tool whose status is `ready` needs nothing further. One marked
# `dynamic_analysis` claims OPAL can already do the job through run_python —
# a claim only a passing acceptance probe substantiates, so it is checked
# against probe evidence rather than trusted. Every other status means work
# remains, and blocks staging.
_REQUIRED_TOOL_READY = "ready"
_REQUIRED_TOOL_NEEDS_PROOF = "dynamic_analysis"


def check_readiness(
    definition: WorkspaceDefinition, *, repo_root: Path = REPO_ROOT
) -> ReadinessReport:
    """Report declared-versus-observed state without changing anything.

    Reads generated schemas to compare each dataset's `expect` block against
    what was actually observed, and reads any probe evidence already on disk to
    decide whether a `dynamic_analysis` required tool has been substantiated.
    """
    paths = workspace_layout(definition.workspace_id, repo_root)
    missing_data, missing_schemas, mismatches = [], [], []

    for key, spec in definition.datasets.items():
        filename = spec["file"]
        if not (paths["data_root"] / filename).exists():
            missing_data.append(filename)
            continue
        # Reference material has no schema to generate, so presence is the whole
        # check. Demanding one would block a workspace forever on a PDF.
        if spec.get("kind", DATASET_TABULAR) == DATASET_REFERENCE:
            continue
        schema_path = paths["schema_root"] / f"schema__{Path(filename).stem}.json"
        if not schema_path.exists():
            missing_schemas.append(filename)
            continue
        mismatches.extend(
            compare_expectations(key, spec, json.loads(schema_path.read_text()))
        )

    missing_instructions = [
        user_id for user_id in definition.users
        if not (paths["distro_dir"] / f"project_instructions_{user_id}.md").exists()
    ]
    unready, unproven = _assess_required_tools(definition, paths["store_root"])

    return ReadinessReport(
        unusable_credential=_credential_problem(definition),
        workspace_id=definition.workspace_id,
        missing_data=sorted(missing_data),
        missing_schemas=sorted(missing_schemas),
        missing_instructions=sorted(missing_instructions),
        expectation_mismatches=sorted(mismatches),
        unready_required_tools=unready,
        unproven_required_tools=unproven,
        tool_status={tool["name"]: tool["status"] for tool in definition.tools},
    )


def compare_expectations(
    dataset_key: str, spec: dict, schema: dict
) -> list[str]:
    """Compare a dataset's `expect` block against its generated schema.

    Reports what the protocol declared but the schema does not show. Nothing is
    normalized: if the protocol names two sheets the schema does not have, that
    is two findings, not a rename. `notes` is deliberately not consulted — it is
    prose for the agent, and treating it as a contract would make traps look
    enforced when they are not.
    """
    expect = spec.get("expect") or {}
    if not expect:
        return []
    observed = _observed_schema_facts(schema)
    mismatches = []
    for field_name, observed_values in (
        ("sheets", observed["sheets"]),
        ("conditions", observed["conditions"]),
        ("feature_id_columns", observed["feature_id_columns"]),
        ("columns", observed["columns"]),
    ):
        for declared in expect.get(field_name) or []:
            if declared not in observed_values:
                mismatches.append(
                    f"datasets.{dataset_key}.expect.{field_name} declares "
                    f"{declared!r}, which the generated schema does not show"
                )
    return mismatches


def _observed_schema_facts(schema: dict) -> dict[str, set]:
    """Flatten a generated schema into the four sets `expect` can be checked against.

    Handles the single-sheet and multi-sheet schema shapes together: every sheet
    contributes its own conditions, identifier column, and column names to one
    union per fact, because `expect` declares what the file contains rather than
    which sheet contains it.
    """
    sheets = schema.get("sheets") or []
    facts = {
        "sheets": {s.get("sheet") for s in sheets if s.get("sheet")},
        "conditions": set(),
        "feature_id_columns": set(),
        "columns": set(),
    }
    facts["sheets"].update(schema.get("sheet_names") or [])
    for sheet in sheets:
        facts["conditions"].update(sheet.get("conditions") or [])
        if sheet.get("feature_id_column"):
            facts["feature_id_columns"].add(sheet["feature_id_column"])
        facts["columns"].update(_column_names(sheet.get("columns")))
    return facts


def _column_names(columns) -> set[str]:
    """Column metadata is a name->role mapping on some schemas and a list on others."""
    if isinstance(columns, dict):
        return set(columns)
    if isinstance(columns, list):
        return {
            c if isinstance(c, str) else c.get("name", "")
            for c in columns
        } - {""}
    return set()


def _assess_required_tools(
    definition: WorkspaceDefinition, store_root: Path
) -> tuple[dict[str, str], dict[str, str]]:
    """Split required tools into those still needing work and those needing proof."""
    passed_probes = _passed_probe_ids(definition, store_root)
    unready: dict[str, str] = {}
    unproven: dict[str, str] = {}

    for tool in definition.required_tools:
        status = tool["status"]
        if status == _REQUIRED_TOOL_READY:
            continue
        if status != _REQUIRED_TOOL_NEEDS_PROOF:
            unready[tool["name"]] = status
            continue
        exercising = list(tool.get("exercised_by") or [])
        if not exercising:
            unproven[tool["name"]] = (
                "claims dynamic_analysis but no probe exercises it"
            )
        elif not set(exercising) <= passed_probes:
            outstanding = sorted(set(exercising) - passed_probes)
            unproven[tool["name"]] = (
                f"probe(s) {outstanding} have not passed as currently declared"
            )
    return unready, unproven


def _passed_probe_ids(definition: WorkspaceDefinition, store_root: Path) -> set[str]:
    """Declared probes whose latest run proves them as they are declared now.

    `<probe_id>.json` holds the latest run. The stamped files beside it are
    history, so a pass there does not outlive a later failure.
    """
    probes_dir = store_root / "readiness" / "probes"
    passed = set()
    for probe in definition.probes:
        latest = probes_dir / f"{probe['id']}.json"
        if latest.exists() and _evidence_proves_probe(
            json.loads(latest.read_text()), probe
        ):
            passed.add(probe["id"])
    return passed


def _evidence_proves_probe(evidence: dict, probe: dict) -> bool:
    """Whether one saved run passed and still answers the declared probe.

    The recorded verdict alone is not enough: the file may predate a rule the
    harness now applies, or an edit to the probe. `grader_calibrated: false`
    without a calibration error means the probe supplied no samples, which the
    evidence discloses but which does not block.
    """
    asked_as_declared = (
        evidence.get("question") == probe["question"]
        and set(evidence.get("must_call_any") or []) == set(probe["must_call_any"])
    )
    return (
        evidence.get("verdict") == "PASS"
        and asked_as_declared
        and evidence.get("calibration_error") is None
        and required_tool_answered(
            evidence.get("tool_events") or [], probe["must_call_any"]
        )
    )


def required_tool_answered(tool_events: list[dict], must_call_any: list[str]) -> bool:
    """Whether a required tool ran and returned something to answer from.

    The result decides, not the log's `error` field: a tool that raises is
    logged with an `{"error": ...}` result, and one that reports its own
    failure, such as run_python on a nonzero exit, returns the same shape while
    the field stays null. A missing or blank result is no answer either, but an
    empty list or object is: it can be how a tool reports an honest absence.
    """
    return any(
        event["tool_name"] in must_call_any
        and _has_content(event.get("result"))
        and not _tool_result_is_error(event.get("result"))
        for event in tool_events
    )


def _has_content(result: str | None) -> bool:
    return result is not None and str(result).strip() != ""


def _rel(path: Path, repo_root: Path) -> str:
    try:
        return str(path.relative_to(repo_root))
    except ValueError:
        return str(path)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Stage an OPAL workspace from a reviewed workspace definition."
    )
    parser.add_argument("definition", help="Path to workspace_definition.yaml")
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Run every validation and report the plan without writing anything.",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Overwrite generated files whose content differs. Never touches "
             "knowledge_store.jsonl or sessions/.",
    )
    parser.add_argument("--publish-objectives", action="store_true",
                        help="Apply the reviewed objective list to this workspace's Knowledge Store.")
    args = parser.parse_args()
    try:
        definition = load_definition(args.definition)
        result = prepare_workspace(
            definition, dry_run=args.dry_run, force=args.force, publish_objectives=args.publish_objectives
        )
    except (DefinitionError, UnsafeArchiveError, ConflictError, ValueError) as exc:
        print(f"prepare_workspace: {exc}", file=sys.stderr)
        return 1
    print(result.summary())
    return 0


if __name__ == "__main__":
    sys.exit(main())
