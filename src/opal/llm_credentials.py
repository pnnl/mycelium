"""Workspace LLM credentials: which provider and key a server-side call is billed to.

Strategy: a workspace's project.yaml may declare an `llm` block naming a
provider and a stored credential, never its value. The value lives in
`<credentials dir>/<name>.env`, readable only by the service user, under the
variable name the server's own .env uses for that provider. Code that knows
the workspace binds its resolved credential to the current context, and
core_utils._get_client() reads it for every call. A workspace that declares
no credential binds None, which means the server's shared credential.
Development and setup tools bind a scope marked as the server's own work,
which uses the shared credential even when the server requires workspace
credentials.

Entry points:
  validate_declaration(declaration, where)          check an llm block without reading any file.
  resolve_workspace_llm(workspace_id, declaration)  validate and read one workspace's credential.
  bind(scope)                                        make it current for this context.
  current_scope()                                    the scope bound here, or None outside any workspace.

Scope: values are read when a workspace call begins, so replacing a credential
file takes effect at the next tool call or worker tick without a restart.
Errors name the workspace, the credential and the file, never the value.
"""

from __future__ import annotations

import os
import re
import stat
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

PROVIDER_VARIABLE = {
    "anthropic": "ANTHROPIC_API_KEY",
    "bedrock": "AWS_BEARER_TOKEN_BEDROCK",
}
_ALLOWED_KEYS = {"provider", "credential", "region"}
_CREDENTIAL_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


class WorkspaceCredentialError(RuntimeError):
    """A workspace's declared credential is malformed, missing, or unsafe to read."""


@dataclass(frozen=True)
class WorkspaceLLM:
    """One workspace's own provider and credential, resolved for use."""

    workspace_id: str | None
    provider: str
    credential: str
    region: str | None
    secret: str = field(repr=False)


@dataclass(frozen=True)
class LLMScope:
    """The workspace a context's LLM calls belong to; llm None means the shared credential.

    server_work marks development and setup work (simulated sessions, probes,
    command-line tools), which auth.require_workspace_credential does not refuse.
    """

    workspace_id: str | None
    llm: WorkspaceLLM | None
    server_work: bool = False


_CURRENT: ContextVar[LLMScope | None] = ContextVar("workspace_llm_scope", default=None)


def credentials_dir() -> Path:
    configured = os.getenv("OPAL_CREDENTIALS_DIR")
    if configured:
        return Path(configured).expanduser()
    return Path.home() / ".config" / "mycelium" / "credentials"


def resolve_workspace_llm(workspace_id: str | None, declaration: Any) -> WorkspaceLLM | None:
    """Return the workspace's resolved credential, or None when it declares none.

    Raises WorkspaceCredentialError when the declaration is malformed or the
    stored credential cannot be used; a workspace that names a credential
    never falls back to the server's shared one.
    """
    if declaration is None:
        return None
    where = f"workspace {workspace_id!r}" if workspace_id else "this project.yaml"
    checked = validate_declaration(declaration, where)
    secret = _read_credential_value(checked["credential"], PROVIDER_VARIABLE[checked["provider"]], where)
    return WorkspaceLLM(
        workspace_id=workspace_id,
        provider=checked["provider"],
        credential=checked["credential"],
        region=checked.get("region"),
        secret=secret,
    )


@contextmanager
def bind(scope: LLMScope) -> Iterator[None]:
    token = _CURRENT.set(scope)
    try:
        yield
    finally:
        _CURRENT.reset(token)


def current_scope() -> LLMScope | None:
    return _CURRENT.get()


def validate_declaration(declaration: Any, where: str) -> dict[str, str]:
    """Return the llm block with only its set keys, trimmed; raises WorkspaceCredentialError."""
    if not isinstance(declaration, dict):
        raise WorkspaceCredentialError(f"The llm block for {where} must be a mapping.")
    unknown = sorted(set(declaration) - _ALLOWED_KEYS)
    if unknown:
        raise WorkspaceCredentialError(
            f"The llm block for {where} has unknown keys {unknown}; "
            f"allowed keys are {sorted(_ALLOWED_KEYS)}."
        )
    provider = _optional_text(declaration, "provider", where)
    credential = _optional_text(declaration, "credential", where)
    region = _optional_text(declaration, "region", where)

    if provider not in PROVIDER_VARIABLE:
        raise WorkspaceCredentialError(
            f"The llm block for {where} must set provider to anthropic or bedrock, not {provider!r}."
        )
    if provider == "anthropic" and region:
        raise WorkspaceCredentialError(
            f"The llm block for {where} uses the Anthropic API; region applies only to bedrock."
        )
    if credential is None:
        raise WorkspaceCredentialError(f"The llm block for {where} must name a credential.")
    if not _CREDENTIAL_NAME.match(credential):
        raise WorkspaceCredentialError(
            f"The llm block for {where} names credential {credential!r}; a credential name "
            "may contain only letters, digits, '.', '_' and '-'."
        )
    checked = {"provider": provider, "credential": credential, "region": region}
    return {key: value for key, value in checked.items() if value is not None}


def _optional_text(declaration: dict, key: str, where: str) -> str | None:
    value = declaration.get(key)
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise WorkspaceCredentialError(f"The llm block for {where} has an empty or non-text {key}.")
    return value.strip()


def _read_credential_value(credential: str, variable: str, where: str) -> str:
    path = credentials_dir() / f"{credential}.env"
    if not path.is_file():
        raise WorkspaceCredentialError(
            f"{where.capitalize()} names credential {credential!r}, but {path} does not exist."
        )
    if os.name != "nt" and stat.S_IMODE(path.stat().st_mode) & 0o077:
        raise WorkspaceCredentialError(
            f"Credential file {path} for {where} can be read by other accounts on this machine. "
            f"Restrict it with: chmod 600 {path}"
        )
    value = _env_file_values(path).get(variable)
    if not value:
        raise WorkspaceCredentialError(
            f"Credential file {path} for {where} does not set {variable}."
        )
    return value


def _env_file_values(path: Path) -> dict[str, str]:
    """Parse KEY=VALUE lines; `export` prefixes and quotes are allowed, comments skipped."""
    values = {}
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.removeprefix("export ").split("=", 1)
        values[name.strip()] = value.strip().strip("'\"")
    return values
