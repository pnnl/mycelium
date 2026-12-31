"""
Workspace Context — per-tenant routing for knowledge store, sessions, and
session management.

One OPAL server process serves many workspaces. A workspace is a tenant:
  - production (real Jeff + Lummy)
  - a demo trial (demo-jeff-apr)
  - a Claude Chat test project (test-lipidomics-feature)
  - a sprint simulation run (sim/jeff_lummy_week1_20260422T1700)

Every stateful tool call carries a workspace_id. The server instantiates a
WorkspaceContext lazily on first use and caches it. Each workspace owns its
own KnowledgeStore and SessionManager; user state inside a workspace is keyed
by user_id as before.

Filesystem layout:
    $data_root/{workspace_id}/knowledge_store.jsonl
    $data_root/{workspace_id}/sessions/{user_id}/{session_id}.jsonl
    $data_root/{workspace_id}/events-orphaned.jsonl   (fallback; empty if healthy)

Data files (data/) and schemas (schemas/) stay global read-only inputs. They
are NOT per-workspace.
"""

from __future__ import annotations

import re
import inspect
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from opal.knowledge.knowledge_store import KnowledgeStore
from opal.project_config import ProjectConfig
from opal.session_integration import SessionManager


# Allow letters, digits, `-`, `_`, `.`, and `/` for categorization (e.g. "sim/foo").
# Explicitly forbid `..` segments and leading/trailing slashes.
_VALID_SEGMENT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
RETIRED_WORKSPACE_MARKER = "RETIRED"

# Federation-prep contract:
#   workspace_id and user_id are OPAQUE handles to the rest of the codebase.
#   Only this module parses them, and only for path-traversal validation —
#   never to infer org/tenant/role from the string. Identity decoding belongs
#   outside the core. If you find yourself splitting a user_id or workspace_id
#   to extract meaning, stop and route the meaning explicitly through config.


def validate_workspace_id(workspace_id: str) -> None:
    """Fail loudly if workspace_id is malformed or could escape the data root."""
    if not workspace_id or not isinstance(workspace_id, str):
        raise ValueError(
            "workspace_id is required. Set it in project_instructions.md and "
            "pass on every tool call."
        )
    if workspace_id.startswith("/") or workspace_id.endswith("/"):
        raise ValueError(
            f"workspace_id '{workspace_id}' cannot start or end with '/'."
        )
    segments = workspace_id.split("/")
    for seg in segments:
        if seg == ".." or seg == "." or not _VALID_SEGMENT.match(seg):
            raise ValueError(
                f"workspace_id '{workspace_id}' contains an invalid segment '{seg}'. "
                f"Segments must match [A-Za-z0-9][A-Za-z0-9._-]* and cannot be '.' or '..'."
            )


class RetiredWorkspaceError(ValueError):
    """Raised before a retired workspace can be constructed or reused."""


@dataclass
class WorkspaceContext:
    """All the per-workspace state the server needs to handle a tool call."""

    workspace_id: str
    root: Path
    store: KnowledgeStore
    session_mgr: SessionManager
    sessions_dir: Path
    data_dir: Path
    schema_dir: Path
    project_config: Any

    @property
    def store_path(self) -> Path:
        return self.store.store_path


def _resolve_workspace_root(data_root: Path, workspace_id: str) -> Path:
    """Resolve and validate the workspace root directory."""
    validate_workspace_id(workspace_id)
    root = (data_root / workspace_id).resolve()
    try:
        root.relative_to(data_root.resolve())
    except ValueError:
        raise ValueError(
            f"workspace_id '{workspace_id}' resolves outside data_root "
            f"{data_root.resolve()}."
        )
    return root


class WorkspaceRegistry:
    """Cache of live WorkspaceContexts, keyed by workspace_id.

    One per server process. Built lazily on first use. The registry itself
    is just a dict with a factory; nothing persists across process restarts
    except what's on disk (which is everything that matters).
    """

    def __init__(
        self,
        data_root: Path,
        *,
        build_tool_executors: Callable[..., dict[str, Callable[..., str]]],
        tool_definitions: list[dict],
        project_config: Any,
        distros_dir: Path | None = None,
        data_inputs_root: Path | None = None,
        schema_inputs_root: Path | None = None,
    ):
        self._data_root = data_root
        self._build_tool_executors = build_tool_executors
        self._tool_definitions = tool_definitions
        self._project_config = project_config
        self._distros_dir = distros_dir
        self._data_inputs_root = data_inputs_root
        self._schema_inputs_root = schema_inputs_root
        self._cache: dict[str, WorkspaceContext] = {}
        self._cache_lock = threading.RLock()
        self._construction_locks: dict[str, threading.Lock] = {}
        self._background_waker: Callable[[], None] | None = None

    def set_background_waker(self, callback: Callable[[], None]) -> None:
        """Wake the worker immediately when any workspace queues a task."""
        with self._cache_lock:
            self._background_waker = callback
            for context in self._cache.values():
                context.store.set_background_task_callback(callback)

    def _resolve_project_config(self, workspace_id: str) -> Any:
        """Pick the per-workspace project config.

        If `distros/<workspace_id>/project.yaml` exists, load a ProjectConfig
        from there. Otherwise fall back to the boot-time root config so dev /
        CI / single-project setups keep working unchanged.
        """
        self._reject_retired_workspace(workspace_id)
        if self._distros_dir is None:
            return self._project_config
        distro_dir = self._distros_dir / workspace_id
        if (distro_dir / "project.yaml").exists():
            return ProjectConfig(str(distro_dir))
        return self._project_config

    def reload_project_config(self, workspace_id: str) -> Any:
        """Re-read the project config from disk. Used by BackgroundWorker so
        editing `pollinate.daily_at` (or any other config field) moves the
        next scheduled run without a server restart. Always returns a fresh
        ProjectConfig — never a cached instance."""
        validate_workspace_id(workspace_id)
        self._reject_retired_workspace(workspace_id)
        if self._distros_dir is not None:
            distro_dir = self._distros_dir / workspace_id
            if (distro_dir / "project.yaml").exists():
                return ProjectConfig(str(distro_dir))
        return self.reload_root_project_config()

    def reload_root_project_config(self) -> Any:
        """Re-read the root project config when it is filesystem-backed."""
        project_root = getattr(self._project_config, "_root", None)
        if project_root is None:
            return self._project_config
        return ProjectConfig(str(project_root))

    @property
    def data_root(self) -> Path:
        return self._data_root

    def get_cached(self, workspace_id: str) -> WorkspaceContext | None:
        """Return an existing active context without constructing one."""
        validate_workspace_id(workspace_id)
        self._reject_retired_workspace(workspace_id)
        with self._cache_lock:
            return self._cache.get(workspace_id)

    def get(self, workspace_id: str) -> WorkspaceContext:
        """Return one lazily built context, serialized across first access."""
        validate_workspace_id(workspace_id)
        self._reject_retired_workspace(workspace_id)
        with self._cache_lock:
            cached = self._cache.get(workspace_id)
            if cached is not None:
                return cached
            construction_lock = self._construction_locks.setdefault(
                workspace_id,
                threading.Lock(),
            )

        with construction_lock:
            with self._cache_lock:
                cached = self._cache.get(workspace_id)
                if cached is not None:
                    return cached
            context = self._build_context(workspace_id)
            with self._cache_lock:
                if self._background_waker is not None:
                    context.store.set_background_task_callback(self._background_waker)
                self._cache[workspace_id] = context
                return context

    def _build_context(self, workspace_id: str) -> WorkspaceContext:
        """Construct one uncached context outside the registry-wide lock."""
        self._reject_retired_workspace(workspace_id)
        root = _resolve_workspace_root(self._data_root, workspace_id)
        root.mkdir(parents=True, exist_ok=True)
        sessions_dir = root / "sessions"
        sessions_dir.mkdir(parents=True, exist_ok=True)

        # Per-workspace input dirs. Auto-created so a fresh workspace can
        # ingest immediately; legacy single-root setups (no inputs roots
        # configured) collapse onto data_root for back-compat.
        if self._data_inputs_root is not None:
            data_dir = (self._data_inputs_root / workspace_id).resolve()
        else:
            data_dir = root / "data"
        if self._schema_inputs_root is not None:
            schema_dir = (self._schema_inputs_root / workspace_id).resolve()
        else:
            schema_dir = root / "schemas"
        data_dir.mkdir(parents=True, exist_ok=True)
        schema_dir.mkdir(parents=True, exist_ok=True)

        project_config = self._resolve_project_config(workspace_id)

        # Plumb hub_id from project config so every entry written through
        # this store records which hub authored it (federation-prep).
        store = KnowledgeStore(
            str(root / "knowledge_store.jsonl"),
            hub_id=getattr(project_config, "hub_id", "local"),
            workspace_id=workspace_id,
            data_dir=data_dir,
            browser_config=lambda: self.reload_project_config(workspace_id),
            federation_required=getattr(project_config, "raw", {}).get("enterprise_federation", {}).get("enabled") is True,
        )
        executor_kwargs = {"data_dir": str(data_dir), "schema_dir": str(schema_dir)}
        if "project_config" in inspect.signature(self._build_tool_executors).parameters:
            executor_kwargs["project_config"] = project_config
        executors = self._build_tool_executors(store, **executor_kwargs)

        session_mgr = SessionManager(
            knowledge_store=store,
            tool_executors=executors,
            tool_definitions=self._tool_definitions,
            sessions_dir=sessions_dir,
            project_config=project_config,
            schema_dir=schema_dir,
            workspace_id=workspace_id,
            workspace_root=root,
        )

        return WorkspaceContext(
            workspace_id=workspace_id,
            root=root,
            store=store,
            session_mgr=session_mgr,
            sessions_dir=sessions_dir,
            data_dir=data_dir,
            schema_dir=schema_dir,
            project_config=project_config,
        )

    def _reject_retired_workspace(self, workspace_id: str) -> None:
        if self._distros_dir is None:
            return
        marker = self._distros_dir / workspace_id / RETIRED_WORKSPACE_MARKER
        if marker.is_file():
            raise RetiredWorkspaceError(
                f"Workspace '{workspace_id}' is retired and cannot be accessed."
            )

    def known(self) -> list[str]:
        """List workspace_ids already instantiated in this process."""
        with self._cache_lock:
            return sorted(self._cache.keys())

    def discover_on_disk(self) -> list[str]:
        """Scan data_root for every workspace that has a knowledge_store.jsonl
        on disk. Returns workspace_ids relative to data_root, in stable order.

        Used by the background worker to find pending tasks in workspaces
        that aren't yet in the in-process cache (e.g. work queued by a
        previous server run, or by a different user's session)."""
        ids: list[str] = []
        for ks in self._data_root.glob("**/knowledge_store.jsonl"):
            rel = ks.parent.relative_to(self._data_root)
            ids.append(str(rel))
        return sorted(ids)

    def iter_contexts(self):
        """Yield (workspace_id, context) for every workspace on disk.
        Materialises any not yet in cache via .get(). Used by the
        background worker."""
        for ws_id in self.discover_on_disk():
            try:
                yield ws_id, self.get(ws_id)
            except (ValueError, OSError):
                continue
