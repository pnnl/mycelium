"""Define Mycelium's LLM schemas and workspace-bound tool executors.

Strategy: every installed capability has exactly one definition in
CAPABILITY_DEFINITIONS, while TOOL_DEFINITIONS projects the public audience.
Workspace-bound tools have one implementing closure built by
build_tool_executors; SessionRunner itself implements the four host-managed
lifecycle tools. The raw executor map additionally retains
``get_investigation_notebook`` for trusted internal compatibility; public
clients expose only its viewer-scoped ``get_context_evidence`` replacement.
Audience membership lives in ``capability_registry``; it derives the
investigator and read-only chat subsets without a parallel JSON registry.
``wrap_for_session`` bolts
auto-capture and session logging onto the raw closures without changing
their signatures, so SessionRunner (used by the simulator and CLI)
reproduces the production behavior. ``mcp_registration`` validates these
definitions against its wire interfaces and binds the same raw executors to
the public FastMCP surface. ``server.py`` only assembles those bindings.

Entry points:
  CAPABILITY_DEFINITIONS           installed tool-definition catalog.
  TOOL_DEFINITIONS                 public outer-agent projection.
  BACKGROUND_TOOL_DEFS             default investigator projection.
  build_tool_executors(store, ...) dict of workspace-bound public plus
                                   trusted-internal closures. Host-managed
                                   lifecycle tools are intentionally absent.
  wrap_for_session(executors, ...) add auto-capture + session log around
                                   the raw closures from build_tool_executors.
"""

from __future__ import annotations

import base64
import hashlib
import io
import ipaddress
import json
import logging
import os
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

log = logging.getLogger(__name__)


def _snapshot_data_dir(data_dir: str) -> dict[str, tuple[int, float]]:
    """Snapshot {rel_path: (size, mtime)} for every file under data_dir.

    Used by `run_python` to detect new or modified files after a snippet
    runs, so the executor can stamp agent-generated artifacts with
    pending_review=True (ADR-008). Returns {} if data_dir is missing.
    """
    snap: dict[str, tuple[int, float]] = {}
    if not os.path.isdir(data_dir):
        return snap
    for root, _dirs, files in os.walk(data_dir):
        for f in files:
            full = os.path.join(root, f)
            try:
                st = os.stat(full)
            except OSError:
                continue
            rel = os.path.relpath(full, data_dir)
            snap[rel] = (st.st_size, st.st_mtime)
    return snap


def _diff_snapshots(
    pre: dict[str, tuple[int, float]],
    post: dict[str, tuple[int, float]],
) -> list[str]:
    """Return relative paths that are new or modified between pre and post.
    Deletions are intentionally ignored — ADR-008 cares about agent
    creation/mutation, not removal."""
    changed: list[str] = []
    for rel, post_stat in post.items():
        if rel not in pre or pre[rel] != post_stat:
            changed.append(rel)
    return sorted(changed)

from opal.knowledge.knowledge_store import KnowledgeStore, revised_text
from opal.capability_registry import (
    CHAT,
    MCP_PUBLIC,
    background_capabilities,
    capabilities_for,
    normalize_specialist_finding,
    specialist_instructions,
)
from opal.knowledge.context_retrieval import get_context as resolve_context
from opal.agentic_analysis.image_inspection import (
    MAX_VISION_IMAGE_SIZE,
    inspect_image as inspect_workspace_image,
    is_supported_image_name,
    validate_image_bytes,
)
from opal.agentic_analysis.document_inspection import (
    inspect_document as inspect_workspace_document,
    validate_document_bytes,
)
from opal.agentic_analysis.literature_search import literature_search as run_literature_search
from opal.agentic_analysis.investigation_notebook import read_investigation_notebook
from opal.knowledge.project_memory import CONTEXT_PREFIX, build_project_memory_view
from opal.knowledge import mycelium_model
from opal.agentic_analysis.data_sensemaker import ingest_file, load_schema
from opal.agentic_analysis import file_profiles
from opal.agentic_analysis.task_executor import (
    differential_abundance,
    find_features_by_annotation,
    pca_analysis,
    pathway_enrichment,
    temporal_clustering,
    cross_omics_correlation,
)
from opal.agentic_analysis.analysis_capture import capture_analysis, analysis_input_scope, analysis_inputs_changed
from opal.agentic_analysis.artifact_contracts import missing_experiment_proposal_fields
from opal.networking.pollinate import run_pollinate_impl
from opal.knowledge.reference_enrichment import (
    enrich_reference_metadata,
    infer_dataset_derived_from,
    should_enrich_entry_type,
)
from opal.knowledge.tag_taxonomy import TAG_ENTRY_TYPE, normalize_tag
from opal.agentic_analysis import pathway_seeker


@dataclass(frozen=True)
class ImageBearingToolResult:
    """A tool result carrying real image bytes for a connected model to
    interpret, alongside the safe (image-byte-free) JSON text that gets
    logged, captured, and shown wherever only metadata belongs.

    Deliberately carries raw ingredients, not a pre-built wire value: the
    two places that consume this (the raw MCP wire path in
    mcp_registration.py, and the agent_loop path via wrap_for_session below)
    each build their own format-appropriate representation, since MCP's
    ImageContent and Anthropic's native tool_result image block are shaped
    differently. Every other tool keeps returning a plain str; only
    inspect_image(op='vision') produces this.
    """

    log_text: str
    image_bytes: bytes
    mime_type: str

    def model_content(self) -> list[dict]:
        """Return live model content; persist log_text instead of these pixel bytes."""
        return [
            {'type': 'text', 'text': self.log_text},
            {'type': 'image', 'source': {
                'type': 'base64', 'media_type': self.mime_type,
                'data': base64.b64encode(self.image_bytes).decode('ascii'),
            }},
        ]


_TASK_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")

# A full read lists the newest links that challenge or refine the record, each rationale cut short.
MAX_QUALIFYING_LINKS = 3
MAX_QUALIFYING_RATIONALE_CHARS = 300

SESSION_LIFECYCLE_TOOL_NAMES = frozenset({
    "session_start",
    "session_record_turn",
    "session_mark_idle",
    "session_end",
})


def get_context_evidence(
    store: KnowledgeStore,
    user_id: str,
    context_id: str,
    cells: str = "",
) -> str:
    """Return notebook evidence authorized by one visible context entry."""
    context = resolve_context(store, user_id, context_id)
    if "error" in context:
        return json.dumps(context, indent=2)

    canonical_context_id = context["context_id"]
    entry = context["entry"]
    metadata_value = entry.get("metadata")
    metadata = metadata_value if isinstance(metadata_value, dict) else {}
    notebook_path = metadata.get("notebook_path")
    if not notebook_path:
        return json.dumps({
            "context_id": canonical_context_id,
            "status": "no_evidence",
            "message": "Visible context entry advertises no investigation notebook.",
        }, indent=2)

    workspace_root = store.store_path.parent
    evidence = read_investigation_notebook(workspace_root, notebook_path, cells)
    if "error" in evidence:
        error = dict(evidence["error"])
        error["context_id"] = canonical_context_id
        return json.dumps({"error": error}, indent=2)

    return json.dumps({
        "context_id": canonical_context_id,
        "entry_id": entry["entry_id"],
        "task_id": metadata.get("task_id"),
        "notebook_path": notebook_path,
        "evidence": evidence,
    }, indent=2)


class DataPathEscapeError(ValueError):
    """A requested path resolves outside the workspace's own data directory."""


def _contains(base: str, candidate: str) -> bool:
    """True when `candidate` is `base` itself or sits underneath it.

    Compares normalised path expressions rather than realpath, so an operator's
    deliberate symlink inside the data directory (the documented way to share
    unchanged inputs across campaigns) still resolves, while a `..` in the
    requested string cannot climb out.
    """
    return candidate == base or candidate.startswith(base + os.sep)


def _resolve_data_path(file_path: str, data_dir: str) -> str:
    """Resolve a path against data_dir, refusing anything outside it.

    Every workspace-scoped tool routes through here, so this is the boundary
    that keeps one pilot out of another pilot's data — and out of host files
    such as the `.env` holding Bedrock credentials. A path that normalises
    outside `data_dir` raises `DataPathEscapeError` whether it got there by
    `..` or by being absolute.

    Tolerates the LLM passing the path *with* a leading data-dir component
    (e.g. 'data/proteomics/foo.csv' when data_dir is '/repo/data') — strips
    the redundant prefix instead of double-joining. The documented form in
    `project_instructions.md` and TaskScope descriptions uses 'data/...',
    so the LLM naturally reproduces that.
    """
    base = os.path.abspath(data_dir)

    if os.path.isabs(file_path):
        candidate = os.path.normpath(file_path)
        if not _contains(base, candidate):
            raise DataPathEscapeError(
                f"Path {file_path!r} is outside this workspace's data directory. "
                f"Use workspace_files(op='list') and pass a name relative to it."
            )
        if not os.path.exists(candidate):
            raise FileNotFoundError(f"Data file not found: {file_path}")
        return candidate

    data_basename = os.path.basename(os.path.normpath(data_dir))  # e.g. "data" or "<workspace_id>"
    parts = file_path.split(os.sep, 1)
    if parts[0] == data_basename:
        file_path = parts[1] if len(parts) > 1 else ""

    resolved = os.path.normpath(os.path.join(base, file_path))
    if not _contains(base, resolved):
        raise DataPathEscapeError(
            f"Path {file_path!r} escapes this workspace's data directory. "
            f"Use workspace_files(op='list') to see available files."
        )

    if not os.path.exists(resolved):
        # Tolerate the LLM prepending a literal "data/" — project_instructions.md
        # uses that prefix in examples. Strip it and retry once.
        if parts[0] == "data" and len(parts) > 1:
            retry = os.path.normpath(os.path.join(base, parts[1]))
            if _contains(base, retry) and os.path.exists(retry):
                return retry
        raise FileNotFoundError(
            f"Data file not found. Looked for {resolved!r} (input: {file_path!r}). "
            f"Use workspace_files(op='list') to see available files."
        )
    return resolved


# ---------------------------------------------------------------------------
# workspace_files — shared implementation for list/write/delete.
# Both the closure-based executor and the MCP @tool wrapper delegate here so
# the spec lives in one place. Raises with messages designed for verbatim
# chat surfacing; the caller is responsible for catching and JSON-shaping.
# ---------------------------------------------------------------------------

_WORKSPACE_FILES_SIZE_LIMIT = 26_214_400  # 25 MB
_URL_FETCH_EXTENSIONS = {
    ".csv", ".docx", ".json", ".md", ".pdf", ".tif", ".tiff", ".tsv", ".xls", ".xlsx",
}
_TABULAR_EXTENSIONS = {".csv", ".tsv", ".xls", ".xlsx"}
_DOCUMENT_EXTENSIONS = {".doc", ".docx", ".md", ".pdf", ".txt"}
_TEXT_WRITE_EXTENSIONS = {".csv", ".json", ".md", ".tsv", ".txt"}
_URL_FETCH_TIMEOUT_SECONDS = 20
_URL_FETCH_MAX_REDIRECTS = 5
_URL_FETCH_ALLOWED_HOSTS = {"docs.google.com", "drive.google.com"}
_URL_FETCH_ALLOWED_HOST_SUFFIXES = (".googleusercontent.com",)


def _validate_workspace_filename(filename) -> str:
    if not isinstance(filename, str) or not filename.strip():
        raise ValueError(
            "filename is required; got empty string. Provide a filename and retry."
        )
    if "\x00" in filename:
        raise ValueError(
            f"filename must not contain null bytes; got: {filename!r}. Rename and retry."
        )
    if "/" in filename or "\\" in filename or ".." in filename:
        raise ValueError(
            f"filename must not contain '/', '\\\\', or '..'; got: {filename}. "
            f"Rename and retry."
        )
    return filename


def _workspace_file_kind(filename: str) -> str:
    ext = os.path.splitext(filename)[1].lower()
    if is_supported_image_name(filename):
        return "image"
    if ext == ".json":
        return "graph"
    if ext in _TABULAR_EXTENSIONS:
        return "tabular"
    if ext in _DOCUMENT_EXTENSIONS:
        return "document"
    return "artifact"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _decode_workspace_file_content(name: str, content: str, encoding: str) -> bytes:
    ext = os.path.splitext(name)[1].lower()
    if encoding != "utf8":
        raise ValueError(
            "workspace_files op=write only accepts encoding='utf8'. "
            "For uploaded files, provide a public HTTPS URL and use "
            "workspace_files(op='fetch_url')."
        )
    if ext not in _TEXT_WRITE_EXTENSIONS:
        raise ValueError(
            f"{name} is not an inline text file type. Use "
            "workspace_files(op='fetch_url') with a public HTTPS URL for "
            "uploaded files."
        )
    return content.encode("utf-8")


def _normalize_workspace_fetch_url(url: str, filename: str) -> str:
    parsed = urllib.parse.urlparse(url)
    ext = os.path.splitext(filename)[1].lower()
    if parsed.netloc == "docs.google.com":
        parts = [part for part in parsed.path.split("/") if part]
        if len(parts) >= 3 and parts[0] == "document" and parts[1] == "d":
            if ext != ".docx":
                raise ValueError(
                    "Google Docs document links can only be fetched as .docx. "
                    "Choose a .docx filename or provide a direct HTTPS file URL."
                )
            doc_id = parts[2]
            return f"https://docs.google.com/document/d/{doc_id}/export?format=docx"
        if len(parts) >= 3 and parts[0] == "spreadsheets" and parts[1] == "d":
            formats = {".csv": "csv", ".tsv": "tsv", ".xlsx": "xlsx"}
            if ext not in formats:
                raise ValueError(
                    "Google Sheets links can only be fetched as .csv, .tsv, "
                    "or .xlsx. Choose one of those filenames or provide a "
                    "direct HTTPS file URL."
                )
            sheet_id = parts[2]
            return (
                f"https://docs.google.com/spreadsheets/d/{sheet_id}/export"
                f"?format={formats[ext]}"
            )
    if parsed.netloc == "drive.google.com":
        parts = [part for part in parsed.path.split("/") if part]
        if len(parts) >= 3 and parts[0] == "file" and parts[1] == "d":
            file_id = parts[2]
            return f"https://drive.google.com/uc?export=download&id={file_id}"
    return url


def _validate_public_https_url(url: str) -> None:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https":
        raise ValueError("workspace_files op=fetch_url only accepts HTTPS URLs.")
    if not parsed.hostname:
        raise ValueError("workspace_files op=fetch_url requires a URL hostname.")
    if parsed.username or parsed.password:
        raise ValueError("workspace_files op=fetch_url does not accept URL credentials.")
    hostname = parsed.hostname.lower()
    if not _is_allowed_fetch_host(hostname):
        raise ValueError(
            "workspace_files op=fetch_url only accepts public Google Docs, "
            "Google Sheets, or Google Drive download links."
        )
    _validate_public_hostname(hostname, parsed.port or 443)


def _is_allowed_fetch_host(hostname: str) -> bool:
    if hostname in _URL_FETCH_ALLOWED_HOSTS:
        return True
    return any(
        hostname.endswith(suffix)
        for suffix in _URL_FETCH_ALLOWED_HOST_SUFFIXES
    )


def _validate_public_hostname(hostname: str, port: int) -> None:
    try:
        addresses = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    except socket.gaierror as e:
        raise ValueError(f"could not resolve URL hostname {hostname!r}: {e}.")
    if not addresses:
        raise ValueError(f"could not resolve URL hostname {hostname!r}.")
    for _family, _type, _proto, _canonname, sockaddr in addresses:
        ip = ipaddress.ip_address(sockaddr[0])
        if (
            ip.is_loopback
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_private
            or ip.is_reserved
            or ip.is_unspecified
        ):
            raise ValueError(
                f"URL hostname {hostname!r} resolves to non-public address {ip}."
            )


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _open_url_no_redirect(request: urllib.request.Request, timeout: int):
    opener = urllib.request.build_opener(_NoRedirectHandler)
    return opener.open(request, timeout=timeout)


def _fetch_workspace_file_url(url: str, filename: str) -> tuple[bytes, str, str]:
    current_url = _normalize_workspace_fetch_url(url, filename)
    for _redirect_count in range(_URL_FETCH_MAX_REDIRECTS + 1):
        _validate_public_https_url(current_url)
        request = urllib.request.Request(
            current_url,
            headers={"User-Agent": "Mycelium workspace_files/1.0"},
        )
        try:
            with _open_url_no_redirect(request, timeout=_URL_FETCH_TIMEOUT_SECONDS) as response:
                return _read_workspace_url_response(response, current_url)
        except urllib.error.HTTPError as e:
            if e.code not in {301, 302, 303, 307, 308}:
                raise ValueError(f"URL fetch failed with HTTP {e.code}: {e.reason}.")
            location = e.headers.get("Location")
            if not location:
                raise ValueError(f"URL fetch returned HTTP {e.code} without Location.")
            current_url = urllib.parse.urljoin(current_url, location)
    raise ValueError("URL fetch followed too many redirects.")


def _read_workspace_url_response(response, final_url: str) -> tuple[bytes, str, str]:
    content_type = response.headers.get("Content-Type", "")
    length = response.headers.get("Content-Length")
    if length and int(length) > _WORKSPACE_FILES_SIZE_LIMIT:
        raise ValueError(
            f"URL file size {length} bytes exceeds 25 MB limit "
            f"({_WORKSPACE_FILES_SIZE_LIMIT} bytes)."
        )
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = response.read(1024 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > _WORKSPACE_FILES_SIZE_LIMIT:
            raise ValueError(
                f"URL file size exceeds 25 MB limit "
                f"({_WORKSPACE_FILES_SIZE_LIMIT} bytes)."
            )
        chunks.append(chunk)
    return b"".join(chunks), final_url, content_type


def _validate_fetched_workspace_file(name: str, data: bytes, content_type: str) -> None:
    _validate_workspace_fetch_extension(name)
    if not data:
        raise ValueError("URL fetch returned an empty file.")
    if "text/html" in content_type.lower() or _looks_like_html(data):
        raise ValueError(
            "URL fetch returned HTML instead of the requested file. "
            "Check that the link is public and directly downloadable."
        )
    ext = os.path.splitext(name)[1].lower()
    if is_supported_image_name(name):
        validate_image_bytes(name, data)
        return
    if ext in {".csv", ".md", ".tsv"}:
        data.decode("utf-8")
        return
    if ext == ".json":
        json.loads(data.decode("utf-8-sig"))
        return
    if ext == ".xls":
        if not data.startswith(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"):
            raise ValueError("URL fetch did not return a valid .xls file.")
        return
    if ext == ".xlsx":
        _validate_zip_member(data, "xl/workbook.xml", ".xlsx")
        return
    if ext == ".docx":
        _validate_zip_member(data, "word/document.xml", ".docx")
        return
    if ext == ".pdf":
        validate_document_bytes(name, data)
        return


def _validate_workspace_fetch_extension(name: str) -> None:
    ext = os.path.splitext(name)[1].lower()
    if ext not in _URL_FETCH_EXTENSIONS:
        allowed = ", ".join(sorted(_URL_FETCH_EXTENSIONS))
        raise ValueError(
            f"{name} has unsupported upload extension {ext!r}. "
            f"Allowed URL upload extensions: {allowed}."
        )


def _looks_like_html(data: bytes) -> bool:
    prefix = data[:512].lstrip().lower()
    return prefix.startswith(b"<!doctype html") or prefix.startswith(b"<html")


def _validate_zip_member(data: bytes, required_member: str, extension: str) -> None:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            names = set(archive.namelist())
    except zipfile.BadZipFile as e:
        raise ValueError(f"URL fetch did not return a valid {extension} file: {e}.")
    if "[Content_Types].xml" not in names or required_member not in names:
        raise ValueError(f"URL fetch did not return a valid {extension} file.")


def _write_workspace_file(
    *,
    data_dir: str,
    name: str,
    data: bytes,
    encoding: str,
    user_id: str | None,
    transfer: str,
    source_url: str | None = None,
) -> str:
    if len(data) > _WORKSPACE_FILES_SIZE_LIMIT:
        raise ValueError(
            f"file size {len(data)} bytes exceeds 25 MB limit "
            f"({_WORKSPACE_FILES_SIZE_LIMIT} bytes). Reduce file size and retry."
        )
    os.makedirs(data_dir, exist_ok=True)
    target = os.path.join(data_dir, name)
    if os.path.exists(target):
        raise FileExistsError(
            f"{name} already exists in workspace. Delete it first via "
            f"workspace_files(op='delete'), or upload under a different name."
        )
    with open(target, "xb") as fh:
        fh.write(data)
    result = {
        "path":       target,
        "owner":      user_id or "",
        "size_bytes": len(data),
        "sha256":     _sha256_bytes(data),
        "encoding":   encoding,
        "transfer":   transfer,
        "written_at": datetime.now(timezone.utc).isoformat(),
    }
    if source_url:
        result["source_url"] = _redact_url_for_log(source_url)
    return json.dumps(result, indent=2)


def _redact_url_for_log(url: str) -> str:
    """Keep the scheme and network location; an unparseable URL becomes a marker so its call is still logged."""
    try:
        parsed = urllib.parse.urlparse(url)
    except ValueError:
        return "<unparseable URL>"
    return urllib.parse.urlunparse((parsed.scheme, parsed.netloc, "", "", "", ""))


def _list_workspace_files(data_dir: str, schema_dir: str) -> list[dict]:
    files: list[dict] = []
    for root, _dirs, filenames in os.walk(data_dir):
        for f in sorted(filenames):
            if f.startswith("schema__") or f.startswith("~$"):
                continue
            if f in {".DS_Store"}:
                continue
            rel_path = os.path.relpath(os.path.join(root, f), data_dir)
            full_path = os.path.join(root, f)
            kind = _workspace_file_kind(f)
            if kind == "tabular":
                schema_name = f"schema__{os.path.splitext(f)[0]}.json"
                has_schema = os.path.exists(os.path.join(schema_dir, schema_name))
            else:
                has_schema = False
            sha256_hex = _sha256_file(full_path)
            files.append({
                "file":       rel_path,
                "kind":       kind,
                "has_schema": has_schema,
                # profile_state is domain-neutral (unlike has_schema, which
                # is tabular-only) — every file gets one, per the file
                # profile lifecycle in opal.agentic_analysis.file_profiles.
                "profile_state": file_profiles.state_for_hash(sha256_hex, schema_dir=schema_dir),
                "size_bytes": os.path.getsize(full_path),
                "sha256":     sha256_hex,
                "modified_at": datetime.fromtimestamp(
                    os.path.getmtime(full_path), timezone.utc
                ).isoformat(),
            })
    files.sort(key=lambda x: x["file"])
    return files


def workspace_files_op(
    op: str,
    *,
    data_dir: str,
    schema_dir: str,
    filename: str | None = None,
    new_filename: str | None = None,
    content: str | None = None,
    encoding: str | None = None,
    url: str | None = None,
    expected_sha256: str | None = None,
    user_id: str | None = None,
) -> str:
    """Execute the workspace_files tool. Returns a JSON-encoded result.

    Caller-supplied `op` selects the operation; required args per op:
        list         → none
        write        → filename, content, encoding ("utf8")
        fetch_url    → filename, url
        rename       → filename, new_filename
        delete       → filename

    Exceptions are raised with user-facing messages, intended to be relayed
    verbatim by the chat agent.
    """
    if op == "list":
        return json.dumps(_list_workspace_files(data_dir, schema_dir), indent=2)

    if op == "write":
        if filename is None or content is None or encoding is None:
            raise ValueError(
                "workspace_files op=write requires filename, content, and encoding."
            )
        name = _validate_workspace_filename(filename)
        data = _decode_workspace_file_content(name, content, encoding)
        return _write_workspace_file(
            data_dir=data_dir,
            name=name,
            data=data,
            encoding=encoding,
            user_id=user_id,
            transfer="inline",
        )

    if op == "fetch_url":
        if filename is None or url is None:
            raise ValueError(
                "workspace_files op=fetch_url requires filename and url."
            )
        name = _validate_workspace_filename(filename)
        _validate_workspace_fetch_extension(name)
        data, final_url, content_type = _fetch_workspace_file_url(url, name)
        _validate_fetched_workspace_file(name, data, content_type)
        actual_sha256 = _sha256_bytes(data)
        if expected_sha256 and expected_sha256.lower() != actual_sha256:
            raise ValueError(
                f"downloaded file SHA-256 {actual_sha256} does not match "
                f"expected_sha256 {expected_sha256.lower()}."
            )
        return _write_workspace_file(
            data_dir=data_dir,
            name=name,
            data=data,
            encoding="url",
            user_id=user_id,
            transfer="url",
            source_url=final_url,
        )

    if op == "rename":
        if filename is None or new_filename is None:
            raise ValueError(
                "workspace_files op=rename requires filename and new_filename."
            )
        old_name = _validate_workspace_filename(filename)
        new_name = _validate_workspace_filename(new_filename)
        source = os.path.join(data_dir, old_name)
        target = os.path.join(data_dir, new_name)
        if not os.path.exists(source):
            raise FileNotFoundError(
                f"{old_name} does not exist in workspace; nothing to rename."
            )
        if os.path.exists(target):
            raise FileExistsError(
                f"{new_name} already exists in workspace. Choose a different name "
                "or delete the destination first."
            )
        os.replace(source, target)
        return json.dumps({
            "old_path":    source,
            "new_path":    target,
            "renamed_at":  datetime.now(timezone.utc).isoformat(),
            "size_bytes":  os.path.getsize(target),
            "sha256":      _sha256_file(target),
        }, indent=2)

    if op == "delete":
        if filename is None:
            raise ValueError("workspace_files op=delete requires filename.")
        name = _validate_workspace_filename(filename)
        target = os.path.join(data_dir, name)
        if not os.path.exists(target):
            raise FileNotFoundError(
                f"{name} does not exist in workspace; nothing to delete."
            )
        size_bytes = os.path.getsize(target)
        sha256 = _sha256_file(target)
        os.remove(target)
        return json.dumps({
            "path":       target,
            "deleted_at": datetime.now(timezone.utc).isoformat(),
            "size_bytes": size_bytes,
            "sha256":     sha256,
        }, indent=2)

    raise ValueError(
        "workspace_files op must be 'list', 'write', 'fetch_url', "
        f"'rename', or 'delete'; got: {op!r}."
    )


def file_profile_op(
    op: str,
    file_path: str,
    *,
    data_dir: str,
    schema_dir: str,
    profile_json: str | None = None,
    corrections_json: str | None = None,
    user_id: str | None = None,
) -> str:
    """Execute the file_profile tool. Returns a JSON-encoded result.

    Caller-supplied `op` selects the operation; required args per op:
        get         → none beyond file_path
        save_draft  → profile_json (the full envelope, as JSON)
        confirm     → user_id; corrections_json optional (may be empty to
                       confirm the profile as inferred)
        candidates  → none beyond file_path

    Resolves file_path via _resolve_data_path and delegates all envelope
    persistence/validation to opal.agentic_analysis.file_profiles — this function only does
    path resolution, JSON (de)serialization, and op dispatch.
    """
    resolved = _resolve_data_path(file_path, data_dir)

    if op == "get":
        profile = file_profiles.get(resolved, schema_dir=schema_dir)
        if profile is None:
            return json.dumps({"status": "uninspected", "file": file_path})
        return json.dumps(profile, indent=2)

    if op == "candidates":
        return json.dumps(
            file_profiles.candidates(resolved, schema_dir=schema_dir), indent=2
        )

    if op == "save_draft":
        if not profile_json:
            raise ValueError("file_profile op=save_draft requires profile_json.")
        profile = json.loads(profile_json)
        saved = file_profiles.save_draft(resolved, profile, schema_dir=schema_dir)
        return json.dumps(saved, indent=2)

    if op == "confirm":
        if not user_id:
            raise ValueError("file_profile op=confirm requires user_id.")
        corrections = json.loads(corrections_json) if corrections_json else {}
        confirmed = file_profiles.confirm(
            resolved, corrections, user_id, schema_dir=schema_dir
        )
        return json.dumps(confirmed, indent=2)

    raise ValueError(
        "file_profile op must be 'get', 'save_draft', 'confirm', or "
        f"'candidates'; got: {op!r}."
    )


def ingest_tabular_file(
    file_path: str,
    *,
    schema_dir: str,
) -> dict:
    """Ingest with the confirmed exact-hash profile's bounded read plan."""
    read_plan = file_profiles.confirmed_tabular_read_plan(
        file_path,
        schema_dir=schema_dir,
    )
    return ingest_file(file_path, data_dir=schema_dir, read_plan=read_plan)


def load_tabular_schema(
    file_path: str,
    *,
    schema_dir: str,
    ingest_if_missing: bool = False,
) -> dict:
    """Load and reconcile a schema against the confirmed exact-hash read plan."""
    read_plan = file_profiles.confirmed_tabular_read_plan(
        file_path,
        schema_dir=schema_dir,
    )
    try:
        return load_schema(
            file_path,
            data_dir=schema_dir,
            read_plan=read_plan,
        )
    except FileNotFoundError:
        if not ingest_if_missing:
            raise
        return ingest_file(file_path, data_dir=schema_dir, read_plan=read_plan)


def reconcile_confirmed_tabular_schema(
    file_path: str,
    *,
    schema_dir: str,
) -> None:
    """Refuse analysis when the cached schema and effective read identity differ.

    Analysis lanes never regenerate schemas because ingestion may call the LLM.
    The caller must use analyze_schema, whose long-running lane owns that work.
    """
    read_plan = file_profiles.confirmed_tabular_read_plan(
        file_path,
        schema_dir=schema_dir,
    )
    try:
        load_schema(
            file_path,
            data_dir=schema_dir,
            read_plan=read_plan,
            reingest_on_mismatch=False,
        )
    except FileNotFoundError:
        if read_plan is not None:
            raise


def write_browser_uploaded_workspace_file(
    *,
    data_dir: str,
    filename: str,
    data: bytes,
    user_id: str | None = None,
    content_type: str = "",
) -> str:
    """Validate and write bytes uploaded through Mycelium's browser upload page."""
    name = _validate_workspace_filename(filename)
    _validate_workspace_fetch_extension(name)
    _validate_fetched_workspace_file(name, data, content_type)
    return _write_workspace_file(
        data_dir=data_dir,
        name=name,
        data=data,
        encoding="browser",
        user_id=user_id,
        transfer="browser",
    )


# ---------------------------------------------------------------------------
# Raw executor factory — one per workspace, closed over its store.
# ---------------------------------------------------------------------------

def _project_sheet_summary(sheet: dict) -> dict:
    """Compact per-sheet view for analyze_schema. Skips column-level detail."""
    return {
        "sheet":              sheet.get("sheet"),
        "purpose":            sheet.get("purpose", ""),
        "status":             sheet.get("status", "unknown"),
        "data_type":          sheet.get("data_type", "unknown"),
        "n_columns":          sheet.get("n_columns", 0),
        "n_features":         sheet.get("n_features", 0),
        "n_samples":          sheet.get("n_samples", 0),
        "value_column_kind":   _sheet_value_column_kind(sheet),
        "count_note":          _sheet_count_note(sheet),
        "conditions":         sheet.get("conditions") or [],
        "timepoints":         sheet.get("timepoints") or [],
        "annotation_columns": sheet.get("annotation_columns") or [],
    }


def _project_sheet_detail(sheet: dict) -> dict:
    """Per-sheet view for get_schema. Includes feature_id_column + roles."""
    return {
        "sheet":             sheet.get("sheet"),
        "purpose":           sheet.get("purpose", ""),
        "status":            sheet.get("status", "unknown"),
        "data_type":         sheet.get("data_type", "unknown"),
        "feature_id_column": sheet.get("feature_id_column"),
        "columns":           sheet.get("columns") or {},
        "conditions":        sheet.get("conditions") or [],
        "timepoints":        sheet.get("timepoints") or [],
        "n_features":        sheet.get("n_features", 0),
        "n_samples":         sheet.get("n_samples", 0),
        "value_column_kind":  _sheet_value_column_kind(sheet),
        "count_note":         _sheet_count_note(sheet),
        "notes":             sheet.get("notes", ""),
    }


def _sheet_value_column_kind(sheet: dict) -> str:
    sample_columns = sheet.get("sample_columns") or []
    names = [str(col.get("name", "")) for col in sample_columns if isinstance(col, dict)]
    if not names:
        return "none"

    summary_prefixes = ("Count_", "Mean_", "log2_Fold_change_", "Adj_P_value_")
    summary_columns = [name for name in names if name.startswith(summary_prefixes)]
    if summary_columns and len(summary_columns) >= max(1, len(names) // 2):
        return "summary_or_statistical_result_columns"
    return "replicate_sample_measurement_columns"


def _sheet_count_note(sheet: dict) -> str:
    n_samples = int(sheet.get("n_samples") or 0)
    kind = _sheet_value_column_kind(sheet)
    if kind == "summary_or_statistical_result_columns":
        return (
            f"n_samples={n_samples} counts value-like result columns on this "
            "comparison sheet, not independent biological sample columns."
        )
    if kind == "replicate_sample_measurement_columns":
        return f"n_samples={n_samples} counts replicate-level sample measurement columns."
    return "No recognizable sample measurement columns."


def validate_store_write_type(entry_type: str) -> None:
    """Reject direct tool writes to the scheduler-owned execution queue."""
    if entry_type == "background_task":
        raise ValueError(
            "background_task is reserved for the scheduler. Record deferred requests "
            "with session_record_turn or as an open_question with timing constraints; "
            "session review queues executable work when permitted."
        )


def _parse_derived_from(derived_from: str) -> list[str]:
    """Split a comma-separated derived_from string into bare entry-id refs.

    Strips a leading ``ctx:`` from each ref so keys returned by get_context/
    get_project_memory/search_findings/get_finding can be passed straight
    through; store.write_entry still rejects whatever doesn't resolve to a
    real entry.
    """
    if not derived_from:
        return []
    refs = [r.strip() for r in derived_from.split(",") if r.strip()]
    return [r[len(CONTEXT_PREFIX):] if r.startswith(CONTEXT_PREFIX) else r for r in refs]


def build_tool_executors(
    store: KnowledgeStore,
    *,
    data_dir: str,
    schema_dir: str,
    project_config=None,
) -> dict[str, Callable[..., str]]:
    """Build raw executors for installed public and specialist capabilities.

    Each returned callable takes the same parameters as the matching
    CAPABILITY_DEFINITIONS entry and returns a JSON string. Executors are raw:
    no auto-capture, no tool-call logging. Wrap them with wrap_for_session
    when driving an agent loop that should behave like production.
    """
    enabled_specialist_packs = (
        getattr(project_config, "specialist_capability_packs", None)
        if project_config is not None
        else None
    )
    background_capabilities(enabled_specialist_packs)

    # --- Workspace file ops (list / write / delete) ---

    def _exec_workspace_files(
        op: str,
        filename: str | None = None,
        new_filename: str | None = None,
        content: str | None = None,
        encoding: str | None = None,
        url: str | None = None,
        expected_sha256: str | None = None,
        user_id: str | None = None,
    ) -> str:
        return workspace_files_op(
            op,
            data_dir=data_dir,
            schema_dir=schema_dir,
            filename=filename,
            new_filename=new_filename,
            content=content,
            encoding=encoding,
            url=url,
            expected_sha256=expected_sha256,
            user_id=user_id,
        )

    def _exec_inspect_image(
        file_path: str,
        op: str = "metadata",
        series_index: int = 0,
        plane_index: int = 0,
        thumbnail_size: int = 256,
        image_size: int = MAX_VISION_IMAGE_SIZE,
    ) -> str | ImageBearingToolResult:
        resolved = _resolve_data_path(file_path, data_dir)
        preview_dir = store.store_path.parent / "image_previews"
        result_json = inspect_workspace_image(
            resolved,
            op=op,
            series_index=series_index,
            plane_index=plane_index,
            thumbnail_size=thumbnail_size,
            image_size=image_size,
            preview_dir=preview_dir,
        )
        if op != "vision":
            return result_json
        vision_image = json.loads(result_json).get("vision_image")
        if not vision_image:
            # image_inspection already reported the failure as text (bad
            # selection, resource limit, malformed file, ...) -- nothing to
            # attach, so this stays a plain text result like any other op.
            return result_json
        image_bytes = Path(vision_image["path"]).read_bytes()
        return ImageBearingToolResult(
            log_text=result_json, image_bytes=image_bytes, mime_type="image/png",
        )

    def _exec_inspect_document(
        file_path: str,
        op: str = "metadata",
        page_start: int = 1,
        page_end: int = 0,
        element_start: int = 0,
        element_end: int = 0,
    ) -> str:
        resolved = _resolve_data_path(file_path, data_dir)
        return inspect_workspace_document(
            resolved,
            op=op,
            page_start=page_start,
            page_end=page_end,
            element_start=element_start,
            element_end=element_end,
        )

    def _exec_get_upload_link(user_id: str | None = None) -> str:
        base_url = os.environ.get("OPAL_PUBLIC_BASE_URL", "").strip()
        secret = os.environ.get("OPAL_UPLOAD_TOKEN_SECRET", "").strip()
        if not base_url or not secret:
            return json.dumps({
                "error": (
                    "get_upload_link requires OPAL_PUBLIC_BASE_URL and "
                    "OPAL_UPLOAD_TOKEN_SECRET in this non-server runtime. "
                    "Use the MCP server tool in production."
                )
            })
        from opal.web_companion import (
            UPLOAD_TOKEN_TTL_SECONDS,
            build_upload_url,
            make_upload_token,
        )
        workspace_id = ""
        if project_config is not None:
            workspace_id = (
                getattr(project_config, "raw", {}).get("project", {}).get("workspace_id", "")
            )
        token = make_upload_token(
            secret=secret,
            workspace_id=workspace_id,
            user_id=user_id or "",
        )
        return json.dumps({
            "upload_url": build_upload_url(base_url, token),
            "expires_in_seconds": UPLOAD_TOKEN_TTL_SECONDS,
            "workspace_id": workspace_id,
            "user_id": user_id or "",
            "message": (
                "Send this URL to the user. Tell them to click Visit Site if "
                "an ngrok warning appears, upload the file, close the upload "
                "tab after success, and return to chat. When they return, call "
                "workspace_files(op='list') and use modified_at to identify "
                "the latest upload instead of asking for the filename."
            ),
        }, indent=2)

    def _exec_get_download_link(filename: str, user_id: str | None = None) -> str:
        base_url = os.environ.get("OPAL_PUBLIC_BASE_URL", "").strip()
        secret = os.environ.get("OPAL_UPLOAD_TOKEN_SECRET", "").strip()
        if not base_url or not secret:
            return json.dumps({
                "error": (
                    "get_download_link requires OPAL_PUBLIC_BASE_URL and "
                    "OPAL_UPLOAD_TOKEN_SECRET in this non-server runtime. "
                    "Use the MCP server tool in production."
                )
            })
        from opal.web_companion import (
            UPLOAD_TOKEN_TTL_SECONDS,
            build_download_url,
            make_download_token,
        )
        workspace_id = ""
        if project_config is not None:
            workspace_id = (
                getattr(project_config, "raw", {}).get("project", {}).get("workspace_id", "")
            )
        token = make_download_token(
            secret=secret,
            workspace_id=workspace_id,
            user_id=user_id or "",
            filename=filename,
        )
        return json.dumps({
            "download_url": build_download_url(base_url, token),
            "expires_in_seconds": UPLOAD_TOKEN_TTL_SECONDS,
            "workspace_id": workspace_id,
            "user_id": user_id or "",
            "filename": filename,
            "message": (
                "Send this URL to the user. Tell them to click Visit Site if "
                "an ngrok warning appears. The browser will download the file directly."
            ),
        }, indent=2)

    def _exec_get_file_explorer_link(user_id: str | None = None) -> str:
        base_url = os.environ.get("OPAL_PUBLIC_BASE_URL", "").strip()
        secret = os.environ.get("OPAL_UPLOAD_TOKEN_SECRET", "").strip()
        if not base_url or not secret:
            return json.dumps({
                "error": (
                    "get_file_explorer_link requires OPAL_PUBLIC_BASE_URL and "
                    "OPAL_UPLOAD_TOKEN_SECRET in this non-server runtime. "
                    "Use the MCP server tool in production."
                )
            })
        from opal.web_companion import (
            UPLOAD_TOKEN_TTL_SECONDS,
            build_file_explorer_url,
            make_file_explorer_token,
        )
        workspace_id = ""
        if project_config is not None:
            workspace_id = (
                getattr(project_config, "raw", {}).get("project", {}).get("workspace_id", "")
            )
        token = make_file_explorer_token(
            secret=secret,
            workspace_id=workspace_id,
            user_id=user_id or "",
        )
        file_explorer_url = build_file_explorer_url(base_url, token)
        markdown_link = f"[Open Mycelium file explorer]({file_explorer_url})"
        return json.dumps({
            "file_explorer_url": file_explorer_url,
            "markdown_link": markdown_link,
            "expires_in_seconds": UPLOAD_TOKEN_TTL_SECONDS,
            "workspace_id": workspace_id,
            "user_id": user_id or "",
            "message": (
                "Send markdown_link to the user exactly as returned. Do not "
                "shorten, rewrite, or strip the /files?t= token from the URL. "
                "Tell them to click Visit Site if an ngrok warning appears. "
                "They can upload, browse, download, rename, and delete "
                "workspace files in the browser."
            ),
        }, indent=2)

    # --- Ingestion ---

    def _exec_analyze_schema(file_path: str) -> str:
        resolved = _resolve_data_path(file_path, data_dir)
        schema = ingest_tabular_file(resolved, schema_dir=schema_dir)
        return json.dumps({
            "file": schema["file"],
            "sheets": [_project_sheet_summary(s) for s in schema["sheets"]],
        }, indent=2)

    def _exec_confirm_schema(
        file_path: str,
        column_role_overrides: str = "",
        sheet: str = "",
        user_id: str = "",
    ) -> str:
        resolved = _resolve_data_path(file_path, data_dir)
        schema = load_tabular_schema(
            resolved,
            schema_dir=schema_dir,
            ingest_if_missing=True,
        )
        overrides = json.loads(column_role_overrides) if column_role_overrides else {}
        target = None
        if overrides:
            usable = [
                candidate
                for candidate in schema["sheets"]
                if candidate.get("status") in ("ok", "no_recognizable_samples")
            ]
            if sheet:
                matches = [candidate for candidate in usable if candidate.get("sheet") == sheet]
                if not matches:
                    raise ValueError(
                        f"Sheet {sheet!r} not found in {schema['file']}. "
                        f"Available: {[candidate['sheet'] for candidate in usable]}"
                    )
                target = matches[0]
            elif len(usable) == 1:
                target = usable[0]
            else:
                raise ValueError(
                    f"{schema['file']} has multiple usable sheets "
                    f"{[candidate['sheet'] for candidate in usable]}; "
                    "pass sheet= to target overrides."
                )
            columns = target.setdefault("columns", {})
            for column_name, role in overrides.items():
                if role not in ("feature_id", "sample_value", "annotation"):
                    raise ValueError(f"Invalid role {role!r} for column {column_name!r}")
                columns[column_name] = {"role": role}
                if role == "feature_id":
                    target["feature_id_column"] = column_name
                    target["feature_index_name"] = column_name

        schema["confirmed"] = True
        schema["confirmed_by"] = user_id
        schema["confirmed_at"] = datetime.now(timezone.utc).isoformat()
        schema_path = os.path.join(
            schema_dir,
            f"schema__{os.path.splitext(os.path.basename(resolved))[0]}.json",
        )
        with open(schema_path, "w") as schema_file:
            json.dump(schema, schema_file, indent=2)
        return json.dumps({
            "file": schema["file"],
            "confirmed": True,
            "overrides_applied": list(overrides),
            "target_sheet": target["sheet"] if target is not None else None,
        })

    def _exec_get_schema(file_path: str) -> str:
        """Return the schema for a data file. Lazily ingests if missing.

        Schema-first contract: agents call this before any analysis tool to
        learn column roles (feature_id, sample_value, annotation), the
        feature_id_column to use, and the inferred experimental design.
        Includes `confirmed` flag — if false, the role inferences are drafts.

        Multi-sheet xlsx files return all sheets in `sheets[]`. Analysis tools
        pick the right one from the schema's metadata (or via an explicit
        `sheet=` arg) — agents should never assume a multi-sheet file
        collapses to a single set of conditions/columns.
        """
        resolved = _resolve_data_path(file_path, data_dir)
        schema = load_tabular_schema(
            resolved,
            schema_dir=schema_dir,
            ingest_if_missing=True,
        )
        return json.dumps({
            "file":      schema.get("file"),
            "confirmed": schema.get("confirmed", False),
            "sheets": [_project_sheet_detail(s) for s in schema["sheets"]],
        }, indent=2)

    def _exec_file_profile(
        op: str,
        file_path: str,
        profile_json: str = "",
        corrections_json: str = "",
        user_id: str = "",
    ) -> str:
        return file_profile_op(
            op, file_path,
            data_dir=data_dir, schema_dir=schema_dir,
            profile_json=profile_json or None,
            corrections_json=corrections_json or None,
            user_id=user_id or None,
        )

    # --- Analysis (schema-driven) ---

    def _exec_run_pca(file_path: str, n_components: int = 2, sheet: str = "") -> str:
        resolved = _resolve_data_path(file_path, data_dir)
        reconcile_confirmed_tabular_schema(resolved, schema_dir=schema_dir)
        return json.dumps(
            pca_analysis(resolved, int(n_components), schema_dir=schema_dir,
                         sheet=sheet or None),
            indent=2,
        )

    def _exec_run_differential(
        file_path: str, condition_a: str, condition_b: str, sheet: str = "",
    ) -> str:
        resolved = _resolve_data_path(file_path, data_dir)
        reconcile_confirmed_tabular_schema(resolved, schema_dir=schema_dir)
        return json.dumps(
            differential_abundance(
                resolved, condition_a, condition_b,
                schema_dir=schema_dir, sheet=sheet or None,
            )[:50],
            indent=2,
        )

    def _exec_run_enrichment(
        annotation_file: str,
        protein_ids_json: str = "",
        protein_ids_file: str = "",
        annotation_column: str = "goName",
        sheet: str = "",
    ) -> str:
        resolved = _resolve_data_path(annotation_file, data_dir)
        reconcile_confirmed_tabular_schema(resolved, schema_dir=schema_dir)
        if protein_ids_json:
            protein_ids = json.loads(protein_ids_json)
        elif protein_ids_file:
            ids_path = _resolve_data_path(protein_ids_file, data_dir)
            with open(ids_path, encoding="utf-8") as handle:
                protein_ids = json.load(handle)
        else:
            raise ValueError(
                "Provide protein_ids_json or protein_ids_file. For a large "
                "feature set, write a JSON list and pass its path."
            )
        if not isinstance(protein_ids, list):
            raise ValueError("The enrichment protein IDs must be a JSON list.")
        return json.dumps(
            pathway_enrichment(
                protein_ids, resolved, annotation_column,
                schema_dir=schema_dir, sheet=sheet or None,
            )[:30],
            indent=2,
        )

    def _exec_find_features_by_annotation(
        annotation_file: str,
        query_terms_json: str,
        annotation_columns_json: str = "",
        match_mode: str = "contains",
        case_sensitive: bool = False,
        max_matches: int = 100,
        sheet: str = "",
    ) -> str:
        resolved = _resolve_data_path(annotation_file, data_dir)
        reconcile_confirmed_tabular_schema(resolved, schema_dir=schema_dir)
        query_terms = (
            json.loads(query_terms_json)
            if isinstance(query_terms_json, str)
            else query_terms_json
        )
        annotation_columns = (
            json.loads(annotation_columns_json)
            if annotation_columns_json
            else None
        )
        return json.dumps(
            find_features_by_annotation(
                resolved,
                query_terms,
                annotation_columns=annotation_columns,
                match_mode=match_mode,
                case_sensitive=bool(case_sensitive),
                max_matches=int(max_matches),
                schema_dir=schema_dir,
                sheet=sheet or None,
            ),
            indent=2,
        )

    def _exec_run_correlation(
        file_a: str,
        file_b: str,
        sample_links_file: str,
        col_a: str = "prot_redox_id",
        col_b: str = "lipidomics_id",
        sheet_a: str = "",
        sheet_b: str = "",
    ) -> str:
        resolved_a = _resolve_data_path(file_a, data_dir)
        resolved_b = _resolve_data_path(file_b, data_dir)
        reconcile_confirmed_tabular_schema(resolved_a, schema_dir=schema_dir)
        reconcile_confirmed_tabular_schema(resolved_b, schema_dir=schema_dir)
        return json.dumps(
            cross_omics_correlation(
                resolved_a,
                resolved_b,
                _resolve_data_path(sample_links_file, data_dir),
                col_a, col_b, schema_dir=schema_dir,
                sheet_a=sheet_a or None, sheet_b=sheet_b or None,
            ),
            indent=2,
        )

    def _exec_run_temporal(
        file_path: str, condition: str, n_clusters: int = 3, sheet: str = "",
    ) -> str:
        resolved = _resolve_data_path(file_path, data_dir)
        reconcile_confirmed_tabular_schema(resolved, schema_dir=schema_dir)
        return json.dumps(
            temporal_clustering(
                resolved, condition, int(n_clusters),
                schema_dir=schema_dir, sheet=sheet or None,
            ),
            indent=2,
        )

    def _exec_run_python(code: str, timeout_s: int = 60) -> str:
        """Escape hatch when structured tools don't expose the data the
        planner needs. Runs `code` via the parent Python interpreter (so
        pandas/numpy/scipy are already available). Working directory is the
        workspace's data dir, so relative paths like 'proteomics/foo.csv'
        resolve. Captures stdout (truncated at 10k chars) and stderr.

        ADR-008: if the snippet creates or modifies any file under the data
        dir, a `dataset` entry is stamped per file with
        `metadata.pending_review=True` so the user is aware of agent-
        generated artifacts before downstream agents consume them.
        """
        from opal.distributed.linux_execution import require_scoped_python
        if require_scoped_python() or store is None:
            return json.dumps({"error": "declared_trial_inputs_required"})
        with store.locked():
            if store._index.has_protected_editions():
                return json.dumps({"error": "declared_trial_inputs_required"})
        pre = _snapshot_data_dir(data_dir)
        try:
            result = subprocess.run(
                [sys.executable, "-c", code],
                cwd=data_dir,
                capture_output=True,
                text=True,
                timeout=int(timeout_s),
            )
        except subprocess.TimeoutExpired:
            return json.dumps({
                "error":  f"Timeout after {timeout_s}s",
                "stdout": "",
                "stderr": "",
            })
        post = _snapshot_data_dir(data_dir)
        new_or_changed = _diff_snapshots(pre, post)
        for rel_path in new_or_changed:
            try:
                store.write_entry(
                    entry_type="dataset",
                    content=f"agent-generated artifact: {rel_path}",
                    source_user="system",
                    metadata={
                        "origin":         "agent_generated",
                        "artifact_path":  rel_path,
                        "pending_review": True,
                    },
                )
            except Exception as e:
                log.warning(
                    "run_python: failed to stamp dataset entry for %s: %s",
                    rel_path, e,
                )

        out = result.stdout
        err = result.stderr
        if len(out) > 10_000:
            out = out[-10_000:]
            out = "[truncated]\n" + out
        if len(err) > 2_000:
            err = err[-2_000:]
            err = "[truncated]\n" + err

        if result.returncode != 0:
            return json.dumps({
                "error":     f"Exit {result.returncode}",
                "returncode": result.returncode,
                "stdout":    out,
                "stderr":    err,
            })
        payload = {"stdout": out, "stderr": err}
        if new_or_changed:
            payload["pending_review_artifacts"] = new_or_changed
        return json.dumps(payload)

    # --- Knowledge store ---

    def _exec_store_write(
        entry_type: str, content: str, source_user: str,
        derived_from: str = "", metadata_json: str = "{}", user_id: str = "",
    ) -> str:
        validate_store_write_type(entry_type)
        refs = _parse_derived_from(derived_from)
        metadata = json.loads(metadata_json) if metadata_json else {}
        if not isinstance(metadata, dict) or any(key.startswith('federation_') for key in metadata):
            raise ValueError("Record audience metadata is assigned by the trusted writer")
        # Artifact-contract floor (#74): a chat-created experiment_proposal must
        # name all six fields. Reject loudly without writing if any are missing
        # — the agent sees the named gaps and can correct or decline. Scoped to
        # this chat-facing executor; KnowledgeStore.write_entry stays unvalidated
        # for its many non-chat callers.
        if entry_type == "experiment_proposal":
            missing = missing_experiment_proposal_fields(content, metadata)
            if missing:
                return json.dumps({
                    "status": "rejected",
                    "error": (
                        "experiment_proposal is missing required field(s): "
                        + ", ".join(missing)
                        + ". Name all six (perturbation, condition, timepoint, "
                        "measurement, quantitative prediction, decision criterion) "
                        "in the content or metadata, or persist a different entry "
                        "type. Nothing was written."
                    ),
                    "missing_fields": missing,
                })
        if should_enrich_entry_type(entry_type):
            metadata = enrich_reference_metadata(
                content=content,
                metadata=metadata,
                project_config=project_config,
                schema_dir=schema_dir,
            )
            refs = infer_dataset_derived_from(
                store=store,
                refs=refs,
                metadata=metadata,
                project_config=project_config,
            )
        from opal.distributed.federation_readers import shared_basis
        metadata.update(shared_basis(store))
        entry_id = store.write_entry(
            entry_type=entry_type, content=content,
            source_user=source_user, derived_from=refs, metadata=metadata, viewer=user_id or source_user,
        )
        return json.dumps({
            "entry_id": entry_id,
            "status": "stored",
            "derived_from": refs,
        })

    def _exec_discover(task: str, user_id: str = '', mode: str = 'network') -> str:
        from opal.knowledge.network_context import discover
        return json.dumps(discover(store, user_id, task, mode=mode))

    def _exec_read_entries(context_ids: list[str], user_id: str = '', mode: str = 'network') -> str:
        from opal.knowledge.network_context import read_context_entries
        return json.dumps(read_context_entries(store, user_id, context_ids, mode=mode))

    def _exec_get_network_context(task: str, user_id: str = '', mode: str = 'network') -> str:
        from opal.knowledge.network_context import get_network_context
        return json.dumps(get_network_context(store, user_id, task,
                                             workspace_id=store.store_path.parent.name, mode=mode))

    def _bounded_read_limit(value: int, *, default: int, maximum: int) -> int:
        try:
            requested = int(value)
        except (TypeError, ValueError):
            requested = default
        return max(1, min(requested, maximum))

    def _visible_entry_result(entry_id: str, user_id: str) -> str:
        entry = store.get_visible_entry(entry_id, user_id)
        if entry is None:
            return json.dumps({
                "error": {"code": "not_found", "message": "Entry not found."}
            })
        payload = entry.to_dict()
        _add_qualified_by(payload, entry.entry_id, user_id)
        return json.dumps(payload, indent=2, sort_keys=True)

    def _add_qualified_by(payload: dict, entry_id: str, user_id: str) -> None:
        """Add `qualified_by` when later evidence challenges or refines the record, after the lower
        layer has built the read, so retrieval modules never import the scientific model."""
        from opal.knowledge.scientific_premises import premise_state
        payload.update(premise_state(store).qualification(entry_id, user_id))
        links = mycelium_model.qualification_index(store, user_id).get(entry_id)
        if not links:
            return
        payload["qualified_by"] = {
            "links": [_qualifying_link(link) for link in links[:MAX_QUALIFYING_LINKS]],
            "more": len(links) > MAX_QUALIFYING_LINKS,
        }

    def _qualifying_link(link: dict) -> dict:
        rendered = {
            "relationship_id": link["relationship_id"],
            "predicate": link["predicate"],
            "source": CONTEXT_PREFIX + link["source_id"],
            "rationale": link["rationale"][:MAX_QUALIFYING_RATIONALE_CHARS],
        }
        if link["pending_review"]:
            rendered["pending_review"] = True
        return rendered

    def _exec_store_read(
        user_id: str = "",
        user: str = "",
        entry_type: str = "",
        since: str = "",
        related_to: str = "",
        limit: int = 100,
    ) -> str:
        entries = store.read_entries(
            user=user or None, entry_type=entry_type or None,
            since=since or None, related_to=related_to or None,
            viewer=user_id,
        )
        entries.sort(key=lambda entry: (entry.timestamp, entry.entry_id), reverse=True)
        bounded_limit = _bounded_read_limit(limit, default=100, maximum=500)
        from opal.knowledge.scientific_premises import premise_state
        premises = premise_state(store)
        return json.dumps([{**e.to_dict(), **premises.qualification(e.entry_id, user_id)}
                           for e in entries[:bounded_limit]], indent=2, sort_keys=True)

    def _exec_store_get(entry_id: str, user_id: str = "") -> str:
        return _visible_entry_result(entry_id, user_id)

    def _exec_store_summary(user_id: str = "") -> str:
        entries = store.read_entries(viewer=user_id)
        by_type, by_user, stale = {}, {}, 0
        for e in entries:
            by_type[e.entry_type] = by_type.get(e.entry_type, 0) + 1
            by_user[e.source_user] = by_user.get(e.source_user, 0) + 1
            if e.stale:
                stale += 1
        return json.dumps({
            "total_entries": len(entries), "by_type": by_type,
            "by_user": by_user, "stale_entries": stale,
        }, indent=2)

    # --- Chat-tier retrieval (read-only) ---
    #
    # These are the tools the chat agent uses to answer questions about
    # prior work. They wrap KnowledgeStore + the notebook artifacts written
    # by BackgroundInvestigator. No execution, no side effects.

    def _exec_search_findings(
        user_id: str = "",
        contains: str = "", entry_type: str = "finding",
        source_user: str = "", since: str = "", limit: int = 50,
    ) -> str:
        """Return candidate entries with full TLDR + metadata for the
        caller to rank.

        This is a structured-filter primitive, NOT a search engine. It
        does no scoring, no semantic match, no relevance ordering — the
        calling LLM has more context (the user's question, conversation
        history) than the server does, and is the right place to rank.

        Filters:
          - contains:    optional case-insensitive substring; binary
                         include/exclude against tldr + content + any
                         revised wording
          - entry_type:  default "finding"
          - source_user: optional ("system", "jeff", "lummy")
          - since:       ISO8601 — only entries newer than this
          - limit:       safety cap on result size (default 50)

        Returns:
          List of {entry_id, entry_type, source_user, timestamp, tldr,
          metadata: {task_id, notebook_path, tool_chain, runtime_seconds},
          and revised when its author's merge reworded a hypothesis or question}
          sorted by timestamp DESC (most recent first). Stale entries
          excluded. The full TLDR is returned uncapped — that's the
          ranking signal.

        Pattern: caller invokes this once to get candidates, reads TLDRs
        to pick the top N, then calls get_finding(entry_id) on those for
        full content. Mirrors Claude Chat's project memory access.
        """
        entries = store.read_entries(
            user=source_user or None,
            entry_type=entry_type or None,
            since=since or None,
            viewer=user_id,
        )

        needle = (contains or "").lower().strip()
        rows: list[dict] = []
        for e in entries:
            if e.stale:
                continue
            md   = e.metadata or {}
            tldr = md.get("tldr") or ""
            revision = revised_text(e.entry_type, md)
            if needle:
                haystack = f"{tldr}\n{e.content}\n{revision}".lower()
                if needle not in haystack:
                    continue
            row = {
                "entry_id":    e.entry_id,
                "entry_type":  e.entry_type,
                "source_user": e.source_user,
                "timestamp":   e.timestamp,
                "tldr":        tldr,
                "metadata": {
                    "task_id":         md.get("task_id"),
                    "notebook_path":   md.get("notebook_path"),
                    "tool_chain":      md.get("tool_chain"),
                    "runtime_seconds": md.get("runtime_seconds"),
                    "pending_review":  md.get("pending_review"),
                    "capture":         md.get("capture"),
                    "source_excerpt":  md.get("source_excerpt"),
                    "tag":             md.get("tag"),
                    "origin":          md.get("origin"),
                },
            }
            # A tldr was written from the original wording, so an author's revision travels beside it.
            if revision:
                row["revised"] = revision
            if e.source_user == "remote_import":
                from opal.distributed.relay_import import mirror_origin
                origin = mirror_origin(e)
                if origin:
                    row["origin"] = origin
                    row["tldr"] = e.content
            rows.append(row)
        rows.sort(key=lambda r: r["timestamp"], reverse=True)
        bounded_limit = _bounded_read_limit(limit, default=50, maximum=100)
        returned = rows[:bounded_limit]
        qualified_ids = mycelium_model.qualification_index(store, user_id)
        from opal.knowledge.scientific_premises import premise_state
        premises = premise_state(store)
        for row in returned:
            row.update(premises.qualification(row["entry_id"], user_id))
        _mark_qualified(returned, qualified_ids, lambda row: row["entry_id"])
        return json.dumps(returned, indent=2)

    def _exec_get_finding(entry_id: str, user_id: str = "") -> str:
        """Full content + metadata for a single finding. Use after
        search_findings narrows the candidate set."""
        return _visible_entry_result(entry_id, user_id)

    def _exec_get_project_memory(user_id: str = "", limit: int = 200) -> str:
        view = build_project_memory_view(store, user_id, limit=limit)
        qualified_ids = mycelium_model.qualification_index(store, user_id)
        _mark_qualified(view["records"], qualified_ids, _context_entry_id)
        _mark_qualified(view["thread_frontier"]["threads"], qualified_ids, _context_entry_id)
        return json.dumps(view, indent=2)

    def _context_entry_id(row: dict) -> str:
        return row["context_id"].removeprefix(CONTEXT_PREFIX)

    def _mark_qualified(rows: list[dict], qualified_ids, entry_id_of) -> None:
        """Flag each row whose record later evidence challenges or refines, so a reader opens it first."""
        for row in rows:
            if entry_id_of(row) in qualified_ids:
                row["qualified"] = True

    def _exec_get_scientific_model(user_id: str = "", format: str = "json", topic: str = "") -> str:
        """Read the viewer-scoped scientific model from current records and current objectives."""
        from opal.knowledge.planning_report import observe_model_view

        if format not in ("json", "markdown"):
            return json.dumps({"error": {"code": "invalid_format", "message": "format must be json or markdown"}})
        current_config = project_config.reload() if project_config is not None else None
        with store.locked():
            view = mycelium_model.build_model_view(store, current_config, user_id)
            if topic:
                try:
                    view = mycelium_model.topic_view(view, topic.removeprefix(CONTEXT_PREFIX))
                except mycelium_model.ModelError as error:
                    return json.dumps({"error": {"code": "not_found", "message": str(error)}})
            observe_model_view(store, view)
        if format == "markdown":
            return mycelium_model.render_model_markdown(view)
        return json.dumps(mycelium_model.model_view_json(view), indent=2)

    def _exec_get_context(
        context_id: str,
        user_id: str,
        include_provenance: bool = False,
    ) -> str:
        result = resolve_context(
            store,
            user_id,
            context_id,
            include_provenance=include_provenance,
        )
        if "entry" in result:
            _add_qualified_by(result, result["entry"]["entry_id"], user_id)
        return json.dumps(result, indent=2, sort_keys=True)

    def _exec_get_context_evidence(
        context_id: str,
        user_id: str,
        cells: str = "",
    ) -> str:
        return get_context_evidence(store, user_id, context_id, cells)

    def _exec_get_investigation_notebook(
        entry_id: str = "", task_id: str = "", cells: str = "",
    ) -> str:
        """Read an investigation notebook for trusted internal consumers.

        Lookup priority: entry_id → metadata.notebook_path; else task_id.
        Cell selection: cells="" → table-of-contents (one line per cell);
                        cells="0,3,5" → full source + outputs for those cells;
                        cells="all"   → entire notebook.
        """
        notebook_path = ""
        if entry_id:
            entry = store.get_entry(entry_id)
            notebook_path = (entry.metadata or {}).get("notebook_path")
            if not notebook_path:
                return json.dumps({"error": f"Entry {entry_id} has no notebook_path."})
        elif task_id:
            if not _TASK_ID_PATTERN.fullmatch(task_id):
                return json.dumps({"error": "Invalid task_id."})
            notebook_path = f"notebooks/{task_id}.ipynb"
        else:
            return json.dumps({"error": "Provide either entry_id or task_id."})
        result = read_investigation_notebook(
            store.store_path.parent,
            notebook_path,
            cells,
        )
        return json.dumps(result, indent=2)

    # --- PathwaySeeker (metabolic-network graph) ---

    def _exec_pathway_summary(file_path: str) -> str:
        from pathlib import Path
        resolved = _resolve_data_path(file_path, data_dir)
        return json.dumps(pathway_seeker.summary(Path(resolved)), indent=2)

    def _exec_pathway_neighbors(
        file_path: str, compound: str, max_hops: int = 1,
    ) -> str:
        from pathlib import Path
        resolved = _resolve_data_path(file_path, data_dir)
        return json.dumps(
            pathway_seeker.neighbors(Path(resolved), compound, int(max_hops)),
            indent=2,
        )

    def _exec_pathway_path(
        file_path: str, source: str, target: str,
        cutoff: int = 5, max_paths: int = 5,
    ) -> str:
        from pathlib import Path
        from opal.core_utils import llm_call
        resolved = _resolve_data_path(file_path, data_dir)
        return json.dumps(
            pathway_seeker.pathway_path(
                Path(resolved),
                source,
                target,
                cutoff=int(cutoff),
                max_paths=int(max_paths),
                llm=llm_call,
                cache_dir=store.store_path.parent / "pathway_seeker_cache",
            ),
            indent=2,
        )

    def _exec_review_entry(entry_id: str, user_id: str, note: str = "") -> str:
        """Acknowledge a visible pending entry and bind an authorized local review to its exact version."""
        from opal.knowledge.authoritative_changes import can_clear_finding, effective_version

        with store.locked():
            try:
                entry = store.get_visible_entry(entry_id, user_id)
            except KeyError:
                entry = None
            if entry is None:
                return json.dumps({"status": "error", "reason": f"no entry {entry_id}"})
            if entry.source_user == "remote_import" and entry.metadata.get("remote"):
                return json.dumps({"status": "no-op", "entry_id": entry_id,
                                   "reason": "the origin controls review of this mirror"})
            if not entry.metadata.get("pending_review"):
                return json.dumps({"status": "no-op", "entry_id": entry_id,
                                   "reason": "entry is not pending review"})
            updates = dict(pending_review=False, reviewed_by=user_id, reviewed_at=datetime.now(timezone.utc).isoformat())
            if note:
                updates["review_note"] = note[:500]
            clearance = None
            if can_clear_finding(store, project_config, user_id, entry):
                clearance = dict(kind="review_entry", actor=user_id, version=effective_version(entry),
                                 at=updates["reviewed_at"])
            store.update_entry_metadata_fields(entry_id, updates, change_context=clearance)
        return json.dumps({"status": "reviewed", "entry_id": entry_id, "reviewed_by": user_id})

    def _exec_tag_entry(
        tag: str,
        user_id: str,
        content: str = "",
        entry_id: str = "",
        context: str = "",
        derived_from: str = "",
    ) -> str:
        normalized_tag = normalize_tag(tag)
        if entry_id:
            existing = store.get_visible_entry(entry_id, user_id)
            if existing is None:
                raise ValueError("Entry not found")
            existing_tags = existing.metadata.get("tags", [])
            if normalized_tag not in existing_tags:
                existing_tags.append(normalized_tag)
            store.update_entry_metadata(entry_id, "tags", existing_tags)
            return json.dumps({
                "entry_id": entry_id,
                "tag": normalized_tag,
                "mode": "tagged_existing",
            })

        if not content or not content.strip():
            raise ValueError(
                f"content is required when creating a new #{normalized_tag} entry. "
                "Provide the text to store, or pass entry_id to tag an existing entry."
            )
        metadata = {"tag": normalized_tag, "capture": "explicit"}
        if context:
            metadata["context"] = context
        refs = [ref.strip() for ref in derived_from.split(",") if ref.strip()]
        metadata = enrich_reference_metadata(
            content=content,
            metadata=metadata,
            project_config=project_config,
            schema_dir=schema_dir,
        )
        new_id = store.write_entry(
            entry_type=TAG_ENTRY_TYPE[normalized_tag],
            content=content,
            source_user=user_id,
            derived_from=refs,
            metadata=metadata,
        )
        return json.dumps({
            "entry_id": new_id,
            "tag": normalized_tag,
            "mode": "new_entry",
        })

    def _exec_run_pollinate(triggered_by: str, session_id: str = "") -> str:
        """Explicit user trigger for pollinate. Workspace root is derived
        from the bound store's path — matches the pattern used by
        get_investigation_notebook."""
        from pathlib import Path
        workspace_root = Path(store.store_path).parent
        ack = run_pollinate_impl(
            store=store,
            workspace_root=workspace_root,
            triggered_by=triggered_by,
            session_id=session_id or None,
        )
        return json.dumps(ack, indent=2)

    def _exec_run_investigation(question: str, user_id: str) -> str:
        from opal.agentic_analysis.background_investigator import TaskScope
        from opal.agentic_analysis.investigation_factory import make_investigator

        investigator_cfg = getattr(project_config, "background_investigator", {}) or {}
        workspace_instructions = background_tool_instructions(project_config)
        workspace_instructions.extend(investigator_cfg.get("instructions", []))
        investigator = make_investigator(
            tool_executors=build_tool_executors(
                store,
                data_dir=data_dir,
                schema_dir=schema_dir,
                project_config=project_config,
            ),
            tool_definitions=background_tool_definitions(project_config),
            knowledge_store=store,
            workspace_instructions=workspace_instructions,
            finding_content_normalizer=background_finding_normalizer(
                project_config
            ),
        )
        scope = TaskScope(
            description=question,
            consumer=user_id,
            benefit="",
            required_data=[],
            estimated_cost="moderate",
            source="explicit",
        )
        entry_id = investigator.investigate(
            scope,
            max_iterations=20,
            reasoning_effort="high",
        )
        if entry_id:
            entry = store.get_entry(entry_id)
            metadata = entry.metadata or {}
            return json.dumps({
                "entry_id": entry_id,
                "content": entry.content,
                "notebook_path": metadata.get("notebook_path"),
                "tool_chain": metadata.get("tool_chain"),
                "runtime_seconds": metadata.get("runtime_seconds"),
                "outcome": getattr(investigator, "last_outcome", None),
            })
        return json.dumps({
            "entry_id": None,
            "content": investigator.last_final_answer,
            "notebook_path": investigator.last_notebook_path,
            "tool_chain": investigator.last_tool_chain,
            "runtime_seconds": investigator.last_runtime_seconds,
            "outcome": getattr(investigator, "last_outcome", None),
            "error": (
                "investigator produced no finding because it did not call "
                "store_write"
            ),
        })

    def _exec_biocyc_query(question: str) -> str:
        from opal.agentic_analysis.external_skill import run_biocyc_query

        workspace_root = store.store_path.parent
        tool_log_path = workspace_root / "external_tools" / "biocyc.jsonl"
        return run_biocyc_query(question, tool_log_path=tool_log_path)

    def _exec_genome_scale_modeling(question: str) -> str:
        from opal.agentic_analysis.external_skill import run_genome_scale_modeling

        workspace_root = store.store_path.parent
        tool_log_path = (
            workspace_root / "external_tools" / "genome_scale_modeling.jsonl"
        )
        return run_genome_scale_modeling(
            question,
            data_dir=data_dir,
            tool_log_path=tool_log_path,
        )

    def _exec_afm_pfm(question: str) -> str:
        from opal.agentic_analysis.external_skill import run_afm_pfm

        workspace_root = store.store_path.parent
        tool_log_path = workspace_root / "external_tools" / "afm_pfm.jsonl"
        return run_afm_pfm(
            question,
            data_dir=data_dir,
            tool_log_path=tool_log_path,
        )

    def _exec_literature_search(
        question: str,
        max_results: int = 5,
    ) -> str:
        return run_literature_search(question, max_results)

    return {
        "workspace_files":          _exec_workspace_files,
        "inspect_image":            _exec_inspect_image,
        "inspect_document":         _exec_inspect_document,
        "get_upload_link":          _exec_get_upload_link,
        "get_download_link":        _exec_get_download_link,
        "get_file_explorer_link":   _exec_get_file_explorer_link,
        "analyze_schema":           _exec_analyze_schema,
        "confirm_schema":           _exec_confirm_schema,
        "get_schema":               _exec_get_schema,
        "file_profile":             _exec_file_profile,
        "run_pca":                  _exec_run_pca,
        "run_differential":         _exec_run_differential,
        "run_enrichment":           _exec_run_enrichment,
        "find_features_by_annotation": _exec_find_features_by_annotation,
        "run_correlation":          _exec_run_correlation,
        "run_temporal_clustering":  _exec_run_temporal,
        "run_python":               _exec_run_python,
        "store_write":              _exec_store_write,
        "discover":                 _exec_discover,
        "read_entries":             _exec_read_entries,
        "get_network_context":      _exec_get_network_context,
        "store_read":               _exec_store_read,
        "store_get":                _exec_store_get,
        "store_summary":            _exec_store_summary,
        # Chat-tier retrieval
        "search_findings":            _exec_search_findings,
        "get_finding":                _exec_get_finding,
        "get_project_memory":         _exec_get_project_memory,
        "get_scientific_model":       _exec_get_scientific_model,
        "get_context":                _exec_get_context,
        "get_context_evidence":       _exec_get_context_evidence,
        "get_investigation_notebook": _exec_get_investigation_notebook,
        "tag_entry":                  _exec_tag_entry,
        # Explicit pollinate trigger (Mode 1)
        "run_pollinate":            _exec_run_pollinate,
        "biocyc_query":             _exec_biocyc_query,
        "genome_scale_modeling":    _exec_genome_scale_modeling,
        "afm_pfm":                  _exec_afm_pfm,
        "literature_search":        _exec_literature_search,
        "run_investigation":        _exec_run_investigation,
        # ADR-008 review acknowledgement
        "review_entry":             _exec_review_entry,
        # PathwaySeeker
        "pathway_summary":          _exec_pathway_summary,
        "pathway_neighbors":        _exec_pathway_neighbors,
        "pathway_path":             _exec_pathway_path,
    }


# ---------------------------------------------------------------------------
# Session-wrap layer — adds the production behaviors (auto-capture + log).
# ---------------------------------------------------------------------------

# Which tools should auto-capture their result as an observation entry.
# Keys are executor names; values are the canonical analysis_type strings
# that analysis_capture.build_analysis_metadata expects.
_AUTO_CAPTURE_MAP = {
    "run_pca":                  "analyze_pca",
    "run_differential":         "analyze_differential",
    "run_enrichment":           "analyze_enrichment",
    "run_correlation":          "analyze_correlation",
    "run_temporal_clustering":  "analyze_temporal",
}


def wrap_for_session(
    executors: dict[str, Callable[..., str]],
    *,
    store: KnowledgeStore,
    session_mgr,
    user_id: str,
    conversation_id: str = "default",
    data_dir: str | Path | None = None,
) -> dict[str, Callable[..., str | list[dict]]]:
    """Wrap raw executors with the production session behaviors.

    Every call produces a `tool_call` event in the user's session file
    (full args + full result, no truncation). Analysis tools additionally
    auto-capture the result as an `observation` entry in the knowledge
    store, deduplicated on (analysis_type, input_params).

    This is what SessionRunner (CLI + sim) uses. The FastMCP registration
    adapter applies the matching capture and logging policy for public calls.
    """

    def _auto_capture(tool_name: str, arguments: dict, result_json: str) -> str | None:
        analysis_type = _AUTO_CAPTURE_MAP.get(tool_name)
        if analysis_type is None:
            return None
        return capture_analysis(store, analysis_type, arguments, result_json, user_id=user_id)

    def _workspace_files_log_arguments(arguments: dict, result_json: str) -> dict:
        safe = {
            key: value for key, value in arguments.items()
            if key != "content"
        }
        if "url" in safe:
            safe["url"] = _redact_url_for_log(str(safe["url"]))
        try:
            result = json.loads(result_json)
        except json.JSONDecodeError:
            return safe
        for key in ("path", "size_bytes", "sha256", "encoding", "transfer", "source_url"):
            if key in result:
                safe[key] = result[key]
        return safe

    def _log_arguments(tool_name: str, arguments: dict, result_json: str) -> dict:
        if tool_name == "workspace_files":
            return _workspace_files_log_arguments(arguments, result_json)
        return dict(arguments)

    def _wrap(tool_name: str, fn: Callable[..., str]) -> Callable[..., str | list[dict]]:
        def wrapper(**kwargs):
            if tool_name in {
                "discover",
                "read_entries",
                "get_network_context",
                "store_write",
                "store_read",
                "store_get",
                "store_summary",
                "search_findings",
                "get_finding",
                "get_project_memory",
                "get_scientific_model",
                "get_context",
                "get_context_evidence",
            }:
                kwargs["user_id"] = user_id
            if tool_name in {
                "workspace_files",
                "get_upload_link",
                "get_download_link",
                "get_file_explorer_link",
                "confirm_schema",
            }:
                kwargs.setdefault("user_id", user_id)
            t0 = time.monotonic()
            error = None
            with analysis_input_scope(_AUTO_CAPTURE_MAP.get(tool_name), kwargs, data_dir=data_dir):
                try:
                    result = fn(**kwargs)
                except Exception as e:
                    # Match production (MCP) behavior: return the error as a tool
                    # result so the LLM can react and recover (e.g. retry with a
                    # different annotation column). Re-raising would kill the agent
                    # loop, which the MCP server doesn't do. The error is still
                    # captured in the session log and surfaced to the test via
                    # `error=` on log_tool_call.
                    error = f"{type(e).__name__}: {e}"
                    result = json.dumps({"error": error})
                duration_ms = int((time.monotonic() - t0) * 1000)
                image_result = result if isinstance(result, ImageBearingToolResult) else None
                log_result = image_result.log_text if image_result else result
                captured_observation_id = None
                if error is None:
                    captured_observation_id = _auto_capture(tool_name, kwargs, log_result)
                if analysis_inputs_changed():
                    error = 'Input files changed during analysis; rerun against stable inputs'
                    result = log_result = json.dumps({'error': error})
            log_arguments = _log_arguments(tool_name, kwargs, log_result)
            if captured_observation_id:
                log_arguments["_captured_observation_id"] = captured_observation_id
            session_mgr.log_tool_call(
                user_id=user_id,
                tool_name=tool_name,
                arguments=log_arguments,
                result=log_result,
                duration_ms=duration_ms,
                error=error,
                **({"conversation_id": conversation_id} if conversation_id != "default" else {}),
            )
            if image_result is None:
                return result
            return image_result.model_content()
        return wrapper

    return {name: _wrap(name, fn) for name, fn in executors.items()}


# ---------------------------------------------------------------------------
# Tool definitions — what the outer LLM sees.
# ---------------------------------------------------------------------------

CAPABILITY_DEFINITIONS: list[dict] = [
    {"type": "function", "function": {
        "name": "discover",
        "description": "Find bounded task-relevant thread routes and source previews, including fresh unthreaded work. Follow with read_entries for authoritative content.",
        "parameters": {"type": "object", "properties": {
            "task": {"type": "string", "description": "Original task and applicability constraints."}
        }, "required": ["task"]}}},
    {"type": "function", "function": {
        "name": "read_entries",
        "description": "Read a bounded set of authoritative context sources by known ctx keys or entry IDs; unavailable and over-budget records are explicit. A hypothesis or question its author reworded carries `revised`, its current wording, beside the original content.",
        "parameters": {"type": "object", "properties": {
            "context_ids": {"type": "array", "items": {"type": "string"}, "description": "At most 100 known source IDs."}
        }, "required": ["context_ids"]}}},
    {"type": "function", "function": {
        "name": "get_network_context",
        "description": "Select one bounded supplementary packet for the original task from own and peer memory. Preserves attribution and qualifications; may abstain or fail. Never treats retrieved sources as already used.",
        "parameters": {"type": "object", "properties": {
            "task": {"type": "string", "description": "Original task and applicability constraints."}
        }, "required": ["task"]}}},
    {"type": "function", "function": {
        "name": "workspace_files",
        "description": (
            "All data-file operations on the workspace's data dir. Pick `op` "
            "based on user intent.\n"
            "  op='list'   → list every workspace data file or uploaded "
            "artifact with kind, byte size, SHA-256 hash, modified_at, and "
            "a flag for whether tabular files have a generated schema. No "
            "other args. Use this first when discovering what's in the "
            "workspace, and use modified_at to identify the most recent "
            "browser upload after a user returns from the upload page.\n"
            "  op='write'  → add a new file. Requires `filename` (bare name, "
            "no path components), `content` (file body as a string), and "
            "`encoding='utf8'`. This is only for exact small text the user "
            "pasted or the assistant generated; do not use it for chat "
            "attachments, local file paths, or binary content.\n"
            "  op='fetch_url' → add a new uploaded file by fetching a public "
            "Google Docs, Google Sheets, or Google Drive HTTPS URL server-side. "
            "Requires `filename` and `url`; optionally "
            "include `expected_sha256`. Supported upload extensions are csv, "
            "md, tsv, json, xls, xlsx, docx, pdf, tif, and tiff. TIFF uploads are "
            "validated as parseable containers without decompressing pixels. "
            "Google Docs document links "
            "are exported as docx; Google Sheets links are exported as csv, "
            "tsv, or xlsx based on the filename. The fetcher rejects local "
            "network addresses, non-Google hosts, URL credentials, HTML login pages, unsupported "
            "extensions, and files over 25 MB. Files are immutable: a "
            "duplicate name raises; the only way to update is delete + "
            "re-upload. The result includes size_bytes and sha256 computed "
            "from the written bytes.\n"
            "  op='rename' → rename one file after the user has confirmed the "
            "exact old and new filenames. Requires `filename` and "
            "`new_filename`. Refuses missing sources, path components, and "
            "destination overwrite.\n"
            "  op='delete' → remove a file. Requires `filename`. Raises if "
            "the file does not exist. List files and get explicit confirmation "
            "before deleting.\n"
            "Errors returned by this tool are written to be surfaced to the "
            "user verbatim — do not paraphrase them."
        ),
        "parameters": {"type": "object", "properties": {
            "op":       {"type": "string", "enum": ["list", "write", "fetch_url", "rename", "delete"]},
            "filename": {"type": "string", "description": "Bare filename. Required for write, fetch_url, rename, and delete."},
            "new_filename": {"type": "string", "description": "Bare destination filename. Required for rename."},
            "content":  {"type": "string", "description": "File body. Required for write."},
            "url": {"type": "string", "description": "Public Google Docs, Google Sheets, or Google Drive HTTPS URL. Required for fetch_url."},
            "expected_sha256": {"type": "string", "description": "Optional expected SHA-256 hex digest for fetch_url."},
            "encoding": {"type": "string", "enum": ["utf8"], "description": "Required for write."},
        }, "required": ["op"]},
    }},
    {"type": "function", "function": {
        "name": "inspect_image",
        "description": (
            "Inspect one TIFF, OME-TIFF, PNG, or JPEG workspace file through "
            "bounded structured outputs. Use op='metadata' first to validate "
            "the container and return bounded series, axes, "
            "shape, pixel type, channel/plane counts, dimension order, physical "
            "pixel sizes, and explicit OME XML status. Use op='plane_summary' "
            "for numeric statistics from one selected page, op='thumbnail' "
            "for those statistics plus a derived PNG path and a small normalized "
            "spatial grid, or op='vision' to see the actual image pixels "
            "yourself, downscaled only if larger than image_size (bounded to "
            "Claude's effective vision resolution) — use this when the question "
            "needs visual judgment (what's shown, whether it looks contaminated "
            "or damaged, colors, layout) rather than pixel statistics. Plane "
            "decoding, decompressed bytes, TIFF directories, summary working "
            "sets, and preview dimensions are bounded before work proceeds. "
            "Percentiles may use the declared bounded sample for large planes."
        ),
        "parameters": {"type": "object", "properties": {
            "file_path": {
                "type": "string",
                "description": "Workspace-relative .tif, .tiff, .ome.tif, .ome.tiff, .png, .jpg, or .jpeg path.",
            },
            "op": {
                "type": "string",
                "enum": ["metadata", "plane_summary", "thumbnail", "vision"],
                "default": "metadata",
            },
            "series_index": {"type": "integer", "minimum": 0, "default": 0},
            "plane_index": {"type": "integer", "minimum": 0, "default": 0},
            "thumbnail_size": {
                "type": "integer", "minimum": 1, "maximum": 256, "default": 256,
            },
            "image_size": {
                "type": "integer",
                "minimum": 1,
                "maximum": MAX_VISION_IMAGE_SIZE,
                "default": MAX_VISION_IMAGE_SIZE,
                "description": "Maximum width/height in pixels for op='vision'.",
            },
        }, "required": ["file_path"]},
    }},
    {"type": "function", "function": {
        "name": "inspect_document",
        "description": (
            "Inspect one PDF or DOCX workspace file through bounded "
            "structured text extraction. Use op='metadata' first to check "
            "page/element counts, encryption status, and whether the file "
            "has extractable text at all. Use op='text' with an explicit "
            "page_start/page_end (PDF) or element_start/element_end (DOCX) "
            "to retrieve a bounded, source-located slice of the document's "
            "real text — never the whole document at once. DOCX extraction "
            "covers paragraphs and tables in true document order; headers, "
            "footers, footnotes, comments, tracked changes, and embedded "
            "images are out of scope. Encrypted PDFs that require an "
            "unknown password, malformed files, and image-only/scanned "
            "PDFs with no extractable text each return an explicit "
            "structured status — this tool never guesses or fabricates "
            "document content."
        ),
        "parameters": {"type": "object", "properties": {
            "file_path": {
                "type": "string",
                "description": "Workspace-relative .pdf or .docx path.",
            },
            "op": {
                "type": "string",
                "enum": ["metadata", "text"],
                "default": "metadata",
            },
            "page_start": {"type": "integer", "minimum": 1, "default": 1},
            "page_end": {"type": "integer", "minimum": 0, "default": 0},
            "element_start": {"type": "integer", "minimum": 0, "default": 0},
            "element_end": {"type": "integer", "minimum": 0, "default": 0},
        }, "required": ["file_path"]},
    }},
    {"type": "function", "function": {
        "name": "get_file_explorer_link",
        "description": (
            "Return a short-lived browser file explorer URL for routine "
            "workspace file management. Use this as the default when the user "
            "asks to upload, browse, download, rename, delete, or otherwise "
            "manage workspace files. Do not ask for workspace_id or user_id; "
            "those come from the project instructions. The browser exposes a "
            "restricted action surface and sends bytes directly over HTTP, "
            "while chat only carries the link. Send the returned "
            "`markdown_link` exactly; never shorten the URL or strip its "
            "`/files?t=` token."
        ),
        "parameters": {"type": "object", "properties": {}},
    }},
    {"type": "function", "function": {
        "name": "get_upload_link",
        "description": (
            "Return a short-lived browser upload URL for a user-local file. "
            "Use this when the user wants to upload a file from their machine "
            "and does not have a public Google Docs, Google Sheets, or Google "
            "Drive URL. The user opens the link, drops the file in the browser, "
            "then comes back to chat. Do not ask the user for workspace_id, "
            "user_id, or the landed filename; workspace/user come from the "
            "project instructions, and the latest filename can be verified "
            "with workspace_files(op='list'). Do not send file bytes through "
            "chat or tool arguments."
        ),
        "parameters": {"type": "object", "properties": {}},
    }},
    {"type": "function", "function": {
        "name": "get_download_link",
        "description": (
            "Return a short-lived browser download URL for one workspace file. "
            "Use workspace_files(op='list') first unless the user named an "
            "exact file already. Do not ask for workspace_id or user_id; those "
            "come from the project instructions. The browser downloads bytes "
            "directly, and chat only carries the link."
        ),
        "parameters": {"type": "object", "properties": {
            "filename": {"type": "string", "description": "Bare filename to download."},
        }, "required": ["filename"]},
    }},
    {"type": "function", "function": {
        "name": "analyze_schema",
        "description": (
            "Ingest a data file and return its per-sheet schema summary. "
            "When the file's exact content hash has a confirmed file profile "
            "with sheet_header_rows, those physical header rows control this "
            "read and replace any contradictory cached schema. "
            "Returns `{file, sheets: [...]}` where each entry has sheet name, "
            "purpose (one-line description of what distinguishes the sheet — "
            "comparison axis, canonical role, metadata-only — for multi-sheet "
            "files), status, data_type, conditions, timepoints, n_features, "
            "n_samples, and annotation_columns. Multi-sheet xlsx files return "
            "EVERY sheet — use `purpose` to decide which sheet matches the "
            "user's intent. Call this first on any new data file."
        ),
        "parameters": {"type": "object", "properties": {
            "file_path": {"type": "string", "description": "Path to CSV or XLSX file."},
        }, "required": ["file_path"]},
    }},
    {"type": "function", "function": {
        "name": "confirm_schema",
        "description": (
            "Confirm a generated tabular schema after owner review. Optionally "
            "apply column-role corrections before marking it confirmed. Use "
            "only when the user has reviewed the inferred schema."
        ),
        "parameters": {"type": "object", "properties": {
            "file_path": {"type": "string"},
            "column_role_overrides": {
                "type": "string",
                "default": "",
                "description": "Optional JSON mapping of column name to feature_id, sample_value, or annotation.",
            },
            "sheet": {
                "type": "string",
                "default": "",
                "description": "Sheet receiving overrides when the file has multiple usable sheets.",
            },
        }, "required": ["file_path"]},
    }},
    {"type": "function", "function": {
        "name": "get_schema",
        "description": (
            "Return the schema for a data file: `{file, confirmed, sheets: [...]}`. "
            "Each sheet entry has per-column role "
            "(feature_id|sample_value|annotation), the feature_id_column, "
            "conditions, timepoints, notes, and a one-line `purpose` "
            "describing what distinguishes the sheet from siblings. The "
            "`confirmed` flag at the top level signals draft (False) vs. "
            "owner-reviewed (True) role inferences. Multi-sheet xlsx files "
            "return EVERY sheet. ALWAYS call this BEFORE any analysis tool — "
            "it tells you which sheet (if multi-sheet) and which columns to use."
        ),
        "parameters": {"type": "object", "properties": {
            "file_path": {"type": "string", "description": "Path to CSV or XLSX file."},
        }, "required": ["file_path"]},
    }},
    {"type": "function", "function": {
        "name": "file_profile",
        "description": (
            "Domain-neutral inspect→infer→validate→confirm→reuse lifecycle "
            "for ANY workspace file, not just CSV/XLSX — the broader "
            "reading-strategy layer that get_schema/analyze_schema don't "
            "cover (docx protocols, JSON graphs, or anything else). "
            "op='get' loads the profile keyed to the file's CURRENT content "
            "hash — returns {status: 'uninspected'} if none exists, which "
            "includes a file that changed since it was last profiled. "
            "op='save_draft' persists your inferred reading strategy as a "
            "draft — it can never self-confirm. `profile_json` MUST match "
            "this exact shape (get the types right — a common mistake is "
            "putting a plain string where an object is required):\n"
            '{"profile_version": 1, '
            '"observed_structure": {<any JSON object describing what you '
            'observed — sheet names, columns, format, whatever fits>}, '
            '"semantic_summary": "<one string, what the file IS>", '
            '"semantic_details": {<any JSON object with domain specifics>}, '
            '"read_guidance": {"method": "structured_tool"|"generated_python"'
            '|"team_tool", "requirements": [<list of strings, may be empty>], '
            '"instructions": "<string, how to read it>", '
            '"sheet_header_rows": {"<sheet name>": <one-based physical row>}'
            '}, '
            '"uncertainties": [<list of strings, may be empty>], '
            '"validation": {"task": "<string, may be empty>", '
            '"evidence": "<string, may be empty>", "result": "<string, may '
            'be empty>"}}\n'
            "observed_structure, semantic_details, read_guidance, and "
            "validation MUST be JSON objects, never strings. uncertainties "
            "MUST be a JSON array, never a string. read_guidance.method "
            "MUST be exactly one of the three listed values. On a "
            "spreadsheet with validated sheet-specific headers, include the "
            "optional sheet_header_rows object; values are one-based physical "
            "row numbers. For a CSV, use the literal key 'default'; a single "
            "filename-style key is canonicalized to 'default' on read. Omit "
            "sheet_header_rows when no such plan was validated. On a "
            "validation error, fix the ONE field the error names — don't "
            "guess a whole new shape. op='confirm' applies user corrections "
            "(`corrections_json`, a partial subset of those same fields; "
            "may be empty to confirm as inferred) and records confirmation "
            "provenance — only call this after the owner has reviewed and, "
            "ideally, a real task has validated the reading strategy. "
            "op='candidates' surfaces confirmed profiles from other "
            "similarly-typed files as SUGGESTIONS ONLY — never treat a "
            "candidate as confirmed for the file you're actually looking "
            "at; always revalidate."
        ),
        "parameters": {"type": "object", "properties": {
            "op": {"type": "string", "enum": ["get", "save_draft", "confirm", "candidates"]},
            "file_path": {"type": "string", "description": "Path to any workspace file."},
            "profile_json": {"type": "string", "default": "", "description": "Full envelope JSON. Required for save_draft."},
            "corrections_json": {"type": "string", "default": "", "description": "Partial envelope fields to merge, as JSON. Optional for confirm (empty confirms as-inferred)."},
            "user_id": {"type": "string", "default": "", "description": "Required for confirm."},
        }, "required": ["op", "file_path"]},
    }},
    {"type": "function", "function": {
        "name": "run_pca",
        "description": (
            "PCA analysis. Shows how samples group by condition. "
            "For multi-sheet xlsx, set `sheet` to one of the names returned "
            "by get_schema — the tool cannot pick a sheet automatically when "
            "the schema has more than one usable sheet."
        ),
        "parameters": {"type": "object", "properties": {
            "file_path": {"type": "string"},
            "n_components": {"type": "integer", "default": 2},
            "sheet": {"type": "string", "description": "Sheet name; required only for multi-sheet xlsx."},
        }, "required": ["file_path"]},
    }},
    {"type": "function", "function": {
        "name": "run_differential",
        "description": (
            "Differential abundance between two conditions. Returns top 50 "
            "by p-value. For multi-sheet xlsx the sheet is auto-picked when "
            "exactly one sheet's `conditions[]` contains both names; "
            "otherwise set `sheet=` explicitly."
        ),
        "parameters": {"type": "object", "properties": {
            "file_path": {"type": "string"},
            "condition_a": {"type": "string"},
            "condition_b": {"type": "string"},
            "sheet": {"type": "string", "description": "Sheet name; only needed if auto-resolution is ambiguous."},
        }, "required": ["file_path", "condition_a", "condition_b"]},
    }},
    {"type": "function", "function": {
        "name": "run_enrichment",
        "description": (
            "Pathway/GO enrichment on a protein list using Fisher's exact test. "
            "Use this only after you already have a grounded/data-derived "
            "feature set. For a biological concept such as ROS stress or "
            "nitrate metabolism, call find_features_by_annotation first. "
            "For multi-sheet annotation files, set `sheet` explicitly. "
            "When the feature set comes from signed differential abundance, "
            "call this separately for up-regulated and down-regulated proteins "
            "before any combined overview. If the chosen annotation column "
            "returns fewer than five concrete ranked terms or is mostly "
            "unannotated, rerun with another pathway-relevant column such as "
            "Gene Ontology (biological process)."
        ),
        "parameters": {"type": "object", "properties": {
            "protein_ids_json": {"type": "string", "description": "Inline JSON list of protein IDs. Use only for a reasonably small list."},
            "protein_ids_file": {"type": "string", "description": "Path to a JSON list of protein IDs. Prefer this for a large list produced by run_python."},
            "annotation_file": {"type": "string"},
            "annotation_column": {"type": "string", "default": "goName"},
            "sheet": {"type": "string", "description": "Sheet name; only needed for multi-sheet annotation files."},
        }, "required": ["annotation_file"]},
    }},
    {"type": "function", "function": {
        "name": "find_features_by_annotation",
        "description": (
            "Ground a biological concept to feature/protein IDs by searching "
            "declared annotation columns. Use this before enrichment or "
            "targeted differential work when the user names a concept such as "
            "ROS stress, nitrosative stress, nitrate/nitrite metabolism, "
            "iron/heme handling, or membrane remodeling. Returns matched "
            "feature IDs plus the exact columns and snippets that matched."
        ),
        "parameters": {"type": "object", "properties": {
            "annotation_file": {"type": "string"},
            "query_terms_json": {
                "type": "string",
                "description": "JSON list of literal terms or regexes to search for."
            },
            "annotation_columns_json": {
                "type": "string",
                "default": "",
                "description": "Optional JSON list of annotation columns. Empty searches schema-declared annotation columns."
            },
            "match_mode": {
                "type": "string",
                "default": "contains",
                "description": "contains, exact, or regex."
            },
            "case_sensitive": {"type": "boolean", "default": False},
            "max_matches": {"type": "integer", "default": 100},
            "sheet": {"type": "string", "description": "Sheet name; only needed for multi-sheet annotation files."},
        }, "required": ["annotation_file", "query_terms_json"]},
    }},
    {"type": "function", "function": {
        "name": "run_correlation",
        "description": (
            "Cross-omics correlation between two datasets using a sample-linkage file. "
            "Set `sheet_a` / `sheet_b` for multi-sheet xlsx inputs."
        ),
        "parameters": {"type": "object", "properties": {
            "file_a": {"type": "string"},
            "file_b": {"type": "string"},
            "sample_links_file": {"type": "string"},
            "col_a": {"type": "string", "default": "prot_redox_id"},
            "col_b": {"type": "string", "default": "lipidomics_id"},
            "sheet_a": {"type": "string"},
            "sheet_b": {"type": "string"},
        }, "required": ["file_a", "file_b", "sample_links_file"]},
    }},
    {"type": "function", "function": {
        "name": "run_temporal_clustering",
        "description": (
            "Cluster features by temporal profile within a condition. For "
            "multi-sheet xlsx the sheet is auto-picked when exactly one "
            "sheet has both this condition and non-empty timepoints; "
            "otherwise set `sheet=` explicitly."
        ),
        "parameters": {"type": "object", "properties": {
            "file_path": {"type": "string"},
            "condition": {"type": "string"},
            "n_clusters": {"type": "integer", "default": 3},
            "sheet": {"type": "string", "description": "Sheet name; only needed if auto-resolution is ambiguous."},
        }, "required": ["file_path", "condition"]},
    }},
    {"type": "function", "function": {
        "name": "run_python",
        "description": (
            "Execute a Python snippet with pandas, numpy, scipy available. "
            "Print results via print(); only stdout is returned (truncated at "
            "10k chars). Use this when the structured analysis tools don't "
            "expose the columns or transformations you need — for example, "
            "joining a differential's top-N protein IDs with annotation "
            "columns from the source file before running enrichment on a "
            "filtered subset.\n\n"
            "PATH CONTRACT: working directory is the workspace's DATA dir. "
            "File paths inside this snippet are relative to the data dir "
            "(e.g. 'proteomics/foo.csv'), NOT relative to the repo "
            "(do NOT prefix with 'data/' — that yields 'data/data/...' and "
            "fails). The other tools (get_schema / run_differential / etc.) "
            "accept the 'data/...' prefix because they strip it; run_python "
            "does not.\n\n"
            "ARTIFACT REVIEW (ADR-008): if your snippet creates or modifies "
            "any file under the data dir, the executor automatically writes "
            "a `dataset` entry with `metadata.pending_review=True` for each "
            "changed file. The user will be asked to review before "
            "downstream agents treat that file as authoritative. Surface "
            "the `pending_review_artifacts` field in your reply so the user "
            "knows what landed. Do not repair, regenerate, normalize, "
            "transform, or substitute user-provided datasets unless the user "
            "explicitly requests it; derived files are not replacements for "
            "the originals."
        ),
        "parameters": {"type": "object", "properties": {
            "code":      {"type": "string", "description": "Python source. Use print() to return values."},
            "timeout_s": {"type": "integer", "default": 60},
        }, "required": ["code"]},
    }},
    {"type": "function", "function": {
        "name": "store_write",
        "description": "Write a typed entry to the shared project knowledge store.",
        "parameters": {"type": "object", "properties": {
            "entry_type": {"type": "string", "description": "One of: dataset, observation, interpretation, hypothesis, finding, open_question, recommendation, experiment_proposal, task, relationship, concept. A concept's first content line is its name; the rest defines its meaning and scope. background_task is reserved for the scheduler; preserve deferred requests as recorded turns or open_question entries."},
            "content": {"type": "string"},
            "source_user": {"type": "string", "description": "Who produced this (jeff, lummy, system)."},
            "derived_from": {"type": "string", "description": "Comma-separated existing knowledge-store entry IDs only. Never pass filenames or paths; name raw source files in content and omit this field when no dataset entry exists.", "default": ""},
            "metadata_json": {"type": "string", "default": "{}"},
        }, "required": ["entry_type", "content", "source_user"]},
    }},
    {"type": "function", "function": {
        "name": "store_read",
        "description": (
            "Read entries from the knowledge store with filters. Do not call "
            "with an empty argument object; use at least one of user, "
            "entry_type, since, or related_to. Prefer search_findings for "
            "chat-tier retrieval. Results are newest-first and bounded."
        ),
        "parameters": {"type": "object", "properties": {
            "user": {"type": "string", "default": ""},
            "entry_type": {"type": "string", "default": ""},
            "since": {"type": "string", "default": ""},
            "related_to": {"type": "string", "default": ""},
            "limit": {"type": "integer", "default": 100, "description": "Maximum entries to return; clamped to 1-500."},
        }},
    }},
    {"type": "function", "function": {
        "name": "store_get",
        "description": (
            "Get a single entry by ID from the knowledge store. "
            "When later evidence challenges or refines the record, qualified_by "
            "lists up to three of the newest such links, each with its source ctx "
            "key, and more says whether there are others; check them before "
            "presenting the record as current."
        ),
        "parameters": {"type": "object", "properties": {
            "entry_id": {"type": "string"},
        }, "required": ["entry_id"]},
    }},
    {"type": "function", "function": {
        "name": "store_summary",
        "description": "Summary of what is in the knowledge store (counts by type + user).",
        "parameters": {"type": "object", "properties": {}},
    }},

    # ----- Explicit pollinate trigger (Mode 1, issue #9) -----
    {"type": "function", "function": {
        "name": "run_pollinate",
        "description": (
            "Explicit user trigger to run pollinate over the workspace. "
            "Pushes the user's accumulated thinking to the network: scans the "
            "knowledge store for hypothesis/finding/open_question/"
            "interpretation/observation entries written since the last "
            "completed pollinate cursor. If the workspace is ready, enqueues a single "
            "background task to process them; otherwise returns a not-ready "
            "ack with the readiness reasons. Queued results appear at the "
            "user's next session_start after the background worker drains it; "
            "observed latency depends on worker and model load. Call this when the "
            "user says 'run pollinate' or otherwise asks to push their ideas."
        ),
        "parameters": {"type": "object", "properties": {
            "triggered_by": {"type": "string", "description": "user_id of the user issuing the trigger (e.g. 'jeff', 'lummy')."},
            "session_id":   {"type": "string", "default": "", "description": "Optional active session_id for audit."},
        }, "required": ["triggered_by"]},
    }},

    {"type": "function", "function": {
        "name": "biocyc_query",
        "description": (
            "Answer a question about genes, proteins, enzymes, complexes, "
            "pathways, reactions, compounds, or operons using the curated "
            "BioCyc database. This composite tool runs the provider-owned "
            "BioCyc skill, including frame-ID resolution, relationship "
            "traversal, absence handling, and source links. Prefer it over "
            "general knowledge when the question asks what BioCyc records."
        ),
        "parameters": {"type": "object", "properties": {
            "question": {"type": "string", "description": "The complete biological question to answer through BioCyc."},
        }, "required": ["question"]},
    }},

    {"type": "function", "function": {
        "name": "genome_scale_modeling",
        "description": (
            "Run solver-backed genome-scale metabolic modeling through the "
            "isolated COBRApy and MICOM provider. Use this for requests to run "
            "FBA, pFBA, FVA, model inspection, model comparison, or MICOM "
            "cooperative tradeoff. The provider resolves a requested model "
            "against the workspace catalog, verifies its hash, invokes the "
            "actual solver, and returns an execution receipt. Never replace "
            "this tool with heuristic Python code for a quantitative flux "
            "claim. A pFBA zero is one parsimonious solution; use FVA before "
            "claiming a reaction is forced to zero."
        ),
        "parameters": {"type": "object", "properties": {
            "question": {
                "type": "string",
                "description": (
                    "The complete modeling request, including task, model name, "
                    "reactions, objective/media, and MICOM community inputs when applicable."
                ),
            },
        }, "required": ["question"]},
    }},

    {"type": "function", "function": {
        "name": "afm_pfm",
        "description": (
            "Analyse raw piezoresponse force microscopy images (.ibw) and "
            "trajectory streams from the ATHENA trajectory-lithography campaign "
            "with the team's own tools. Use this for any value taken from an "
            "image or stream: scan geometry, centre, save time, DART settings "
            "and holder; signed response, sideband agreement (r12) and readout "
            "flags; stripe orientation (A/B/C window classes, director, "
            "anisotropy); as-grown null references; conversion of a prepared "
            "site by a later write; lattice-pattern following; topography "
            "change and debris between two reads; auditing or compiling "
            "trajectory streams. It can save the campaign's orientation and "
            "height-difference figures as PNGs under outputs/afm_pfm/figures/ "
            "for inspect_image."
        ),
        "parameters": {"type": "object", "properties": {
            "question": {
                "type": "string",
                "description": (
                    "The complete request, naming each frame or stream by its "
                    "path in the workspace data folder, e.g. "
                    "raw_data/260924/PZTO_LDART_0063.ibw or "
                    "recipes/trajectories/SQ12_A600.txt, the values needed, and "
                    "whether a figure should be saved."
                ),
            },
        }, "required": ["question"]},
    }},

    {"type": "function", "function": {
        "name": "literature_search",
        "description": (
            "Search the biomedical literature through PubMed and return "
            "bounded, structured, attributable records. Call this whenever "
            "the user asks what papers, publications, or prior literature "
            "report about a topic, even when they do not name PubMed or this "
            "tool. Translate the request into a concise PubMed expression: "
            "use a few distinctive biological terms, group synonyms in "
            "parentheses with OR, and combine concept groups with AND instead "
            "of passing complete prose. "
            "This is not unrestricted web search. Results include "
            "title, authors, year, journal, DOI when available, PMID, a "
            "canonical PubMed URL, the exact query, provider, retrieval time, "
            "and query provenance. Preserve those identifiers when answering. "
            "A no-results or provider-error response is authoritative for the "
            "attempt: report it explicitly and never substitute invented "
            "citations or unsupported general knowledge."
        ),
        "parameters": {"type": "object", "properties": {
            "question": {
                "type": "string",
                "minLength": 1,
                "maxLength": 500,
                "description": (
                    "Concise PubMed search expression, not the user's complete "
                    "prose question."
                ),
            },
            "max_results": {
                "type": "integer",
                "minimum": 1,
                "maximum": 10,
                "default": 5,
                "description": "Maximum PubMed records to return.",
            },
        }, "required": ["question"]},
    }},

    {"type": "function", "function": {
        "name": "run_investigation",
        "description": (
            "Run a workspace-specific scientific investigation. Use this for "
            "pathways, enrichment, non-literature reference providers, raw-file "
            "computation, or multi-step domain work. Routine schema, PCA, "
            "differential, correlation, and temporal analyses stay direct. "
            "Requests only for papers, publications, or citations also stay "
            "direct through literature_search, even when several records must "
            "be selected or summarized. "
            "The server resolves the workspace's specialist capability "
            "packs and the investigator selects the required chain. Returns "
            "the stored finding, context-bearing entry ID, notebook path, "
            "tool chain, and runtime. Do not use it for lifecycle, routine "
            "file management, or knowledge retrieval; those stay direct. "
            "Do not call this for work the user explicitly deferred until "
            "they step away; route that through the session lifecycle "
            "(session_mark_idle or session_end) instead."
        ),
        "parameters": {"type": "object", "properties": {
            "question": {"type": "string"},
            "user_id": {"type": "string", "description": "Configured project user ID."},
        }, "required": ["question", "user_id"]},
    }},

    {"type": "function", "function": {
        "name": "tag_entry",
        "description": (
            "Persist a canonical hashtag command. Use #idea for a hypothesis, "
            "#question for an open question, #result for a finding, #note for "
            "an observation, and #share for a recommendation. Provide content "
            "for a new entry or entry_id to tag an existing entry."
        ),
        "parameters": {"type": "object", "properties": {
            "tag": {"type": "string"},
            "user_id": {"type": "string", "description": "Configured project user ID."},
            "content": {"type": "string", "default": ""},
            "entry_id": {"type": "string", "default": ""},
            "context": {"type": "string", "default": ""},
            "derived_from": {"type": "string", "default": ""},
        }, "required": ["tag", "user_id"]},
    }},

    # ----- ADR-008 review acknowledgement -----
    {"type": "function", "function": {
        "name": "review_entry",
        "description": (
            "Acknowledge a system-generated entry as reviewed (ADR-008). "
            "Clears `metadata.pending_review` on the entry, stamps "
            "`reviewed_by` + `reviewed_at`, optionally records a short "
            "`note`. No-op when the entry is not pending review. "
            "Rejection (entry is wrong, do not use) goes through the "
            "existing `flag_stale` path, not this tool. Call when the "
            "user says 'I've reviewed X', 'cleared X', 'accept X', or "
            "similar."
        ),
        "parameters": {"type": "object", "properties": {
            "entry_id": {"type": "string"},
            "user_id":  {"type": "string", "description": "Who is doing the reviewing."},
            "note":     {"type": "string", "default": "", "description": "Optional short comment, truncated at 500 chars."},
        }, "required": ["entry_id", "user_id"]},
    }},

    # ----- Browser/Desktop session lifecycle -----
    {"type": "function", "function": {
        "name": "session_start",
        "description": (
            "Start the configured user's conversation session before any "
            "substantive response. SessionRunner makes this idempotent because "
            "its host opens the same session before the model turn."
        ),
        "parameters": {"type": "object", "properties": {
            "user_id": {"type": "string", "description": "Configured project user ID."},
            "conversation_id": {"type": "string", "default": "default"},
        }, "required": ["user_id"]},
    }},
    {"type": "function", "function": {
        "name": "session_record_turn",
        "description": (
            "Record one user or assistant turn in the active session. Browser "
            "clients call this explicitly; SessionRunner already records turn "
            "boundaries and treats the model call as an idempotent acknowledgement."
        ),
        "parameters": {"type": "object", "properties": {
            "user_id": {"type": "string", "description": "Configured project user ID."},
            "conversation_id": {"type": "string", "default": "default"},
            "role": {"type": "string", "enum": ["user", "assistant"]},
            "content": {"type": "string"},
            "tool_names": {"type": "string", "default": ""},
            "event_id": {"type": "string", "default": ""},
        }, "required": ["user_id", "role", "content"]},
    }},
    {"type": "function", "function": {
        "name": "session_mark_idle",
        "description": (
            "Mark the active session idle when the user steps away but plans "
            "to return to the same thread."
        ),
        "parameters": {"type": "object", "properties": {
            "user_id": {"type": "string", "description": "Configured project user ID."},
            "conversation_id": {"type": "string", "default": "default"},
        }, "required": ["user_id"]},
    }},
    {"type": "function", "function": {
        "name": "session_end",
        "description": (
            "End the active session when the user is leaving the thread for "
            "good and dispatch asynchronous intent review."
        ),
        "parameters": {"type": "object", "properties": {
            "user_id": {"type": "string", "description": "Configured project user ID."},
            "conversation_id": {"type": "string", "default": "default"},
        }, "required": ["user_id"]},
    }},

    # ----- PathwaySeeker (KEGG-style metabolic-network graph queries) -----
    {"type": "function", "function": {
        "name": "pathway_summary",
        "description": (
            "Return node + edge counts and a sample of node IDs from a "
            "metabolic-network JSON graph. Call this first to confirm the "
            "graph file exists and to learn the ID convention before "
            "querying specific compounds."
        ),
        "parameters": {"type": "object", "properties": {
            "file_path": {"type": "string", "description": "Path to the graph JSON, relative to the workspace data dir (e.g. 'putida_proteins_graph.json')."},
        }, "required": ["file_path"]},
    }},
    {"type": "function", "function": {
        "name": "pathway_neighbors",
        "description": (
            "BFS neighborhood of a compound in the metabolic-network graph. "
            "Returns up to `max_hops` away, with the edge label (KEGG reaction "
            "id + full reaction equation) for each step. Treats edges as "
            "undirected — reactions are reversible at this level. Use this "
            "to answer 'what reactions touch compound X' or 'what compounds "
            "are within N steps of X'."
        ),
        "parameters": {"type": "object", "properties": {
            "file_path": {"type": "string"},
            "compound":  {"type": "string", "description": "Compound ID (e.g. 'C00022' for pyruvate)."},
            "max_hops":  {"type": "integer", "default": 1, "description": "BFS depth from the start compound."},
        }, "required": ["file_path", "compound"]},
    }},
    {"type": "function", "function": {
        "name": "pathway_path",
        "description": (
            "Return one provenance-rich pathway answer between two graph "
            "nodes. Searches the curated graph first; if the endpoints are "
            "in disconnected components, asks an LLM bridge oracle for "
            "hypothesized links between existing nodes, augments a copy of "
            "the graph, and scores the answer. Always relay "
            "`provenance_summary`; any inferred hop is a hypothesized "
            "bridge pending validation, not an established graph fact."
        ),
        "parameters": {"type": "object", "properties": {
            "file_path": {"type": "string"},
            "source":    {"type": "string", "description": "Starting compound ID."},
            "target":    {"type": "string", "description": "Destination compound ID."},
            "cutoff":    {"type": "integer", "default": 5, "description": "Max hops to search."},
            "max_paths": {"type": "integer", "default": 5, "description": "Cap on returned candidates; `truncated`=true if more existed."},
        }, "required": ["file_path", "source", "target"]},
    }},

    # ----- Chat-tier retrieval (read-only) -----
    {"type": "function", "function": {
        "name": "search_findings",
        "description": (
            "Return candidate findings from the knowledge store with full "
            "TLDR + metadata. This is a structured-filter primitive, NOT "
            "a search engine: no scoring, no semantic ranking — that's "
            "your job. Read the returned TLDRs and decide relevance using "
            "the user's question and conversation context. A hypothesis or "
            "question its author reworded carries `revised`, its current "
            "wording, which supersedes its TLDR. Each candidate "
            "includes an entry_id; resolve selected current candidates with "
            "get_context(context_id='ctx:<entry_id>') for authoritative content. "
            "Do not use get_finding for ordinary current retrieval; it is a "
            "legacy compatibility read. "
            "Request provenance only when relationships help, then call "
            "get_context_evidence(context_id='ctx:<entry_id>') when stored "
            "notebook evidence is available. ALWAYS call this before answering a 'what did we "
            "find / conclude' question. "
            "A row carries qualified=true when later evidence challenges or "
            "refines its record; open it before relying on it."
        ),
        "parameters": {"type": "object", "properties": {
            "contains":    {"type": "string", "default": "", "description": "Optional case-insensitive substring filter against tldr + content + any revised wording. Binary include/exclude (no scoring). Leave empty to get all entries matching the structured filters."},
            "entry_type":  {"type": "string", "default": "finding", "description": "Filter by entry type. Default 'finding'."},
            "source_user": {"type": "string", "default": "", "description": "Filter by source_user (e.g. 'jeff', 'system')."},
            "since":       {"type": "string", "default": "", "description": "ISO8601 timestamp; only return entries newer than this."},
            "limit":       {"type": "integer", "default": 50, "description": "Safety cap on result size; sort is timestamp-DESC so most recent N return first."},
        }},
    }},
    {"type": "function", "function": {
        "name": "get_finding",
        "description": (
            "Legacy compatibility read for a single finding's full content "
            "+ metadata. Use only when a caller explicitly requires the "
            "legacy finding-record shape. For candidates returned by "
            "search_findings, use get_context(context_id='ctx:<entry_id>') "
            "so current visibility, staleness, attribution, and bounded "
            "provenance remain connected. "
            "When later evidence challenges or refines the record, qualified_by "
            "lists up to three of the newest such links, each with its source ctx "
            "key, and more says whether there are others; check them before "
            "presenting the record as current."
        ),
        "parameters": {"type": "object", "properties": {
            "entry_id": {"type": "string"},
        }, "required": ["entry_id"]},
    }},
    {"type": "function", "function": {
        "name": "get_project_memory",
        "description": (
            "Return a bounded, newest-first Project Memory routing snapshot "
            "computed from current visible knowledge-store entries. Each "
            "record has a context_id for optional get_context resolution. "
            "A separate thread_frontier contains at most 20 latest Pollinate "
            "thread routes without displacing records; resolve a selected "
            "thread context_id for its full synthesis and provenance. The "
            "tool is read-only and performs no relevance ranking. "
            "A row carries qualified=true when later evidence challenges or "
            "refines its record; open it before relying on it."
        ),
        "parameters": {"type": "object", "properties": {
            "limit": {"type": "integer", "default": 200, "description": "Maximum routing records to return; clamped to 1-500."},
        }},
    }},
    {"type": "function", "function": {
        "name": "get_scientific_model",
        "description": (
            "Return the project's scientific model: objectives, concepts with "
            "definitions, questions and Pollinate threads, and labeled "
            "relationships (concerns, subtopic_of, addresses, requires, "
            "supports, challenges, refines, related_to) with their rationale. "
            "Pass topic (a concept, question or thread entry ID) for that "
            "topic's direct connections. Each node and linked record carries a "
            "ctx: key; resolve it with get_context or get_finding to read the "
            "original evidence. Edges marked needs_reassessment rest on stale "
            "or superseded records. Read-only; no LLM call."
        ),
        "parameters": {"type": "object", "properties": {
            "format": {"type": "string", "enum": ["json", "markdown"], "default": "json"},
            "topic": {"type": "string", "default": "", "description": "Optional entry ID or ctx: key to focus on."},
        }},
    }},
    {"type": "function", "function": {
        "name": "get_context",
        "description": (
            "Resolve a Project Memory context key to the current full visible "
            "entry. Set include_provenance=true only when bounded one-hop "
            "parent and child summaries are needed. Accepts "
            "either ctx:<entry_id> or the raw entry ID. This read-only tool "
            "does not retrieve notebook contents; use "
            "get_context_evidence when available_details advertises "
            "investigation_notebook. "
            "When later evidence challenges or refines the record, qualified_by "
            "lists up to three of the newest such links, each with its source ctx "
            "key, and more says whether there are others; check them before "
            "presenting the record as current."
        ),
        "parameters": {"type": "object", "properties": {
            "context_id": {"type": "string"},
            "include_provenance": {
                "type": "boolean",
                "default": False,
                "description": "Include bounded one-hop parent and child summaries.",
            },
        }, "required": ["context_id"]},
    }},
    {"type": "function", "function": {
        "name": "get_context_evidence",
        "description": (
            "Read stored investigation-notebook evidence authorized by a "
            "visible Project Memory context entry. Accepts ctx:<entry_id> or "
            "the raw entry ID. Default cells='' returns a bounded table of "
            "contents and should be called before selecting cells. Then pass "
            "unique indices such as cells='0,3,5' for stored source and "
            "outputs. Use cells='all' only when the user explicitly requests "
            "all evidence. This tool never executes or edits notebook cells."
        ),
        "parameters": {"type": "object", "properties": {
            "context_id": {"type": "string", "description": "Raw entry UUID or ctx:<entry UUID>."},
            "cells": {"type": "string", "default": "", "description": "Cell selector: '' (TOC), 'all' (full), or unique comma-separated indices like '0,3,5'."},
        }, "required": ["context_id"]},
    }},
]


# Background investigations don't get ingestion — overnight tasks operate on
# files whose schemas are already cached. store_summary is also excluded to
# reduce context noise (the investigator is scoped to specific analyses).
# Chat-tier retrieval tools are excluded too — the investigator writes
# findings; it doesn't need to search them.
def background_tool_definitions(project_config=None) -> list[dict]:
    """Return the specialist tool surface resolved for one workspace."""
    enabled_packs = (
        getattr(project_config, "specialist_capability_packs", None)
        if project_config is not None
        else None
    )
    names = background_capabilities(enabled_packs)
    return [
        definition
        for definition in CAPABILITY_DEFINITIONS
        if definition["function"]["name"] in names
    ]


def background_tool_instructions(project_config=None) -> list[str]:
    """Return prompt constraints owned by one workspace's specialist packs."""
    enabled_packs = (
        getattr(project_config, "specialist_capability_packs", None)
        if project_config is not None
        else None
    )
    return list(specialist_instructions(enabled_packs))


def background_finding_normalizer(project_config=None):
    """Return the selected packs' pre-persistence content normalizer."""
    enabled_packs = (
        getattr(project_config, "specialist_capability_packs", None)
        if project_config is not None
        else None
    )
    return lambda content: normalize_specialist_finding(content, enabled_packs)


# Public outer-agent surface. Domain-specific tools remain installed in
# CAPABILITY_DEFINITIONS but are reached through run_investigation.
_PUBLIC_TOOL_NAMES = capabilities_for(MCP_PUBLIC)
TOOL_DEFINITIONS: list[dict] = [
    definition
    for definition in CAPABILITY_DEFINITIONS
    if definition["function"]["name"] in _PUBLIC_TOOL_NAMES
]


# Legacy/default investigator surface enables every installed specialist pack.
BACKGROUND_TOOL_DEFS: list[dict] = background_tool_definitions()


# Chat-tier surface — read-only retrieval over findings and notebooks for
# scripts/ask.py and future read-only consumers.
_CHAT_TOOL_NAMES = capabilities_for(CHAT)
CHAT_TOOL_DEFS: list[dict] = [
    t for t in CAPABILITY_DEFINITIONS if t["function"]["name"] in _CHAT_TOOL_NAMES
]
