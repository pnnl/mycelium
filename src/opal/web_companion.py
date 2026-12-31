"""Serve Mycelium's browser companion pages beside the MCP endpoint.

Strategy: keep the web surface deliberately small and server-rendered. The
join page reads workspace configuration and generated instruction files. Upload
and download links accept short-lived HMAC tokens so browser-local bytes move
over HTTP while chat carries only URLs. The module has no background state
beyond the caller-provided signing secret.

Entry points: `make_upload_token`, `verify_upload_token`, `render_join_page`,
`render_upload_page`, `handle_upload_post`, `make_download_token`,
`verify_download_token`, and `handle_download_get`.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import html
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, JSONResponse, Response

from opal.tool_executors import (
    _WORKSPACE_FILES_SIZE_LIMIT,
    _validate_workspace_filename,
    workspace_files_op,
    write_browser_uploaded_workspace_file,
)
from opal.workspace import WorkspaceContext

UPLOAD_TOKEN_TTL_SECONDS = 15 * 60
BRAND_NAME = "Mycelium"
LOGO_PATH = "/assets/mycelium_logo.png"


@dataclass(frozen=True)
class UploadTokenClaims:
    workspace_id: str
    user_id: str
    expires_at: int


@dataclass(frozen=True)
class DownloadTokenClaims:
    workspace_id: str
    user_id: str
    filename: str
    expires_at: int


@dataclass(frozen=True)
class FileExplorerTokenClaims:
    workspace_id: str
    user_id: str
    expires_at: int


def make_upload_token(
    *,
    secret: str,
    workspace_id: str,
    user_id: str,
    ttl_seconds: int = UPLOAD_TOKEN_TTL_SECONDS,
    now: int | None = None,
) -> str:
    """Create a signed, short-lived token scoped to one workspace and user."""
    issued_at = int(time.time()) if now is None else int(now)
    payload = {
        "workspace_id": workspace_id,
        "user_id": user_id,
        "expires_at": issued_at + int(ttl_seconds),
    }
    payload_bytes = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    signature = hmac.new(secret.encode(), payload_bytes, hashlib.sha256).digest()
    return f"{_b64(payload_bytes)}.{_b64(signature)}"


def verify_upload_token(
    token: str,
    *,
    secret: str,
    now: int | None = None,
) -> UploadTokenClaims:
    """Return token claims or raise ValueError for malformed, expired, or forged tokens."""
    try:
        payload_part, signature_part = token.split(".", 1)
        payload_bytes = _unb64(payload_part)
        signature = _unb64(signature_part)
    except Exception as e:
        raise ValueError("upload token is malformed") from e

    expected = hmac.new(secret.encode(), payload_bytes, hashlib.sha256).digest()
    if not hmac.compare_digest(signature, expected):
        raise ValueError("upload token signature is invalid")

    try:
        payload = json.loads(payload_bytes.decode())
        claims = UploadTokenClaims(
            workspace_id=str(payload["workspace_id"]),
            user_id=str(payload["user_id"]),
            expires_at=int(payload["expires_at"]),
        )
    except Exception as e:
        raise ValueError("upload token payload is invalid") from e

    current = int(time.time()) if now is None else int(now)
    if claims.expires_at < current:
        raise ValueError("upload token has expired")
    return claims


def make_download_token(
    *,
    secret: str,
    workspace_id: str,
    user_id: str,
    filename: str,
    ttl_seconds: int = UPLOAD_TOKEN_TTL_SECONDS,
    now: int | None = None,
) -> str:
    """Create a signed, short-lived token for one workspace file download."""
    issued_at = int(time.time()) if now is None else int(now)
    payload = {
        "workspace_id": workspace_id,
        "user_id": user_id,
        "filename": _validate_workspace_filename(filename),
        "expires_at": issued_at + int(ttl_seconds),
    }
    payload_bytes = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    signature = hmac.new(secret.encode(), payload_bytes, hashlib.sha256).digest()
    return f"{_b64(payload_bytes)}.{_b64(signature)}"


def verify_download_token(
    token: str,
    *,
    secret: str,
    now: int | None = None,
) -> DownloadTokenClaims:
    """Return download claims or raise ValueError for malformed, expired, or forged tokens."""
    try:
        payload_part, signature_part = token.split(".", 1)
        payload_bytes = _unb64(payload_part)
        signature = _unb64(signature_part)
    except Exception as e:
        raise ValueError("download token is malformed") from e

    expected = hmac.new(secret.encode(), payload_bytes, hashlib.sha256).digest()
    if not hmac.compare_digest(signature, expected):
        raise ValueError("download token signature is invalid")

    try:
        payload = json.loads(payload_bytes.decode())
        claims = DownloadTokenClaims(
            workspace_id=str(payload["workspace_id"]),
            user_id=str(payload["user_id"]),
            filename=_validate_workspace_filename(str(payload["filename"])),
            expires_at=int(payload["expires_at"]),
        )
    except Exception as e:
        raise ValueError("download token payload is invalid") from e

    current = int(time.time()) if now is None else int(now)
    if claims.expires_at < current:
        raise ValueError("download token has expired")
    return claims


def make_file_explorer_token(
    *,
    secret: str,
    workspace_id: str,
    user_id: str,
    ttl_seconds: int = UPLOAD_TOKEN_TTL_SECONDS,
    now: int | None = None,
) -> str:
    """Create a signed, short-lived token for the restricted file explorer."""
    issued_at = int(time.time()) if now is None else int(now)
    payload = {
        "purpose": "file_explorer",
        "workspace_id": workspace_id,
        "user_id": user_id,
        "expires_at": issued_at + int(ttl_seconds),
    }
    payload_bytes = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    signature = hmac.new(secret.encode(), payload_bytes, hashlib.sha256).digest()
    return f"{_b64(payload_bytes)}.{_b64(signature)}"


def verify_file_explorer_token(
    token: str,
    *,
    secret: str,
    now: int | None = None,
) -> FileExplorerTokenClaims:
    """Return file-explorer claims or raise ValueError for invalid tokens."""
    try:
        payload_part, signature_part = token.split(".", 1)
        payload_bytes = _unb64(payload_part)
        signature = _unb64(signature_part)
    except Exception as e:
        raise ValueError("file explorer token is malformed") from e

    expected = hmac.new(secret.encode(), payload_bytes, hashlib.sha256).digest()
    if not hmac.compare_digest(signature, expected):
        raise ValueError("file explorer token signature is invalid")

    try:
        payload = json.loads(payload_bytes.decode())
        if payload.get("purpose") != "file_explorer":
            raise ValueError("wrong token purpose")
        claims = FileExplorerTokenClaims(
            workspace_id=str(payload["workspace_id"]),
            user_id=str(payload["user_id"]),
            expires_at=int(payload["expires_at"]),
        )
    except Exception as e:
        raise ValueError("file explorer token payload is invalid") from e

    current = int(time.time()) if now is None else int(now)
    if claims.expires_at < current:
        raise ValueError("file explorer token has expired")
    return claims


def build_upload_url(base_url: str, token: str) -> str:
    return f"{base_url.rstrip('/')}/upload?t={quote(token)}"


def build_download_url(base_url: str, token: str) -> str:
    return f"{base_url.rstrip('/')}/download?t={quote(token)}"


def build_file_explorer_url(base_url: str, token: str) -> str:
    return f"{base_url.rstrip('/')}/files?t={quote(token)}"


def build_join_url(base_url: str, workspace_id: str, user_id: str = "") -> str:
    url = f"{base_url.rstrip('/')}/join/{quote(workspace_id)}"
    if user_id:
        url += f"?user_id={quote(user_id)}"
    return url


def render_join_page(
    *,
    ctx: WorkspaceContext,
    base_url: str,
    user_id: str = "",
    distros_dir: Path,
) -> HTMLResponse:
    users = ctx.project_config.users
    selected_user = user_id if user_id in users else ""
    instruction_text = _read_instruction_file(
        distros_dir=distros_dir,
        workspace_id=ctx.workspace_id,
        user_id=selected_user,
    )
    body = _page_shell(
        title=f"Join {_brand_text(ctx.project_config.project_name)}",
        main=_render_join_main(ctx, base_url, users, selected_user, instruction_text),
    )
    return HTMLResponse(body)


def render_upload_page(
    *,
    token: str,
    secret: str,
) -> HTMLResponse:
    try:
        claims = verify_upload_token(token, secret=secret)
        error = ""
    except ValueError as e:
        claims = None
        error = str(e)
    body = _page_shell(
        title=f"Upload to {BRAND_NAME}",
        main=_render_upload_main(token=token, claims=claims, error=error),
    )
    return HTMLResponse(body, status_code=400 if error else 200)


def render_file_explorer_page(
    *,
    token: str,
    secret: str,
) -> HTMLResponse:
    try:
        verify_file_explorer_token(token, secret=secret)
        error = ""
    except ValueError as e:
        error = str(e)
    body = _page_shell(
        title=f"{BRAND_NAME} File Explorer",
        main=_render_file_explorer_main(token=token, error=error),
    )
    return HTMLResponse(body, status_code=400 if error else 200)


async def handle_upload_post(
    request: Request,
    *,
    secret: str,
    get_workspace,
) -> Response:
    token = request.query_params.get("t", "")
    try:
        claims = verify_upload_token(token, secret=secret)
        upload = await _extract_single_upload(request)
        data = await _read_upload_bytes(upload)
        ctx = get_workspace(claims.workspace_id)
        result_json = write_browser_uploaded_workspace_file(
            data_dir=str(ctx.data_dir),
            filename=upload.filename or "",
            data=data,
            user_id=claims.user_id,
            content_type=upload.content_type or "",
        )
        result = json.loads(result_json)
        return JSONResponse({
            "status": "uploaded",
            "workspace_id": claims.workspace_id,
            "user_id": claims.user_id,
            "file": os.path.basename(result["path"]),
            "size_bytes": result["size_bytes"],
            "sha256": result["sha256"],
        })
    except Exception as e:
        return JSONResponse({"status": "error", "error": str(e)}, status_code=400)


async def handle_files_upload_post(
    request: Request,
    *,
    secret: str,
    get_workspace,
) -> Response:
    token = request.query_params.get("t", "")
    try:
        claims = verify_file_explorer_token(token, secret=secret)
        upload = await _extract_single_upload(request)
        data = await _read_upload_bytes(upload)
        ctx = get_workspace(claims.workspace_id)
        result_json = write_browser_uploaded_workspace_file(
            data_dir=str(ctx.data_dir),
            filename=upload.filename or "",
            data=data,
            user_id=claims.user_id,
            content_type=upload.content_type or "",
        )
        result = json.loads(result_json)
        return JSONResponse({
            "status": "uploaded",
            "file": os.path.basename(result["path"]),
            "size_bytes": result["size_bytes"],
            "sha256": result["sha256"],
        })
    except Exception as e:
        return JSONResponse({"status": "error", "error": str(e)}, status_code=400)


async def handle_download_get(
    request: Request,
    *,
    secret: str,
    get_workspace,
) -> Response:
    token = request.query_params.get("t", "")
    try:
        claims = verify_download_token(token, secret=secret)
        ctx = get_workspace(claims.workspace_id)
        path = Path(ctx.data_dir) / claims.filename
        if not path.exists():
            raise FileNotFoundError(
                f"{claims.filename} does not exist in workspace; nothing to download."
            )
        if not path.is_file():
            raise ValueError(f"{claims.filename} is not a downloadable file.")
        return FileResponse(path, filename=claims.filename)
    except Exception as e:
        return Response(str(e), status_code=400, media_type="text/plain")


async def handle_files_list_get(
    request: Request,
    *,
    secret: str,
    get_workspace,
) -> Response:
    try:
        claims = verify_file_explorer_token(request.query_params.get("t", ""), secret=secret)
        ctx = get_workspace(claims.workspace_id)
        result = workspace_files_op(
            "list",
            data_dir=str(ctx.data_dir),
            schema_dir=str(ctx.schema_dir),
            user_id=claims.user_id,
        )
        return JSONResponse({"status": "ok", "files": json.loads(result)})
    except Exception as e:
        return JSONResponse({"status": "error", "error": str(e)}, status_code=400)


async def handle_files_rename_post(
    request: Request,
    *,
    secret: str,
    get_workspace,
) -> Response:
    try:
        claims = verify_file_explorer_token(request.query_params.get("t", ""), secret=secret)
        payload = await request.json()
        ctx = get_workspace(claims.workspace_id)
        result = workspace_files_op(
            "rename",
            data_dir=str(ctx.data_dir),
            schema_dir=str(ctx.schema_dir),
            filename=payload.get("filename"),
            new_filename=payload.get("new_filename"),
            user_id=claims.user_id,
        )
        return JSONResponse({"status": "renamed", "result": json.loads(result)})
    except Exception as e:
        return JSONResponse({"status": "error", "error": str(e)}, status_code=400)


async def handle_files_delete_post(
    request: Request,
    *,
    secret: str,
    get_workspace,
) -> Response:
    try:
        claims = verify_file_explorer_token(request.query_params.get("t", ""), secret=secret)
        payload = await request.json()
        ctx = get_workspace(claims.workspace_id)
        result = workspace_files_op(
            "delete",
            data_dir=str(ctx.data_dir),
            schema_dir=str(ctx.schema_dir),
            filename=payload.get("filename"),
            user_id=claims.user_id,
        )
        return JSONResponse({"status": "deleted", "result": json.loads(result)})
    except Exception as e:
        return JSONResponse({"status": "error", "error": str(e)}, status_code=400)


async def handle_files_download_get(
    request: Request,
    *,
    secret: str,
    get_workspace,
) -> Response:
    try:
        claims = verify_file_explorer_token(request.query_params.get("t", ""), secret=secret)
        filename = _validate_workspace_filename(request.query_params.get("filename", ""))
        ctx = get_workspace(claims.workspace_id)
        path = Path(ctx.data_dir) / filename
        if not path.exists():
            raise FileNotFoundError(
                f"{filename} does not exist in workspace; nothing to download."
            )
        if not path.is_file():
            raise ValueError(f"{filename} is not a downloadable file.")
        return FileResponse(path, filename=filename)
    except Exception as e:
        return Response(str(e), status_code=400, media_type="text/plain")


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode().rstrip("=")


def _unb64(text: str) -> bytes:
    padding = "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode(text + padding)


async def _extract_single_upload(request: Request):
    form = await request.form()
    upload = form.get("file")
    if upload is None or not hasattr(upload, "filename"):
        raise ValueError("POST /upload requires one multipart file field named 'file'.")
    return upload


async def _read_upload_bytes(upload) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await upload.read(1024 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > _WORKSPACE_FILES_SIZE_LIMIT:
            raise ValueError(
                f"file size exceeds 25 MB limit ({_WORKSPACE_FILES_SIZE_LIMIT} bytes)."
            )
        chunks.append(chunk)
    if not chunks:
        raise ValueError("uploaded file is empty")
    return b"".join(chunks)


def _read_instruction_file(
    *,
    distros_dir: Path,
    workspace_id: str,
    user_id: str,
) -> str:
    if not user_id:
        return ""
    path = distros_dir / workspace_id / f"project_instructions_{user_id}.md"
    if not path.exists():
        return ""
    return path.read_text()


def _brand_text(text: str) -> str:
    return text.replace("OPAL", BRAND_NAME)


def _render_join_main(
    ctx: WorkspaceContext,
    base_url: str,
    users: dict,
    selected_user: str,
    instruction_text: str,
) -> str:
    workspace_id = html.escape(ctx.workspace_id)
    project_name = html.escape(_brand_text(ctx.project_config.project_name))
    description = html.escape(ctx.project_config.project_description.strip())
    mcp_url = html.escape(f"{base_url.rstrip('/')}/sse")
    user_links = "".join(
        _user_link(base_url, ctx.workspace_id, user_id, user_id == selected_user)
        for user_id in users
    )
    datasets = "".join(
        f"<li><strong>{html.escape(name)}</strong><span>{html.escape(meta.get('file', ''))}</span></li>"
        for name, meta in ctx.project_config.datasets.items()
    )
    instructions = html.escape(instruction_text)
    copy_button = (
        "<button id=\"copyInstructions\" type=\"button\">Copy Instructions</button>"
        if instruction_text else ""
    )
    selected_block = (
        f"""
        <section>
          <h2>Claude Project Instructions</h2>
          <div class="actions">
            {copy_button}
            <a class="button" href="https://claude.ai/projects" target="_blank" rel="noreferrer">Open Claude Projects</a>
          </div>
          <textarea id="instructions" readonly>{instructions}</textarea>
        </section>
        """
        if selected_user else
        """
        <section>
          <h2>Choose a User</h2>
          <p>Select who is joining this workspace to reveal the matching project instructions.</p>
        </section>
        """
    )
    return f"""
      <header>
        <div class="brand">
          <img src="{LOGO_PATH}" alt="Mycelium logo" />
          <div>
            <p class="eyebrow">Mycelium Join</p>
            <h1>{project_name}</h1>
          </div>
        </div>
        <p>{description}</p>
      </header>
      <section class="grid">
        <div>
          <h2>Workspace</h2>
          <dl>
            <dt>ID</dt><dd>{workspace_id}</dd>
            <dt>MCP SSE</dt><dd><code>{mcp_url}</code></dd>
          </dl>
        </div>
        <div>
          <h2>Users</h2>
          <div class="pills">{user_links}</div>
        </div>
      </section>
      <section>
        <h2>Data Inventory</h2>
        <ul class="datasets">{datasets}</ul>
      </section>
      {selected_block}
      <script>
        const button = document.getElementById("copyInstructions");
        if (button) {{
          button.addEventListener("click", async () => {{
            const text = document.getElementById("instructions").value;
            await navigator.clipboard.writeText(text);
            button.textContent = "Copied";
          }});
        }}
      </script>
    """


def _user_link(base_url: str, workspace_id: str, user_id: str, selected: bool) -> str:
    cls = "pill selected" if selected else "pill"
    return (
        f"<a class=\"{cls}\" href=\"{html.escape(build_join_url(base_url, workspace_id, user_id))}\">"
        f"{html.escape(user_id)}</a>"
    )


def _render_upload_main(
    *,
    token: str,
    claims: UploadTokenClaims | None,
    error: str,
) -> str:
    if error:
        return f"""
          <header>
            <p class="eyebrow">Mycelium Upload</p>
            <h1>Upload Link Unavailable</h1>
            <p>{html.escape(error)}</p>
          </header>
        """
    assert claims is not None
    return f"""
      <header>
        <div class="brand">
          <img src="{LOGO_PATH}" alt="Mycelium logo" />
          <div>
            <p class="eyebrow">Mycelium Upload</p>
            <h1>Drop a Workspace File</h1>
          </div>
        </div>
        <p>This upload is scoped to your current Mycelium workspace.</p>
      </header>
      <section>
        <form id="uploadForm">
          <label id="dropZone" for="fileInput">
            <strong>Drop CSV, XLSX, JSON, Markdown, DOCX, PDF, TIFF, or OME-TIFF here</strong>
            <span>or click to choose a file</span>
          </label>
          <input id="fileInput" name="file" type="file" />
          <progress id="progress" max="100" value="0"></progress>
          <p id="status" aria-live="polite">Waiting for a file.</p>
        </form>
      </section>
      <script>
        const token = {json.dumps(token)};
        const input = document.getElementById("fileInput");
        const zone = document.getElementById("dropZone");
        const progress = document.getElementById("progress");
        const status = document.getElementById("status");

        function escapeHtml(value) {{
          return String(value).replace(/[&<>"']/g, char => ({{
            "&": "&amp;",
            "<": "&lt;",
            ">": "&gt;",
            '"': "&quot;",
            "'": "&#39;"
          }}[char]));
        }}

        function upload(file) {{
          const form = new FormData();
          form.append("file", file);
          const xhr = new XMLHttpRequest();
          xhr.open("POST", `/upload?t=${{encodeURIComponent(token)}}`);
          xhr.upload.addEventListener("progress", event => {{
            if (event.lengthComputable) {{
              progress.value = Math.round((event.loaded / event.total) * 100);
              status.textContent = `Uploading ${{file.name}} (${{progress.value}}%)`;
            }} else {{
              status.textContent = `Uploading ${{file.name}}`;
            }}
          }});
          xhr.addEventListener("load", () => {{
            let payload = {{}};
            try {{ payload = JSON.parse(xhr.responseText); }} catch (_error) {{}}
            if (xhr.status >= 200 && xhr.status < 300) {{
              progress.value = 100;
              const landed = payload.file || file.name;
              status.innerHTML = `<strong>${{escapeHtml(landed)}} uploaded successfully.</strong><br />You can close this window and return to chat.`;
            }} else {{
              status.textContent = payload.error || "Upload failed.";
            }}
          }});
          xhr.addEventListener("error", () => {{
            status.textContent = "Upload failed.";
          }});
          status.textContent = `Uploading ${{file.name}}`;
          xhr.send(form);
        }}

        input.addEventListener("change", () => {{
          if (input.files.length) upload(input.files[0]);
        }});
        zone.addEventListener("dragover", event => {{
          event.preventDefault();
          zone.classList.add("active");
        }});
        zone.addEventListener("dragleave", () => zone.classList.remove("active"));
        zone.addEventListener("drop", event => {{
          event.preventDefault();
          zone.classList.remove("active");
          if (event.dataTransfer.files.length) upload(event.dataTransfer.files[0]);
        }});
      </script>
    """


def _render_file_explorer_main(
    *,
    token: str,
    error: str,
) -> str:
    if error:
        return f"""
          <header>
            <p class="eyebrow">Mycelium Files</p>
            <h1>File Explorer Unavailable</h1>
            <p>{html.escape(error)}</p>
          </header>
        """
    return f"""
      <header>
        <div class="brand">
          <img src="{LOGO_PATH}" alt="Mycelium logo" />
          <div>
            <p class="eyebrow">Mycelium Files</p>
            <h1>Workspace Files</h1>
          </div>
        </div>
        <p>Manage files for your current Mycelium workspace.</p>
      </header>
      <section>
        <form id="uploadForm">
          <label id="dropZone" for="fileInput">
            <strong>Drop CSV, XLSX, JSON, Markdown, DOCX, PDF, TIFF, or OME-TIFF here</strong>
            <span>or click to choose a file</span>
          </label>
          <input id="fileInput" name="file" type="file" />
          <progress id="progress" max="100" value="0"></progress>
          <p id="status" aria-live="polite">Waiting for a file.</p>
        </form>
      </section>
      <section>
        <div class="section-title">
          <h2>Files</h2>
          <button id="refreshFiles" type="button">Refresh</button>
        </div>
        <div id="fileStatus" class="muted" aria-live="polite">Loading files.</div>
        <div class="table-wrap">
          <table class="file-table">
            <thead>
              <tr>
                <th scope="col">Filename</th>
                <th scope="col">Kind</th>
                <th scope="col">Size</th>
                <th scope="col">Actions</th>
              </tr>
            </thead>
            <tbody id="fileRows"></tbody>
          </table>
        </div>
      </section>
      <script>
        const token = {json.dumps(token)};
        const input = document.getElementById("fileInput");
        const zone = document.getElementById("dropZone");
        const progress = document.getElementById("progress");
        const status = document.getElementById("status");
        const fileStatus = document.getElementById("fileStatus");
        const fileRows = document.getElementById("fileRows");
        const refreshFiles = document.getElementById("refreshFiles");

        function escapeHtml(value) {{
          return String(value).replace(/[&<>"']/g, char => ({{
            "&": "&amp;",
            "<": "&lt;",
            ">": "&gt;",
            '"': "&quot;",
            "'": "&#39;"
          }}[char]));
        }}

        function formatBytes(bytes) {{
          const value = Number(bytes) || 0;
          if (value < 1024) return `${{value}} B`;
          if (value < 1024 * 1024) return `${{(value / 1024).toFixed(1)}} KB`;
          return `${{(value / (1024 * 1024)).toFixed(1)}} MB`;
        }}

        async function postJson(path, body) {{
          const response = await fetch(`${{path}}?t=${{encodeURIComponent(token)}}`, {{
            method: "POST",
            headers: {{"Content-Type": "application/json"}},
            body: JSON.stringify(body)
          }});
          const payload = await response.json();
          if (!response.ok) throw new Error(payload.error || "Request failed.");
          return payload;
        }}

        async function loadFiles() {{
          fileStatus.textContent = "Loading files.";
          const response = await fetch(`/files/list?t=${{encodeURIComponent(token)}}`);
          const payload = await response.json();
          if (!response.ok) {{
            fileStatus.textContent = payload.error || "Could not load files.";
            return;
          }}
          fileRows.innerHTML = "";
          for (const file of payload.files) {{
            const row = document.createElement("tr");
            row.innerHTML = `
              <td><code>${{escapeHtml(file.file)}}</code></td>
              <td>${{escapeHtml(file.kind || "file")}}</td>
              <td>${{formatBytes(file.size_bytes)}}</td>
              <td class="file-actions">
                <button type="button" data-action="download">Download</button>
                <button type="button" data-action="rename">Rename</button>
                <button type="button" data-action="delete">Delete</button>
              </td>
            `;
            row.querySelector('[data-action="download"]').addEventListener("click", () => {{
              window.location.href = `/files/download?t=${{encodeURIComponent(token)}}&filename=${{encodeURIComponent(file.file)}}`;
            }});
            row.querySelector('[data-action="rename"]').addEventListener("click", async () => {{
              const nextName = prompt(`Rename ${{file.file}} to:`, file.file);
              if (!nextName || nextName === file.file) return;
              if (!confirm(`Rename ${{file.file}} to ${{nextName}}?`)) return;
              try {{
                await postJson("/files/rename", {{filename: file.file, new_filename: nextName}});
                fileStatus.textContent = `${{file.file}} renamed to ${{nextName}}.`;
                await loadFiles();
              }} catch (error) {{
                fileStatus.textContent = error.message;
              }}
            }});
            row.querySelector('[data-action="delete"]').addEventListener("click", async () => {{
              if (!confirm(`Delete ${{file.file}}? This cannot be undone.`)) return;
              try {{
                await postJson("/files/delete", {{filename: file.file}});
                fileStatus.textContent = `${{file.file}} deleted.`;
                await loadFiles();
              }} catch (error) {{
                fileStatus.textContent = error.message;
              }}
            }});
            fileRows.append(row);
          }}
          fileStatus.textContent = payload.files.length ? `${{payload.files.length}} file(s).` : "No files yet.";
        }}

        function upload(file) {{
          const form = new FormData();
          form.append("file", file);
          const xhr = new XMLHttpRequest();
          xhr.open("POST", `/files/upload?t=${{encodeURIComponent(token)}}`);
          xhr.upload.addEventListener("progress", event => {{
            if (event.lengthComputable) {{
              progress.value = Math.round((event.loaded / event.total) * 100);
              status.textContent = `Uploading ${{file.name}} (${{progress.value}}%)`;
            }} else {{
              status.textContent = `Uploading ${{file.name}}`;
            }}
          }});
          xhr.addEventListener("load", async () => {{
            let payload = {{}};
            try {{ payload = JSON.parse(xhr.responseText); }} catch (_error) {{}}
            if (xhr.status >= 200 && xhr.status < 300) {{
              progress.value = 100;
              const landed = payload.file || file.name;
              status.innerHTML = `<strong>${{escapeHtml(landed)}} uploaded successfully.</strong>`;
              await loadFiles();
            }} else {{
              status.textContent = payload.error || "Upload failed.";
            }}
          }});
          xhr.addEventListener("error", () => {{
            status.textContent = "Upload failed.";
          }});
          status.textContent = `Uploading ${{file.name}}`;
          xhr.send(form);
        }}

        input.addEventListener("change", () => {{
          if (input.files.length) upload(input.files[0]);
        }});
        zone.addEventListener("dragover", event => {{
          event.preventDefault();
          zone.classList.add("active");
        }});
        zone.addEventListener("dragleave", () => zone.classList.remove("active"));
        zone.addEventListener("drop", event => {{
          event.preventDefault();
          zone.classList.remove("active");
          if (event.dataTransfer.files.length) upload(event.dataTransfer.files[0]);
        }});
        refreshFiles.addEventListener("click", loadFiles);
        loadFiles();
      </script>
    """


def _page_shell(*, title: str, main: str) -> str:
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{html.escape(title)}</title>
  <style>
    :root {{
      color-scheme: light;
      --ink: #1b1f24;
      --muted: #5d6875;
      --line: #d8dee6;
      --fill: #f5f7fa;
      --accent: #1f7a8c;
      --accent-ink: #ffffff;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      color: var(--ink);
      background: #ffffff;
    }}
    main {{
      width: min(960px, calc(100vw - 32px));
      margin: 0 auto;
      padding: 40px 0 56px;
    }}
    header {{ margin-bottom: 28px; }}
    .brand {{
      display: flex;
      align-items: center;
      gap: 18px;
      margin-bottom: 12px;
    }}
    .brand img {{
      width: clamp(128px, 22vw, 220px);
      height: auto;
      flex: 0 0 auto;
    }}
    h1 {{ font-size: 32px; line-height: 1.15; margin: 4px 0 12px; letter-spacing: 0; }}
    h2 {{ font-size: 18px; margin: 0 0 12px; letter-spacing: 0; }}
    p {{ color: var(--muted); line-height: 1.5; }}
    code {{ background: var(--fill); border: 1px solid var(--line); border-radius: 6px; padding: 2px 6px; }}
    section {{ border-top: 1px solid var(--line); padding: 22px 0; }}
    textarea {{
      display: block;
      width: 100%;
      min-height: 360px;
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 14px;
      font: 13px/1.45 ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      resize: vertical;
    }}
    button, .button, .pill {{
      display: inline-flex;
      align-items: center;
      min-height: 36px;
      padding: 0 12px;
      border: 1px solid var(--line);
      border-radius: 8px;
      background: #ffffff;
      color: var(--ink);
      text-decoration: none;
      font: inherit;
      cursor: pointer;
    }}
    button, .button.selected, .pill.selected {{
      border-color: var(--accent);
      background: var(--accent);
      color: var(--accent-ink);
    }}
    .eyebrow {{
      margin: 0;
      color: var(--accent);
      font-weight: 700;
      text-transform: uppercase;
      font-size: 12px;
    }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 24px;
    }}
    dl {{ display: grid; grid-template-columns: 80px 1fr; gap: 8px 12px; margin: 0; }}
    dt {{ color: var(--muted); }}
    dd {{ margin: 0; min-width: 0; overflow-wrap: anywhere; }}
    .pills, .actions {{ display: flex; flex-wrap: wrap; gap: 8px; }}
    .section-title {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 16px;
      margin-bottom: 12px;
    }}
    .muted {{ color: var(--muted); }}
    .datasets {{ display: grid; gap: 8px; padding: 0; margin: 0; list-style: none; }}
    .datasets li {{ display: grid; grid-template-columns: 180px 1fr; gap: 12px; }}
    .datasets span {{ color: var(--muted); overflow-wrap: anywhere; }}
    .table-wrap {{ overflow-x: auto; margin-top: 12px; }}
    .file-table {{
      width: 100%;
      border-collapse: collapse;
      min-width: 680px;
    }}
    .file-table th, .file-table td {{
      border-bottom: 1px solid var(--line);
      padding: 10px 8px;
      text-align: left;
      vertical-align: middle;
    }}
    .file-table th {{ color: var(--muted); font-size: 13px; font-weight: 700; }}
    .file-actions {{ display: flex; flex-wrap: wrap; gap: 8px; }}
    .file-actions button {{
      min-height: 32px;
      padding: 0 10px;
      border-color: var(--line);
      background: #ffffff;
      color: var(--ink);
    }}
    #dropZone {{
      display: grid;
      place-items: center;
      min-height: 220px;
      gap: 8px;
      border: 2px dashed var(--line);
      border-radius: 8px;
      background: var(--fill);
      text-align: center;
      cursor: pointer;
    }}
    #dropZone.active {{ border-color: var(--accent); background: #eef8fa; }}
    #fileInput {{ position: absolute; width: 1px; height: 1px; opacity: 0; }}
    progress {{ width: 100%; margin-top: 16px; }}
    @media (max-width: 720px) {{
      main {{ width: min(100vw - 24px, 960px); padding-top: 24px; }}
      .grid, .datasets li {{ grid-template-columns: 1fr; }}
      .brand {{ align-items: flex-start; flex-direction: column; gap: 12px; }}
      .brand img {{ width: min(220px, 82vw); }}
      h1 {{ font-size: 26px; }}
    }}
  </style>
</head>
<body>
  <main>{main}</main>
</body>
</html>
"""
