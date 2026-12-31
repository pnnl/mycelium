"""Test contract: Mycelium web companion pages are safe workspace helpers.

How: exercise token signing, join-page rendering, and the upload POST handler
with a tiny Starlette app and temporary workspace directories. The tests assert
that browser-uploaded bytes land through the shared workspace-file validation
path and that forged or expired upload tokens are rejected. The script of a
valid page is read as text and compared with the page's elements and the
handlers' routes, never run.
Out of scope: what a page does while its script runs, live ngrok, browser
automation, and Claude Project creation.
"""

from __future__ import annotations

import hashlib
import io
import re
from html.parser import HTMLParser
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import tifffile
from PIL import Image
from starlette.applications import Starlette
from starlette.routing import Route
from starlette.testclient import TestClient

from opal.web_companion import (
    LOGO_PATH,
    build_download_url,
    build_file_explorer_url,
    build_upload_url,
    handle_download_get,
    handle_files_delete_post,
    handle_files_download_get,
    handle_files_list_get,
    handle_files_rename_post,
    handle_files_upload_post,
    handle_upload_post,
    make_download_token,
    make_file_explorer_token,
    make_upload_token,
    render_file_explorer_page,
    render_join_page,
    render_upload_page,
    verify_download_token,
    verify_file_explorer_token,
    verify_upload_token,
)

pytestmark = pytest.mark.gate


def test_upload_token_verifies_scope_and_rejects_tampering() -> None:
    """A valid token returns its workspace/user scope, while a changed signature is rejected."""
    token = make_upload_token(
        secret="secret",
        workspace_id="ws",
        user_id="lummy",
        now=100,
    )

    claims = verify_upload_token(token, secret="secret", now=101)
    assert claims.workspace_id == "ws"
    assert claims.user_id == "lummy"

    with pytest.raises(ValueError, match="signature"):
        verify_upload_token(token[:-1] + "x", secret="secret", now=101)


def test_upload_token_rejects_expired_links() -> None:
    """A token whose expires_at is earlier than now fails before any upload can be written."""
    token = make_upload_token(
        secret="secret",
        workspace_id="ws",
        user_id="jeff",
        ttl_seconds=5,
        now=100,
    )

    with pytest.raises(ValueError, match="expired"):
        verify_upload_token(token, secret="secret", now=106)


def test_download_token_verifies_file_scope_and_rejects_tampering() -> None:
    """A valid download token carries its filename, while a changed signature is rejected."""
    token = make_download_token(
        secret="secret",
        workspace_id="ws",
        user_id="lummy",
        filename="table.csv",
        now=100,
    )

    claims = verify_download_token(token, secret="secret", now=101)
    assert claims.workspace_id == "ws"
    assert claims.user_id == "lummy"
    assert claims.filename == "table.csv"

    with pytest.raises(ValueError, match="signature"):
        verify_download_token(token[:-1] + "x", secret="secret", now=101)


def test_file_explorer_token_verifies_scope_and_rejects_wrong_purpose() -> None:
    """A valid explorer token carries workspace/user scope and refuses upload tokens."""
    token = make_file_explorer_token(
        secret="secret",
        workspace_id="ws",
        user_id="lummy",
        now=100,
    )
    upload_token = make_upload_token(
        secret="secret",
        workspace_id="ws",
        user_id="lummy",
        now=100,
    )

    claims = verify_file_explorer_token(token, secret="secret", now=101)
    assert claims.workspace_id == "ws"
    assert claims.user_id == "lummy"

    with pytest.raises(ValueError, match="payload"):
        verify_file_explorer_token(upload_token, secret="secret", now=101)


def test_join_page_renders_workspace_user_and_instruction_file(tmp_path: Path) -> None:
    """The join page shows users and embeds only the selected user's generated instructions.

    Another user of the same workspace and the same user in another workspace also have instruction files,
    and neither file's text may appear on the page.
    """
    distros = tmp_path / "distros"
    distro = distros / "ws"
    other_distro = distros / "other-ws"
    distro.mkdir(parents=True)
    other_distro.mkdir()
    (distro / "project_instructions_lummy.md").write_text("workspace_id: ws\nuser_id: lummy\n")
    (distro / "project_instructions_jeff.md").write_text("workspace_id: ws\nuser_id: jeff\n")
    (other_distro / "project_instructions_lummy.md").write_text("workspace_id: other-ws\nuser_id: lummy\n")
    ctx = _fake_workspace(tmp_path, workspace_id="ws")

    response = render_join_page(
        ctx=ctx,
        base_url="https://opal.example",
        user_id="lummy",
        distros_dir=distros,
    )

    assert response.status_code == 200
    body = response.body.decode()
    assert "Join Mycelium Test Workspace" in body
    assert "/assets/mycelium_logo.png" in body
    assert "workspace_id: ws" in body
    assert "user_id: lummy" in body
    assert "user_id: jeff" not in body
    assert "workspace_id: other-ws" not in body
    assert "https://opal.example/sse" in body


def test_upload_page_renders_valid_token_form() -> None:
    """A valid upload token renders an enabled form whose script keeps the token and names only the upload route."""
    token = make_upload_token(
        secret="secret",
        workspace_id="ws",
        user_id="erin",
    )

    response = render_upload_page(token=token, secret="secret")

    assert response.status_code == 200
    body = response.body.decode()
    assert "Mycelium Upload" in body
    assert "/assets/mycelium_logo.png" in body
    assert "Drop a Workspace File" in body
    assert "Drop CSV, XLSX, JSON, Markdown, DOCX, PDF, TIFF, or OME-TIFF here" in body
    assert "This upload is scoped to your current Mycelium workspace." in body
    assert "uploaded successfully." in body
    assert "You can close this window and return to chat." in body
    assert "Workspace <code>ws</code>" not in body
    assert "as <code>erin</code>" not in body
    assert token in body
    _assert_controls_are_wired(body, _upload_test_app(secret="secret", ctx=None))


def test_upload_page_rejects_invalid_token_before_showing_form() -> None:
    """A malformed upload token renders an error page instead of the file picker form."""
    response = render_upload_page(token="not-a-token", secret="secret")

    assert response.status_code == 400
    body = response.body.decode()
    assert "Upload Link Unavailable" in body
    assert "upload token is malformed" in body
    assert "Drop a Workspace File" not in body
    assert re.search(r"<(form|input|button)\b", body) is None
    assert "/upload" not in body


def test_file_explorer_page_renders_restricted_file_actions() -> None:
    """A valid explorer token renders the browser surface for all supported file actions, naming only file routes."""
    token = make_file_explorer_token(
        secret="secret",
        workspace_id="ws",
        user_id="erin",
    )

    response = render_file_explorer_page(token=token, secret="secret")

    assert response.status_code == 200
    body = response.body.decode()
    assert "Mycelium Files" in body
    assert "Workspace Files" in body
    assert "Manage files for your current Mycelium workspace." in body
    assert "Drop CSV, XLSX, JSON, Markdown, DOCX, PDF, TIFF, or OME-TIFF here" in body
    assert "Download" in body
    assert "Rename" in body
    assert "Delete" in body
    assert "Workspace <code>ws</code>" not in body
    assert "erin" not in body
    assert token in body
    _assert_controls_are_wired(body, _files_test_app(secret="secret", ctx=None))


def test_file_explorer_page_rejects_invalid_token_before_showing_actions() -> None:
    """A malformed explorer token renders an error page instead of file actions."""
    response = render_file_explorer_page(token="not-a-token", secret="secret")

    assert response.status_code == 400
    body = response.body.decode()
    assert "File Explorer Unavailable" in body
    assert "file explorer token is malformed" in body
    assert "Workspace Files" not in body
    assert re.search(r"<(form|input|button)\b", body) is None
    assert "/files/" not in body


def test_upload_post_writes_file_to_token_workspace(tmp_path: Path) -> None:
    """A multipart upload with a valid token writes the file and returns size/hash metadata."""
    secret = "secret"
    ctx = _fake_workspace(tmp_path, workspace_id="ws")
    token = make_upload_token(
        secret=secret,
        workspace_id="ws",
        user_id="erin",
    )
    client = TestClient(_upload_test_app(secret=secret, ctx=ctx))
    raw = b"a,b\n1,2\n"

    response = client.post(
        f"/upload?t={token}",
        files={"file": ("table.csv", raw, "text/csv")},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "uploaded"
    assert payload["workspace_id"] == "ws"
    assert payload["user_id"] == "erin"
    assert payload["file"] == "table.csv"
    assert payload["sha256"] == hashlib.sha256(raw).hexdigest()
    assert (ctx.data_dir / "table.csv").read_bytes() == raw


def test_upload_post_preserves_valid_ome_tiff_bytes_exactly(tmp_path: Path) -> None:
    """Browser upload validates OME-TIFF structure and preserves every source byte.

    Bytes that keep the TIFF signature but lack the image directory after it are refused and leave no file.
    """
    secret = "secret"
    ctx = _fake_workspace(tmp_path, workspace_id="ws")
    token = make_upload_token(secret=secret, workspace_id="ws", user_id="erin")
    client = TestClient(_upload_test_app(secret=secret, ctx=ctx))
    buffer = io.BytesIO()
    tifffile.imwrite(
        buffer,
        np.arange(16, dtype=np.uint16).reshape(4, 4),
        ome=True,
        metadata={"axes": "YX"},
    )
    raw = buffer.getvalue()

    refused = client.post(
        f"/upload?t={token}",
        files={"file": ("truncated.OME.TIFF", raw[:8], "image/tiff")},
    )
    response = client.post(
        f"/upload?t={token}",
        files={"file": ("field.OME.TIFF", raw, "image/tiff")},
    )

    assert response.status_code == 200
    assert response.json()["sha256"] == hashlib.sha256(raw).hexdigest()
    assert (ctx.data_dir / "field.OME.TIFF").read_bytes() == raw
    assert refused.status_code == 400
    assert [path.name for path in ctx.data_dir.iterdir()] == ["field.OME.TIFF"]


def test_upload_post_rejects_token_for_another_secret(tmp_path: Path) -> None:
    """A forged token is rejected and leaves the workspace data directory empty."""
    ctx = _fake_workspace(tmp_path, workspace_id="ws")
    token = make_upload_token(
        secret="other-secret",
        workspace_id="ws",
        user_id="jeff",
    )
    client = TestClient(_upload_test_app(secret="secret", ctx=ctx))

    response = client.post(
        f"/upload?t={token}",
        files={"file": ("table.csv", b"a,b\n1,2\n", "text/csv")},
    )

    assert response.status_code == 400
    assert response.json()["status"] == "error"
    assert list(ctx.data_dir.iterdir()) == []


def test_download_get_serves_token_file_as_attachment(tmp_path: Path) -> None:
    """A valid download token serves the scoped workspace file without chat carrying bytes."""
    secret = "secret"
    ctx = _fake_workspace(tmp_path, workspace_id="ws")
    (ctx.data_dir / "table.csv").write_bytes(b"a,b\n1,2\n")
    token = make_download_token(
        secret=secret,
        workspace_id="ws",
        user_id="erin",
        filename="table.csv",
    )
    client = TestClient(_download_test_app(secret=secret, ctx=ctx))

    response = client.get(f"/download?t={token}")

    assert response.status_code == 200
    assert response.content == b"a,b\n1,2\n"
    assert "attachment" in response.headers["content-disposition"]
    assert "table.csv" in response.headers["content-disposition"]


def test_download_get_rejects_missing_file(tmp_path: Path) -> None:
    """A token for a missing file fails loudly instead of returning an empty download."""
    secret = "secret"
    ctx = _fake_workspace(tmp_path, workspace_id="ws")
    token = make_download_token(
        secret=secret,
        workspace_id="ws",
        user_id="erin",
        filename="missing.csv",
    )
    client = TestClient(_download_test_app(secret=secret, ctx=ctx))

    response = client.get(f"/download?t={token}")

    assert response.status_code == 400
    assert "missing.csv does not exist" in response.text


def test_files_list_get_returns_workspace_files(tmp_path: Path) -> None:
    """The explorer list endpoint returns file metadata for the token-scoped workspace."""
    secret = "secret"
    ctx = _fake_workspace(tmp_path, workspace_id="ws")
    (ctx.data_dir / "table.csv").write_bytes(b"a,b\n1,2\n")
    token = make_file_explorer_token(
        secret=secret,
        workspace_id="ws",
        user_id="erin",
    )
    client = TestClient(_files_test_app(secret=secret, ctx=ctx))

    response = client.get(f"/files/list?t={token}")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["files"][0]["file"] == "table.csv"
    assert payload["files"][0]["kind"] == "tabular"


def test_files_upload_post_writes_file_and_returns_metadata(tmp_path: Path) -> None:
    """The explorer upload endpoint writes bytes and returns the saved filename."""
    secret = "secret"
    ctx = _fake_workspace(tmp_path, workspace_id="ws")
    token = make_file_explorer_token(
        secret=secret,
        workspace_id="ws",
        user_id="erin",
    )
    client = TestClient(_files_test_app(secret=secret, ctx=ctx))
    raw = b"a,b\n1,2\n"

    response = client.post(
        f"/files/upload?t={token}",
        files={"file": ("table.csv", raw, "text/csv")},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "uploaded"
    assert payload["file"] == "table.csv"
    assert payload["sha256"] == hashlib.sha256(raw).hexdigest()
    assert (ctx.data_dir / "table.csv").read_bytes() == raw


def test_files_rename_post_renames_workspace_file(tmp_path: Path) -> None:
    """The explorer rename endpoint performs a single confirmed file rename."""
    secret = "secret"
    ctx = _fake_workspace(tmp_path, workspace_id="ws")
    (ctx.data_dir / "old.csv").write_bytes(b"a,b\n1,2\n")
    token = make_file_explorer_token(
        secret=secret,
        workspace_id="ws",
        user_id="erin",
    )
    client = TestClient(_files_test_app(secret=secret, ctx=ctx))

    response = client.post(
        f"/files/rename?t={token}",
        json={"filename": "old.csv", "new_filename": "new.csv"},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "renamed"
    assert not (ctx.data_dir / "old.csv").exists()
    assert (ctx.data_dir / "new.csv").read_bytes() == b"a,b\n1,2\n"


def test_files_delete_post_deletes_workspace_file(tmp_path: Path) -> None:
    """The explorer delete endpoint removes only the named workspace file.

    The neighbors sort before and after it, and two of them share its stem or its whole name as a prefix.
    """
    secret = "secret"
    ctx = _fake_workspace(tmp_path, workspace_id="ws")
    neighbors = {"keep.csv": b"a,b\n3,4\n", "remove.csv.md": b"# Notes\n", "remove_2.csv": b"a,b\n5,6\n"}
    for name, content in neighbors.items():
        (ctx.data_dir / name).write_bytes(content)
    (ctx.data_dir / "remove.csv").write_bytes(b"a,b\n1,2\n")
    token = make_file_explorer_token(
        secret=secret,
        workspace_id="ws",
        user_id="erin",
    )
    client = TestClient(_files_test_app(secret=secret, ctx=ctx))

    response = client.post(
        f"/files/delete?t={token}",
        json={"filename": "remove.csv"},
    )

    assert response.status_code == 200
    assert response.json()["status"] == "deleted"
    assert not (ctx.data_dir / "remove.csv").exists()
    assert _file_contents(ctx) == neighbors


def test_files_download_get_serves_workspace_file(tmp_path: Path) -> None:
    """The explorer download endpoint streams the named file as an attachment."""
    secret = "secret"
    ctx = _fake_workspace(tmp_path, workspace_id="ws")
    (ctx.data_dir / "table.csv").write_bytes(b"a,b\n1,2\n")
    token = make_file_explorer_token(
        secret=secret,
        workspace_id="ws",
        user_id="erin",
    )
    client = TestClient(_files_test_app(secret=secret, ctx=ctx))

    response = client.get(f"/files/download?t={token}&filename=table.csv")

    assert response.status_code == 200
    assert response.content == b"a,b\n1,2\n"
    assert "attachment" in response.headers["content-disposition"]
    assert "table.csv" in response.headers["content-disposition"]


def test_build_upload_url_uses_token_query_parameter() -> None:
    """Upload URLs are rooted at the provided base URL and carry only the token query string."""
    url = build_upload_url("https://opal.example/", "abc.def")

    assert url == "https://opal.example/upload?t=abc.def"


def test_build_download_url_uses_token_query_parameter() -> None:
    """Download URLs are rooted at the provided base URL and carry only the token query string."""
    url = build_download_url("https://opal.example/", "abc.def")

    assert url == "https://opal.example/download?t=abc.def"


def test_build_file_explorer_url_uses_token_query_parameter() -> None:
    """Explorer URLs are rooted at the provided base URL and carry only the token query string."""
    url = build_file_explorer_url("https://opal.example/", "abc.def")

    assert url == "https://opal.example/files?t=abc.def"


def test_logo_static_route_serves_png_asset() -> None:
    """The server's own app serves the logo path the pages reference as the whole repository PNG, which decodes."""
    import server

    asset = Path(__file__).resolve().parents[2] / "src" / "opal" / "static" / "mycelium_logo.png"
    client = TestClient(server.mcp.sse_app())

    response = client.get(LOGO_PATH)

    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"
    assert response.content == asset.read_bytes()
    with Image.open(io.BytesIO(response.content)) as logo:
        logo.load()
        assert logo.format == "PNG"


def _assert_controls_are_wired(page: str, app: Starlette) -> None:
    """Check that a page's script names real elements and routes and that no control is marked disabled or hidden.

    Each id the script looks up belongs to exactly one element, a label names the file input, no form, fieldset,
    label, input or button carries a disabled or hidden attribute, and each path the script writes out in full is a
    route of the app. Hiding a control through an enclosing element or CSS is not checked.
    """
    elements = []
    parser = HTMLParser()
    parser.handle_starttag = lambda tag, attributes: elements.append((tag, dict(attributes)))
    # Without its tags the script is read as page text, so the file rows it builds count as elements too.
    parser.feed(re.sub(r"</?script[^>]*>", "", page))
    element_ids = [attributes.get("id") for _, attributes in elements]
    file_inputs = {attributes.get("id") for _, attributes in elements if attributes.get("type") == "file"}
    label_targets = {attributes["for"] for _, attributes in elements if "for" in attributes}
    controls = [attributes for tag, attributes in elements if tag in ("form", "fieldset", "label", "input", "button")]
    script = page.partition("<script")[2]
    looked_up_ids = re.findall(r"""getElementById\(["'`]([^"'`]+)""", script)
    script_paths = set(re.findall(r"""["'`](/[\w/-]*\w)["'`?]""", script))

    assert [name for name in looked_up_ids if element_ids.count(name) != 1] == []
    assert file_inputs and file_inputs <= label_targets
    assert [control for control in controls if "disabled" in control or "hidden" in control] == []
    assert script_paths <= {route.path for route in app.routes}


def _file_contents(ctx) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in ctx.data_dir.iterdir()}


def _fake_workspace(tmp_path: Path, workspace_id: str):
    data_dir = tmp_path / "data" / workspace_id
    schema_dir = tmp_path / "schemas" / workspace_id
    data_dir.mkdir(parents=True)
    schema_dir.mkdir(parents=True)
    project_config = SimpleNamespace(
        project_name="OPAL Test Workspace",
        project_description="A test workspace.",
        users={
            "erin": {"role": "experimentalist"},
            "jeff": {"role": "experimentalist"},
            "lummy": {"role": "computational biologist"},
        },
        datasets={"table": {"file": "table.csv"}},
    )
    return SimpleNamespace(
        workspace_id=workspace_id,
        data_dir=data_dir,
        schema_dir=schema_dir,
        project_config=project_config,
    )


def _upload_test_app(*, secret: str, ctx):
    async def upload(request):
        return await handle_upload_post(
            request,
            secret=secret,
            get_workspace=lambda workspace_id: _workspace_or_error(workspace_id, ctx),
        )

    return Starlette(routes=[Route("/upload", upload, methods=["POST"])])


def _download_test_app(*, secret: str, ctx):
    async def download(request):
        return await handle_download_get(
            request,
            secret=secret,
            get_workspace=lambda workspace_id: _workspace_or_error(workspace_id, ctx),
        )

    return Starlette(routes=[Route("/download", download, methods=["GET"])])


def _files_test_app(*, secret: str, ctx):
    async def list_files(request):
        return await handle_files_list_get(
            request,
            secret=secret,
            get_workspace=lambda workspace_id: _workspace_or_error(workspace_id, ctx),
        )

    async def upload(request):
        return await handle_files_upload_post(
            request,
            secret=secret,
            get_workspace=lambda workspace_id: _workspace_or_error(workspace_id, ctx),
        )

    async def rename(request):
        return await handle_files_rename_post(
            request,
            secret=secret,
            get_workspace=lambda workspace_id: _workspace_or_error(workspace_id, ctx),
        )

    async def delete(request):
        return await handle_files_delete_post(
            request,
            secret=secret,
            get_workspace=lambda workspace_id: _workspace_or_error(workspace_id, ctx),
        )

    async def download(request):
        return await handle_files_download_get(
            request,
            secret=secret,
            get_workspace=lambda workspace_id: _workspace_or_error(workspace_id, ctx),
        )

    return Starlette(routes=[
        Route("/files/list", list_files, methods=["GET"]),
        Route("/files/upload", upload, methods=["POST"]),
        Route("/files/rename", rename, methods=["POST"]),
        Route("/files/delete", delete, methods=["POST"]),
        Route("/files/download", download, methods=["GET"]),
    ])


def _workspace_or_error(workspace_id: str, ctx):
    if workspace_id != ctx.workspace_id:
        raise ValueError(f"unknown workspace {workspace_id}")
    return ctx
