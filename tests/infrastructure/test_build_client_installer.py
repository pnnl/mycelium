"""Test contract: build_client_installer writes a client.conf the installer scripts can use, and a package that carries every script and no secret.

How: render client.conf for http, https and ngrok servers and read it back as
KEY=VALUE lines, then build a zip into a temporary folder and inspect members.
Out of scope: running the macOS or Windows installers, which change Claude
Desktop's state and are tested by hand on each platform.
"""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

import pytest

pytestmark = pytest.mark.gate

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from build_client_installer import build_package, client_conf  # noqa: E402

from opal.mcp_registration import PUBLIC_CAPABILITY_DECLARATIONS  # noqa: E402

CLIENT_SCRIPTS = REPO_ROOT / "client-install"


def _parse(conf: str) -> dict[str, str]:
    pairs = (line.split("=", 1) for line in conf.splitlines() if line and not line.startswith("#"))
    return {key: value for key, value in pairs}


def test_tool_list_is_the_public_mcp_surface():
    """The policy grants exactly the tools the server exposes, so TOOLS must name each
    tool the server declares once, with nothing added or missing."""
    conf = _parse(client_conf("https://opal.example.org/sse", "mycelium-mcp", "mycelium", ""))

    declared = [declaration.name for declaration in PUBLIC_CAPABILITY_DECLARATIONS]
    assert sorted(conf["TOOLS"].split()) == sorted(declared)


@pytest.mark.parametrize(
    ("url", "expected_header"),
    [
        ("https://opal.example.org/sse", "0"),
        ("http://10.0.0.5:8766/sse", "0"),
        ("https://lab-server.ngrok-free.dev/sse", "1"),
    ],
)
def test_ngrok_header_is_set_only_for_ngrok_hosts(url, expected_header):
    """Each parametrized URL names its expected NGROK_HEADER: only an ngrok host
    turns on the header that skips ngrok's browser warning page."""
    conf = _parse(client_conf(url, "mycelium-mcp", "mycelium", ""))

    assert conf["SERVER_URL"] == url
    assert conf["NGROK_HEADER"] == expected_header


@pytest.mark.parametrize(
    ("url", "gateway"),
    [
        ("ftp://opal.example.org/sse", ""),
        ("https://opal.example.org/mcp", ""),
        ("https://opal.example.org/sse", "http://gateway.example.org"),
    ],
)
def test_unusable_urls_are_refused(url, gateway):
    """A server URL that is not http(s) or does not end in /sse, and a gateway URL
    that is not https, each raise ValueError instead of producing a package."""
    with pytest.raises(ValueError):
        client_conf(url, "mycelium-mcp", "mycelium", gateway)


def test_gateway_choice_is_recorded_for_the_installer():
    """The owner's gateway decision reaches the installer as GATEWAY_URL: the
    given https URL for a gateway deployment, and an empty value for none."""
    with_gateway = _parse(client_conf("https://opal.example.org/sse", "mycelium-mcp", "mycelium", "https://gateway.example.org"))
    without = _parse(client_conf("https://opal.example.org/sse", "mycelium-mcp", "mycelium", ""))

    assert with_gateway["GATEWAY_URL"] == "https://gateway.example.org"
    assert without["GATEWAY_URL"] == ""


def test_package_holds_every_script_executable_and_no_key(tmp_path, monkeypatch):
    """The zip carries client.conf and every file under client-install, each once and
    nothing else, and marks the macOS scripts executable. Its client.conf holds the
    owner's choices and no other field, and no member holds the provider credentials
    set where the package was built."""
    for credential in ("ANTHROPIC_API_KEY", "AWS_BEARER_TOKEN_BEDROCK"):
        monkeypatch.setenv(credential, "owner-credential")
    scripts = [path.relative_to(CLIENT_SCRIPTS).as_posix() for path in CLIENT_SCRIPTS.rglob("*")
               if path.is_file() and path.name != ".DS_Store"]
    conf = client_conf("https://opal.example.org/sse", "mycelium-mcp", "mycelium", "https://gateway.example.org")

    out = build_package(conf, tmp_path / "client.zip")

    with zipfile.ZipFile(out) as archive:
        names = archive.namelist()
        shell_modes = {i.filename: (i.external_attr >> 16) & 0o777 for i in archive.infolist() if i.filename.endswith(".sh")}
        packaged_conf = archive.read("mycelium-client/client.conf").decode()
        leaking = [name for name in names if b"owner-credential" in archive.read(name)]
    fields = _parse(packaged_conf)
    assert {"README.md", "macos/install.sh", "windows/Install.cmd"} <= set(scripts)
    assert sorted(names) == sorted(f"mycelium-client/{name}" for name in ["client.conf", *scripts])
    assert shell_modes and all(mode == 0o755 for mode in shell_modes.values())
    assert fields.pop("TOOLS")
    assert fields == {
        "SERVER_NAME": "mycelium-mcp",
        "SERVER_URL": "https://opal.example.org/sse",
        "PLUGIN_NAME": "mycelium",
        "NGROK_HEADER": "0",
        "GATEWAY_URL": "https://gateway.example.org",
    }
    assert leaking == []
