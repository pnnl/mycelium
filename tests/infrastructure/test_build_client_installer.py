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

from opal.capability_registry import MCP_PUBLIC, capabilities_for  # noqa: E402


def _parse(conf: str) -> dict[str, str]:
    pairs = (line.split("=", 1) for line in conf.splitlines() if line and not line.startswith("#"))
    return {key: value for key, value in pairs}


def test_tool_list_is_the_public_mcp_surface():
    """The policy grants exactly the tools the server exposes, so TOOLS must equal
    the registry's public audience, with nothing added or missing."""
    conf = _parse(client_conf("https://opal.example.org/sse", "mycelium-mcp", "mycelium", ""))

    assert set(conf["TOOLS"].split()) == set(capabilities_for(MCP_PUBLIC))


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


def test_package_holds_every_script_executable_and_no_key(tmp_path):
    """The zip carries client.conf, the README and both platforms' scripts, marks
    the macOS scripts executable, and its client.conf holds no key setting."""
    conf = client_conf("https://opal.example.org/sse", "mycelium-mcp", "mycelium", "https://gateway.example.org")

    out = build_package(conf, tmp_path / "client.zip")

    with zipfile.ZipFile(out) as archive:
        names = set(archive.namelist())
        shell_modes = {i.filename: (i.external_attr >> 16) & 0o777 for i in archive.infolist() if i.filename.endswith(".sh")}
        packaged_conf = archive.read("mycelium-client/client.conf").decode()
    assert {"mycelium-client/client.conf", "mycelium-client/README.md", "mycelium-client/macos/install.sh", "mycelium-client/windows/Install.cmd"} <= names
    assert shell_modes and all(mode == 0o755 for mode in shell_modes.values())
    assert "KEY" not in "".join(_parse(packaged_conf))
