#!/usr/bin/env python3
"""Build the client installer a server owner sends to researchers.

The installer scripts in client-install/ are the same for every server; this
script fills in client.conf with one server's details and zips the folder.
The owner decides here whether researchers use an AI gateway, because that
sets Claude Desktop's mode and so how the installer connects; researchers are
never asked. The tool list comes from the public audience of
opal.capability_registry, so the permission policy always matches the tools
the server exposes. Nothing secret goes into the package: a gateway API key is
typed by each researcher.

Entry point: python scripts/build_client_installer.py --url <server>/sse
(--gateway-url <url> | --no-gateway). Writes
dist/mycelium-client-installer-<host>.zip unless --out says otherwise.
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path
from urllib.parse import urlparse

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from opal.capability_registry import MCP_PUBLIC, capabilities_for  # noqa: E402

CLIENT_DIR = REPO_ROOT / "client-install"
PACKAGED = ("README.md", "macos", "windows")
NGROK_SUFFIXES = (".ngrok-free.dev", ".ngrok-free.app", ".ngrok.app", ".ngrok.dev", ".ngrok.io")


def client_conf(url: str, server_name: str, plugin_name: str, gateway_url: str) -> str:
    """Render client.conf, or raise ValueError when the server URL cannot work."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(f"server URL must be http:// or https://: {url}")
    if not parsed.path.endswith("/sse"):
        raise ValueError(f"server URL must end in /sse: {url}")
    if gateway_url and not gateway_url.startswith("https://"):
        raise ValueError(f"gateway URL must be https://: {gateway_url}")
    ngrok = parsed.hostname.endswith(NGROK_SUFFIXES)
    lines = [
        "# Written by scripts/build_client_installer.py. One KEY=VALUE per line.",
        f"SERVER_NAME={server_name}",
        f"SERVER_URL={url}",
        f"PLUGIN_NAME={plugin_name}",
        f"NGROK_HEADER={1 if ngrok else 0}",
        f"GATEWAY_URL={gateway_url}",
        f"TOOLS={' '.join(sorted(capabilities_for(MCP_PUBLIC)))}",
    ]
    return "\n".join(lines) + "\n"


def build_package(conf: str, out: Path) -> Path:
    """Zip the client-install scripts with this server's client.conf at the root."""
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("mycelium-client/client.conf", conf)
        for name in PACKAGED:
            for path in sorted(_files_under(CLIENT_DIR / name)):
                archive.write(path, _member_name(path), compress_type=zipfile.ZIP_DEFLATED)
    _mark_shell_scripts_executable(out)
    return out


def _files_under(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    return [p for p in path.rglob("*") if p.is_file() and p.name != ".DS_Store"]


def _member_name(path: Path) -> str:
    return "mycelium-client/" + path.relative_to(CLIENT_DIR).as_posix()


def _mark_shell_scripts_executable(out: Path) -> None:
    """Rewrite the archive so .sh members unzip as executable on macOS."""
    with zipfile.ZipFile(out) as archive:
        members = [(info, archive.read(info)) for info in archive.infolist()]
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        for info, data in members:
            mode = 0o755 if info.filename.endswith(".sh") else 0o644
            info.external_attr = (0o100000 | mode) << 16
            archive.writestr(info, data)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", required=True, help="the server's /sse URL researchers connect to")
    parser.add_argument("--server-name", default="mycelium-mcp", help="MCP server name shown in Claude Desktop")
    parser.add_argument("--plugin-name", default="mycelium", help="organization plugin folder name (gateway mode)")
    gateway = parser.add_mutually_exclusive_group(required=True)
    gateway.add_argument("--gateway-url", help="the AI gateway your researchers' Claude Desktop uses")
    gateway.add_argument("--no-gateway", action="store_true", help="researchers sign in with claude.ai accounts")
    parser.add_argument("--out", type=Path, help="zip to write (default: dist/mycelium-client-installer-<host>.zip)")
    args = parser.parse_args()

    try:
        conf = client_conf(args.url, args.server_name, args.plugin_name, args.gateway_url or "")
    except ValueError as error:
        parser.error(str(error))
    out = args.out or REPO_ROOT / "dist" / f"mycelium-client-installer-{urlparse(args.url).hostname}.zip"
    print(f"wrote {build_package(conf, out)}")
    print(conf)


if __name__ == "__main__":
    main()
