#!/usr/bin/env python3
"""Store a workspace's LLM credential on this server without showing the key to anyone.

A workspace's project.yaml names its credential (`llm: {provider, credential}`);
the key itself lives in `<credentials dir>/<credential>.env`, outside the
repository. This script reads the key from a hidden prompt, writes that file
with mode 600 in a folder with mode 700, and reads it back the way the server
will. It never prints the key, so the agent that runs the setup skill can
create the slot and check the result while only the operator types the value.

Entry point: python scripts/store_credential.py <credential> --provider anthropic|bedrock [--replace]
Run it as the account the server runs as, on the machine that serves the
workspace: the default credentials folder is in that account's home. It loads
the repository's .env first, so OPAL_CREDENTIALS_DIR set there is honored.
A key piped on stdin is accepted, for example from a password manager.
"""

from __future__ import annotations

import argparse
import getpass
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "src"))

from check_llm import load_env_file  # noqa: E402
from opal import llm_credentials  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    args = parse_arguments(argv)
    load_env_file(args.env_file)
    try:
        llm_credentials.validate_declaration(
            {"provider": args.provider, "credential": args.credential}, "this credential"
        )
    except llm_credentials.WorkspaceCredentialError as error:
        print(f"FAIL: {error}")
        return 1

    variable = llm_credentials.PROVIDER_VARIABLE[args.provider]
    path = llm_credentials.credentials_dir() / f"{args.credential}.env"
    if path.exists() and not args.replace:
        print(f"FAIL: {path} already exists. Pass --replace to rotate the key; the old one is then discarded.")
        return 1

    secret = getpass.getpass(f"{variable} for credential {args.credential!r} (input hidden): ").strip()
    if not secret:
        print("FAIL: no key was entered; nothing was written.")
        return 1

    write_private_file(path, f"{variable}={secret}\n")
    return report_stored(path, args.provider, args.credential)


def parse_arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("credential", help="the credential name the workspace's llm block uses")
    parser.add_argument("--provider", required=True, choices=sorted(llm_credentials.PROVIDER_VARIABLE))
    parser.add_argument("--replace", action="store_true", help="overwrite an existing key (rotation)")
    parser.add_argument("--env-file", type=Path, default=REPO_ROOT / ".env", help="the .env to load (default: the repo's)")
    return parser.parse_args(argv)


def write_private_file(path: Path, content: str) -> None:
    """Create the file at mode 600 from the start and swap it in whole, so no reader sees a wider or partial file."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "w") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, 0o600)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def report_stored(path: Path, provider: str, credential: str) -> int:
    """Read the file back the way the server will, and say what was stored without the value."""
    try:
        llm_credentials.resolve_workspace_llm(None, {"provider": provider, "credential": credential})
    except llm_credentials.WorkspaceCredentialError as error:
        print(f"FAIL: the file was written but the server could not use it: {error}")
        return 1
    print(f"OK: stored credential {credential!r} for {provider} in {path} (mode 600). The key was not shown.")
    print(f"     Folder permissions: {oct(path.parent.stat().st_mode & 0o777)}.")
    print("     Check it with: python scripts/check_llm.py --workspace <workspace_id> --reachability-only")
    return 0


if __name__ == "__main__":
    sys.exit(main())
