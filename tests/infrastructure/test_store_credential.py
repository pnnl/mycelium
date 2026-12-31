"""Test contract: store_credential writes a workspace key the server can read, private to its owner, and never prints it.

How: point OPAL_CREDENTIALS_DIR at a temporary folder, answer the hidden prompt
by replacing getpass, run the script's main, then read the file back through
llm_credentials and inspect its mode and the captured output.
Out of scope: whether the provider accepts the key, which only a real call
through check_llm.py proves.
"""

from __future__ import annotations

import stat
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.gate

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import store_credential  # noqa: E402
from opal import llm_credentials  # noqa: E402

SECRET = "sk-ant-test-value-never-printed"


@pytest.fixture
def credentials_dir(tmp_path, monkeypatch):
    folder = tmp_path / "credentials"
    monkeypatch.setenv("OPAL_CREDENTIALS_DIR", str(folder))
    return folder


def _answer_prompt(monkeypatch, value: str) -> None:
    monkeypatch.setattr(store_credential.getpass, "getpass", lambda prompt: value)


def _run(*argv: str) -> int:
    return store_credential.main([*argv, "--env-file", "/nonexistent/.env"])


def test_stored_key_is_private_and_readable_by_the_server(credentials_dir, monkeypatch, capsys):
    """Storing an Anthropic key creates the folder at mode 700 and the file at mode
    600, and the server's own reader returns the same key from it. The key never
    appears in anything the script prints."""
    _answer_prompt(monkeypatch, SECRET)

    status = _run("my_team", "--provider", "anthropic")

    resolved = llm_credentials.resolve_workspace_llm("ws", {"provider": "anthropic", "credential": "my_team"})
    output = capsys.readouterr()
    assert status == 0
    assert resolved.secret == SECRET
    assert stat.S_IMODE((credentials_dir / "my_team.env").stat().st_mode) == 0o600
    assert stat.S_IMODE(credentials_dir.stat().st_mode) == 0o700
    assert SECRET not in output.out + output.err


def test_bedrock_key_is_stored_under_the_bearer_token_variable(credentials_dir, monkeypatch):
    """A Bedrock credential is written as AWS_BEARER_TOKEN_BEDROCK, the variable the
    server reads for that provider."""
    _answer_prompt(monkeypatch, SECRET)

    _run("lab_bedrock", "--provider", "bedrock")

    assert (credentials_dir / "lab_bedrock.env").read_text() == f"AWS_BEARER_TOKEN_BEDROCK={SECRET}\n"


def test_existing_key_is_kept_unless_replace_is_given(credentials_dir, monkeypatch):
    """A second store under the same name refuses and leaves the first key in place;
    with --replace it rotates to the new key."""
    _answer_prompt(monkeypatch, "first-key")
    _run("my_team", "--provider", "anthropic")
    _answer_prompt(monkeypatch, "second-key")

    refused = _run("my_team", "--provider", "anthropic")
    kept = (credentials_dir / "my_team.env").read_text()
    rotated = _run("my_team", "--provider", "anthropic", "--replace")

    assert (refused, kept) == (1, "ANTHROPIC_API_KEY=first-key\n")
    assert rotated == 0
    assert (credentials_dir / "my_team.env").read_text() == "ANTHROPIC_API_KEY=second-key\n"


@pytest.mark.parametrize("name, typed", [("my_team", "   "), ("../escape", SECRET)])
def test_empty_key_or_unsafe_name_writes_nothing(credentials_dir, tmp_path, monkeypatch, name, typed):
    """An empty answer to the prompt, or a credential name that could leave the
    credentials folder, fails before any file is written in that folder or beside it."""
    _answer_prompt(monkeypatch, typed)

    status = _run(name, "--provider", "anthropic")

    assert status == 1
    assert [path for path in tmp_path.rglob("*") if path != credentials_dir] == []
