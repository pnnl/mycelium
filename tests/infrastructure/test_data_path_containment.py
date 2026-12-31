"""Test contract: a workspace-scoped tool cannot read outside its own data
directory, however the path is phrased.

How: two sibling workspace data directories and a host file are built in a
tmp_path, then `_resolve_data_path` is called the way a tool executor calls it
— with the caller's data_dir and an LLM-supplied path string. Legitimate
phrasings must still resolve, so the escape cases and the tolerated ones are
tested together.

Out of scope: `run_python`, which executes arbitrary code in the parent
interpreter and is bounded by policy rather than by this resolver.
"""

from __future__ import annotations

import builtins
import os
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.gate

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from opal.tool_executors import (  # noqa: E402
    DataPathEscapeError,
    _resolve_data_path,
)


@pytest.fixture
def two_pilots(tmp_path: Path) -> dict:
    """One host secret and two workspaces, each with a file of its own."""
    (tmp_path / ".env").write_text("AWS_BEARER_TOKEN_BEDROCK=secret\n")
    alpha = tmp_path / "data" / "pilot_alpha"
    beta = tmp_path / "data" / "pilot_beta"
    alpha.mkdir(parents=True)
    beta.mkdir(parents=True)
    (alpha / "mine.csv").write_text("a,b\n1,2\n")
    (beta / "private.csv").write_text("pilot beta confidential\n")
    return {"root": tmp_path, "alpha": str(alpha), "beta": beta}


def test_a_pilot_reads_its_own_file(two_pilots):
    """The ordinary case still works: a bare filename resolves inside the
    caller's own data directory.
    """
    resolved = _resolve_data_path("mine.csv", two_pilots["alpha"])

    assert Path(resolved).read_text() == "a,b\n1,2\n"


def test_traversal_into_another_pilot_is_refused(two_pilots):
    """`../pilot_beta/private.csv` is rejected rather than resolved. This is the
    case that makes two pilots on one host safe to run concurrently.
    """
    with pytest.raises(DataPathEscapeError, match="escapes"):
        _resolve_data_path("../pilot_beta/private.csv", two_pilots["alpha"])


def test_deep_traversal_to_a_host_file_is_refused(two_pilots):
    """Climbing several levels to reach the host's .env — which holds the
    Bedrock token — is refused. A single workspace is enough for this to matter.
    """
    with pytest.raises(DataPathEscapeError):
        _resolve_data_path("../../.env", two_pilots["alpha"])


def test_absolute_path_outside_the_workspace_is_refused(two_pilots):
    """An absolute path is no longer an escape hatch. Previously any existing
    file on the host was returned verbatim.
    """
    outside = str(two_pilots["root"] / ".env")

    with pytest.raises(DataPathEscapeError, match="outside"):
        _resolve_data_path(outside, two_pilots["alpha"])


def test_absolute_path_inside_the_workspace_still_resolves(two_pilots):
    """Absolute paths are not banned outright — one pointing at the caller's own
    data directory is legitimate and still works.
    """
    inside = str(Path(two_pilots["alpha"]) / "mine.csv")

    assert _resolve_data_path(inside, two_pilots["alpha"]) == inside


def test_escape_is_refused_before_existence_is_checked(two_pilots, monkeypatch):
    """A path outside the workspace is refused in the same words whether or not
    the file exists, relative or absolute, and the resolver never looks the file
    up by stat, lstat, access or open, so it cannot be used to probe the host
    filesystem for which paths are present. Nor does it look up another pilot's
    file when dropping a leading `data/` is what takes the path outside. A lookup
    inside the workspace shows that lookups are recorded.
    """
    looked_up = set()

    def recording(lookup):
        def record_and_look_up(path, *args, **kwargs):
            looked_up.add(os.path.normpath(str(path)))
            return lookup(path, *args, **kwargs)
        return record_and_look_up

    def refusal(folder, name):
        with pytest.raises(DataPathEscapeError) as refused:
            _resolve_data_path(f"{folder}/{name}", two_pilots["alpha"])
        return str(refused.value).replace(name, "NAME")

    for module, lookup in ((os, "stat"), (os, "lstat"), (os, "access"), (builtins, "open")):
        monkeypatch.setattr(module, lookup, recording(getattr(module, lookup)))
    outside_files = {
        str(two_pilots["root"] / ".env"),
        str(two_pilots["root"] / "nonexistent-probe-target"),
        str(two_pilots["beta"] / "private.csv"),
    }

    own_file = _resolve_data_path("mine.csv", two_pilots["alpha"])

    assert own_file in looked_up
    for outside in ("../..", str(two_pilots["root"])):
        assert refusal(outside, ".env") == refusal(outside, "nonexistent-probe-target")
    with pytest.raises((DataPathEscapeError, FileNotFoundError)):
        _resolve_data_path("data/../pilot_beta/private.csv", two_pilots["alpha"])
    assert not looked_up & outside_files


def test_redundant_data_prefix_is_still_tolerated(tmp_path, two_pilots):
    """The documented 'data/...' phrasing the instructions teach the agent still
    resolves, both when the data directory is itself named data and when it is
    named for its workspace; hardening the resolver did not break the tolerance
    that stops it double-joining the data directory. Dropping the prefix cannot
    reach another pilot's file.
    """
    data_dir = tmp_path / "data"
    (data_dir / "proteomics").mkdir(parents=True)
    (data_dir / "proteomics" / "foo.csv").write_text("x\n")

    resolved = _resolve_data_path("data/proteomics/foo.csv", str(data_dir))
    in_workspace = _resolve_data_path("data/mine.csv", two_pilots["alpha"])

    assert Path(resolved).read_text() == "x\n"
    assert Path(in_workspace).read_text() == "a,b\n1,2\n"
    with pytest.raises((DataPathEscapeError, FileNotFoundError)):
        _resolve_data_path("data/../pilot_beta/private.csv", two_pilots["alpha"])


def test_subdirectories_inside_the_workspace_still_resolve(tmp_path):
    """Nested paths within the workspace are unaffected — only paths leaving it
    are refused.
    """
    data_dir = tmp_path / "data" / "ws"
    (data_dir / "proteomics").mkdir(parents=True)
    (data_dir / "proteomics" / "a.csv").write_text("y\n")

    resolved = _resolve_data_path("proteomics/a.csv", str(data_dir))

    assert Path(resolved).read_text() == "y\n"


def test_a_symlink_inside_the_workspace_is_allowed(tmp_path):
    """The runbook documents symlinking unchanged inputs into a fresh campaign's
    data directory. Containment is checked on the path expression, not the
    realpath, so that workflow keeps working while `..` stays blocked.
    """
    shared = tmp_path / "shared"
    shared.mkdir()
    (shared / "big.csv").write_text("shared payload\n")
    data_dir = tmp_path / "data" / "ws"
    data_dir.mkdir(parents=True)
    (data_dir / "big.csv").symlink_to(shared / "big.csv")

    resolved = _resolve_data_path("big.csv", str(data_dir))

    assert Path(resolved).read_text() == "shared payload\n"
