"""Compare every reachable object in a controlled local relay with approved bytes.

The caller freezes a reviewed root commit plus the expected file tree after
each permitted publication. The audit checks all refs, each commit's entire
metadata, every filename, and the content digest of every blob in each tree.
Only counts and a pass or hold label are returned. No remote is contacted.
"""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import re
import subprocess


class ReachableAuditError(ValueError):
    """The local repository differs from the supplied review envelope."""


def _require(condition):
    if not condition:
        raise ReachableAuditError("Unaccounted reachable content")


def _git(repo, *args):
    return subprocess.run(
        ["/usr/bin/git", "--no-replace-objects", "--git-dir", str(repo), *args],
        env={"PATH": "/usr/bin:/bin", "HOME": "/nonexistent", "GIT_CONFIG_NOSYSTEM": "1",
             "GIT_CONFIG_GLOBAL": "/dev/null", "LC_ALL": "C"}, check=True,
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=15,
    ).stdout


def _verify_tree(repo, commit, allowed):
    seen = set()
    for row in _git(repo, "ls-tree", "-r", "-t", "-z", commit).split(b"\0"):
        if not row:
            continue
        header, raw_name = row.split(b"\t", 1)
        mode, kind, object_id = header.split()
        name = raw_name.decode("utf-8")
        if kind == b"tree":
            _require(mode == b"040000" and any(path.startswith(name + "/") for path in allowed))
            continue
        _require(kind == b"blob" and mode == b"100644" and name in allowed and name not in seen)
        data = _git(repo, "cat-file", "blob", object_id.decode())
        _require(sha256(data).hexdigest() == allowed[name])
        seen.add(name)
    _require(seen == set(allowed))


def audit_reachable_feed(repo: Path, root_commit: str, approved_trees: list[dict[str, str]]) -> dict:
    """Verify the approved single-branch fixture and complete consecutive trees, starting with its root."""
    _require(repo.is_dir() and re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", root_commit))
    _require(_git(repo, "rev-parse", "--is-bare-repository") == b"true\n")
    _require(_git(repo, "symbolic-ref", "HEAD") == b"refs/heads/main\n")
    _require(_git(repo, "for-each-ref", "--format=%(refname)") == b"refs/heads/main\n")
    history = _git(repo, "rev-list", "--reverse", "--all").decode().splitlines()
    _require(len(history) == len(approved_trees) and history[0] == root_commit)
    for index, (commit, allowed) in enumerate(zip(history, approved_trees)):
        if index:
            tree = _git(repo, "rev-parse", commit + "^{tree}").strip().decode()
            actor = "Relay <relay@example.invalid> 946684800 +0000"
            expected = (f"tree {tree}\nparent {history[index-1]}\nauthor {actor}\n"
                        f"committer {actor}\n\nPublish release\n")
            _require(_git(repo, "cat-file", "commit", commit) == expected.encode())
        _verify_tree(repo, commit, allowed)
    objects = _git(repo, "rev-list", "--objects", "--no-object-names", "--all").splitlines()
    counts = Counter(_git(repo, "cat-file", "-t", oid.decode()).strip().decode() for oid in objects)
    _require(set(counts) <= {"commit", "tree", "blob"} and counts["commit"] == len(history))
    return dict(verdict="pass", refs=1, objects=len(objects), **counts)
