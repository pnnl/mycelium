"""Test contract: legacy user-tag vocabulary must not appear anywhere in
the tracked source tree, in any of three shapes — user-facing hashtag
strings, bare ``metadata.tag`` values inside fixtures, or
intent-review prompt text that teaches them as accepted aliases.

How: three sweeps over every git-tracked text file under src/, tests/,
evals/, distros/, evals/simulator/, and scripts/. Each sweep targets
one shape and reports its hits separately so a regression points
straight at the wrong layer.

  - Sweep 1: literal ``#hypothesis`` and ``#issue`` strings (user-facing
    hashtag teaching). Allow-listed in the retirement-explanation prose
    in the rendered user-facing prompts and in the negative-coverage
    tests.
  - Sweep 2: bare ``"tag": "hypothesis"`` or ``"tag": "issue"`` values
    (legacy ``metadata.tag`` smuggled into a fixture). Caught here in
    addition to runtime validation so a fixture file that never gets
    executed in the gate still fails CI loudly.
  - Sweep 3: the intent-review ``_SYSTEM_PROMPT`` constant must not
    contain the literal alias words ``hypothesis`` or ``issue``
    anywhere — the prompt is what teaches the LLM, and any mention
    (even as "rejected" prose) risks teaching the alias by example.

Internal ``entry_type="hypothesis"`` / ``entry_type="open_question"``
is the canonical scientific ontology and is never matched by these
sweeps — entry_type values are not user-tag vocabulary.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest


pytestmark = pytest.mark.gate


REPO_ROOT = Path(__file__).resolve().parents[4]

# Trees that must be canonical. Anything outside this list is not policed.
_SEARCH_DIRS = (
    "src",
    "tests",
    "evals",
    "distros",
    "scripts",
)

# File extensions to scan. Binary / generated formats are excluded.
_TEXT_EXTENSIONS = {
    ".py", ".md", ".yaml", ".yml", ".json", ".jsonl", ".j2", ".toml", ".txt",
}

# Allow-listed paths (POSIX-style, relative to repo root). Each entry
# either names a specific file that intentionally references the legacy
# strings or names a directory tree to skip entirely. The reason a path
# is on the list MUST be one of:
#   - retirement-explanation prose in a user-facing prompt
#   - a guard test that asserts the strings are absent elsewhere
#   - a historical archive (``*_v0.md``) frozen for reference
#
# DO NOT add a path here without writing the reason next to it.
_ALLOWLIST = {
    # This test itself contains the legacy strings as match patterns.
    "tests/components/knowledge/context_graph_creation/test_legacy_tag_denylist.py",
    # Guard tests in test_tag_entry.py parametrize over legacy strings to
    # assert tag_entry rejects them. Removing the strings would defeat the
    # negative-coverage contract.
    "tests/components/knowledge/context_graph_creation/test_tag_entry.py",
    # User-facing prompts retain explanatory prose telling the user the
    # aliases were retired. Each rendered file gets its own allow-list
    # entry; the template too.
    "src/project_instructions.md",
    "src/project_instructions.md.j2",
}

_DENY_PATTERN = re.compile(r"#hypothesis|#issue")

# Bare metadata.tag legacy values inside fixtures — e.g.
#   {"tag": "hypothesis"}  or  "tag":  "issue"
# Same allow-list applies: the negative-coverage tests in
# test_tag_entry.py and the calibration eval intentionally include the
# strings for assertion purposes.
_BARE_TAG_PATTERN = re.compile(
    r'"tag"\s*:\s*"(?:hypothesis|issue)"'
)

# Files whose bare-tag matches are part of the negative-coverage
# contract — i.e. the test asserts the legacy value is REJECTED. These
# allow the literal pattern to appear because removing it would defeat
# the test.
_BARE_TAG_ALLOWLIST = {
    "tests/components/knowledge/context_graph_creation/test_tag_entry.py",
    "tests/components/knowledge/context_graph_creation/test_legacy_tag_denylist.py",
    "tests/components/intent_extraction/test_legacy_tag_calibration.py",
}


def _tracked_files() -> list[str]:
    """Return repo-relative POSIX paths for every git-tracked file under
    the policed dirs. Untracked WIP is not scanned: an untracked file is
    not yet part of the contract, and once the user commits it the
    scanner picks it up automatically.
    """
    result = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "ls-files", "-z", "--", *_SEARCH_DIRS],
        capture_output=True,
        text=True,
        check=True,
    )
    return [rel for rel in result.stdout.split("\0") if rel]


def _tracked_text(rel: str) -> str:
    """Return one tracked file's text, or "" when the working tree has deleted it.
    A file that is not valid UTF-8 fails the sweep, because skipping it would
    report the file as clean without reading it.
    """
    path = REPO_ROOT / rel
    if not path.exists():
        return ""
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        pytest.fail(f"{rel} is not valid UTF-8, so the legacy-tag sweep cannot read it.")


def _scan() -> list[tuple[str, int, str]]:
    """Return every (relpath, lineno, line) hit that is not on the
    allow-list across the tracked files in the policed dirs."""
    hits: list[tuple[str, int, str]] = []
    for rel in _tracked_files():
        if Path(rel).suffix not in _TEXT_EXTENSIONS:
            continue
        if rel in _ALLOWLIST:
            continue
        for lineno, line in enumerate(_tracked_text(rel).splitlines(), start=1):
            if _DENY_PATTERN.search(line):
                hits.append((rel, lineno, line.strip()))
    return hits


def test_no_legacy_hashtags_outside_allowlist() -> None:
    """Sweep 1: literal ``#hypothesis`` / ``#issue`` strings."""
    hits = _scan()
    if hits:
        formatted = "\n".join(f"  {rel}:{lineno}: {line}" for rel, lineno, line in hits)
        pytest.fail(
            "Legacy hashtag aliases must not appear outside the deny-list "
            "allow-list. New hits:\n" + formatted
        )


def _scan_bare_tag_values() -> list[tuple[str, int, str]]:
    """Return hits for ``"tag": "hypothesis"`` / ``"tag": "issue"`` in
    tracked text files outside the bare-tag allow-list."""
    hits: list[tuple[str, int, str]] = []
    for rel in _tracked_files():
        if Path(rel).suffix not in _TEXT_EXTENSIONS:
            continue
        if rel in _BARE_TAG_ALLOWLIST:
            continue
        for lineno, line in enumerate(_tracked_text(rel).splitlines(), start=1):
            if _BARE_TAG_PATTERN.search(line):
                hits.append((rel, lineno, line.strip()))
    return hits


def test_no_bare_legacy_metadata_tag_in_fixtures() -> None:
    """Sweep 2: bare ``metadata.tag`` legacy values inside fixtures.

    A fixture file that contains ``{"tag": "hypothesis"}`` would still
    pass the user-facing-hashtag sweep, but produces a payload that the
    intent-review / tag_entry validators now reject. Catch it here in
    addition to at runtime so unexecuted fixture files still fail CI.
    """
    hits = _scan_bare_tag_values()
    if hits:
        formatted = "\n".join(f"  {rel}:{lineno}: {line}" for rel, lineno, line in hits)
        pytest.fail(
            'Bare legacy metadata.tag values ("hypothesis" / "issue") must '
            "not appear outside the negative-coverage allow-list. New "
            "hits:\n" + formatted
        )


def _tag_vocab_section(prompt: str) -> str:
    """Slice the prompt's tag-vocabulary section.

    The section is bounded by ``## Tag vocabulary for explicit user
    hashtags`` and the next ``##`` header. The rest of the prompt
    legitimately mentions ``hypothesis`` and ``open_question`` as
    entry_type values (internal scientific ontology), so the sweep
    must not flag those — only the tag-vocab section is what teaches
    the LLM the user-tag set.
    """
    header = "## Tag vocabulary for explicit user hashtags"
    start = prompt.find(header)
    if start == -1:
        raise AssertionError(
            f"Could not find tag-vocab header {header!r} in prompt — "
            "the prompt structure changed and this guard is stale."
        )
    after_header = start + len(header)
    next_header = prompt.find("\n## ", after_header)
    end = next_header if next_header != -1 else len(prompt)
    return prompt[start:end]


def _names_tag(section: str, tag: str) -> bool:
    """Say whether the lowercased section presents ``tag`` as a term rather
    than as an ordinary word. A line with no marker counts only when no
    sentence runs on from the word, because wrapped prose can begin a line
    with "note worth preserving".
    """
    quoted_or_emphasized = rf"""["'`#*]{tag}\b"""
    first_after_list_heading_or_table_marker = rf"^[^a-z\n]*[^a-z0-9\s][^a-z\n]*{tag}\b"
    first_on_unmarked_line = rf"^\s*{tag}\b(?! ?[\w,.;])"
    forms = (quoted_or_emphasized, first_after_list_heading_or_table_marker, first_on_unmarked_line)
    return any(re.search(form, section, re.MULTILINE) for form in forms)


def test_intent_review_tag_vocab_section_has_no_legacy_alias_text() -> None:
    """Sweep 3: the tag-vocabulary section of intent_review's system
    prompt must name all five canonical tags and must not contain the
    words ``hypothesis`` or ``issue``. A tag word inside ordinary prose,
    such as "a context note", does not name the tag, and a longer word
    that ends in an alias, such as "tissue", is not a mention of it.

    The prompt is what teaches the LLM the user-tag vocabulary; any
    mention of the legacy aliases in that section — even as "rejected"
    prose — gives the LLM a token it can latch onto and emit in
    ``new_statements.tag``. Entry-type uses of ``hypothesis`` /
    ``open_question`` elsewhere in the prompt are scientific ontology
    and remain valid; only the tag-vocab section is policed.
    """
    from opal import intent_review
    from opal.knowledge.tag_taxonomy import CANONICAL_USER_TAGS

    section = _tag_vocab_section(intent_review._SYSTEM_PROMPT).lower()
    missing = [tag for tag in CANONICAL_USER_TAGS if not _names_tag(section, tag)]
    assert not missing, f"The tag-vocab section never names the canonical tag(s) {missing}."
    offenders = re.findall(r"(?<![a-z])(?:hypothesis|issue)", section)
    if offenders:
        pytest.fail(
            f"intent_review._SYSTEM_PROMPT tag-vocab section mentions "
            f"legacy alias word(s) {offenders}. The section must teach "
            f"only the canonical five tags; legacy aliases must never "
            f"appear, even in 'rejected' descriptive prose."
        )
