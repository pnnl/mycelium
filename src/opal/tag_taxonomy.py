"""Canonical user-tag taxonomy — single source of truth.

Purpose: define the exact set of hashtags users can type and the
canonical entry_type each one maps to. Every consumer (the `tag_entry`
workspace executor, `intent_review.py`'s new_statements validator, and
the test guards) imports from here so the taxonomy cannot drift between
modules.

Strategy: two tiny exports — a frozen ordered tuple of bare tag values
(no `#`) and the canonical tag → entry_type map. Both immutable. Tests
that need to assert the contract import these directly.

Namespace boundary (critical — do not collapse):
  - Hashtag / metadata.tag vocabulary: idea, question, result, note, share.
    Bare values, no `#`, lowercase.
  - Internal entry_type vocabulary: includes `hypothesis` and
    `open_question`, which remain valid for implicit-intent
    classification. They are NOT user-tag values.

Entry points:
  - `CANONICAL_USER_TAGS` — bare tag strings in display order.
  - `TAG_ENTRY_TYPE` — bare tag → entry_type mapping.
  - `normalize_tag(value)` — strip leading `#`, lowercase, then return
    the canonical value or raise `ValueError`.
"""

from __future__ import annotations


# Display-order tuple. Single source of truth for the user-tag vocabulary.
CANONICAL_USER_TAGS: tuple[str, ...] = (
    "idea",
    "question",
    "result",
    "note",
    "share",
)


# Bare tag → entry_type. Every key MUST appear in CANONICAL_USER_TAGS.
TAG_ENTRY_TYPE: dict[str, str] = {
    "idea":     "hypothesis",
    "question": "open_question",
    "result":   "finding",
    "note":     "observation",
    "share":    "recommendation",
}


# Invariant: the map keys are exactly the canonical set. Asserted at
# import time so any future edit that breaks the contract fails loudly
# the first time anything imports this module.
assert set(TAG_ENTRY_TYPE.keys()) == set(CANONICAL_USER_TAGS), (
    f"TAG_ENTRY_TYPE keys {sorted(TAG_ENTRY_TYPE.keys())} must equal "
    f"CANONICAL_USER_TAGS {sorted(CANONICAL_USER_TAGS)}"
)


def normalize_tag(value: str) -> str:
    """Strip a leading `#`, lowercase, then validate against the canonical set.

    Accepts `#idea`, `idea`, `Idea`, `#Idea` and returns `"idea"`.
    Raises `ValueError` on anything else — including the retired legacy
    aliases `hypothesis` and `issue`, which are rejected with the same
    error as any other unknown value.
    """
    if not isinstance(value, str):
        raise ValueError(
            f"tag must be a string; got {type(value).__name__}: {value!r}"
        )
    # Strip whitespace first so an input like "  #share  " loses the
    # outer spaces; then strip leading `#`s; then lowercase.
    bare = value.strip().lstrip("#").strip().lower()
    if bare not in TAG_ENTRY_TYPE:
        raise ValueError(
            f"Unknown tag '#{bare}'. Valid tags: "
            f"{', '.join('#' + t for t in CANONICAL_USER_TAGS)}"
        )
    return bare
