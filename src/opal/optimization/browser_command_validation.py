"""Validate the local browser command envelope before reserving a request identity.

The accepted fields are specific to each action. An authenticated identity and workspace
come from the server. Start with validate_command and CommandError.
"""

import hashlib
import json


class CommandError(Exception):
    def __init__(self, status, code, current=None):
        self.status = status
        self.body = {"error": {"code": code, "message": code.replace("_", " "), "current": current}}


def digest(payload):
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


_COMMON = {"request_id", "action"}
_TARGET = {"target_id", "record_token"}
_WORDS = {"text", "reason", "evidence"}
_DECISION = {"text", "scope", "audience", "condition", "rationale"}
_FIELDS = {
    "revise": _TARGET | _WORDS,
    "finding.replace": _TARGET | _WORDS | {"confirmed", "target_version"},
    "trial.review": _TARGET | {"target_version", "destination", "edition_token", "confirmed"},
    "finding.review": _TARGET | {"target_version"},
    "contribute": _TARGET | _WORDS | {"scope", "relation"},
    "decision.create": _DECISION,
    "decision.revise": _TARGET | _DECISION,
    "decision.respond": _TARGET | {"disposition", "text", "rationale", "evidence"},
    "decision.resolve": _TARGET | {"rationale"},
    "investigate": _TARGET | {"question", "inputs"},
}


def validate_command(payload):
    if not isinstance(payload, dict) or not isinstance(payload.get("action"), str):
        raise CommandError(422, "invalid_command")
    action = payload["action"]
    extra = {"output_scope", "evidence"}.intersection(payload) if action == "investigate" else set()
    if action == "decision.respond":
        extra = {"discovery_ref", "estimate_ref", "selected_option", "delivery_id"}.intersection(payload)
    if action not in _FIELDS or set(payload) != _FIELDS[action] | _COMMON | extra:
        raise CommandError(422, "invalid_command")
    for field, value in payload.items():
        if field == "confirmed":
            if value is not True:
                raise CommandError(422, "confirmation_required")
            continue
        if field in {"discovery_ref", "estimate_ref"}:
            if (not isinstance(value, dict) or set(value) != {"id", "record_token"}
                    or any(not isinstance(v, str) or not v.strip() or len(v) > 512 for v in value.values())):
                raise CommandError(422, "invalid_references")
            continue
        if field in {"inputs", "evidence"}:
            continue
        limit = 6000 if field in {"text", "question", "rationale", "reason", "condition"} else 256
        if not isinstance(value, str) or len(value) > limit or (not value.strip() and field != "condition"):
            raise CommandError(422, "invalid_field")
    for field, key in (("inputs", "sha256"), ("evidence", "record_token")):
        if field not in payload:
            continue
        items = payload[field]
        minimum = 0 if action in ("investigate", "finding.replace", "decision.respond") and field == "evidence" else 1
        if not isinstance(items, list) or not minimum <= len(items) <= 32:
            raise CommandError(422, "invalid_references")
        for item in items:
            if not isinstance(item, dict) or set(item) != {"id", key}:
                raise CommandError(422, "invalid_references")
            if any(not isinstance(v, str) or not v.strip() or len(v) > 512 for v in item.values()):
                raise CommandError(422, "invalid_references")
        if len({item["id"] for item in items}) != len(items):
            raise CommandError(422, "duplicate_reference")
    if "scope" in payload and payload["scope"] not in {"workspace", "private"}:
        raise CommandError(422, "invalid_scope")
    if "disposition" in payload and payload["disposition"] not in {"keep", "change"}:
        raise CommandError(422, "invalid_disposition")
    if "relation" in payload and payload["relation"] not in {"challenges", "refines"}:
        raise CommandError(422, "invalid_relation")
    if "audience" in payload and (payload["audience"], payload["scope"]) not in {
        ("self", "private"), ("workspace", "workspace")
    }:
        raise CommandError(422, "invalid_audience")
