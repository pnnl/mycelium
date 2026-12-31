"""Keep incomplete model decisions pending and fence stale workers.

A Claim uses the workspace store's writer lock and an owner-only, atomic receipt
for each invocation. The worker passes its own clock, identity and current
configuration check. Bind retrieved records with context() around one call.
"""

from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timedelta
from pathlib import Path

from opal.distributed.federation_registry import private_directory, private_json
from opal.knowledge.browser_basis import atomic_write, canonical
from opal.knowledge.knowledge_store import revised_text
from opal.knowledge.planning import current_sources, digest, planning_time, source_pins
from opal.knowledge.planning_integrity import intact


_RECORD_BYTES = 16 * 1024
CONTINUATION_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["defer"],
    "properties": {"defer": {
        "type": "object", "required": ["target", "reason", "source"], "additionalProperties": False,
        "description": f"One request for missing context, up to {_RECORD_BYTES} UTF-8 bytes of compact JSON",
        "properties": {
            "target": {"type": "string"},
            "reason": {"type": "string"},
            "source": {"type": "string", "description": "Missing record ID or condition for reconsideration"},
        },
    }},
}
_context = ContextVar("planning_supplement", default=None)
_owner = ContextVar("planning_owner", default=None)
_SCIENCE = {"thread", "observation", "hypothesis", "interpretation", "recommendation",
            "finding", "open_question", "dataset"}


class Deferred(Exception):
    """A request for more context is neither a decision nor a completed silence."""

    def __init__(self, target, reason, source):
        super().__init__("More context needed")
        self.target = target
        self.reason = reason
        self.source = source


class LostClaim(Exception):
    """A replacement writer, expired lease or changed configuration precludes a write."""


def defer_if_requested(answer):
    """Reject mixed decisions and preserve only a complete request for a continuation."""
    if not isinstance(answer, dict):
        raise ValueError("Expected an object")
    if "defer" not in answer:
        return
    body = answer["defer"]
    if list(answer) != ["defer"] or not isinstance(body, dict) or set(body) != {"target", "reason", "source"}:
        raise ValueError("Invalid deferral")
    if not all(isinstance(value, str) and value.strip() for value in body.values()):
        raise ValueError("Invalid deferral fields")
    if len(canonical(body)) > _RECORD_BYTES:
        raise ValueError("Oversize deferral")
    raise Deferred(**body)


def supplement():
    """Return the bounded extra source for this request, if the worker found one."""
    return _context.get() or {}


@contextmanager
def operator_usage():
    """Keep measured calls, even after an invalid answer, separate from a logical decision replay."""
    from opal.core_utils import collect_llm_usage

    claim = _owner.get()
    if claim is None:
        yield
        return
    with collect_llm_usage() as calls:
        try:
            yield
        finally:
            if calls:
                from opal.knowledge.planning_history import record_usage

                request = digest([claim.path.stem, claim.token])
                record_usage(claim.store, claim.workspace_id, request, claim.stage, claim.clock().isoformat(), calls)


def track_preparation(path):
    """Register the expected private answer before saving it so recovery needs no extra generation."""
    owner = _owner.get()
    if owner:
        state = owner.check()
        state["prepared"] = str(Path(path).resolve().relative_to(owner.path.parent.parent))
        owner._save(state)


def _retrieve(store, key, viewer):
    try:
        pins = source_pins(store, [key], viewer)
    except (ValueError, KeyError):
        return {}
    item = store.get_entry(key)
    if (item.entry_type not in _SCIENCE or not intact(store, item)
            or not current_sources(store, pins, viewer, reviewed=True)):
        return {}
    text = revised_text(item.entry_type, item.metadata) or item.content
    result = dict(id=key, version=pins[key], text=text, author=item.source_user,
                  type=item.entry_type, derived_from=item.derived_from)
    for field in ("limits", "limitations", "condition", "conditions", "qualification", "basis_changed"):
        if field in item.metadata:
            result[field] = item.metadata[field]
    if len(canonical(result)) > _RECORD_BYTES:
        return {}
    return result


class Claim:
    """Own one bounded attempt. Call check under the store lock before each effect or publication."""

    def __init__(self, ctx, stage, key, clock, *, seconds, enabled, epoch=0, viewer="system"):
        self.store = ctx.store
        self.workspace_id = ctx.workspace_id
        self.stage = stage
        self.clock = clock
        self.seconds = seconds
        self.enabled = enabled
        self.epoch = epoch
        self.viewer = viewer
        self.token = None
        self.extra = {}
        self.recovery_only = False
        root = private_directory(Path(ctx.root).resolve() / "planning-claims")
        self.path = root / (digest([ctx.workspace_id, stage, key, viewer]) + ".json")

    def _read(self):
        return private_json(self.path) if self.path.exists() else {}

    def _save(self, state):
        atomic_write(self.path, canonical(state))

    def acquire(self, *, committed=False):
        """Advance a monotone token only for eligible work. Three attempts exhaust one budget epoch."""
        with self.store.locked():
            self.store.recover_pending_append()
            state = self._read()
            now = self.clock()
            if not self.enabled() or state.get("status") == "completed":
                return False
            if state.get("status") == "running" and now < datetime.fromisoformat(state["until"]):
                return False
            attempts = state.get("attempts", 0) if state.get("epoch") == self.epoch else 0
            self.recovery_only = attempts >= 3
            prepared = self.path.parent.parent / state.get("prepared", "")
            if self.recovery_only and not (committed or prepared.is_file()):
                return False
            if self.recovery_only and state.get("recovery_failed"):
                return False
            waiting = state.get("waiting")
            if waiting:
                self.extra = _retrieve(self.store, waiting["source"], self.viewer)
                if attempts and not self.recovery_only and self.extra.get("version") == state.get("seen"):
                    return False
            self.token = state.get("token", 0) + 1
            until = (now + timedelta(seconds=self.seconds)).isoformat()
            state.update(status="running", token=self.token, until=until, attempts=attempts + 1, epoch=self.epoch)
            state.pop("recovery_failed", None)
            self._save(state)
            return True

    def check(self):
        """Compare the live lease and retrieved source with this invocation's exact basis."""
        state = self._read()
        if (self.token is None or state.get("token") != self.token or state.get("status") != "running"
                or self.clock() >= datetime.fromisoformat(state["until"]) or not self.enabled()):
            raise LostClaim()
        if self.extra and _retrieve(self.store, self.extra["id"], self.viewer) != self.extra:
            raise LostClaim()
        return state

    @contextmanager
    def context(self):
        """Expose only the authorized supplemental evidence for this one model request."""
        token = _context.set(self.extra)
        owner = _owner.set(self)
        try:
            with planning_time(self.clock):
                yield
        finally:
            _owner.reset(owner)
            _context.reset(token)

    def finish(self, *, deferred=None, failed=False, retry=False):
        """Record a durable continuation, retriable failure or completed attempt."""
        with self.store.locked():
            state = self.check()
            if self.recovery_only and failed:
                state["recovery_failed"] = True
            if retry:
                state.update(status="held")
            elif deferred is not None:
                state.update(status="deferred", waiting=vars(deferred), seen=self.extra.get("version"))
            else:
                state.update(status="failed" if failed else "completed")
            self._save(state)
