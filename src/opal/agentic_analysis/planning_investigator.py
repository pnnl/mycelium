"""Bind an investigator to one worker-approved request.

PlanningInvestigation narrows the workspace tool surface without changing the
original investigator. It uses shared readership for workspace reports and
checks the live worker grant before dispatch and under the writer lock.
"""

from copy import deepcopy
import json


def _report_tool(definition):
    """Expose the same finding-only contract that the executor enforces."""
    tool = deepcopy(definition)
    function = tool["function"]
    function["description"] = "Save a finding for this investigation. The worker assigns attribution and delivery."
    parameters = function.setdefault("parameters", {"type": "object"})
    fields = parameters.setdefault("properties", {})
    fields["entry_type"] = dict(type="string", enum=["finding"])
    fields["source_user"] = dict(type="string", enum=["system"])
    fields["metadata_json"] = dict(
        type="string",
        description="A JSON object with tldr, outcome when requested, and optional scientific data in report_details.",
    )
    return tool


class PlanningInvestigation:
    """Keep the worker's authority and identity separate from all model-supplied arguments."""

    def __init__(self, store, capability, check):
        if store is None or not callable(check):
            raise PermissionError("A planned investigation requires a live workspace grant")
        self.store = store
        self.capability = capability
        self.check = check
        self.scope = None

    def tools(self, definitions, executors, allowed):
        """Intersect the grant with advertised, installed tools. A missing capability cannot broaden the grant."""
        required = {"store_write"}
        if self.capability is not None:
            required.add(self.capability)
        enabled = allowed if self.capability is None else allowed.intersection(required)
        scoped = []
        installed = {}
        for row in definitions:
            name = row.get("function", {}).get("name")
            if name in enabled and callable(executors.get(name)):
                scoped.append(_report_tool(row) if name == "store_write" else row)
                installed[name] = executors[name]
        if not required.issubset(installed):
            raise PermissionError("Approved investigation tool unavailable")
        return scoped, installed

    def begin(self, scope):
        """Pin the original requester and beneficiary before reading any workspace context."""
        if scope.source == "explicit":
            if not scope.requested_by:
                raise PermissionError("Missing requester")
        elif scope.source != "inferred" or scope.requested_by is not None:
            raise PermissionError("Invalid inferred requester")
        if not scope.consumer or self.scope is not None:
            raise PermissionError("Expected a single authorized investigation")
        self.scope = deepcopy(scope)
        self.recheck()

    def recheck(self):
        """Check a live claim without holding the workspace lock during long-running tools."""
        with self.store.locked():
            self.check()

    def attribution(self):
        """Attribute a report to the authenticated requester only for explicit work."""
        fields = dict(producer="investigator", derived_from_user=self.scope.consumer)
        if self.scope.source == "explicit":
            fields.update(requester=self.scope.requested_by, system_generated=True)
        else:
            fields["pending_review"] = True
        return fields

    def report_arguments(self, arguments):
        """Accept scientific content and citations only. Readers trust the other metadata as server state."""
        from opal.knowledge.planning import current_sources, source_pins
        from opal.tool_executors import _parse_derived_from

        if (arguments.get("entry_type") != "finding" or arguments.get("source_user") != "system"
                or not isinstance(arguments.get("content"), str) or not arguments["content"].strip()):
            raise ValueError("Write a nonempty finding with source_user system")
        metadata = json.loads(arguments.get("metadata_json", "{}"))
        if not isinstance(metadata, dict) or metadata.keys() - {"tldr", "outcome", "report_details"}:
            raise ValueError("Only tldr, outcome and report_details are accepted in finding metadata")
        if not isinstance(metadata.get("tldr", ""), str):
            raise ValueError("A finding summary must be text")
        if "outcome" in metadata:
            from opal.agentic_analysis.adaptive_investigator import validate_outcome
            metadata["outcome"] = validate_outcome(metadata["outcome"])
        citations = arguments.get("derived_from", "")
        if not isinstance(citations, str):
            raise ValueError("Cite existing entries in a comma-separated string")
        pins = source_pins(self.store, _parse_derived_from(citations), viewer="")
        for person in (self.scope.consumer, self.scope.requested_by):
            if person and not current_sources(self.store, pins, person):
                raise ValueError("Evidence unavailable")
        metadata.update(self.attribution())
        return dict(entry_type="finding", content=arguments["content"],
                    source_user=self.scope.requested_by or "system", user_id="",
                    derived_from=citations, metadata_json=json.dumps(metadata, allow_nan=False))
