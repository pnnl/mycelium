"""Scope Germinate's comparisons and preferences to the current planning input.

shared_inputs prepares authorized projections under the store lock. represented
lists the records they replace. inputs_identity fences stale prepared answers.
"""

from opal.knowledge.planning import Plan, digest, planning_time, source_pins
from opal.knowledge.planning_forecast import ForecastBook
from opal.knowledge.planning_history import PlanHistory, observation_scope
from opal.knowledge.planning_preferences import shared
from opal.networking.planning_context import supplement


def shared_inputs(ctx, people, now, keys):
    """Project applicable owner comparisons and availability at the same instant as the plan."""
    store = ctx.store
    workspace = ctx.workspace_id
    triggers = set(keys)
    if extra := supplement():
        triggers.add(extra["id"])
    with store.locked(), planning_time(now):
        source_pins(store, triggers)
        affected, owners = _affected(store, workspace, people, triggers)
        data = _comparisons(store, workspace, people, now, triggers, affected)
        for item in data.get("comparisons", ()):
            owners.add(item["owner"])
        owners.update(store.get_entry(key).source_user for key in affected)
        notes = shared(store, workspace, "availability", people=owners.intersection(people))
        if notes:
            data["preferences"] = notes
        return data


def _affected(store, workspace, people, triggers):
    """A trigger can cite evidence or change a task's owner, revision or prerequisite.
    A forecast's own supporting references do not make sibling forecasts relevant.
    """
    affected = set(triggers)
    owners = set()
    for key in triggers:
        entry = store.get_entry(key)
        if entry.metadata.get("origin") not in {"planning_forecast", "planning_observation"}:
            affected.update(entry.derived_from)
    view = Plan(store, workspace, people).view("system")
    for key, question in view["questions"].items():
        refs = {key, question["head"], *store.get_entry(key).derived_from}
        if affected.intersection(refs):
            affected.add(key)
    matches = set()
    for key, task in view["tasks"].items():
        refs = {key, *task["questions"], *task["sources"], *task["satisfied_by"]}
        refs.update(event["id"] for event in task["history"])
        if affected.intersection(refs):
            matches.update((key, task["revision"], task["head"]))
            matches.update(task["sources"])
            owners.add(task["owner"])
    return affected | matches, owners


def _comparisons(store, workspace, people, now, triggers, affected):
    reports = {}
    for key in affected:
        if store.get_entry(key).metadata.get("origin") == "planning_observation":
            if scope := observation_scope(store, workspace, key):
                reports[key] = scope
    estimates = ForecastBook(store, workspace, people).view("system", now)
    scopes = set(reports.values())
    scopes.update(item["scope"] for item in estimates if item["id"] in triggers)
    data = {}
    for item in estimates:
        if item["status"] != "current":
            if item["id"] not in triggers:
                continue
        elif item["scope"] not in scopes and not affected.intersection(item["pins"]):
            data["other_comparisons_omitted"] = True
            continue
        data.setdefault("comparisons", []).append(item)
    covered = {item["scope"] for item in data.get("comparisons", ()) if "history" in item}
    remaining = set(reports.values()) - covered
    if remaining:
        history = PlanHistory(store, workspace, people)
        data["observations"] = [history.cohort("system", scope, now) for scope in sorted(remaining)]
    inactive = reports.keys() - represented(data)
    if inactive:
        data["inactive_observations"] = sorted(inactive)
    return data


def inputs_identity(inputs):
    """Identify evidence and current eligibility independently of the passage of open wait time."""
    identity = [(item["id"], item["version"]) for item in inputs.get("preferences", ())]
    identity.extend(inputs.get("inactive_observations", ()))
    for item in inputs.get("comparisons", ()):
        assessment = item.get("assessment", {})
        blocks = [(option["id"], option["blocked"]) for option in assessment.get("options", ())]
        identity.append((item["id"], item["pins"], item["status"], blocks, assessment.get("preferred"),
                         assessment.get("transitions"), item.get("valid_until")))
    for cohort in inputs.get("observations", ()):
        identity.extend(row["pins"] for row in cohort["items"])
    return digest(identity)


def represented(inputs):
    """List the IDs described in structured decision data instead of rendering raw publication records."""
    shown = {item["id"] for item in inputs.get("preferences", ())}
    shown.update(inputs.get("inactive_observations", ()))
    cohorts = list(inputs.get("observations", ()))
    for item in inputs.get("comparisons", ()):
        shown.add(item["id"])
        if "history" in item:
            cohorts.append(item["history"])
    for cohort in cohorts:
        shown.update(row["id"] for row in cohort["items"])
        # A realized error can still cite its prediction after that estimate has expired.
        shown.update(error["forecast"] for error in cohort["errors"])
    return shown


def evidence_ids(inputs):
    """Include authoritative source records alongside the estimates and observations they support."""
    keys = represented(inputs)
    for item in inputs.get("comparisons", ()):
        if item["status"] == "current":
            keys.update(item["pins"])
    for cohort in inputs.get("observations", ()):
        for item in cohort["items"]:
            keys.update(item["pins"])
    return keys
