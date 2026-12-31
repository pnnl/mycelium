"""Publish source-bound interpretations of changes made by workspace members.

A browser command identifies the claim it changes and the evidence its author selected.
Thread membership determines where that change can be applied. Scientific wording, authors,
and the direction of a disputed comparison come from those records at publication time.
The organizer still decides materiality and assembles the surrounding workstreams.
Start with attribute_changes.
"""

import re
from decimal import Decimal


def _sentences(text):
    return [s.strip().casefold().rstrip(".!?") for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def _duplicate(item, thread):
    if item.entry_id in thread.material_evidence_ids:
        return True
    text = item.change.get("wording", item.summary)
    sentences = _sentences(text)
    prior = _sentences(thread.synthesis)
    complete_passage = any(prior[i:i + len(sentences)] == sentences for i in range(len(prior)))
    basis = {ref["id"] for ref in item.change.get("evidence_versions", ())}
    return bool(sentences and complete_passage and basis.issubset(thread.material_evidence_ids))


def _hold(item, message):
    from opal.networking.pollinate_batch import BrowserChangeNeedsReview
    raise BrowserChangeNeedsReview(message, [item.entry_id])


def _check_routing(item, decisions, threads, target_decisions):
    owners = set(item.change["target_threads"])
    active = item.change["status"] not in {"unavailable", "superseded_revision"}
    if not owners:
        targets = {(d.get("thread_id"), d.get("new_thread_key")) for d in target_decisions
                   if d["action"] in {"material_update", "attach_non_material"}}
    else:
        targets = {(key, None) for key in owners}
    addressed = set()
    for d in decisions:
        action = d["action"]
        target = d.get("thread_id"), d.get("new_thread_key")
        if not active and action != "ignore_irrelevant":
            _hold(item, "Outdated browser change requires reassessment.")
        if action == "ignore_irrelevant" and not active:
            continue
        if not owners and not targets and action == "ignore_irrelevant":
            continue
        if target not in targets or not any(target):
            _hold(item, "The contribution's own thread was omitted or an unrelated destination was named.")
        addressed.add(target)
        if action == "ignore_redundant" and target[0] in threads and _duplicate(item, threads[target[0]]):
            continue
        if action not in {"material_update", "attach_non_material"}:
            _hold(item, "Unresolved contribution needs review on its target.")
        if action == "attach_non_material" and item.change["relation"] in {"revise", "refines"}:
            if target[0] not in threads or not _duplicate(item, threads[target[0]]):
                _hold(item, "Unresolved contribution needs review on its target.")
    if active and targets - addressed:
        _hold(item, "A current owner of the changed claim lacks a disposition.")


_NUMBERS = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()
_ORDINALS = "first second third fourth fifth sixth seventh eighth ninth tenth".split()
_NUMBER = r"[-+]?(?:\d+(?:\.\d+)?|\.\d+)"
_VALUES = rf"(?P<values>{_NUMBER}(?:, {_NUMBER})*(?:,? and |, ){_NUMBER})"
_UNIT = r"(?P<unit>(?:signal )?units?|milliseconds?|seconds?|minutes?|hours?|millivolts?|volts?|millimeters?|meters?|grams?|degrees?)"
_DEVICE = r"(?P<device>gauge|instrument|sensor|meter|probe)"
_NUMBERED = re.compile(
    rf"{_DEVICE} (?P<label>[1-9]\d*) measured (?P<quantity>deviations|delays|readings|values) {_VALUES} {_UNIT}\.?"
)
_TIMED = re.compile(
    rf"(?P<quantity>drying times|elapsed times|transit times|response times) for "
    rf"(?P<position>passes|cycles|trials|runs) (?P<order>[a-z, ]+) were {_VALUES} {_UNIT} "
    rf"on the (?P<label>optical|gravimetric) {_DEVICE}\.?"
)
_COMPARISON = re.compile(
    rf"the (?P<ordinal>{'|'.join(_ORDINALS)}) (?P<subject>reading|measurement|value|pass|cycle|trial|run) "
    rf"(?P<operator>exceeded|fell below|was greater than|was less than|took more than|took less than) "
    rf"(?P<threshold>{_NUMBER}|{'|'.join(_NUMBERS)}) {_UNIT} on both "
    r"(?P<device>gauges|instruments|sensors|meters|probes)\.?"
)
_TIME_UNITS = {"millisecond", "second", "minute", "hour"}


def _unit(value):
    return value[:-2] if value == "passes" else value.removesuffix("s")


def _series(record, claim):
    """Accept a whole, unqualified observation with an explicit device, quantity, unit and order."""
    text = record["text"].strip().casefold()
    timed = claim["subject"] in {"pass", "cycle", "trial", "run"}
    match = (_TIMED if timed else _NUMBERED).fullmatch(text)
    if not match or match["device"] != _unit(claim["device"]) or _unit(match["unit"]) != _unit(claim["unit"]):
        return None
    values = tuple(Decimal(n) for n in re.split(r", |,? and ", match["values"].replace(", and ", " and ")))
    if timed:
        if _unit(match["unit"]) not in _TIME_UNITS or _unit(match["position"]) != claim["subject"]:
            return None
        order = re.split(r", | and ", match["order"].replace(", and ", " and "))
        if order != _NUMBERS[1:len(values) + 1]:
            return None
    elif claim["operator"].startswith("took "):
        return None
    return match["quantity"], match["label"], values


def _measured_comparison(claim, observations):
    """Compare two complete primary series; an unrecognized or qualified statement stays unresolved."""
    match = _COMPARISON.fullmatch(claim.strip().casefold())
    if not match or len(observations) != 2 or any(r.get("condition_scoped") for r in observations):
        return None
    devices = [r.get("device_ids", ()) for r in observations]
    if any(devices) and (any(len(ids) != 1 for ids in devices) or devices[0] == devices[1]):
        return None
    first, second = (_series(record, match) for record in observations)
    if first is None or second is None:
        return None
    quantity, label, left = first
    other_quantity, other_label, right = second
    offset = _ORDINALS.index(match["ordinal"])
    if quantity != other_quantity or label == other_label or len(left) != len(right) or len(left) <= offset:
        return None
    threshold_text = match["threshold"]
    threshold = _NUMBERS.index(threshold_text) if threshold_text in _NUMBERS else Decimal(threshold_text)
    below = match["operator"] in {"fell below", "was less than", "took less than"}
    values = left[offset], right[offset]
    supported = all(x < threshold if below else x > threshold for x in values)
    return ("supported" if supported else "contradicted",
            f"The {match['ordinal']} values were {values[0]:g} and {values[1]:g} {match['unit']}.")
 
 
def _stance(item):
    claim = item.change.get("wording", item.summary)
    submitted = item.change.get("basis", ())
    expected = {r["id"] for r in item.change.get("evidence_versions", ())}
    if expected and expected != {r["id"] for r in submitted}:
        return "unresolved", "The complete set of cited observations could not be compared."
    if any(r["pending_review"] for r in submitted):
        return "unresolved", "A cited source is pending review."
    basis = list(submitted)
    observations = [r for r in basis if r["type"] == "observation" and r.get("primary", True)]
    result = _measured_comparison(claim, observations)
    if result and (result[0] == "contradicted" or len(observations) == len(basis)):
        return result
    if _COMPARISON.fullmatch(claim.strip().casefold()):
        return "unresolved", "The cited records do not provide two compatible, unqualified measurement series."
    direct = [r for r in observations if r.get("independent", True) and r["author"] != item.source_user]
    if len(direct) == len(basis) and direct and all(_sentences(claim) == _sentences(r["text"]) for r in direct):
        return "supported", "Independent primary observations record the same statement."
    return "unresolved", "The cited evidence does not independently settle this challenge."


def _source(item, action):
    relation = item.change["relation"]
    assessment, detail = ("submitted", "")
    if relation == "challenges":
        assessment, detail = _stance(item)
        if action == "material_update" and assessment != "supported":
            _hold(item, "A disputed challenge cannot establish a material claim without independent support.")
    if not item.change.get("wording_complete", True):
        _hold(item, "The source wording exceeds the bound for exact attribution.")
    checks = {r["id"]:r["version"] for r in item.change.get("basis", ()) if r.get("version")}
    if item.change.get("record_version"):
        checks[item.entry_id] = item.change["record_version"]
    if item.change.get("current_version"):
        checks[item.change["target_id"]] = item.change["current_version"]
    return dict(id=item.entry_id, author=item.source_user, relation=relation, version_checks=checks,
                wording=item.change.get("wording", item.summary), target_id=item.change.get("target_id"),
                target_version=item.change.get("target_version"), disposition=action,
                assessment=assessment, assessment_detail=detail, basis_ids=[r["id"] for r in item.change.get("basis", ())],
                pending_review=item.pending_review)


def _attributed(source):
    role = {"revise":"revision", "refines":"refinement", "challenges":"challenge"}[source["relation"]]
    state = source["assessment"]
    if role == "challenge":
        role = {"contradicted":"contradicted challenge", "unresolved":"unresolved challenge",
                "supported":"corroborated challenge"}[state]
    review = " (pending review)" if source["pending_review"] else ""
    return f'{source["author"]}’s {role}{review}: “{source["wording"]}”' + (
        " " + source["assessment_detail"] if source["assessment_detail"] else "")


_STEPS = {
    "verify_affected_cases": "Prioritize an additional check for the affected cases before applying the previous decision.",
    "separate_explanations": "Compare the alternative explanations in a controlled check before changing the process.",
    "verify_measurement": "Verify the affected measurement independently before acting on it.",
    "review_changed_premise": "Reassess the previous decision using the current evidence.",
}


def _decision_step(update, question):
    proposed = update.get("decision_step")
    if proposed in _STEPS:
        return proposed
    if re.search(r"\b(which|what)\b.*\b(check|inspect|test|release)\b", question, re.I):
        return "verify_affected_cases"
    if re.search(r"\b(should|cause|caused|causes|explain|explains)\b", question, re.I):
        return "separate_explanations"
    return "review_changed_premise"


def _signed_summary(title, sources, step, caution):
    """Keep signed limitations and challenge stance in abbreviated delivery without cutting a claim."""
    statements = [_attributed(s) for s in sources]
    if caution:
        statements.append(caution)
    statements.append(_STEPS[step])
    summary = " ".join([title, *statements])
    if len(summary) <= 1000:
        return summary
    labels = []
    for relation, noun in (("revise", "revision"), ("refines", "qualification"), ("challenges", "challenge")):
        count = sum(s["relation"] == relation for s in sources)
        if count:
            labels.append(f"{count} {noun}" + ("s" if count > 1 else ""))
    challenges = [s for s in sources if s["relation"] == "challenges"]
    dispositions = ", ".join(sorted({s["assessment"] for s in challenges}))
    review = " Some contributions remain pending review." if any(s["pending_review"] for s in sources) else ""
    stance = f" Challenge assessments: {dispositions}." if challenges else ""
    return f"{title} Full workstream update includes {', '.join(labels)}.{stance}{review} See the linked statements and evidence."


def _render_update(update, sources, records, prior, history, delta_ids):
    sources.sort(key=lambda s: {"revise":0, "refines":1, "challenges":2}[s["relation"]])
    statements = [_attributed(s) for s in sources]
    statements.extend(f'{r["author"]} recorded: “{r["text"]}”' for r in records)
    if not statements:
        raise ValueError("A grounded update needs a current source.")
    title = prior.title if prior else (sources[0]["wording"] if sources else records[0]["text"])[:240]
    question = (prior.open_question or prior.title) if prior else title
    origin = history.get("origin") or (prior.synthesis if prior and not history else "")
    initial_gap = history.get("gap") or (getattr(prior, "remaining_gap", "") if not history else "")
    step = _decision_step(update, question)
    decision = f'{_STEPS[step]} Workstream question: {question}'
    if origin:
        decision += f' Earlier position under review: “{origin}”'
    if sources:
        # Preserve the earlier question and distinguish the suggested action from the observed result.
        gap = " ".join(filter(None, (initial_gap, question, _STEPS[step])))
        qualifications = [s for s in sources if s["relation"] == "refines"]
        if qualifications:
            gap += " Relevant qualification: " + _attributed(qualifications[0])
        statements.insert(0, decision)
    else:
        gap = (getattr(prior, "remaining_gap", "") or question) if prior else ""
    caution = ""
    if any(s["relation"] == "refines" and re.search(r"\b(coincided with|associated with|correlated with)\b", s["wording"], re.I)
           and not re.search(r"\b(cause|caused|causation|causal)\b", s["wording"], re.I) for s in sources):
        caution = "The association alone does not establish causation."
        statements.append(caution)
    full = " ".join(statements)
    if len(full) > 2000:
        from opal.networking.pollinate_batch import BrowserChangeNeedsReview
        keys = [s["id"] for s in sources] or [r["id"] for r in records]
        raise BrowserChangeNeedsReview("Grounded synthesis exceeds the publication limit.", keys)
    if sources:
        ordered = sorted(sources, key=lambda s: s["id"] not in delta_ids)
        summary = _signed_summary(title, ordered, step, caution)
    else:
        summary = f'{title} {statements[-1]}'
    return dict(update, synthesis=full, title=title, open_question=question, remaining_gap=gap,
                update_summary=summary, _authored_sources=sources, _decision_origin=origin, _decision_gap=initial_gap)


def _ground_progress(proposed, objectives, prior_progress, updates):
    known = {o.objective_id:o for o in objectives}
    prior = {p.objective_id:p for p in prior_progress}
    output = []
    for item in proposed:
        key = item["objective_id"]
        if key not in known:
            raise ValueError("Unknown project objective.")
        old = prior.get(key)
        cited = set(item["evidence_entry_ids"])
        relevant = [u for u in updates if key in u["objective_ids"] and cited.intersection(u["material_evidence_ids"])]
        accepted = [i for u in relevant for i in u["material_evidence_ids"] if i in cited]
        if relevant:
            status = "active"
            summary = " ".join(u["update_summary"] for u in relevant)
            gaps = [u["remaining_gap"] for u in relevant if u["remaining_gap"]]
        elif old:
            status, summary, gaps = old.status, old.summary, list(old.unresolved_gaps)
        else:
            status = "unstarted"
            summary = "No accepted material update establishes progress toward this objective."
            gaps = [known[key].outcome]
        output.append(dict(objective_id=key, status=status, summary=summary, unresolved_gaps=gaps,
                           evidence_entry_ids=list(dict.fromkeys([*(old.evidence_entry_ids if old else ()), *accepted]))))
    return output


def attribute_changes(response, evidence, aliases, threads, *, history=None, objectives=(), prior_progress=()):
    """Ground every publication in a member-bearing batch, carrying prior signed contributions forward."""
    from opal.networking.pollinate_batch import _BrowserEvidenceItem
    changes = [i for i in evidence if isinstance(i, _BrowserEvidenceItem)]
    if any(set(u).intersection({"_authored_sources", "_decision_origin", "_decision_gap"}) for u in response["thread_updates"]):
        raise ValueError("Reserved publication field in organizer reply.")
    history = history or {}
    if not changes and not history:
        return response
    thread_by_id = {t.thread_id:t for t in threads}
    lookup = {key:item for item in evidence for key in (item.entry_id, aliases[item.entry_id])}
    decisions = [dict(d) for d in response["entry_decisions"]]
    assigned = {}
    for decision in decisions:
        item = lookup.get(decision["entry_id"])
        if item:
            assigned.setdefault(item.entry_id, []).append(decision)
    sources_by_target = {}
    for item in changes:
        entries = assigned.get(item.entry_id, [])
        _check_routing(item, entries, thread_by_id, assigned.get(item.change.get("target_id"), []))
        for d in entries:
            if d["action"] in {"material_update", "attach_non_material"}:
                target = d.get("thread_id"), d.get("new_thread_key")
                source = _source(item, d["action"])
                sources_by_target.setdefault(target, []).append(source)
                d["reason"] = _attributed(source)
            else:
                d["reason"] = "Prior wording and evidence already cover the change." if d["action"] == "ignore_redundant" else "The contribution has no current target."
    for d in decisions:
        target = d.get("thread_id"), d.get("new_thread_key")
        item = lookup.get(d["entry_id"])
        if item and not isinstance(item, _BrowserEvidenceItem):
            d["reason"] = f'{item.source_user} supplied the {item.entry_type} recorded for this workstream.'

    basis = {r["id"]:r for i in changes for r in i.change.get("basis", ())}
    updates = []
    for update in response["thread_updates"]:
        target = update.get("thread_id"), update.get("new_thread_key")
        previous = history.get(target[0], {})
        by_id = dict(previous.get("sources", {}))
        by_id.update({s["id"]:s for s in sources_by_target.get(target, [])})
        sources = list(by_id.values())
        records = {}
        for alias in update["material_evidence_ids"]:
            item = lookup.get(alias)
            if item and not isinstance(item, _BrowserEvidenceItem):
                if sources and item.entry_type not in {"observation", "finding"}:
                    continue
                records[item.entry_id] = dict(id=item.entry_id, author=item.source_user, text=item.summary)
        available = {**previous.get("basis", {}), **basis}
        for source in sources:
            for key in source["basis_ids"]:
                if key in available:
                    records[key] = available[key]
        delta_ids = {s["id"] for s in sources_by_target.get(target, []) if s["disposition"] == "material_update"}
        updates.append(_render_update(update, sources, list(records.values()), thread_by_id.get(target[0]), previous, delta_ids))
    progress = _ground_progress(response.get("objective_progress", []), objectives, prior_progress, updates)
    return {**response, "thread_updates":updates, "entry_decisions":decisions, "objective_progress":progress}
