"""Produce a local scientific finding from a completed, confined paired-measurement trial.

Reopen the protected admission, the actual execution output, the local mirror and
its original selected edition. Independently recompute the reported value from the
pinned dataset before publishing. Start with persist_completed_trial_finding.
"""
from dataclasses import dataclass
import json
from pathlib import Path
from types import SimpleNamespace

from opal.agentic_analysis.background_investigator import investigation_reader
from opal.knowledge.browser_basis import current_config, dataset_scope
from opal.distributed.imported_trial_queue import _private_bytes, completed_trial_material
from opal.distributed.linux_execution import DeclaredInput
from opal.distributed.relay_import import pinned_method_edition
from opal.distributed.relay_protocol import MAX_BODY, canonical, digest, parse, require
from opal.distributed.trial_return import _independent_measurement


@dataclass(frozen=True)
class TrialMaterial:
    viewer: str
    beneficiary: str
    admission: dict
    receipt: dict
    data: DeclaredInput
    dataset_path: str
    network: str
    method: dict
    method_body: bytes
    measurement: dict
    output: bytes


def _admitted_step(ctx, meta, config):
    """Check the sealed request directly. Reading a live plan here would revisit the result under evaluation."""
    from opal.knowledge.planning_integrity import recorded_state
    from opal.networking.planning_effects import _approved, _member, _named, request_id
    from opal.networking.planning_jobs import _binding
    from opal.networking.planning_journal import _sealed

    store = ctx.store
    request = meta["planning_request"]
    journal = store.get_entry(meta["planning_journal"])
    receipt = store.get_publication("mycelium-plan:admission:" + request, "job")
    if (not receipt or receipt.stale or receipt.share_scope != "private" or receipt.source_user != "system"
            or receipt.metadata["origin"] != "planning_admission" or not recorded_state(store, receipt)
            or journal.stale or not _sealed(store, ctx.workspace_id, journal)):
        raise ValueError("invalid_trial_admission")
    step, = [item for item in json.loads(journal.content)["steps"]
             if item["purpose"] == "job" and request_id(ctx.workspace_id, item) == request]
    task = store.get_entry(meta["task_id"])
    binding = _binding(ctx, task, step)
    consumer = step["beneficiary"]
    if (receipt.content.encode() != canonical(binding) or binding["journal"] != journal.entry_id
            or task.share_scope != "private" or task.metadata["investigation_status"] != "completed"
            or task.metadata["imported_execution"]["receipt_sha256"] != meta["imported_execution_sha256"]
            or not _member(ctx, config, consumer)
            or not _named(config.raw["planning"]["agent_jobs"].get(consumer), "imported_trial")
            or not _approved(ctx, config, journal.entry_id, step, "initial")):
        raise PermissionError("trial_not_authorized")
    raw = _private_bytes(ctx.root / "imported-trial-admissions" / task.entry_id, 512 * 1024)
    if digest(raw) != binding["grant"]:
        raise ValueError("trial_grant_changed")
    grant = json.loads(raw)
    requester = grant["content"]["scope"]["requested_by"]
    if requester is not None and not _member(ctx, config, requester):
        raise PermissionError("trial_requester_unavailable")
    return step, grant


def shared_planned_file(store, config, finding):
    """Require a current file grant, named authority and bound workspace for each reader of a trial result."""
    from opal.distributed.trial_selection import _current_file, _selection, _settings

    if not store.workspace_id or not store.data_dir:
        return False
    ctx = SimpleNamespace(store=store, workspace_id=store.workspace_id, root=store.store_path.parent)
    meta = finding["metadata"]
    publication = "paired-trial-finding:" + meta["task_id"]
    if (finding["entry_id"] != store.publication_entry_id(publication, "finding")
            or meta["publication_operation"] != publication):
        return False
    step, grant = _admitted_step(ctx, meta, config)
    _, settings = _settings(ctx, proposal=False)
    files = settings.get("file_inputs", [])
    selection = _selection(ctx, step, meta["planning_journal"], meta["planning_request"])
    dataset = step["imported_trial"]["dataset"]
    return (isinstance(files, list) and dataset["id"] in files and grant["datasets"] == [dataset]
            and grant["selection"] == selection and grant["workspace"] == ctx.workspace_id
            and grant["task_id"] == meta["task_id"]
            and grant["content"]["scope"]["consumer"] == step["beneficiary"] == meta["derived_from_user"]
            and finding["derived_from"] == [grant["mirror"]["id"], selection["journal"]]
            and meta["trial_file_grants"] == [dict(id=dataset["id"], path=selection["path"])]
            and _current_file(store, Path(selection["path"]), dataset["sha256"]))


def trial_material(ctx, task_id):
    """Resolve the two distinct method identities and reproduce the retained structured measurement."""
    scope, grant, receipt, inputs, output = completed_trial_material(ctx, task_id)
    require(len(inputs) == 2, 'unexpected_trial_input')
    mirror, data = inputs
    viewer = investigation_reader(scope)
    config = current_config(ctx, viewer)
    require(dataset_scope(ctx, viewer, data.identity, config) == 'workspace'
            and scope.consumer in config.users and data.identity in receipt['opened_inputs']
            and set(scope.required_data) <= {mirror.identity, data.identity}, 'restricted_trial_input')
    record = ctx.store.get_visible_entry(mirror.identity, viewer)
    network, address, method = pinned_method_edition(ctx, record, mirror.data, viewer=viewer)
    require(receipt['reason'] == 'declared_inputs_confined', 'incomplete_observation')
    offset = parse(method, MAX_BODY)['method']['parameters']['after_offset']
    value = _independent_measurement(data.data, offset)
    measurement = dict(quantity='signed_median_change', unit='reading units', value=value,
                       reason='incomplete_pair' if value is None else None)
    require(output == canonical(measurement), 'result_not_reproduced')
    return TrialMaterial(viewer, scope.consumer, grant, receipt, data, config.datasets[data.identity]['file'],
                         network, address, method, measurement, output)


def finding_output(ctx, task_id, material):
    """Construct only the independently checked local result and its exact execution references."""
    value = material.measurement['value']
    text = ('The signed median change could not be computed because a paired reading was missing.' if value is None
            else f'The measured signed median change was {value} reading units.')
    pointer = ctx.store.get_entry(task_id).metadata['imported_execution']
    metadata = dict(
        system_generated=True, producer='investigator', task_id=task_id, derived_from_user=material.beneficiary,
        imported_execution_sha256=pointer['receipt_sha256'], trial_measurement=material.measurement,
        trial_file_grants=[dict(id=material.data.identity, path=material.dataset_path)], pending_review=True,
    )
    sources = [material.admission['mirror']['id']]
    selection = material.admission.get("selection", {})
    if "request" in selection:
        sources.append(selection["journal"])
        metadata.update(planning_request=selection["request"], planning_journal=selection["journal"])
    return dict(output_id='finding', entry_type='finding', content=text,
                derived_from=sources, share_scope='workspace', metadata=metadata)


def persist_completed_trial_finding(ctx, task_id):
    """Publish one local, pending-review finding and return its Entry on initial completion or replay."""
    with ctx.store.locked():
        material = trial_material(ctx, task_id)
        finding = finding_output(ctx, task_id, material)
        operation = 'paired-trial-finding:' + task_id
        key = ctx.store.publication_entry_id(operation, 'finding')
        task = ctx.store.get_entry(task_id)
        if "request" in material.admission.get("selection", {}):
            from opal.distributed.trial_selection import verify_planned_trial

            verify_planned_trial(ctx, task)
        require(task.metadata.get('investigation_finding_id') in (None, key), 'different_trial_finding')
        ctx.store.publish(operation, [finding], source_user='system')
        if task.metadata.get('investigation_finding_id') != key:
            ctx.store.update_entry_metadata(task_id, 'investigation_finding_id', key)
        return ctx.store.get_entry(key)
