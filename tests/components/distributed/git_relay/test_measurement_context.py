"""Check how local synthesis revalidates the measurement context of a selected Git edition.

Build a method from paired readings and admit it through a real bare feed.
Use a fixed completion solely to test the deterministic post-call comparison.
Scientific selection and model interpretation have separate evaluations.
"""
import base64

import pytest

from opal.networking.pollinate_batch import BatchPollinateContext, BrowserChangeNeedsReview, run_batch_pollination
from opal.distributed.origin_method import method_page
from opal.distributed.relay_evidence import shared_measurement_basis
from opal.distributed.relay_protocol import ADDRESS, canonical, digest
from opal.distributed.relay_receiver import receive_workspace_pages
from test_relay_exchange import Network, push
from test_scientific_editions import DATA, origin_setup, site


pytestmark = pytest.mark.gate


def import_method(tmp_path):
    network, origin, key = origin_setup(tmp_path)
    receiver, _ = site(tmp_path, "b")
    for ctx in (origin, receiver):
        ctx.project_config.raw["relay_import"] = dict(enabled=True, site=ctx.store.hub_id, workspace=ctx.workspace_id,
            network="network", destination="lab", file_inputs=["pairs"], reviewed_acquisitions={digest(DATA): "run-1"})
    assert receive_workspace_pages(receiver, client=network.receiver)
    mirror, = receiver.store.read_entries(entry_type="finding")
    return network, origin, origin.store.get_entry(key), receiver, mirror


def publish_method(network, page_id, page):
    """Release one method page from site A and return its exact address."""
    raw = canonical(page)
    event = dict(protocol=1, network="network", site="a", workspace="ws-a", page=page_id, version=digest(raw),
                 kind="page", review="unreviewed", file_hashes=page["file_hashes"], deps=page["deps"], links=page["links"])
    prepared = network.sender.request("publish", dict(action="prepare", publication_id=page_id, event=event,
                                                       body_b64=base64.b64encode(raw).decode()))
    network.sender.request("publish", push(prepared))
    return {key: event[key] for key in ADDRESS}


def ignored():
    return dict(entry_decisions=[dict(entry_id="E001", action="ignore_irrelevant", reason="Structural response fixture.")],
                thread_updates=[], objective_progress=[])


def test_verified_origin_and_mirror_share_acquisition(tmp_path):
    """A locally confirmed method and its exact selected edition give synthesis identical groups on reviewed inputs.
    A method on other bytes shares that acquisition only while the reviewer assigns both files to the same run.
    """
    network, origin, method, receiver, mirror = import_method(tmp_path)
    local = shared_measurement_basis(origin.store, method)
    remote = shared_measurement_basis(receiver.store, mirror)
    assert local == remote and local["ancestry_complete"] and len(local["acquisition_groups"]) == 1

    readings = DATA.replace(b"c,4,20", b"c,5,21")
    (receiver.data_dir / "later.csv").write_bytes(readings)
    receiver.project_config.datasets["later"] = {"file": "later.csv"}
    settings = receiver.project_config.raw["relay_import"]
    settings["file_inputs"].append("later")
    publish_method(network, "later-method", method_page(1, [digest(readings)]))
    assert receive_workspace_pages(receiver, client=network.receiver)
    later, = [entry for entry in receiver.store.read_entries(entry_type="finding")
              if entry.metadata["remote"]["page"] == "later-method"]
    for run, shared in (("run-1", True), ("run-2", False)):
        settings["reviewed_acquisitions"][digest(readings)] = run
        other = shared_measurement_basis(receiver.store, later)
        assert len(other["acquisition_groups"]) == len(other["input_groups"]) == 1
        assert other["input_groups"] != remote["input_groups"]
        assert (other["acquisition_groups"] == remote["acquisition_groups"]) is shared


@pytest.mark.parametrize("change", [False, True])
def test_revalidate_only_actual_measurement_changes(tmp_path, change):
    """A returned callback reaches validation on stable inputs and holds the exact entry if acquisition review changed."""
    _, _, _, receiver, mirror = import_method(tmp_path)
    context = BatchPollinateContext(receiver.workspace_id, "Compare paired readings.", (), (), ())
    def complete(prompt, schema):
        assert shared_measurement_basis(receiver.store, mirror)["input_groups"][0] in prompt
        if change:
            receiver.project_config.raw["relay_import"]["reviewed_acquisitions"].clear()
        return ignored()
    def post_call():
        return run_batch_pollination(entries=[mirror], context=context, source_store=receiver.store, complete=complete)
    if change:
        with pytest.raises(BrowserChangeNeedsReview) as exc:
            post_call()
        assert exc.value.entry_ids == (mirror.entry_id,)
    else:
        assert post_call().processed_entry_ids == (mirror.entry_id,)


def test_incomplete_ancestry_survives_a_second_hop(tmp_path):
    """An imported method refining an unavailable edition stays incomplete when another edition cites it."""
    network = Network(tmp_path)
    ctx, _ = site(tmp_path, "b")
    ctx.project_config.raw["relay_import"] = dict(enabled=True, site="b", workspace="ws-b", network="network",
                                                   destination="lab", file_inputs=["pairs"])
    missing = dict(site="a", workspace="ws-a", page="prior", version=digest(b"absent fictional page"))
    previous = None
    for page_id in ("revision", "follow-up"):
        page = method_page(1, [digest(DATA)], missing if previous is None else None)
        if previous:
            page["deps"] = [previous]
        previous = publish_method(network, page_id, page)
    assert receive_workspace_pages(ctx, client=network.receiver)
    imported = ctx.store.read_entries(entry_type="finding")
    assert len(imported) == 2 and all(not shared_measurement_basis(ctx.store, e)["ancestry_complete"] for e in imported)
