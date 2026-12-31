"""Test contract: a legacy personal trial file stays readable only within its current scope.

How: resolve an authored finding against a private dataset, then change the mapping or the publication identity.
Out of scope: granting a planned trial or sending evidence to a peer.
"""

from types import SimpleNamespace

import pytest

from opal.knowledge.knowledge_store import KnowledgeStore


pytestmark = pytest.mark.gate


def test_legacy_file_grant_never_becomes_shared_admission(tmp_path):
    """A personal legacy finding is private to its file owner, even after rebuilding the index.

    An unverified worker publication or a personal record claiming a planning request cannot reuse that grant.
    Changing the path with the same dataset ID invalidates the original grant.
    """
    dataset = dict(file="ledger.csv", share_scope="private", source_user="lee")
    config = SimpleNamespace(datasets={"ledger": dataset}, users={"lee": {}, "pat": {}})
    store = KnowledgeStore(tmp_path / "knowledge_store.jsonl", browser_config=lambda: config)
    meta = dict(imported_execution_sha256="3" * 64, trial_file_grants=[dict(id="ledger", path="ledger.csv")])
    output = dict(output_id="finding", entry_type="finding", content="Counts agree.", metadata=meta)
    private, = store.publish("paired-trial-finding:personal", [output], source_user="lee")
    automated, = store.publish("paired-trial-finding:worker", [output], source_user="system")
    claimed = dict(output, metadata=dict(meta, planning_request="unknown"))
    unsupported, = store.publish("paired-trial-finding:unverified", [claimed], source_user="lee")
    store._index.rebuild()

    assert store._index.lineage_access(private, "lee") == (True, True)
    assert store.get_visible_entry(private, "pat") is None
    assert store.get_visible_entry(private, "system") is None
    assert store.get_visible_entry(automated, "lee") is None
    assert store.get_visible_entry(unsupported, "lee") is None
    dataset["source_user"] = "pat"
    assert store.get_visible_entry(private, "lee") is None
    dataset["source_user"] = "lee"
    dataset["share_scope"] = "workspace"
    assert store._index.lineage_access(private, "lee") == (True, True)
    assert store.get_visible_entry(private, "pat") is None
    del config.users["lee"]
    assert store.get_visible_entry(private, "lee") is None
    config.users["lee"] = {}
    dataset["file"] = "other.csv"
    assert store.get_visible_entry(private, "lee") is None
