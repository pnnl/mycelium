"""Read exact openings from locally bound investigator and conversational review receipts.

The capture producer names the full record digest as seen. Only a hash bound to
the produced record is accepted. A workspace's full-record change receipts map
these hashes back to local scientific versions during qualification replay.
"""

import json

from opal.knowledge.browser_artifacts import _publication
from opal.knowledge.browser_basis import canonical, sha256


def recorded_openings(store):
    """Yield result and source record IDs with the exact full-record digest used by their producer."""
    root = store.store_path.parent
    rows = store._index.connection.execute(
        "SELECT entry_id,event FROM local_changes WHERE json_extract(event,'$.effects[0]')='created'"
    )
    created = {key: json.loads(raw)["after_state"] for key, raw in rows}
    for path in (root / "browser-investigations").glob("*.json"):
        key = path.stem
        if key not in created:
            continue
        entry = store._stored_entry(key)
        md = entry.metadata
        if not md.get("browser_result") or not md.get("browser_basis_sha256"):
            continue
        _, state = _publication(
            root, key, md["task_id"], entry.source_user, entry.share_scope, md["browser_basis_sha256"]
        )
        for source in state["sources"]:
            if source["kind"] == "record":
                yield key, created[key], source["id"], source["version"]
    for path in (root / "statement-release").glob("*.json"):
        binding = json.loads(path.read_bytes())
        key = binding["record"]
        if key not in created or path.stem != sha256(canonical([key, binding["record_version"]])):
            continue
        entry = store._stored_entry(key)
        if (
            binding["viewer"] != entry.source_user
            or binding["operation"] != entry.metadata.get("session_review_operation")
            or binding["session"] != entry.metadata.get("session_id", "") + ".jsonl"
        ):
            continue
        directory = root / "sessions" / entry.source_user / ".review-exposure"
        raw = (directory / (sha256(binding["operation"].encode()) + ".json")).read_bytes()
        if sha256(raw) != binding["basis"]:
            raise ValueError("changed_statement_basis")
        for kind, source, version in json.loads(raw)["items"]:
            if kind == "record":
                yield key, binding["record_version"], source, version
