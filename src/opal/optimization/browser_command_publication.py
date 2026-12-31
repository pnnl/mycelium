"""Publish a contribution, its qualifying edge and any authorized retirement in one atomic write.

The store validates each output against existing lineage, so the edge must follow the
interpretation. Stage both ordinary publications in a private same-filesystem copy
under the live writer lease. Readers and workers observe the old or complete file.
"""

import os
from pathlib import Path
import shutil
import tempfile

from opal.knowledge.knowledge_store import KnowledgeStore, _sync_directory


def publish_qualification(store, operation, viewer, plan):
    """Preserve both publication identities and expose the pair at one atomic rename."""
    with store.locked():
        store._claim_writer()
        if "replacement" in plan and store.has_change_action(plan["replacement"]["target_id"], operation):
            return
        source = store.store_path
        with tempfile.TemporaryDirectory(dir=source.parent, prefix=".browser-publication-") as directory:
            path = Path(directory) / source.name
            shutil.copy2(source, path)
            staged = KnowledgeStore(str(path), hub_id=store.hub_id, browser_config=store._browser_config)
            staged._index.artifact_root = source.parent
            staged.publish(operation, [plan["output"]], source_user=plan.get("author", viewer))
            staged.publish("mycelium-model:" + operation, [plan["edge"]], source_user=viewer)
            if "replacement" in plan:
                intent = plan["replacement"]
                old = staged.get_entry(intent["target_id"])
                old.stale = True
                old.stale_reason = "Replaced by finding " + plan["id"]
                old.metadata["replaced_by"] = plan["id"]
                staged._replace_entry(old, change_context=intent)
            os.replace(path, source)
            _sync_directory(source.parent)
