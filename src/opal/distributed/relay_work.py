"""Select work that can proceed safely while a peer feed is catching up.

A closed local browser job can continue when all its inputs and their ancestors
are local, no peer can issue guidance to its reader, and none of the inputs is
a published premise. Open-ended investigation and synthesis resume after the
receiver has applied the pending peer changes.
"""
import json

from opal.distributed.relay_release import confirmed_local_releases


def independent_local_work(ctx, entry):
    if entry.metadata.get("request_origin") != "browser":
        return False
    try:
        settings = ctx.store.current_browser_config().raw["relay_import"]
        viewer = entry.source_user
        for grant in settings.get("close_projects", {}).values():
            for recipients in grant.get("recipients", {}).values():
                recipients = [recipients] if isinstance(recipients, str) else recipients
                if any(person in (viewer, ctx.workspace_id, "workspace") for person in recipients):
                    return False
        route = {field: settings[field] for field in ("site", "workspace", "network")}
        published = {ref["page"] for ref in confirmed_local_releases(ctx, settings["destination"], route)}
        scope = json.loads(entry.content)["scope"]
        inputs = [entry.entry_id, *scope["required_data"]]
        if len(inputs) > 128 or not scope["required_data"]:
            return False
        for key in inputs:
            if not _local_lineage(ctx.store, key, published):
                return False
        return True
    except (AttributeError, KeyError, LookupError, OSError, TypeError, ValueError):
        return False


def _local_lineage(store, entry_id, published):
    store._index.ensure()
    rows = store._index.connection.execute("""
        WITH RECURSIVE inputs(id) AS (
            SELECT ? UNION SELECT r.parent FROM refs r JOIN inputs i ON i.id=r.child
            UNION SELECT x.parent FROM browser_exposures x JOIN inputs i ON i.id=x.child LIMIT 5001
        )
        SELECT i.id, e.user FROM inputs i LEFT JOIN entries e ON i.id=e.id
    """, (entry_id,)).fetchall()
    return len(rows) <= 5000 and all(owner and owner != "remote_import" and key not in published for key, owner in rows)
