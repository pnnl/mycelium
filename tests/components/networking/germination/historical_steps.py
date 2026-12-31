"""Seed historical inbox and investigation records for read compatibility tests."""

import json

from opal.networking.germinate_history import AGENT_TASK_OPERATION


def seed_historical_job(store, step, journal_entry_id):
    """Seed one job in the old store format and return its persistent ID."""
    operation_id = AGENT_TASK_OPERATION + journal_entry_id
    scope = {
        "description": step["step"],
        "consumer": step["result_for"],
        "benefit": step["reason"],
        "required_data": list(step["record_ids"]),
        "estimated_cost": "moderate",
        "source": "inferred",
    }
    task = {
        "output_id": "task",
        "entry_type": "background_task",
        "content": json.dumps({"pending_investigation": True, "scope": scope}),
        "metadata": {"origin": "germinate", "thread_id": step["thread_id"]},
    }
    key, = store.publish(operation_id, [task], source_user="system")
    return key
