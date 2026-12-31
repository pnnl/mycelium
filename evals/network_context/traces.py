"""Identify authoritative source resolution in native context and tool-call traces.

Initial packets and successful full-record reads count as resolved evidence.
Discovery previews, requested-but-unavailable IDs, and completed duplicate packet
events do not. Start with resolved_event_context_ids for one recorded event.
"""

import json


def resolved_event_context_ids(event):
    """Return only IDs whose authoritative content was actually returned at this event."""
    if event.get('event') == 'context_packet':
        if event.get('phase') != 'initial':
            return []
        payload = event['packet']
        if payload.get('status') not in ('completed', 'partial'):
            return []
        return [entry['context_id'] for entry in payload['entries']]
    name = event.get('tool_name') or event.get('tool') or event.get('name')
    if name not in ('get_context', 'read_entries', 'get_network_context', 'store_read', 'get_finding'):
        return []
    payload = event.get('result', {})
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except ValueError:
            return []
    if name == 'store_read':
        return _record_context_ids(payload) if isinstance(payload, list) else []
    if not isinstance(payload, dict) or payload.get('error'):
        return []
    if name == 'get_finding':
        return _record_context_ids([payload])
    if name == 'get_context':
        return [payload['context_id']] if 'entry' in payload else []
    return [entry['context_id'] for entry in payload.get('entries', [])]


def _record_context_ids(records):
    return ['ctx:' + record['entry_id'] for record in records
            if isinstance(record, dict) and isinstance(record.get('entry_id'), str)
            and isinstance(record.get('content'), str)]
