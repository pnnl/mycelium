"""Test contract: live image pixels reach agents while durable text excludes image bytes.

How: inspect a generated PNG through real executors and both agent adapters,
then compare decoded pixels and notebook output. Visual interpretation by a model
is out of scope and is covered by the image-reading regressions.
"""

import base64
import json
from types import SimpleNamespace

import pytest
from PIL import Image

from opal.background_investigator import BackgroundInvestigator, _extract_tool_calls_from_messages
from opal.knowledge_store import KnowledgeStore
from opal.tool_executors import build_tool_executors, wrap_for_session

pytestmark = pytest.mark.gate


def test_raw_investigator_and_session_deliver_pixels_with_safe_persistence(tmp_path):
    """Both adapters carry the same PNG pixels, but session and notebook records contain no base64 payload."""
    data = tmp_path / 'data'
    data.mkdir()
    Image.new('RGB', (12, 8), (19, 77, 211)).save(data / 'fixture.png')
    store = KnowledgeStore(str(tmp_path / 'knowledge.jsonl'))
    raw = build_tool_executors(store, data_dir=str(data), schema_dir=str(tmp_path / 'schemas'))
    definition = {'function': {'name': 'inspect_image'}}
    investigator = BackgroundInvestigator(raw, [definition], store, context_mode='none')
    logs = []
    session = SimpleNamespace(log_tool_call=lambda **event: logs.append(event))
    wrapped = wrap_for_session(raw, store=store, session_mgr=session, user_id='alice')

    args = dict(file_path='fixture.png', op='vision')
    direct = investigator._execute_tool('inspect_image', args, viewer='alice')
    foreground = wrapped['inspect_image'](**args)
    notebook = _extract_tool_calls_from_messages([
        {'role': 'assistant', 'tool_calls': [{'name': 'inspect_image', 'arguments': args, 'result': direct}]}
    ])
    encoded = direct[1]['source']['data']

    assert base64.b64decode(encoded).startswith(b'\x89PNG')
    assert foreground == direct
    assert encoded not in json.dumps(logs)
    assert encoded not in json.dumps(notebook)
    assert notebook[0]['result'][0] == direct[0]
    assert '<redacted,' in notebook[0]['result'][1]['source']['data']
