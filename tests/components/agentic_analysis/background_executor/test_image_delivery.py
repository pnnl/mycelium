"""Test contract: live image pixels reach agents while durable text excludes image bytes.

How: inspect a generated PNG through real executors and both agent adapters,
then compare the decoded pixels with the source image and search the session
event and notebook output for any run of the encoded payload. Visual
interpretation by a model is out of scope and is covered by the image-reading
regressions.
"""

import base64
import io
import json
from types import SimpleNamespace

import pytest
from PIL import Image

from opal.agentic_analysis.background_investigator import BackgroundInvestigator, _extract_tool_calls_from_messages
from opal.knowledge.knowledge_store import KnowledgeStore
from opal.tool_executors import build_tool_executors, wrap_for_session

pytestmark = pytest.mark.gate


def test_raw_investigator_and_session_deliver_pixels_with_safe_persistence(tmp_path):
    """Both adapters carry a PNG with the source image's exact pixels, one of which differs from the rest. The one
    session event keeps the tool's text result, and neither it nor the notebook holds any 16-character run of the
    base64 payload."""
    data = tmp_path / 'data'
    data.mkdir()
    source = Image.new('RGB', (12, 8), (19, 77, 211))
    source.putpixel((2, 1), (240, 16, 3))
    source.save(data / 'fixture.png')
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
    png = base64.b64decode(encoded)
    delivered = Image.open(io.BytesIO(png))

    assert png.startswith(b'\x89PNG')
    assert delivered.size == source.size and delivered.convert('RGB').tobytes() == source.tobytes()
    assert foreground == direct
    assert [(event['tool_name'], event['result']) for event in logs] == [('inspect_image', direct[0]['text'])]
    assert _payload_runs_in(json.dumps(logs), encoded) == []
    assert _payload_runs_in(json.dumps(notebook), encoded) == []
    assert notebook[0]['result'][0] == direct[0]
    assert '<redacted,' in notebook[0]['result'][1]['source']['data']


def _payload_runs_in(text, encoded, length=16):
    """Each run of `length` consecutive payload characters that appears in the persisted text."""
    runs = [encoded[start:start + length] for start in range(len(encoded) - length + 1)]
    return [run for run in runs if run in text]
