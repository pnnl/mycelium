"""Test contract: retiring optional browser clients leaves core workspace helpers usable.

How: reject the retired launcher flag, then run real join, upload and download
checks in a fresh interpreter that refuses optimization imports.
Out of scope: browser automation, scientific inference and deployment credentials.
"""

import os
from pathlib import Path
import subprocess
import sys

import pytest


pytestmark = pytest.mark.gate
ROOT = Path(__file__).resolve().parents[2]


_COMPANION_CHECK = """
import importlib.abc
import sys
import pytest

class RejectOptimization(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'opal.optimization' or fullname.startswith('opal.optimization.'):
            raise ImportError('Core companion attempted to load optional optimization: ' + fullname)
        return None

sys.meta_path.insert(0, RejectOptimization())
raise SystemExit(pytest.main([
    '-q', '-m', 'gate', '-p', 'no:cacheprovider',
    'tests/infrastructure/test_web_companion.py::test_join_page_renders_workspace_user_and_instruction_file',
    'tests/infrastructure/test_web_companion.py::test_upload_token_verifies_scope_and_rejects_tampering',
    'tests/infrastructure/test_web_companion.py::test_upload_post_writes_file_to_token_workspace',
    'tests/infrastructure/test_web_companion.py::test_upload_post_rejects_token_for_another_secret',
    'tests/infrastructure/test_web_companion.py::test_download_get_serves_token_file_as_attachment',
]))
"""


def test_retired_web_launcher_flag_is_rejected(tmp_path):
    """The launcher rejects --web during argument parsing before opening a workspace."""
    command = [sys.executable, str(ROOT / 'scripts/mycelium_browser.py'),
               '--corpus-root', str(tmp_path / 'corpus'), '--auth-dir', str(tmp_path / 'auth'),
               'serve', '--web']

    result = subprocess.run(command, cwd=ROOT, text=True, capture_output=True, timeout=60)

    assert result.returncode == 2 and 'unrecognized arguments: --web' in result.stderr, result.stderr


def test_core_companion_works_without_optimization():
    """Real join, scoped upload and byte-exact download checks pass while optimization imports fail."""
    environment = dict(os.environ, PYTHONPATH=str(ROOT / 'src'))

    result = subprocess.run([sys.executable, '-c', _COMPANION_CHECK], cwd=ROOT,
                            env=environment, text=True, capture_output=True, timeout=90)

    assert result.returncode == 0 and '5 passed' in result.stdout, result.stdout + result.stderr


_SERVER_CHECK = r"""
import importlib.abc
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

class RejectOptimization(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'opal.optimization' or fullname.startswith('opal.optimization.'):
            raise ImportError('Core server attempted to load optional optimization: ' + fullname)
        return None

sys.meta_path.insert(0, RejectOptimization())
import server
from opal.background_worker import BackgroundWorker
from opal.project_config import ProjectConfig
from opal.workspace import WorkspaceRegistry
from opal.web_companion import make_upload_token, make_download_token
from starlette.testclient import TestClient
import yaml

with TemporaryDirectory() as temporary:
    root = Path(temporary)
    inputs, schemas, distros = root / 'data', root / 'schemas', root / 'distros'
    configuration = root / 'configuration'
    configuration.mkdir()
    config_file = configuration / 'project.yaml'
    config_file.write_text(yaml.safe_dump({
        'project': {'name': 'Core guard'}, 'users': {'researcher': {'name': 'Researcher'}},
        'paths': {'data': str(inputs), 'schemas': str(schemas), 'data_root': str(root / 'store')},
        'background_worker': {'enabled': False},
    }))
    config = ProjectConfig(str(configuration))
    server.project_config = config
    server.DISTROS_DIR = str(distros)
    server.workspaces = WorkspaceRegistry(root / 'store', build_tool_executors=server._build_tool_executors,
        tool_definitions=server.BACKGROUND_TOOL_DEFS, project_config=config,
        distros_dir=distros, data_inputs_root=inputs, schema_inputs_root=schemas)
    ctx = server.workspaces.get('team')
    instruction = distros / 'team' / 'project_instructions_researcher.md'
    instruction.parent.mkdir(parents=True)
    instruction.write_text('workspace_id: team\nuser_id: researcher\n')
    lifecycle = []
    BackgroundWorker.start = lambda self: lifecycle.append('start')
    BackgroundWorker.stop = lambda self, **kwargs: lifecycle.append('stop')
    server.mcp.run = lambda **kwargs: None
    sys.argv = ['server', '--transport', 'stdio']
    server.main()
    assert lifecycle == ['start', 'stop']
    with TestClient(server.mcp.sse_app()) as client:
        joined = client.get('/join/team?user_id=researcher')
        assert joined.status_code == 200 and 'workspace_id: team' in joined.text
        token = make_upload_token(secret=server.UPLOAD_TOKEN_SECRET, workspace_id='team', user_id='researcher')
        raw = b'group,value\na,1\n'
        uploaded = client.post('/upload?t=' + token, files={'file': ('table.csv', raw, 'text/csv')})
        assert uploaded.status_code == 200 and uploaded.json()['workspace_id'] == 'team', uploaded.text
        assert (ctx.data_dir / 'table.csv').read_bytes() == raw
        token = make_download_token(secret=server.UPLOAD_TOKEN_SECRET, workspace_id='team', user_id='researcher', filename='table.csv')
        downloaded = client.get('/download?t=' + token)
        assert downloaded.status_code == 200 and downloaded.content == raw, downloaded.text
    assert not any(name == 'opal.optimization' or name.startswith('opal.optimization.') for name in sys.modules)
print('Core startup, real registry and scoped companion routes passed without optimization.')
"""


def test_core_server_routes_work_without_optimization():
    """Start the production entry point and serve scoped workspace bytes while optimization imports fail."""
    environment = dict(os.environ, PYTHONPATH=str(ROOT / 'src'))

    result = subprocess.run([sys.executable, '-c', _SERVER_CHECK], cwd=ROOT,
                            env=environment, text=True, capture_output=True, timeout=90)

    assert result.returncode == 0 and 'routes passed without optimization' in result.stdout, result.stdout + result.stderr
