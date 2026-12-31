"""Check local grant exchange, workspace selection and logout using Chromium's native form submission.

Run with the project interpreter and resolve Playwright through NODE_PATH.
Uses a synthetic two-workspace catalog and disposable browser state.
"""
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace

import uvicorn

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "src"))

from opal.optimization.browser_http import BrowserAdapters, create_browser_app
from opal.optimization.browser_http_auth import LocalSessions, Principal


class Fixtures(BrowserAdapters):
    def reader(self, ctx, viewer):
        assert viewer == "researcher"
        return SimpleNamespace(record=lambda key: {"id": key, "tenant": ctx})


NODE = """
const {chromium} = require('playwright');
const assert = require('node:assert/strict');
(async () => {
  const {grant, origin} = JSON.parse(require('fs').readFileSync(0, 'utf8'));
  const browser = await chromium.launch({channel: 'chrome', chromiumSandbox: true});
  try {
    const page = await browser.newPage();
    const api = '/api/mycelium/v1';
    await page.goto(origin + '/local-login');
    await page.getByLabel('Operator-issued grant').fill(grant);
    const posted = page.waitForResponse(r => r.url().endsWith('/session/exchange'));
    await page.getByRole('button', {name:'Sign in'}).click();
    const response = await posted;
    assert.equal((await response.request().allHeaders()).origin, origin);
    assert.equal(response.status(), 303);
    const session = await page.evaluate(async path => (await fetch(path)).json(), api+'/session');
    assert.deepEqual(session.workspaces.map(w=>w.id), ['east','west']);
    for (const {id} of session.workspaces) {
      const r = await page.goto(origin+api+'/workspaces/'+id+'/records/same-id');
      assert.deepEqual(await r.json(), {id:'same-id', tenant:id});
    }
    const logout = await page.evaluate(async path => (await fetch(path, {method:'POST'})).status, api+'/session/logout');
    assert.equal(logout, 204);
    assert.equal((await page.goto(origin+api+'/session')).status(), 401);
    console.log('Chromium '+browser.version()+': native form exact Origin, 303; east/west colliding record reads, 200; logout, 204; old session, 401.');
  } finally {
    await browser.close();
  }
})().catch(e => {console.error(e.message); process.exitCode=1});
"""


def main():
    with tempfile.TemporaryDirectory() as private, socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        origin = f"http://127.0.0.1:{listener.getsockname()[1]}"
        db = LocalSessions(Path(private) / "auth", origin)
        catalog = SimpleNamespace(member=lambda ws, viewer: ws in {"east", "west"} and viewer == "researcher",
                                  context=lambda ws: ws)
        app = create_browser_app(db, catalog, services=Fixtures())
        server = uvicorn.Server(uvicorn.Config(app, log_level="error", access_log=False, proxy_headers=False))
        worker = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        worker.start()
        try:
            deadline = time.monotonic() + 5
            while not server.started:
                if time.monotonic() >= deadline:
                    raise RuntimeError("Local fixture failed to start")
                time.sleep(0.01)
            grant = db.issue(Principal("researcher", "east", ("west",)))
            subprocess.run(["node", "-e", NODE], input=json.dumps({"origin": origin, "grant": grant}),
                           text=True, check=True, timeout=45)
        finally:
            server.should_exit = True
            worker.join(5)


if __name__ == "__main__":
    main()
