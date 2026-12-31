"""Serve the minimal same-origin handoff from an invitation fragment to a browser session."""

import re

from starlette.responses import HTMLResponse, Response

TOKEN = re.compile(r"[A-Za-z0-9_-]{43}")

_PAGE = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Open Mycelium</title>
<main><p id="status" role="status">Opening the study…</p></main>
<script src="/open.js" defer></script></html>"""

_SCRIPT = """
(async () => {
    const token = new URLSearchParams(location.hash.slice(1)).get("invite");
    history.replaceState(null, "", location.pathname + location.search);
    const status = document.getElementById("status");
    if (!token) {
        try {
            const session = await fetch("/api/mycelium/v1/session", {credentials: "same-origin"});
            if (session.ok) {
                location.replace("/");
                return;
            }
        } catch {}
        status.textContent = "Open this study using your private invitation link.";
        return;
    }
    try {
        const response = await fetch("/api/mycelium/v1/session/invitation", {
            method: "POST",
            credentials: "same-origin",
            headers: {"Content-Type": "application/json"},
            body: JSON.stringify({token}),
        });
        if (response.ok) {
            const receipt = await response.json();
            location.replace(receipt.location);
            return;
        }
    } catch {}
    status.textContent = "This invitation could not open the study. Use a current private invitation link.";
})();
"""


async def invitation_page(_request):
    return HTMLResponse(_PAGE, headers={
        "Content-Security-Policy": "default-src 'none'; script-src 'self'; connect-src 'self'; base-uri 'none'; frame-ancestors 'none'",
        "Referrer-Policy": "no-referrer",
    })


async def invitation_script(_request):
    return Response(_SCRIPT, media_type="text/javascript", headers={"Referrer-Policy": "no-referrer"})
