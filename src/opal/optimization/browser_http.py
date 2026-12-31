"""Serve the single-team JSON API and independently enabled browser applications.

Local evaluation binds every operation to a server-issued session and current
workspace membership. Domain adapters own projections, command persistence and
artifact authorization. Start with create_browser_app for ASGI integration.
"""
import json
import re
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlsplit

from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, PlainTextResponse, RedirectResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from opal.optimization.browser_http_auth import Principal, SESSION_LIFETIME
from opal.optimization.browser_http_invite import TOKEN, invitation_page, invitation_script

PREFIX = "/api/mycelium/v1"
COOKIE = "mycelium_local_session"
DEMO_COOKIE = "mycelium_science_guest_session"
PUBLIC_DEMO_COOKIE = "__Host-mycelium_science_guest_session"
MAX_BODY = 64 * 1024
EXPECTED_VIEWER = "X-Mycelium-Expected-Viewer"
_HOST_LABEL = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?")
QUESTION_FIELDS = {'trigger', 'mirror', 'question', 'request_id', 'deadline'}
WRITE_OPERATIONS = {'command', 'member_message', 'close_member_conversation', 'peer_question',
                    'peer_question_prepare', 'peer_followup'}
PEER_ERRORS = {
    'changed_question_preparation': (409, 'changed_question_preparation'),
    'question_identity_conflict': (409, 'question_identity_conflict'),
    'invalid_question_deadline': (422, 'invalid_question_deadline'),
    'invalid_exchange_approval': (403, 'question_clearance_required'),
    'exchange_reviewer_unavailable': (403, 'question_clearance_required'),
    'peer_authority_unavailable': (403, 'source_unavailable'),
    'source_unavailable': (403, 'source_unavailable'),
    'question_input_restricted': (403, 'question_input_restricted'),
    'question_unavailable': (404, 'question_unavailable'),
}

LOGIN = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Mycelium sign-in</title>
<style>
body {margin:0;background:#f7f8f2;color:#1b2b22;font:100%/1.5 system-ui,sans-serif}
main {max-width:29rem;margin:10vh auto;padding:1.5rem}
input,button {box-sizing:border-box;min-height:44px;border-radius:.4rem;font:inherit}
input {display:block;width:100%;margin:.35rem 0 1rem;padding:.55rem;border:1px solid #60736a}
button {padding:.5rem 1.2rem;border:1px solid #1b533d;background:#1b533d;color:white}
</style>
<main><h1>Sign in to Mycelium</h1><form action="/api/mycelium/v1/session/exchange" method="post">
<label>Operator-issued grant <input name="grant" type="password" required autocomplete="off"
autocapitalize="off" spellcheck="false"></label>
<button>Sign in</button></form></main></html>"""


def browser_authority(origin: str, *, allow_https=False):
    """Accept loopback or one explicitly enabled, canonical HTTPS origin."""
    authority = urlsplit(origin)
    port = authority.port
    if authority.scheme == "http" and port and origin == f"http://127.0.0.1:{port}":
        return authority
    if allow_https and authority.scheme == "https":
        host = authority.hostname or ""
        labels = host.split(".")
        if len(host) <= 253 and all(_HOST_LABEL.fullmatch(label) for label in labels):
            endpoint = f"{host}:{port}" if port and port != 443 else host
            if origin == f"https://{endpoint}":
                return authority
    raise ValueError("Use http://127.0.0.1:<port> or an explicitly enabled canonical HTTPS origin.")


class BrowserAdapters:
    """Load shared service modules only for the operation being requested."""
    def __init__(self, *, conversation_review=True):
        self.conversation_review = conversation_review

    def reader(self, ctx, viewer):
        from opal.optimization.browser_reader import BrowserReader
        return BrowserReader(ctx, viewer)

    def command(self, ctx, viewer, body):
        from opal.optimization.browser_commands import apply_browser_command
        if isinstance(body.get("action"), str) and body["action"].startswith("science."):
            from opal.optimization.science_workspace import apply_action
            return apply_action(ctx, viewer, body)
        if body.get("action") == "delivery.present":
            from opal.optimization.impact_presentation import apply_action
            return apply_action(ctx, viewer, body)
        if isinstance(body.get("action"), str) and body["action"].startswith("economics."):
            from opal.optimization.impact_economics import apply_action
            return apply_action(ctx, viewer, body)
        return apply_browser_command(ctx, viewer, body)

    def member_message(self, ctx, viewer, body):
        if set(body) != {'content', 'event_id'}:
            return 422, {'error': {'code': 'invalid_input'}}
        result = ctx.session_mgr.record_member_message(viewer, body['content'], body['event_id'],
                                                       conversation_id='member-conversation')
        if self.conversation_review:
            ctx.session_mgr.enable_automatic_review()
        return 200, result

    def close_member_conversation(self, ctx, viewer, body):
        from opal.optimization.session_decisions import member_authority
        if body:
            return 422, {'error': {'code': 'invalid_input'}}
        if not member_authority(ctx.store.current_browser_config(), viewer, ctx.workspace_id):
            raise KeyError('not_found')
        if not self.conversation_review:
            return 409, {'error': {'code': 'live_review_disabled'}}
        return 200, {'closed': ctx.session_mgr.end_session(viewer, conversation_id='member-conversation')}

    def artifact(self, ctx, viewer, record_id, artifact_id):
        from opal.knowledge.browser_artifacts import browser_artifact
        return browser_artifact(ctx, viewer, record_id, artifact_id)

    def inputs(self, ctx, viewer, cursor):
        from opal.optimization.browser_queue import browser_inputs
        return browser_inputs(ctx, viewer, cursor=cursor)

    def peer_followup(self, ctx, viewer, body):
        from opal.distributed.federation_followup import decide_followup
        if set(body) in ({'rule_id', 'method_id', 'claim_id', 'answer_id'},
                         {'rule_id', 'method_id', 'prior_decision'}):
            return 200, decide_followup(ctx, viewer, **body)
        return 422, {'error': {'code': 'invalid_input'}}

    def peer_question(self, ctx, viewer, body):
        from opal.distributed.federation_requester import begin_question, refresh_question
        if set(body) == {'request_id'}:
            return _peer_result(lambda: refresh_question(ctx, viewer, body['request_id']))
        if set(body) in (QUESTION_FIELDS, QUESTION_FIELDS | {'preparation'}):
            return _peer_result(lambda: begin_question(ctx, viewer, **body))
        return 422, {'error': {'code': 'invalid_input'}}

    def peer_question_prepare(self, ctx, viewer, body):
        from opal.distributed.federation_requester import question_for_review
        from opal.distributed.relay_protocol import canonical, digest

        if set(body) != QUESTION_FIELDS:
            return 422, {'error': {'code': 'invalid_input'}}

        def prepare():
            proof = question_for_review(ctx, viewer, **body)
            subject, content = proof['subject'], proof['content']
            return dict(subject=subject, content=content, preparation=digest(canonical([subject, content])))

        return _peer_result(prepare)


def _peer_result(action):
    try:
        return 200, action()
    except FileNotFoundError:
        return 403, {'error': {'code': 'question_clearance_required'}}
    except ValueError as error:
        status, code = PEER_ERRORS.get(str(error), (422, 'invalid_input'))
        return status, {'error': {'code': code}}


def _member_read(name, request, services, ctx, viewer):
    from opal.optimization.session_decisions import member_authority
    if (not getattr(ctx, 'session_mgr', None)
            or not member_authority(ctx.store.current_browser_config(), viewer, ctx.workspace_id)):
        return _read(name, request, services, ctx, viewer)
    return ctx.session_mgr.read_member_projection(viewer, name, request.path_params.get('id'),
        lambda: _read(name, request, services, ctx, viewer), conversation_id='member-conversation')


def _error(code, status):
    return JSONResponse({"error": {"code": code, "message": code.replace("_", " "), "current": None}},
                        status_code=status)


async def _bounded_body(request):
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > MAX_BODY:
            raise ValueError("body limit")
        body.extend(chunk)
    return bytes(body)


def _read(name, request, services, ctx, viewer):
    cursor = request.query_params.get("cursor")
    args = request.path_params
    if name == "main-view":
        from opal.optimization.impact_projection import main_view
        return JSONResponse(main_view(ctx, viewer, decision_id=request.query_params.get("decision_id"),
                                      record_id=request.query_params.get("record_id")))
    if name == "scenario":
        if getattr(ctx.project_config, "raw", {}).get("science_demo") is True:
            from opal.optimization.science_workspace import scenario_for
            return JSONResponse(scenario_for(ctx, viewer))
        return JSONResponse({"enabled": False})
    if name == "inputs":
        return JSONResponse(services.inputs(ctx, viewer, cursor))
    if name == "artifact":
        data, media, _ = services.artifact(ctx, viewer, args["id"], args["artifact_id"])
        passive = media in {"image/png", "image/jpeg", "image/webp"}
        return Response(data, media_type=media if passive else "application/octet-stream",
                        headers={"Content-Disposition": "inline" if passive else "attachment",
                                 "Content-Security-Policy": "sandbox; default-src 'none'"})
    if name == "session_history":
        from opal.distributed.federation_readers import member_session_history
        return JSONResponse(member_session_history(ctx, viewer, args["id"]))
    if name == "followup_state":
        from opal.distributed.federation_followup import followup_state
        return JSONResponse(followup_state(ctx, viewer))
    if name == "record_origins":
        from opal.distributed.federation_origin import visible_origins
        return JSONResponse({"origins": visible_origins(ctx, viewer, args["id"])})
    reader = services.reader(ctx, viewer)
    if name == "chat_context":
        return JSONResponse(reader.chat_context(request.query_params.get("q", "")))
    if name == "feed":
        return JSONResponse(reader.feed(request.query_params.get("view", "following"), cursor=cursor))
    if name == "overview":
        return JSONResponse(reader.overview(cursor=cursor))
    if name == "search":
        return JSONResponse(reader.search(request.query_params.get("q", ""), cursor=cursor))
    if name in {"topic", "record"} and cursor is not None:
        return JSONResponse(getattr(reader, name)(args["id"], cursor=cursor))
    return JSONResponse(getattr(reader, name)(args["id"]))


def create_browser_app(sessions, catalog, *, map_dist: Path | None = None,
                       services=None, allow_https=False,
                       local_guests: tuple[Principal, ...] = (), guest_invites=False):
    """Construct the browser app for loopback or the explicitly configured HTTPS origin."""
    services = services or BrowserAdapters()
    authority = browser_authority(sessions.origin, allow_https=allow_https)
    secure = authority.scheme == "https"
    guests = {principal.viewer: principal for principal in local_guests}
    if guests and (map_dist is None or len(guests) != len(local_guests) or secure != guest_invites):
        raise ValueError("Demo guests require a loopback Map app or explicit HTTPS invitation mode.")
    if guest_invites and not guests:
        raise ValueError("HTTPS invitations require explicitly scoped demo guests and one Map app.")
    if guest_invites and len({principal.workspaces for principal in local_guests}) != 1:
        raise ValueError("HTTPS demo guests must share an identical workspace scope.")
    cookie_name, cookie_path = COOKIE, PREFIX
    if guest_invites:
        cookie_name, cookie_path = PUBLIC_DEMO_COOKIE, "/"
    elif guests:
        cookie_name = DEMO_COOKIE

    def authenticate(request):
        principal = sessions.principal(request.cookies.get(cookie_name, ""), invited=guest_invites)
        if guests and principal is not None and guests.get(principal.viewer) != principal:
            return None
        return principal

    def set_session_cookie(response, token, lifetime=SESSION_LIFETIME):
        response.set_cookie(cookie_name, token, secure=secure, httponly=True, samesite="strict",
                            path=cookie_path, max_age=lifetime)

    def guest_request(request):
        return request.method == "GET" and request.headers.get("Sec-Fetch-Site", "none") in {"none", "same-origin"}

    async def choose_guest(request):
        if not guest_request(request):
            return _error("origin_rejected", 403)
        current = authenticate(request)
        if guest_invites and current is None:
            return _error("unauthenticated", 401)
        viewers = request.query_params.getlist("demo_viewer")
        if len(viewers) != 1 or viewers[0] not in guests:
            return _error("not_found", 404)
        principal = guests[viewers[0]]
        if not any(catalog.member(ws, principal.viewer) for ws in principal.workspaces):
            return _error("not_found", 404)
        query = urlencode([(key, value) for key, value in request.query_params.multi_items() if key != "demo_viewer"])
        response = RedirectResponse("/map/" + ("?" + query if query else ""))
        if current == principal:
            return response
        previous = request.cookies.get(cookie_name, "")
        if guest_invites:
            replacement = sessions.switch_guest(previous, principal)
            if replacement is None:
                return _error("unauthenticated", 401)
            set_session_cookie(response, *replacement)
        else:
            set_session_cookie(response, sessions.open_local_guest(principal, previous))
        return response

    async def redeem_invitation(request):
        if request.headers.get("content-type", "").split(";")[0] != "application/json":
            return _error("invalid_invitation", 401)
        try:
            body = json.loads(await _bounded_body(request))
        except (ValueError, RecursionError):
            return _error("invalid_invitation", 401)
        token = body.get("token") if isinstance(body, dict) and set(body) == {"token"} else None
        if not isinstance(token, str) or TOKEN.fullmatch(token) is None:
            return _error("invalid_invitation", 401)
        credentials = sessions.exchange_invitation(token, request.cookies.get(cookie_name, ""))
        if credentials is None:
            return _error("invalid_invitation", 401)
        principal = sessions.principal(credentials[0], invited=True)
        if (principal is None or guests.get(principal.viewer) != principal
                or not catalog.member(principal.workspace, principal.viewer)):
            sessions.revoke(credentials[0])
            return _error("invalid_invitation", 401)
        query = urlencode({"workspace": principal.workspace, "mode": "map"})
        response = JSONResponse({"location": "/map/?" + query})
        set_session_cookie(response, *credentials)
        return response

    async def demo_home(request):
        query = request.url.query
        return RedirectResponse("/map/" + ("?" + query if query else ""))

    def viewer_changed(request, principal):
        expected = request.headers.getlist(EXPECTED_VIEWER)
        return bool(expected and (principal is None or expected != [principal.viewer]))

    async def login(request):
        if guest_invites:
            return RedirectResponse("/open")
        if guests:
            return RedirectResponse("/map/")
        return HTMLResponse(LOGIN)

    async def exchange(request):
        body = await _bounded_body(request)
        grants = parse_qs(body.decode(), max_num_fields=1).get("grant", [])
        if len(grants) != 1:
            return _error("invalid_grant", 401)
        session = sessions.exchange(grants[0], request.cookies.get(cookie_name, ""))
        if session is None:
            return _error("invalid_grant", 401)
        principal = sessions.principal(session)
        if principal is None or not any(catalog.member(ws, principal.viewer) for ws in principal.workspaces):
            sessions.revoke(session)
            return _error("invalid_grant", 401)
        destination = "/map/" if map_dist else PREFIX + "/session"
        response = RedirectResponse(destination, status_code=303)
        set_session_cookie(response, session)
        return response

    async def logout(request):
        if viewer_changed(request, authenticate(request)):
            return _error("identity_changed", 401)
        sessions.revoke(request.cookies.get(cookie_name, ""))
        response = Response(status_code=204)
        response.delete_cookie(cookie_name, path=cookie_path, secure=secure, httponly=True, samesite="strict")
        return response

    async def session(request):
        principal = authenticate(request)
        if viewer_changed(request, principal):
            return _error("identity_changed", 401)
        new_guest = principal is None and bool(guests) and not guest_invites and guest_request(request)
        if new_guest:
            principal = local_guests[0]
        if principal is None:
            return _error("unauthenticated", 401)
        allowed = [ws for ws in principal.workspaces if catalog.member(ws, principal.viewer)]
        if not allowed:
            return _error("unauthenticated", 401)
        document = {"viewer": {"id": principal.viewer, "name": principal.viewer},
                    "workspaces": [{"id": ws, "name": ws} for ws in allowed],
                    "applications": ["map"] if map_dist else []}
        if guests:
            document["demo"] = True
        response = JSONResponse(document)
        if new_guest:
            set_session_cookie(response, sessions.open_local_guest(principal))
        return response

    def endpoint(name):
        async def handle(request: Request):
            principal = authenticate(request)
            if principal is None:
                return _error("unauthenticated", 401)
            if viewer_changed(request, principal):
                return _error("identity_changed", 401)
            workspace = request.path_params["workspace"]
            if workspace not in principal.workspaces or not catalog.member(workspace, principal.viewer):
                return _error("not_found", 404)
            # The raw header IDs must compare exactly in every client and never carry control bytes.
            if any(not identity or any(not 33 <= ord(char) <= 126 for char in identity)
                   for identity in (principal.viewer, workspace)):
                return _error("identity_binding_unavailable", 503)
            ctx = await run_in_threadpool(catalog.context, workspace)
            if name in WRITE_OPERATIONS:
                if request.headers.get("content-type", "").split(";")[0] != "application/json":
                    return _error("invalid_input", 422)
                data = json.loads(await _bounded_body(request))
                if not isinstance(data, dict) or set(data) & {"workspace_id", "user_id", "viewer", "actor", "requested_by"}:
                    return _error("invalid_input", 422)
                action = getattr(services, name)
                status, ack = await run_in_threadpool(action, ctx, principal.viewer, data)
                response = JSONResponse(ack, status_code=status)
            else:
                response = await run_in_threadpool(_member_read, name, request, services, ctx, principal.viewer)
            response.headers["X-Mycelium-Viewer"] = principal.viewer
            response.headers["X-Mycelium-Workspace"] = workspace
            return response
        return handle

    routes = [Route("/local-login", login), Route(PREFIX + "/session", session),
              Route(PREFIX + "/session/logout", logout, methods=["POST"])]
    if guests:
        routes += [Route("/", demo_home), Route(PREFIX + "/session/demo", choose_guest)]
    else:
        routes.append(Route(PREFIX + "/session/exchange", exchange, methods=["POST"]))
    if guest_invites:
        routes += [Route("/open", invitation_page), Route("/open.js", invitation_script),
                   Route(PREFIX + "/session/invitation", redeem_invitation, methods=["POST"])]
    base = PREFIX + "/workspaces/{workspace}/"
    for path, operation in [("chat/context", "chat_context"), ("main-view", "main-view"), ("overview", "overview"), ("feed", "feed"), ("scenario", "scenario"), ("search", "search"), ("topics/{id}", "topic"),
                            ("records/{id}", "record"), ("tasks/{id}", "task"), ("inputs", "inputs"),
                            ("sessions/{id}", "session_history"),
                            ("records/{id}/origins", "record_origins"),
                            ("peer/questions", "peer_question"), ("peer/questions/prepare", "peer_question_prepare"),
                            ("peer/followup", "peer_followup"),
                            ("peer/followup", "followup_state"),
                            ("records/{id}/artifacts/{artifact_id}", "artifact"), ("commands", "command"),
                            ("conversation/turns", "member_message"), ("conversation/close", "close_member_conversation")]:
        routes.append(Route(base + path, endpoint(operation), methods=["POST" if operation in WRITE_OPERATIONS else "GET"]))
    for path, directory in [("/map", map_dist)]:
        if directory is not None:
            routes.append(Mount(path, app=StaticFiles(directory=directory, html=True)))

    async def routing_error(request, exc):
        if request.url.path == PREFIX or request.url.path.startswith(PREFIX + "/"):
            code = {404: "not_found", 405: "method_not_allowed"}.get(exc.status_code, "request_failed")
            response = _error(code, exc.status_code)
            response.headers.update(exc.headers or {})
            return response
        return PlainTextResponse(str(exc.detail), status_code=exc.status_code, headers=exc.headers)

    app = Starlette(routes=routes, exception_handlers={HTTPException: routing_error})

    async def dispatch(request, call_next):
        if secure:
            # The verified external origin controls redirects. Proxy headers are ignored.
            request.scope["scheme"] = "https"
        path = request.url.path
        navigation = path in {"/", "/map", "/map/"}
        if guest_invites and (navigation or path.startswith("/map/")):
            principal = authenticate(request)
            allowed = principal and any(catalog.member(ws, principal.viewer) for ws in principal.workspaces)
            if not allowed:
                if navigation and request.method in {"GET", "HEAD"}:
                    return RedirectResponse("/open")
                return _error("unauthenticated", 401)
        if guests and navigation and request.method == "GET" and "demo_viewer" in request.query_params:
            return RedirectResponse(PREFIX + "/session/demo?" + request.url.query)
        return await call_next(request)

    async def boundary(request, call_next):
        origins = request.headers.getlist("origin")
        origin_required = request.method not in {"GET", "HEAD"}
        if request.headers.getlist("host") != [authority.netloc]:
            response = _error("unrecognized_host", 400)
        elif (origin_required or ((secure or guests) and origins)) and origins != [sessions.origin]:
            response = _error("origin_rejected", 403)
        else:
            try:
                response = await dispatch(request, call_next)
            except (KeyError, FileNotFoundError):
                response = _error("not_found", 404)
            except PermissionError:
                response = _error("forbidden", 403)
            except (ValueError, RecursionError):
                response = _error("invalid_input", 422)
            except Exception:
                response = _error("service_unavailable", 503)
        response.headers["Cache-Control"] = "private, no-store"
        response.headers["Vary"] = "Cookie"
        response.headers["X-Content-Type-Options"] = "nosniff"
        # Native same-origin form POSTs need an origin; suppress cross-origin referrers.
        response.headers.setdefault("Referrer-Policy", "same-origin")
        response.headers["X-Frame-Options"] = "DENY"
        return response
    app.add_middleware(BaseHTTPMiddleware, dispatch=boundary)
    return app
