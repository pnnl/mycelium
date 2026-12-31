"""
core_utils — single entry point for all LLM calls.

All LLM access goes through llm_call() and agent_loop().
Provider: Anthropic Claude, through AWS Bedrock (the default) or, with
OPAL_LLM_PROVIDER=anthropic, through the Anthropic API with ANTHROPIC_API_KEY.
A workspace may name its own provider and credential (ADR-022); calls made
inside workspace_llm_scope() use it instead of the server's shared credential.
"""

import os
import json
import inspect
import logging
import re
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator

from anthropic import Anthropic, AnthropicBedrock, AuthenticationError, PermissionDeniedError

from opal import llm_credentials

_refusal_log = logging.getLogger(__name__)

from opal.knowledge.knowledge_store import revised_text

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

_BEDROCK_REGION = os.getenv("OPAL_BEDROCK_REGION", "us-east-1")
_BEDROCK_PROFILE = os.getenv("AWS_PROFILE")
_BEDROCK_MODEL = os.getenv("OPAL_BEDROCK_MODEL", "us.anthropic.claude-opus-5-5")
_PROVIDERS = ("bedrock", "anthropic")

# --- Counters ---
api_call_counter = 0
input_token_counter = 0
output_token_counter = 0
reasoning_token_counter: int | None = None
_COUNTER_LOCK = threading.Lock()

# --- Prompt logging ---
_LOG_DIR = None
_RUN_ID = None
_CALL_INDEX = 0
_PROMPT_LOG_LOCK = threading.Lock()


def init_prompt_logging(base_dir: str = "logs/prompts"):
    """Initialize prompt logging for this run."""
    global _LOG_DIR, _RUN_ID, _CALL_INDEX
    _RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")
    _LOG_DIR = Path(base_dir) / _RUN_ID
    _LOG_DIR.mkdir(parents=True, exist_ok=True)
    _CALL_INDEX = 0
    print(f"Prompt logging enabled: {_LOG_DIR}")


def _log_prompt(tag: str, sys_prompt: str, usr_prompt: str, response: str, error: str = None):
    """Log prompts and response to files."""
    global _CALL_INDEX
    if _LOG_DIR is None:
        return
    with _PROMPT_LOG_LOCK:
        _CALL_INDEX += 1
        prefix = f"{_CALL_INDEX:03d}_{tag}"

        (_LOG_DIR / f"{prefix}_sys.txt").write_text(sys_prompt or "(empty)")
        (_LOG_DIR / f"{prefix}_usr.txt").write_text(usr_prompt or "(empty)")

        if error:
            (_LOG_DIR / f"{prefix}_err.txt").write_text(error)
        else:
            (_LOG_DIR / f"{prefix}_ret.txt").write_text(response or "(empty)")


def _get_caller_name() -> str:
    """Get the name of the function that called llm_call."""
    for frame_info in inspect.stack():
        name = frame_info.function
        if name not in ('llm_call', 'agent_loop', '_log_prompt', '_get_caller_name'):
            return name
    return "unknown"


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------

_root_auth_cached: dict | None = None


def _root_auth_settings() -> dict:
    """Read the auth block of the root project.yaml once per process."""
    global _root_auth_cached
    if _root_auth_cached is not None:
        return _root_auth_cached

    import yaml
    # Walk up from this file to find project.yaml at the repo root.
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "project.yaml"
        if candidate.exists():
            with open(candidate) as f:
                cfg = yaml.safe_load(f) or {}
            _root_auth_cached = cfg.get("auth", {}) or {}
            return _root_auth_cached
    _root_auth_cached = {}
    return _root_auth_cached


def _require_bearer_token() -> bool:
    """auth.require_bearer_token: the shared Bedrock credential must be a bearer token."""
    return bool(_root_auth_settings().get("require_bearer_token", False))


def _require_workspace_credential() -> bool:
    """auth.require_workspace_credential: no call may use the server's shared credential."""
    return _root_auth_settings().get("require_workspace_credential", False) is True


def _current_workspace_llm() -> llm_credentials.WorkspaceLLM | None:
    scope = llm_credentials.current_scope()
    return scope.llm if scope is not None else None


def _in_server_work() -> bool:
    scope = llm_credentials.current_scope()
    return scope is not None and scope.server_work


def _missing_workspace_credential_message() -> str:
    scope = llm_credentials.current_scope()
    if scope is None or scope.workspace_id is None:
        where = "This LLM call was made outside any workspace"
    else:
        where = f"Workspace {scope.workspace_id!r} names no llm credential in its project.yaml"
    return (
        f"{where}; the server requires a workspace credential "
        "(auth.require_workspace_credential is true in the root project.yaml), "
        "so the server's shared credential may not be used."
    )


def _llm_provider() -> str:
    """The provider named by OPAL_LLM_PROVIDER, read per call; bedrock when unset."""
    provider = os.getenv("OPAL_LLM_PROVIDER", "bedrock").strip().lower() or "bedrock"
    if provider not in _PROVIDERS:
        raise RuntimeError(f"OPAL_LLM_PROVIDER must be one of {', '.join(_PROVIDERS)}, not {provider!r}.")
    return provider


def llm_credentials_configured() -> bool:
    """Whether the configured provider has credentials set, checked without contacting it or logging in.

    Live tests and scripts use this to decide whether a real LLM call can run,
    whichever provider the owner chose. Inside a workspace that names its own
    credential, that credential was already read when the workspace call began.
    """
    if _current_workspace_llm() is not None:
        return True
    if _require_workspace_credential() and not _in_server_work():
        return False
    if _llm_provider() == "anthropic":
        return bool(os.getenv("ANTHROPIC_API_KEY"))
    if os.getenv("AWS_BEARER_TOKEN_BEDROCK"):
        return True
    return bool(_BEDROCK_PROFILE) and not _require_bearer_token()


def _workspace_client(workspace_llm: llm_credentials.WorkspaceLLM) -> Anthropic | AnthropicBedrock:
    """Build a client from a workspace's own credential; no environment credential is consulted."""
    if workspace_llm.provider == "anthropic":
        return Anthropic(api_key=workspace_llm.secret)
    return AnthropicBedrock(aws_region=workspace_llm.region or _BEDROCK_REGION, api_key=workspace_llm.secret)


def _get_client() -> Anthropic | AnthropicBedrock:
    workspace_llm = _current_workspace_llm()
    if workspace_llm is not None:
        return _workspace_client(workspace_llm)
    if _require_workspace_credential() and not _in_server_work():
        raise RuntimeError(_missing_workspace_credential_message())
    if _llm_provider() == "anthropic":
        if not os.getenv("ANTHROPIC_API_KEY"):
            raise RuntimeError("OPAL_LLM_PROVIDER is anthropic but ANTHROPIC_API_KEY is not set.")
        return Anthropic()
    has_bearer = bool(os.getenv("AWS_BEARER_TOKEN_BEDROCK"))
    if _require_bearer_token() and not has_bearer:
        raise RuntimeError(
            "auth.require_bearer_token is true in project.yaml but "
            "AWS_BEARER_TOKEN_BEDROCK is not set. "
            "Export the long-term Bedrock token, or flip the flag to disable this check."
        )
    # Prefer long-term bearer token when present (survives SSO expiry).
    if has_bearer:
        return AnthropicBedrock(aws_region=_BEDROCK_REGION)
    if not _BEDROCK_PROFILE:
        raise RuntimeError(
            "No Bedrock credentials configured. Set AWS_BEARER_TOKEN_BEDROCK, "
            "or set AWS_PROFILE to an AWS profile with Bedrock access."
        )
    return AnthropicBedrock(
        aws_region=_BEDROCK_REGION,
        aws_profile=_BEDROCK_PROFILE,
    )


_REQUEST_BUDGET: ContextVar[Any] = ContextVar("investigation_request_budget", default=None)


def _create_message(client, **request):
    """Apply the current investigation budget, then accumulate one SDK response."""
    budget = _REQUEST_BUDGET.get()
    if budget is not None:
        return budget.request(_create_unbudgeted_message, client, **request)
    return _create_unbudgeted_message(client, **request)


def _api_model_id(model: str) -> str:
    """Translate a Bedrock model id to its Anthropic API name.

    Model ids across the code and workspace configs are Bedrock ids, such as
    us.anthropic.claude-opus-5-5 or anthropic.claude-haiku-4-5-20251001-v1:0.
    The Anthropic API names the same model without the region prefix, the
    anthropic. vendor prefix and the -v1:0 version suffix. Other ids pass
    through unchanged.
    """
    match = re.fullmatch(r"(?:[a-z]+\.)?anthropic\.(.+?)(?:-v\d+:\d+)?", model)
    return match.group(1) if match else model


def _create_unbudgeted_message(client, **request):
    """Stream one admitted request and return the SDK's accumulated message."""
    if isinstance(client, Anthropic) and "model" in request:
        request = {**request, "model": _api_model_id(request["model"])}
    from opal.distributed.release_basis import observe_provider_request
    observe_provider_request(request)
    from opal.distributed.federation_readers import recheck_provider_inputs
    from opal.knowledge.planning_report import check_provider
    recheck_provider_inputs()
    check_provider()
    try:
        return _send_message(client, request)
    except (AuthenticationError, PermissionDeniedError) as error:
        raise _name_workspace_credential(error) from None


def _send_message(client, request: dict):
    stream_request = getattr(client.messages, "stream", None)
    if stream_request is None:
        return client.messages.create(**request)
    with stream_request(**request) as stream:
        stop_details = _streamed_stop_details(stream)
        message = stream.get_final_message()
        _keep_refusal_context(message, stop_details, getattr(stream, "response", None))
        return message


def _streamed_stop_details(stream):
    """Read stop_details from the stream's message_delta event.

    Older SDKs (0.96, on the live server) parse the field but leave it out of
    the accumulated message, so it is taken from the event itself. A stream
    that cannot be iterated (a test stand-in) yields None.
    """
    if not hasattr(type(stream), "__iter__"):
        return None
    stop_details = None
    for event in stream:
        if getattr(event, "type", None) == "message_delta":
            delta = getattr(event, "delta", None)
            stop_details = getattr(delta, "stop_details", None) or stop_details
    return stop_details


def _keep_refusal_context(message, stop_details, http_response) -> None:
    """Fill in stop_details and the request id the accumulated message may lack.

    Bedrock sends its request id as x-amzn-requestid, not the request-id header
    the SDK reads.
    """
    if stop_details is not None and getattr(message, "stop_details", None) is None:
        try:
            message.stop_details = stop_details
        except (AttributeError, TypeError, ValueError):
            pass
    headers = getattr(http_response, "headers", None)
    if headers is not None and not getattr(message, "_request_id", None):
        request_id = headers.get("request-id") or headers.get("x-amzn-requestid")
        try:
            message._request_id = request_id
        except (AttributeError, TypeError, ValueError):
            pass


def refusal_details(message) -> dict | None:
    """Why the provider refused `message`, as far as the response says; None if it did not refuse.

    `category` and `explanation` come from the response's stop_details and stay
    None when the provider or SDK returned none; `stop_details_returned` says
    which. Holds no prompt or response text.
    """
    if getattr(message, "stop_reason", None) != "refusal":
        return None
    stop_details = getattr(message, "stop_details", None)
    if isinstance(stop_details, dict):
        category, explanation = stop_details.get("category"), stop_details.get("explanation")
    else:
        category = getattr(stop_details, "category", None)
        explanation = getattr(stop_details, "explanation", None)
    return {
        "category": category,
        "explanation": explanation,
        "request_id": getattr(message, "_request_id", None),
        "stop_details_returned": stop_details is not None,
    }


def log_refusal(caller: str, model: str | None, details: dict) -> None:
    """One server log line per refusal: caller, model, category, request id, explanation."""
    _refusal_log.warning(
        "model_refusal caller=%s model=%s category=%s request_id=%s explanation=%s",
        caller, model or _BEDROCK_MODEL, details.get("category"), details.get("request_id"),
        details.get("explanation"),
    )


def _name_workspace_credential(error: AuthenticationError | PermissionDeniedError):
    """The provider's refusal, naming the workspace credential it refused; unchanged outside one.

    Keeps the SDK error class and response so callers that handle provider
    errors by type or status code behave exactly as before. A provider message
    that repeats the credential's value has it withheld (ADR-022), and the
    caller raises this error without chaining the provider's original.
    """
    workspace_llm = _current_workspace_llm()
    if workspace_llm is None:
        return error
    provider_message = error.message.replace(workspace_llm.secret, "[credential withheld]")
    message = (
        f"The provider refused the {workspace_llm.provider} credential {workspace_llm.credential!r} "
        f"of workspace {workspace_llm.workspace_id!r} ({error.status_code}): {provider_message}"
    )
    return type(error)(message, response=error.response, body=error.body)


# ---------------------------------------------------------------------------
# llm_call — single-shot LLM call
# ---------------------------------------------------------------------------

class LLMRefusalError(ValueError):
    """Raised when Bedrock refuses a request or returns no usable text.

    A refusal can include text. The stop reason and returned block types
    let callers distinguish a refusal from an empty generation.

    Subclasses ``ValueError`` for backward compatibility: code that
    catches ``ValueError`` (notably the broad ``except Exception``
    wrappers in ``scripts/run_sprint.py``) still catches refusals; new
    code can catch ``LLMRefusalError`` specifically to take the
    structured-diagnostic branch.
    """

    def __init__(
        self,
        *,
        stop_reason: str | None,
        block_types: list[str],
        detail: str = "LLM returned no text block",
        refusal: dict | None = None,
    ):
        self.stop_reason = stop_reason
        self.block_types = block_types
        self.refusal = refusal
        why = ""
        if refusal is not None:
            why = f"; category: {refusal.get('category')}; request id: {refusal.get('request_id')}"
        super().__init__(
            f"{detail}. Stop reason: {stop_reason}; block types: {block_types}{why}"
        )


class LLMOutputTruncatedError(ValueError):
    """Raised before partial model output can be parsed or acted upon."""

    def __init__(self, *, block_types: list[str]):
        self.stop_reason = "max_tokens"
        self.block_types = block_types
        super().__init__(
            "LLM output reached max_output_tokens before completion. "
            f"Stop reason: max_tokens; block types: {block_types}"
        )


MAX_MODEL_OUTPUT_TOKENS = 128_000


def _validated_max_output_tokens(max_output_tokens: int) -> int:
    if isinstance(max_output_tokens, bool) or not isinstance(max_output_tokens, int):
        raise TypeError("max_output_tokens must be an integer")
    if max_output_tokens <= 0:
        raise ValueError("max_output_tokens must be positive")
    if max_output_tokens > MAX_MODEL_OUTPUT_TOKENS:
        raise ValueError(
            f"max_output_tokens cannot exceed {MAX_MODEL_OUTPUT_TOKENS}"
        )
    return max_output_tokens


def _raise_if_output_truncated(response) -> None:
    if response.stop_reason == "max_tokens":
        raise LLMOutputTruncatedError(
            block_types=[block.type for block in response.content],
        )


def _thinking_kwargs(reasoning_effort: str) -> dict:
    """Return Anthropic adaptive-thinking fields independent of output capacity.

    Returns {} when reasoning_effort is below "high" — the model runs without
    extended thinking. Otherwise returns adaptive thinking plus the matching
    output_config effort level.

    Opus 4.8 removed fixed thinking budgets (thinking.type="enabled"/
    budget_tokens) and sampling params (temperature/top_p/top_k): all 400. The
    model self-regulates thinking depth via thinking.type="adaptive" and
    output_config.effort.
    """
    if reasoning_effort not in ("high", "xhigh"):
        return {}
    return {
        "thinking":       {"type": "adaptive"},
        "output_config":  {"effort": reasoning_effort},
    }


def _usage_path_value(usage, path: tuple[str, ...]) -> int | None:
    current = usage
    for key in path:
        if current is None:
            return None
        if isinstance(current, dict):
            current = current.get(key)
        else:
            current = getattr(current, key, None)
    if isinstance(current, bool):
        return None
    if isinstance(current, int):
        return current
    return None


def _usage_token_count(usage, field_name: str) -> int:
    return _usage_path_value(usage, (field_name,)) or 0


def _reasoning_tokens_from_usage(usage) -> int | None:
    paths = [
        ("reasoning_tokens",),
        ("thinking_tokens",),
        ("output_token_details", "reasoning_tokens"),
        ("output_token_details", "thinking_tokens"),
        ("completion_tokens_details", "reasoning_tokens"),
        ("completion_tokens_details", "thinking_tokens"),
    ]
    for path in paths:
        value = _usage_path_value(usage, path)
        if value is not None:
            return value
    return None


def _record_token_usage(usage) -> None:
    """Accumulate API usage, leaving reasoning tokens unavailable when absent."""
    global input_token_counter, output_token_counter, reasoning_token_counter
    with _COUNTER_LOCK:
        input_token_counter += _usage_token_count(usage, "input_tokens")
        output_token_counter += _usage_token_count(usage, "output_tokens")

        reasoning_tokens = _reasoning_tokens_from_usage(usage)
        if reasoning_tokens is None:
            return
        if reasoning_token_counter is None:
            reasoning_token_counter = 0
        reasoning_token_counter += reasoning_tokens


def _increment_api_call_counter() -> None:
    """Increment the process counter safely across concurrent request workers."""
    global api_call_counter
    with _COUNTER_LOCK:
        api_call_counter += 1


# ---------------------------------------------------------------------------
# Usage ledger — process-global, append-only record of every Bedrock call.
#
# This is sprint accounting for OPAL's own server-side LLM spend: greeter,
# background investigator, intent review, schema inference, pollination, and
# the evals/simulator/grader paths. It is process-global, NOT per-workspace — the
# four messages.create sites carry no workspace_id, and a single campaign
# server runs one workspace, so attribution beyond the process is out of scope
# (see GitLab #84). It also cannot see the researchers' Claude Chat tokens,
# which are billed outside this process. scripts/usage_report.py reads it.
# ---------------------------------------------------------------------------

_USAGE_LEDGER_LOCK = threading.Lock()
_usage_ledger_path_cache: Path | None = None
_LLM_USAGE_CONTEXT: ContextVar[dict[str, str]] = ContextVar(
    "llm_usage_context",
    default={},
)


_USAGE_COLLECTOR: ContextVar[list | None] = ContextVar('llm_usage_collector', default=None)


@contextmanager
def collect_llm_usage():
    """Collect exact call usage within this context without mixing concurrent tasks."""
    records = []
    token = _USAGE_COLLECTOR.set(records)
    try:
        yield records
    finally:
        _USAGE_COLLECTOR.reset(token)


@contextmanager
def llm_usage_context(**fields: str | None) -> Iterator[None]:
    """Attach request-scoped attribution fields to usage-ledger records."""
    parent = _LLM_USAGE_CONTEXT.get()
    merged = {**parent, **{key: value for key, value in fields.items() if value}}
    token = _LLM_USAGE_CONTEXT.set(merged)
    try:
        yield
    finally:
        _LLM_USAGE_CONTEXT.reset(token)


@contextmanager
def workspace_llm_scope(workspace_id: str | None, project_config: Any) -> Iterator[None]:
    """Bill this context's LLM calls to the workspace's own credential, and record them under it.

    Every entry point that runs LLM work for a workspace enters this scope,
    including each new thread, because a context variable does not follow work
    into a thread started without it. A workspace that declares no credential
    uses the server's shared one. Raises WorkspaceCredentialError before any
    call when the declared credential cannot be used.
    """
    declaration = getattr(project_config, "llm", None)
    workspace_llm = llm_credentials.resolve_workspace_llm(workspace_id, declaration)
    scope = llm_credentials.LLMScope(workspace_id=workspace_id, llm=workspace_llm)
    credential = workspace_llm.credential if workspace_llm is not None else "server"
    with llm_credentials.bind(scope), llm_usage_context(workspace_id=workspace_id, credential=credential):
        yield


@contextmanager
def server_llm_scope(workspace_id: str | None = None) -> Iterator[None]:
    """Bill this context's LLM calls to the server's shared credential as development or setup work.

    Simulated sessions, acceptance probes and command-line tools enter this
    scope. It ignores any credential the workspace names, and
    auth.require_workspace_credential does not refuse it. Usage records name
    the workspace, when given, and the credential "server".
    """
    scope = llm_credentials.LLMScope(workspace_id=workspace_id, llm=None, server_work=True)
    with llm_credentials.bind(scope), llm_usage_context(workspace_id=workspace_id, credential="server"):
        yield


def _usage_ledger_path() -> Path | None:
    """Resolve the ledger file under the configured store root.

    Anchored at the project.yaml that owns this checkout, honoring
    paths.data_root. Returns None when no project.yaml ancestor exists, so
    capture degrades to a no-op rather than guessing a location.
    """
    global _usage_ledger_path_cache
    if _usage_ledger_path_cache is not None:
        return _usage_ledger_path_cache

    import yaml
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "project.yaml"
        if not candidate.exists():
            continue
        cfg = yaml.safe_load(candidate.read_text()) or {}
        data_root = cfg.get("paths", {}).get("data_root", "./store")
        _usage_ledger_path_cache = (parent / data_root).resolve() / "usage" / "llm_usage.jsonl"
        return _usage_ledger_path_cache
    return None


def _record_call_usage(
    usage,
    reasoning_effort: str,
    caller: str,
    model: str | None = None,
    duration_ms: int | None = None,
    max_output_tokens: int | None = None,
) -> None:
    """Single sink for Bedrock usage counters and the durable usage ledger.

    ``caller`` is the source label captured at the public boundary
    (``llm_call`` or ``agent_loop``), not an internal helper name.
    """
    collector = _USAGE_COLLECTOR.get()
    if collector is not None:
        collector.append(dict(model=model or _BEDROCK_MODEL,
                              input_tokens=_usage_token_count(usage, 'input_tokens'),
                              output_tokens=_usage_token_count(usage, 'output_tokens'),
                              cache_read_input_tokens=_usage_token_count(usage, 'cache_read_input_tokens'),
                              cache_creation_input_tokens=_usage_token_count(usage, 'cache_creation_input_tokens'),
                              duration_ms=duration_ms))
    _record_token_usage(usage)
    _append_usage_ledger(
        usage,
        reasoning_effort,
        caller,
        model=model,
        duration_ms=duration_ms,
        max_output_tokens=max_output_tokens,
    )


def _append_usage_ledger(
    usage,
    reasoning_effort: str,
    caller: str,
    model: str | None = None,
    duration_ms: int | None = None,
    max_output_tokens: int | None = None,
) -> None:
    """Append one line per Bedrock call to the process-global usage ledger.

    Pure telemetry bolted to the side of the LLM path: a failure here must never
    break the call it follows, so every error is swallowed after a diagnostic
    print. Each call writes a single sub-PIPE_BUF JSON line under a lock, so
    concurrent worker and session calls never interleave. reasoning_tokens is a
    subset of output_tokens, so total_tokens is input + output only.
    """
    path = _usage_ledger_path()
    if path is None:
        return

    input_tokens = _usage_token_count(usage, "input_tokens")
    output_tokens = _usage_token_count(usage, "output_tokens")
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": model or _BEDROCK_MODEL,
        "reasoning_effort": reasoning_effort,
        "caller": caller,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "reasoning_tokens": _reasoning_tokens_from_usage(usage),
        "total_tokens": input_tokens + output_tokens,
        "duration_ms": duration_ms,
        "max_output_tokens": max_output_tokens,
    }
    record.update(_LLM_USAGE_CONTEXT.get())
    line = json.dumps(record) + "\n"
    try:
        with _USAGE_LEDGER_LOCK:
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "a") as f:
                f.write(line)
    except Exception as exc:
        print(f"[usage-ledger] append failed (non-fatal): {type(exc).__name__}: {exc}")


def llm_call(
    task_prompt: str,
    sys_prompt: str = '',
    parse_json: bool = False,
    reasoning_effort: str = "medium",
    max_output_tokens: int = MAX_MODEL_OUTPUT_TOKENS,
    *,
    model: str | None = None,
    client: AnthropicBedrock | None = None,
    log_prompt: bool = True,
) -> str | dict:
    """Call Bedrock with independent reasoning effort and output capacity."""
    caller = _get_caller_name()
    max_output_tokens = _validated_max_output_tokens(max_output_tokens)
    _increment_api_call_counter()
    prompt_logged = False

    try:
        if client is None:
            client = _get_client()
        call_started = time.monotonic()
        message = _create_message(
            client,
            model=model or _BEDROCK_MODEL,
            max_tokens=max_output_tokens,
            system=sys_prompt,
            messages=[{"role": "user", "content": task_prompt}],
            **_thinking_kwargs(reasoning_effort),
        )

        duration_ms = int((time.monotonic() - call_started) * 1000)
        _record_call_usage(
            message.usage,
            reasoning_effort,
            caller,
            model=model,
            duration_ms=duration_ms,
            max_output_tokens=max_output_tokens,
        )
        _raise_if_output_truncated(message)

        # With thinking enabled the response leads with thinking blocks; pull
        # the first text block instead of assuming content[0] is text. When no
        # text block comes back at all — Bedrock refused the prompt, or
        # returned only thinking/tool_use blocks — raise the typed
        # LLMRefusalError so eval-tier callers can distinguish provider
        # refusal/empty-content from other parse-time failures.
        text_blocks = [b for b in message.content if b.type == "text"]
        refusal = refusal_details(message)
        if refusal is not None:
            log_refusal(caller, model or _BEDROCK_MODEL, refusal)
            raise LLMRefusalError(
                stop_reason=message.stop_reason,
                block_types=[b.type for b in message.content],
                detail="Bedrock refused the request",
                refusal=refusal,
            )
        if not text_blocks:
            raise LLMRefusalError(
                stop_reason=message.stop_reason,
                block_types=[b.type for b in message.content],
                refusal=refusal,
            )
        content = text_blocks[0].text
        if not isinstance(content, str) or not content.strip():
            raise LLMRefusalError(
                stop_reason=message.stop_reason,
                block_types=[b.type for b in message.content],
                detail="LLM returned empty text",
            )

        if log_prompt:
            _log_prompt(caller, sys_prompt, task_prompt, content)
        prompt_logged = True

        content = content.replace('```json\n', '').replace('```', '').strip()

        if parse_json:
            return _extract_json(content)

        return content

    except Exception as e:
        if log_prompt and _LOG_DIR and not prompt_logged:
            _log_prompt(caller, sys_prompt, task_prompt, None, error=str(e))
        raise


# ---------------------------------------------------------------------------
# JSON extraction
# ---------------------------------------------------------------------------

def _extract_json(content: str) -> dict:
    """Parse the first JSON object out of an LLM response, tolerating prose
    that surrounds it.

    The two real-world shapes this helper has to handle:

    1. The model emits a clean JSON object — the fast path.
    2. The model emits a JSON object then continues with prose, e.g.
       ``{json1} Wait, let me correct the format. {json2}``. Anthropic
       Opus occasionally self-corrects after returning a valid first
       object; the strict ``json.loads`` path used to find ``{`` and
       ``}`` at the outermost positions, which on a two-object response
       returned the unparseable span between them. ``JSONDecoder.raw_decode``
       parses exactly one object starting at index 0 and reports where
       it stopped, so we take the first object and drop the trailing
       slack.

    Falls back to scanning forward for the first ``{`` so prose-before-JSON
    still works. Raises ``ValueError`` when no object is parseable or when
    the first parseable value is not a JSON object — list/scalar leading
    values are rejected because every caller of this helper expects a
    dict.
    """
    stripped = content.strip()
    parsed = None

    try:
        parsed, _ = json.JSONDecoder().raw_decode(stripped)
    except json.JSONDecodeError:
        start = stripped.find('{')
        if start != -1:
            try:
                parsed, _ = json.JSONDecoder().raw_decode(stripped[start:])
            except json.JSONDecodeError:
                parsed = None

    if isinstance(parsed, dict):
        return parsed

    raise ValueError(
        f"Failed to parse LLM response as JSON object. "
        f"Response: {content[:500]}"
    )


# ---------------------------------------------------------------------------
# complete_structured — JSON-with-schema-validation single-shot call
# ---------------------------------------------------------------------------

def complete_structured(
    prompt: str,
    schema: dict,
    sys_prompt: str = "",
    reasoning_effort: str = "medium",
    max_output_tokens: int = MAX_MODEL_OUTPUT_TOKENS,
) -> dict:
    """LLM call that returns a parsed dict validated against a JSON schema.

    Wraps llm_call(parse_json=True) and runs the parsed dict through a small
    in-process validator that enforces the subset of JSON Schema the discovery
    layer uses: type, required, properties, items, enum. Raises ValueError on
    schema violation with the offending path + value, per project standard
    (fail loudly, not silently coerce).
    """
    parsed = llm_call(
        task_prompt=prompt,
        sys_prompt=sys_prompt,
        parse_json=True,
        reasoning_effort=reasoning_effort,
        max_output_tokens=max_output_tokens,
    )
    _validate_against_schema(parsed, schema, path="$")
    return parsed


# JSON-Schema subset validator. Supports the constructs used by the lens-gen,
# projection, and judge schemas: object/array/string/number/integer/boolean/
# null types (including type unions like ["array", "null"]), required, enum,
# properties, items. Anything outside this subset is ignored — promote when
# a real need arises rather than ahead of time.

_JSON_TYPE_MAP = {
    "object":  dict,
    "array":   list,
    "string":  str,
    "integer": int,
    "boolean": bool,
    "null":    type(None),
}


def _validate_against_schema(value, schema: dict, path: str) -> None:
    if not isinstance(schema, dict):
        return  # untyped node — nothing to enforce

    expected = schema.get("type")
    if expected is not None:
        type_names = expected if isinstance(expected, list) else [expected]
        py_types = tuple(
            _JSON_TYPE_MAP[name] for name in type_names if name in _JSON_TYPE_MAP
        )
        # Special-case number: accept int OR float.
        if "number" in type_names:
            py_types = py_types + (int, float)
        # JSON booleans are bool but isinstance(True, int) is True; reject
        # bools where only int is allowed and vice versa for cleanliness.
        if isinstance(value, bool) and bool not in py_types and (int in py_types):
            raise ValueError(
                f"Schema violation at {path}: expected {type_names}, "
                f"got bool ({value}). Boolean is not int in this schema."
            )
        if not isinstance(value, py_types):
            raise ValueError(
                f"Schema violation at {path}: expected type {type_names}, "
                f"got {type(value).__name__} ({repr(value)[:120]})."
            )

    enum = schema.get("items", {}).get("enum") if "items" in schema and isinstance(schema["items"], dict) else None
    # enum on the value itself
    if "enum" in schema and value not in schema["enum"]:
        raise ValueError(
            f"Schema violation at {path}: value {repr(value)[:120]} not in "
            f"enum {schema['enum']}."
        )

    if isinstance(value, dict):
        for required in schema.get("required", []):
            if required not in value:
                raise ValueError(
                    f"Schema violation at {path}: required key '{required}' "
                    f"missing. Got keys: {sorted(value.keys())}"
                )
        for key, sub in (schema.get("properties") or {}).items():
            if key in value:
                _validate_against_schema(value[key], sub, f"{path}.{key}")
    elif isinstance(value, list):
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for i, item in enumerate(value):
                _validate_against_schema(item, item_schema, f"{path}[{i}]")


# ---------------------------------------------------------------------------
# agent_loop — multi-turn tool calling
# ---------------------------------------------------------------------------

def _tools_to_anthropic(tools: list[dict]) -> list[dict]:
    """Convert OpenAI-format tool definitions to Anthropic format."""
    return [
        {
            "name": t["function"]["name"],
            "description": t["function"].get("description", ""),
            "input_schema": t["function"]["parameters"],
        }
        for t in tools
    ]


# One corrective retry per turn for malformed tool_use blocks. If the model
# emits only-malformed tool_use blocks across more than this many consecutive
# iterations, agent_loop bails with a deterministic assistant turn instead of
# spinning the model into more bad output.
_MAX_MALFORMED_TOOL_RETRIES = 1


def _format_malformed_tool_diagnostic(d: dict) -> str:
    return (
        f"Tool-use block name not in known TOOL_DEFINITIONS: {d['raw_block_name']!r}\n"
        f"  raw block.input:     {d['raw_block_input']!r}\n"
        f"  stop_reason:         {d['stop_reason']!r}\n"
        f"  model:               {d['model']}\n"
        f"  iteration:           {d['iteration']}\n"
        f"  recent_user_message: {d['recent_user_message']!r}\n"
        f"  known tool names:    {d['known_tool_names']}"
    )


def _diagnose_tool_use_block(
    block,
    known_tool_names: set[str],
    *,
    stop_reason: str | None,
    iteration: int,
    user_message_text: str,
    tool_log_path: Path | None,
    model: str,
) -> dict | None:
    """Check whether a tool_use block names a real tool.

    Returns ``None`` when the block names an exact known tool. Otherwise builds
    a diagnostic dict carrying enough context to triage model/provider drift
    (raw name, raw input, stop_reason, model, iteration, recent user text,
    known tool names), appends it as a ``malformed_tool_use`` event to
    ``tool_log_path`` when supplied, and returns the dict. Does not raise —
    agent_loop runs a controlled corrective retry on malformed blocks; the
    diagnostic captured here is what post-mortem analysis reads.
    """
    if block.name in known_tool_names:
        return None
    diagnostic = {
        "raw_block_name":      block.name,
        "raw_block_input":     block.input,
        "stop_reason":         stop_reason,
        "model":               model,
        "iteration":           iteration,
        "recent_user_message": user_message_text[:500],
        "known_tool_names":    sorted(known_tool_names),
    }
    if tool_log_path is not None:
        _append_malformed_tool_event(tool_log_path, diagnostic)
    return diagnostic


def _format_malformed_tool_result(block_name: str, known_tool_names: set[str]) -> str:
    """Body of the synthetic tool_result returned to the model when its
    tool_use block named something not in TOOL_DEFINITIONS. Short and
    directive: the model gets one corrective shot to call a valid tool or
    answer without tools.
    """
    return (
        f"ERROR: tool name {block_name!r} is not a valid tool. The previous "
        f"tool-use block was malformed (likely a provider/model serialization "
        f"issue). Call one of the exact known tools, or answer without tools. "
        f"Known tools: {sorted(known_tool_names)}"
    )


def _format_malformed_giveup_message(diagnostic: dict, tool_log_path: Path | None) -> str:
    """Final assistant turn body when corrective retry also fails. Phrased so
    the scenario grader and log readers can detect the case unambiguously.
    Adapts the "where to look" pointer to the caller's logging setup: if a
    tool log path is configured (scenario / sprint runs) it names the
    malformed_tool_use event; otherwise (chat callers like ask.py that pass
    tool_log_path=None) it stays generic so we do
    not promise a log entry the caller never wrote.
    """
    if tool_log_path is not None:
        pointer = (
            " See the malformed_tool_use event in the tool log for the full "
            "diagnostic."
        )
    else:
        pointer = (
            f" Raw block name was {diagnostic['raw_block_name']!r}; the full "
            "diagnostic was not persisted because no tool log path was "
            "configured for this caller."
        )
    return (
        "I was unable to complete this turn: the model emitted a malformed "
        f"tool-use block ({diagnostic['raw_block_name']!r}) and the corrective "
        "retry also returned a malformed tool-use block." + pointer
    )


def _sanitize_assistant_blocks_for_replay(
    blocks: list[dict], known_tool_names: set[str]
) -> list[dict]:
    """Strip malformed tool_use blocks out of captured assistant content
    before persisting it to the agent_loop's messages list.

    Anthropic validates assistant-history tool_use names against the tools
    parameter on every subsequent messages.create call. Replaying a name
    that is not in the declared tool schema causes the API to reject the
    request — which would convert the original Scenario A crash into a
    provider-side rejection on the corrective retry. By rewriting each
    malformed tool_use into a short text block, the assistant history stays
    well-formed for replay and the malformed tool_use_id never asks to be
    paired with a tool_result. The full diagnostic is captured by
    _diagnose_tool_use_block, which writes a malformed_tool_use event to
    the caller's tool log when a tool_log_path is configured (chat callers
    that pass tool_log_path=None get the diagnostic via the corrective
    tool_result text and, on giveup, the give-up message).
    """
    out: list[dict] = []
    for b in blocks:
        if b.get("type") == "tool_use" and b.get("name") not in known_tool_names:
            out.append({
                "type": "text",
                "text": (
                    f"[malformed tool_use suppressed from replay: name="
                    f"{b.get('name')!r}]"
                ),
            })
            continue
        out.append(b)
    return out


def _append_malformed_tool_event(path: Path, diagnostic: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    event = {
        "event_type": "malformed_tool_use",
        "timestamp":  datetime.now().isoformat(),
        **diagnostic,
    }
    with path.open("a") as f:
        f.write(json.dumps(event, default=str) + "\n")


# Sentinel returned when agent_loop exhausts its iteration budget and never
# produced a useful tool result — there is no evidence to synthesize from, so
# we keep the existing bare-sentinel behavior for that case. The
# force-final-synthesis path only kicks in when at least one tool call
# returned a non-error result.
_MAX_ITERATIONS_NO_PROGRESS_SENTINEL = "(max iterations reached)"


def is_harness_ungradable_reply(text: str) -> bool:
    """True when an agent_loop reply is a harness/robustness diagnostic rather
    than a real answer: a final-synthesis failure (the model returned only
    thinking / empty content on a heavy probe, so `_force_final_synthesis` fell
    back to an "ERROR during final synthesis ..." string) or the
    max-iterations no-progress sentinel. Such a reply carries no product
    behavior to grade; the capability runner records it as harness_ungradable
    instead of a product FAIL. See issue #76."""
    if not isinstance(text, str):
        return False
    stripped = text.strip()
    return (
        stripped == _MAX_ITERATIONS_NO_PROGRESS_SENTINEL
        or stripped.startswith("ERROR during final synthesis")
    )


def _tool_result_is_error(result: str) -> bool:
    """Best-effort detection of error-shape tool results.

    Tool executors that catch exceptions (notably BackgroundInvestigator's
    `_execute_tool`) wrap them as JSON objects with an "error" key. agent_loop
    uses this gate to decide whether the iteration loop ever produced useful
    evidence for the final-synthesis path. Anything that does not parse as a
    JSON object, or that parses but has no "error" key, is treated as a
    real (non-error) result. False positives on this gate would push us back
    to the bare exhaustion sentinel, so the predicate stays narrow.
    """
    if not isinstance(result, str):
        return False
    try:
        parsed = json.loads(result)
    except (json.JSONDecodeError, ValueError):
        return False
    return isinstance(parsed, dict) and "error" in parsed


_FINAL_SYNTHESIS_SYSTEM_SUFFIX = (
    "\n\nIMPORTANT: the tool-use budget for this turn is exhausted. Do not "
    "request additional tools — they have been disabled for this final call. "
    "Synthesize a complete answer for the user from the tool results already "
    "in the transcript above. If any aspect of the question remains "
    "unresolved by the available evidence, say so explicitly rather than "
    "guessing."
)

_PERSISTENCE_CORRECTIVE_USER_MESSAGE = (
    "You ended the turn by saying you would record, persist, store, save, or "
    "write something, but no store_write tool call has succeeded in this turn. "
    "Your next response replaces the answer you already drafted, so repeat its "
    "complete substantive answer and preserve every material value and caveat. "
    "If the artifact should be persisted, call store_write now with the best "
    "grounded content and provenance available. If it should not be persisted, "
    "remove only the unsupported persistence claim and give the complete answer."
)

_UNFULFILLED_PERSISTENCE_MESSAGE = (
    "I did not persist a new store entry in this turn. I should not have "
    "promised to record it without making the store_write call."
)

_ARTIFACT_FLOOR_DIAGNOSTIC = (
    "ARTIFACT CONTRACT NOT MET: the objective required a durable typed artifact "
    "that was not persisted after one corrective retry. {corrective}"
)

# Fresh iteration budget granted to the single artifact-floor corrective retry.
# Small but enough for a focused "verify-and-persist" pass even when the first
# loop burned its full budget on retrieval without persisting.
_COMPLETION_RETRY_ITERATIONS = 4


def _record_store_write(sink: list[dict], fn_args: dict, result: str) -> None:
    """Record a successful store_write from THIS invocation for the completion
    floor. A rejected/errored write (no entry_id) is ignored, so a write the
    artifact validator refused never counts as a persisted artifact."""
    try:
        parsed = json.loads(result)
    except (json.JSONDecodeError, ValueError, TypeError):
        return
    if not isinstance(parsed, dict) or not parsed.get("entry_id"):
        return
    record = {
        "entry_type": fn_args.get("entry_type"),
        "entry_id": parsed.get("entry_id"),
        "derived_from": parsed.get("derived_from") or [],
    }
    if fn_args.get("content"):
        record["content"] = fn_args.get("content")
    sink.append(record)


def _is_staged_write(result: str) -> bool:
    """Recognize a browser calculation's accepted write, which has no entry_id
    because the run checks and publishes the staged report after the loop ends."""
    try:
        parsed = json.loads(result)
    except (json.JSONDecodeError, ValueError, TypeError):
        return False
    return isinstance(parsed, dict) and parsed.get("status") == "staged"


def _promises_persistence_without_store_write(
    text: str,
    executed_tool_names: set[str],
    known_tool_names: set[str],
) -> bool:
    """Detect final answers that claim or promise a store mutation that did not happen."""
    if "store_write" not in known_tool_names or "store_write" in executed_tool_names:
        return False

    lowered = text.lower()
    return any(re.search(pattern, lowered) for pattern in _persistence_claim_patterns())


def _persistence_claim_patterns() -> list[str]:
    action = r"(record|persist|store|save|write)"
    artifact = (
        r"(finding|observation|hypothesis|recommendation|proposal|"
        r"interpretation|entry|artifact|result)"
    )
    future_patterns = [
        rf"\b(let me|i['’]?ll|i will|i am going to|i'm going to)\s+(now\s+)?{action}\b",
        rf"\bthen\s+{action}\b",
        rf"\bgoing to\s+{action}\b",
    ]
    completed_patterns = [
        rf"\bi(?:['’]ve| have)?\s+(recorded|persisted|stored|saved|wrote)\s+"
        rf"(?:the|this|a|an)?\s*{artifact}\b",
        rf"(?:^|[.!?]\s+)(recorded|persisted|stored|saved|written)\s+as\s+"
        rf"(?:the|this|a|an)?\s*{artifact}\b",
    ]
    return future_patterns + completed_patterns


def _remove_unfulfilled_persistence_claims(text: str) -> str:
    """Drop unsupported mutation claims while retaining a substantive answer."""
    sentences = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    patterns = _persistence_claim_patterns()
    retained = [
        sentence
        for sentence in sentences
        if sentence and not any(re.search(pattern, sentence.lower()) for pattern in patterns)
    ]
    return " ".join(retained).strip() or _UNFULFILLED_PERSISTENCE_MESSAGE


def _answer_after_unfulfilled_persistence_retry(
    original_answer: str,
    corrective_answer: str,
) -> str:
    """Keep the pre-retry answer when a corrective declines to write.

    The corrective response replaces the prior assistant turn at the API
    boundary. If no write happened, preserve the original answer with only its
    unsupported persistence sentence removed. Fall back to the corrective
    answer only when the original contained no substantive answer at all.
    """
    original_without_claim = _remove_unfulfilled_persistence_claims(original_answer)
    corrective_without_claim = _remove_unfulfilled_persistence_claims(corrective_answer)
    if original_without_claim != _UNFULFILLED_PERSISTENCE_MESSAGE:
        return original_without_claim
    return corrective_without_claim


def _scientific_detail_tokens(text: str) -> set[str]:
    """Return identifiers and decimal measurements that should survive a scientific summary."""
    identifier = r"\b[A-Z][A-Z0-9_]*\d[A-Z0-9_.-]*\b"
    measurement = r"\b\d+\.\d+(?:e[+-]?\d+)?\b"
    return {token.lower() for token in re.findall(f"{identifier}|{measurement}", text)}


def _stored_answer_lacks_substance(text: str, store_writes: list[dict]) -> bool:
    if not store_writes:
        return False
    lowered = text.lower()
    if any(write.get("entry_type") == "experiment_proposal" for write in store_writes):
        missing_prediction = "prediction" not in lowered and "predict" not in lowered
        missing_decision = "decision" not in lowered and "criterion" not in lowered
        if missing_prediction or missing_decision:
            return True

    if len(text.strip()) < 320:
        return True

    stored_content = " ".join(
        str(write.get("content", "")) for write in store_writes if write.get("content")
    )
    stored_details = _scientific_detail_tokens(stored_content)
    answer_details = _scientific_detail_tokens(text)
    required_details = min(3, len(stored_details))
    if required_details and len(stored_details & answer_details) < required_details:
        return True

    acknowledges_write = any(
        word in lowered
        for word in ("recorded", "stored", "persisted", "saved", "entry")
    )
    if not acknowledges_write:
        return False
    return bool(re.match(r"^\s*(recorded|stored|persisted|saved)\s+as\b", lowered))


def _surface_stored_content_if_needed(text: str, store_writes: list[dict]) -> str:
    """Make an under-substantive post-write answer show the stored scientific content."""
    if not _stored_answer_lacks_substance(text, store_writes):
        return text

    content = next(
        (str(write.get("content", "")).strip() for write in store_writes if write.get("content")),
        "",
    )
    if not content:
        return text

    entry_id = store_writes[0].get("entry_id")
    prefix = f"{text.strip()}\n\nRecorded summary"
    if entry_id:
        prefix += f" ({entry_id})"
    return f"{prefix}:\n{content[:1800]}"


def _stored_source_context_ids(store_writes: list[dict]) -> list[str]:
    source_context_ids: list[str] = []
    for write in store_writes:
        for entry_id in write.get("derived_from") or []:
            context_id = str(entry_id)
            if not context_id.startswith("ctx:"):
                context_id = f"ctx:{context_id}"
            if context_id not in source_context_ids:
                source_context_ids.append(context_id)
    return source_context_ids


def _surface_stored_provenance_if_needed(text: str, store_writes: list[dict]) -> str:
    """Keep exact source context IDs visible when a persisted artifact cites them."""
    source_context_ids = _stored_source_context_ids(store_writes)
    missing = [context_id for context_id in source_context_ids if context_id not in text]
    if not missing:
        return text
    return f"{text.rstrip()}\n\nSource context: {', '.join(missing)}"


def _context_attribution_from_result(result: str) -> tuple[str, dict[str, str]] | None:
    try:
        payload = json.loads(result)
    except (json.JSONDecodeError, TypeError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None

    context_id = payload.get("context_id")
    entry = payload.get("entry")
    if not context_id or not isinstance(entry, dict):
        return None
    source_user = str(entry.get("source_user") or "").strip()
    if not source_user:
        return None

    metadata = entry.get("metadata")
    metadata = metadata if isinstance(metadata, dict) else {}
    # An author's revision comes before a tldr, which was written from the original wording.
    revision = revised_text(str(entry.get("entry_type") or ""), metadata)
    summary = (revision or metadata.get("tldr") or entry.get("content")
               or entry.get("entry_type") or "stored context")
    bounded_summary = " ".join(str(summary).split())[:300]
    return str(context_id), {
        "source_user": source_user,
        "summary": bounded_summary,
    }


def _surface_stored_attribution_if_needed(
    text: str,
    store_writes: list[dict],
    resolved_context_attribution: dict[str, dict[str, str]],
) -> str:
    """Restore author-to-evidence labels lost while presenting a persisted artifact."""
    lowered = text.lower()
    attribution_lines: list[str] = []
    for context_id in _stored_source_context_ids(store_writes):
        attribution = resolved_context_attribution.get(context_id)
        if not attribution:
            continue
        source_user = attribution["source_user"]
        if source_user.lower() == "system" or source_user.lower() in lowered:
            continue
        attribution_lines.append(
            f"{source_user.title()} — {attribution['summary']} ({context_id})"
        )

    if not attribution_lines:
        return text
    return f"{text.rstrip()}\n\nSource attribution:\n" + "\n".join(attribution_lines)


def _local_attachment_public_url_response(user_objective: str) -> str | None:
    lowered = user_objective.lower()
    local_attachment = (
        "attached file" in lowered
        or "attached file card" in lowered
        or "local browser path" in lowered
        or "local path" in lowered
    )
    missing_public_url = "no public url" in lowered or "without a public url" in lowered
    upload_request = "upload" in lowered
    if not (upload_request and local_attachment and missing_public_url):
        return None

    return (
        "I can't upload that file from the Claude Chat attachment card or from "
        "a local path on your computer. Please provide a public Google Docs, "
        "Google Sheets, or Google Drive HTTPS URL for the file; then I can use "
        "`workspace_files(op='fetch_url')` to fetch it into the workspace."
    )


def _force_final_synthesis(
    client,
    *,
    system_prompt: str,
    messages: list[dict],
    anthropic_tools: list[dict],
    max_tokens: int,
    reasoning_effort: str,
    source_label: str,
    model: str,
) -> str:
    """One additional, tool-disabled API call to turn exhausted-budget runs
    into a real answer.

    Invoked from agent_loop ONLY when the iteration loop exhausted after at
    least one successful tool result. The model receives the accumulated
    transcript and the synthesis instruction, with `tool_choice={"type":
    "none"}` blocking further tool calls. Returns the model's text. If the
    call itself raises, or comes back with no text content, returns a
    diagnostic string carrying the failure mode so the session JSONL records
    a real assistant turn rather than the bare exhaustion sentinel.
    """
    api_messages = _build_api_messages(messages)
    synthesis_system = system_prompt + _FINAL_SYNTHESIS_SYSTEM_SUFFIX
    request_kwargs = {
        "model": model,
        "max_tokens": max_tokens,
        "system": synthesis_system,
        "messages": api_messages,
        "tools": anthropic_tools,
        "tool_choice": {"type": "none"},
    }
    try:
        call_started = time.monotonic()
        response = _create_message(
            client,
            **request_kwargs,
            **_thinking_kwargs(reasoning_effort),
        )
    except Exception as exc:
        return (
            "ERROR during final synthesis after tool-use budget exhausted: "
            f"{type(exc).__name__}: {exc}"
        )
    _increment_api_call_counter()
    _record_call_usage(
        response.usage,
        reasoning_effort,
        source_label,
        model=model,
        duration_ms=int((time.monotonic() - call_started) * 1000),
        max_output_tokens=max_tokens,
    )
    _raise_if_output_truncated(response)
    text_blocks = [b.text for b in response.content if b.type == "text"]
    if text_blocks:
        return "\n".join(text_blocks)

    first_block_types = [b.type for b in response.content]
    retry_system = (
        synthesis_system
        + "\n\nThe previous final-synthesis call returned no visible text. "
        "Return a concise plain-text answer now. Do not think silently, "
        "request tools, or emit only reasoning."
    )
    try:
        retry_started = time.monotonic()
        retry_response = _create_message(
            client,
            **{**request_kwargs, "system": retry_system},
        )
    except Exception as exc:
        return (
            "ERROR during final synthesis retry after no text content: "
            f"{type(exc).__name__}: {exc}"
        )
    _increment_api_call_counter()
    _record_call_usage(
        retry_response.usage,
        reasoning_effort,
        source_label,
        model=model,
        duration_ms=int((time.monotonic() - retry_started) * 1000),
        max_output_tokens=max_tokens,
    )
    _raise_if_output_truncated(retry_response)
    retry_text_blocks = [b.text for b in retry_response.content if b.type == "text"]
    if retry_text_blocks:
        return "\n".join(retry_text_blocks)

    retry_block_types = [b.type for b in retry_response.content]
    return (
        "ERROR during final synthesis: model returned no text content "
        f"(first_stop_reason={response.stop_reason!r}, "
        f"first_blocks={first_block_types}, "
        f"retry_stop_reason={retry_response.stop_reason!r}, "
        f"retry_blocks={retry_block_types})."
    )


def agent_loop(
    system_prompt: str,
    messages: list[dict],
    tools: list[dict],
    tool_executor,
    max_iterations: int = 10,
    verbose: bool = True,
    reasoning_effort: str = "high",
    tool_log_path: str | Path | None = None,
    completion_check=None,
    model: str | None = None,
    response_selector: Callable[[str], str] | None = None,
    max_output_tokens: int = MAX_MODEL_OUTPUT_TOKENS,
) -> str:
    """Multi-turn tool-calling agent loop with an optional artifact-contract floor.

    Runs the iteration loop (`_run_agent_iterations`), then — only when
    ``completion_check`` is supplied — applies the issue-#74 floor: if the
    turn's objective required a durable artifact that was not persisted, append
    one corrective and re-run the loop with a fresh, small iteration budget
    (`_COMPLETION_RETRY_ITERATIONS`). If the artifact is STILL missing after that
    one retry, return a loud diagnostic rather than the polished-but-empty
    answer. Covering the retry here — outside the core loop — is what lets the
    floor fire on BOTH the natural end_turn exit and the budget-exhaustion
    synthesis exit, including the case where the first pass spent its whole
    budget retrieving and never reached store_write.

    ``completion_check(final_text, latest_user_objective, this_turn_store_writes)
    -> str | None`` returns a corrective instruction when the contract is unmet,
    else None. ``this_turn_store_writes`` covers only THIS turn's successful
    writes — an earlier turn's write in ``messages`` cannot satisfy it. The
    greeter and background investigator pass None, so the floor never fires there.

    ``model`` selects one capability-specific model without changing the process
    default. Callers are responsible for choosing a reasoning effort supported
    by that model; BioCyc uses ``medium``.

    ``response_selector`` optionally lets an outer lifecycle select its declared
    response before persistence correction, store-write surfacing, and artifact
    completion run. Other callers omit it and retain the existing behavior.
    """
    # Capture the source label here, at the public boundary, where the stack
    # walk still reaches the true caller (greeter / background_investigator /
    # session_runner). Computed inside the loop helpers it would collapse to an
    # internal name, so the ledger could not tell those callers apart.
    source_label = _get_caller_name()
    model_id = model or _BEDROCK_MODEL
    max_output_tokens = _validated_max_output_tokens(max_output_tokens)

    direct_response = _local_attachment_public_url_response(_most_recent_user_text(messages))
    if direct_response is not None:
        messages.append({"role": "assistant", "content": direct_response})
        if verbose:
            print(f"\n{'='*60}")
            print(f"OPAL: {direct_response}")
        return direct_response

    final, store_writes, objective = _run_agent_iterations(
        system_prompt, messages, tools, tool_executor,
        max_iterations=max_iterations, verbose=verbose,
        reasoning_effort=reasoning_effort, tool_log_path=tool_log_path,
        source_label=source_label,
        model=model_id,
        response_selector=response_selector,
        max_output_tokens=max_output_tokens,
    )
    if completion_check is None:
        return final

    corrective = completion_check(final, objective, store_writes)
    if not corrective:
        return final

    if verbose:
        print("  [artifact floor] objective expected a durable artifact not persisted; one corrective retry")
    messages.append({"role": "user", "content": corrective})
    retry_final, retry_writes, _ = _run_agent_iterations(
        system_prompt, messages, tools, tool_executor,
        max_iterations=_COMPLETION_RETRY_ITERATIONS, verbose=verbose,
        reasoning_effort=reasoning_effort, tool_log_path=tool_log_path,
        source_label=source_label,
        model=model_id,
        response_selector=response_selector,
        max_output_tokens=max_output_tokens,
    )
    store_writes = store_writes + retry_writes

    if completion_check(retry_final, objective, store_writes):
        diagnostic = _ARTIFACT_FLOOR_DIAGNOSTIC.format(corrective=corrective)
        if verbose:
            print("  [artifact floor] artifact still missing after retry; failing loudly")
        if messages and messages[-1].get("role") == "assistant":
            messages[-1]["content"] = diagnostic
        else:
            messages.append({"role": "assistant", "content": diagnostic})
        return diagnostic
    return retry_final


def _run_agent_iterations(
    system_prompt: str,
    messages: list[dict],
    tools: list[dict],
    tool_executor,
    model: str,
    max_iterations: int = 10,
    verbose: bool = True,
    reasoning_effort: str = "high",
    tool_log_path: str | Path | None = None,
    source_label: str = "agent_loop",
    response_selector: Callable[[str], str] | None = None,
    max_output_tokens: int = MAX_MODEL_OUTPUT_TOKENS,
) -> tuple[str, list[dict], str]:
    """Run the tool-calling iteration loop once. Returns
    ``(final_text, this_turn_store_writes, latest_user_objective)``.

    This is the core loop. The artifact-contract floor (#74) is layered on top
    by the public ``agent_loop`` wrapper, which owns the one corrective retry so
    the floor covers BOTH this function's exits (natural end_turn and the
    budget-exhaustion synthesis path) with a fresh iteration budget.

    Parameters
    ----------
    system_prompt : str
        System instructions. Passed via system= parameter to Anthropic.
    messages : list[dict]
        Conversation history. Mutated in place with normalized messages.
        Format: {"role": "user"/"assistant", "content": ...} and
        {"role": "assistant", "tool_calls": [{"name":, "arguments":, "id":, "result":,
                                              "user_message":, "thinking_text":}]}
    tools : list[dict]
        Tool definitions in OpenAI format. Converted to Anthropic format internally.
    tool_executor : callable
        (fn_name: str, fn_args: dict) -> str
    reasoning_effort : str
        Default "high" — agentic tool-calling is where extended thinking
        earns its place. When >= "high", enables Anthropic adaptive thinking
        with output_config.effort set to the same level.
    tool_log_path : str | Path | None
        When set, every tool call is appended as a JSONL event to this file
        with full provenance: tool_name, arguments, result, duration, error,
        the preceding user_message, and the LLM thinking_text that motivated
        the call. Caller controls the path (e.g. workspace-level audit log).
    """
    client = _get_client()
    anthropic_tools = _tools_to_anthropic(tools)
    known_tool_names = {t["name"] for t in anthropic_tools}
    tool_log_path = Path(tool_log_path) if tool_log_path else None

    # Tracks consecutive iterations whose tool_use blocks were ALL malformed,
    # so a one-shot corrective retry (see _MAX_MALFORMED_TOOL_RETRIES) can
    # nudge the model back to a valid tool name without spinning forever.
    consecutive_malformed_iterations = 0
    last_malformed_diagnostic: dict | None = None

    # Counts non-malformed tool calls that produced a result during this turn.
    # When the iteration loop exhausts with this > 0, agent_loop makes one
    # tool-disabled synthesis call so the assistant turn carries a real
    # answer instead of the bare "(max iterations reached)" sentinel.
    useful_tool_result_count = 0
    executed_tool_names: set[str] = set()
    persistence_retry_used = False
    pre_persistence_retry_answer: str | None = None

    # Artifact-contract floor (#74) inputs returned to the wrapper: the user
    # objective that opened THIS invocation (captured before any corrective
    # user turns are appended) and the successful store_write calls made during
    # THIS invocation only.
    latest_user_objective = _most_recent_user_text(messages)
    this_turn_store_writes: list[dict] = []
    resolved_context_attribution: dict[str, dict[str, str]] = {}

    for iteration in range(max_iterations):
        # Rebuild API messages from normalized format each iteration
        api_messages = _build_api_messages(messages)

        call_started = time.monotonic()
        response = _create_message(
            client,
            model=model,
            max_tokens=max_output_tokens,
            system=system_prompt,
            messages=api_messages,
            tools=anthropic_tools,
            tool_choice={"type": "auto"},
            **_thinking_kwargs(reasoning_effort),
        )
        _increment_api_call_counter()
        _record_call_usage(
            response.usage,
            reasoning_effort,
            source_label,
            model=model,
            duration_ms=int((time.monotonic() - call_started) * 1000),
            max_output_tokens=max_output_tokens,
        )
        _raise_if_output_truncated(response)
        refusal = refusal_details(response)
        if refusal is not None:
            log_refusal(source_label, model, refusal)

        tool_use_blocks = [b for b in response.content if b.type == "tool_use"]

        # Surface the model's reasoning when verbose. Extended-thinking blocks
        # come back signed; we just print the human-readable text so the user
        # can follow the plan without diving into raw API responses.
        if verbose:
            for b in response.content:
                if b.type == "thinking":
                    print(f"\n  [thinking iter={iteration}]")
                    for line in b.thinking.splitlines():
                        print(f"    {line}")

        # Done — no tool calls
        if response.stop_reason == "end_turn" or not tool_use_blocks:
            text_blocks = [b.text for b in response.content if b.type == "text"]
            final = "\n".join(text_blocks) or ""
            final = _select_response_for_caller(final, response_selector)
            if (
                pre_persistence_retry_answer is not None
                and "store_write" not in executed_tool_names
            ):
                final = _answer_after_unfulfilled_persistence_retry(
                    pre_persistence_retry_answer,
                    final,
                )
            if _promises_persistence_without_store_write(
                final, executed_tool_names, known_tool_names,
            ):
                if not persistence_retry_used:
                    persistence_retry_used = True
                    pre_persistence_retry_answer = final
                    messages.append({"role": "assistant", "content": final})
                    messages.append({
                        "role": "user",
                        "content": _PERSISTENCE_CORRECTIVE_USER_MESSAGE,
                    })
                    if verbose:
                        print("  [persistence corrective] final answer promised a store write without store_write")
                    continue
                final = _remove_unfulfilled_persistence_claims(final)
            final = _surface_stored_content_if_needed(final, this_turn_store_writes)
            final = _surface_stored_provenance_if_needed(final, this_turn_store_writes)
            final = _surface_stored_attribution_if_needed(
                final,
                this_turn_store_writes,
                resolved_context_attribution,
            )
            messages.append({"role": "assistant", "content": final})
            if verbose:
                print(f"\n{'='*60}")
                print(f"OPAL: {final}")
            return final, this_turn_store_writes, latest_user_objective

        # Capture every assistant block (thinking + tool_use + text) so we
        # can replay them verbatim on the next iteration. Anthropic requires
        # thinking blocks (with signatures) to be preserved when extended
        # thinking + tools are mixed; dropping them errors on the next call.
        assistant_blocks = _capture_assistant_blocks(response.content)

        # Provenance for every tool call in this iteration: the user message
        # that prompted this LLM turn (most recent user-role content) and the
        # LLM's thinking text that immediately preceded these tool_use blocks.
        # All tool calls in a single iteration share these — they're a property
        # of the LLM turn, not of each individual call.
        user_message_text = _most_recent_user_text(messages)
        thinking_text     = "\n".join(
            b.thinking for b in response.content if b.type == "thinking"
        )

        # Execute tools, normalize into messages. Malformed tool_use blocks
        # take a sanitize-and-correct path instead of crashing: the
        # diagnostic is logged, the malformed block is rewritten to a text
        # block on the replayed assistant history (see
        # _sanitize_assistant_blocks_for_replay), and the corrective
        # directive is appended after any real tool_results on the next
        # user turn so the model can recover on the retry iteration.
        tool_calls_normalized = []
        iteration_had_malformed = False
        iteration_had_valid_tool = False
        for block in tool_use_blocks:
            diagnostic = _diagnose_tool_use_block(
                block,
                known_tool_names,
                stop_reason=response.stop_reason,
                iteration=iteration,
                user_message_text=user_message_text,
                tool_log_path=tool_log_path,
                model=model,
            )
            if diagnostic is not None:
                iteration_had_malformed = True
                last_malformed_diagnostic = diagnostic
                corrective = _format_malformed_tool_result(block.name, known_tool_names)
                if verbose:
                    print(f"  [malformed tool_use] name={block.name!r} (sanitizing from replay; sending corrective text on next user turn)")
                # is_malformed (not is_error) marks this entry as something
                # _build_api_messages must NOT emit as a tool_result: the
                # corresponding tool_use block is sanitized to a text block
                # before replay so there is no tool_use_id to pair with.
                # The corrective text is forwarded as a trailing text block
                # in the next user message — after any real tool_results, so
                # Anthropic's tool protocol still sees tool_result blocks
                # immediately following the assistant's tool_use blocks.
                tool_calls_normalized.append({
                    "name":          block.name,
                    "arguments":     block.input,
                    "id":            block.id,
                    "result":        corrective,
                    "is_malformed":  True,
                    "user_message":  user_message_text,
                    "thinking_text": thinking_text,
                })
                continue

            fn_name = block.name
            fn_args = block.input

            if verbose:
                print(f"  [tool] {fn_name}({json.dumps(fn_args, indent=None)[:200]})")

            t0     = datetime.now()
            result = tool_executor(fn_name, fn_args)
            duration_ms = int((datetime.now() - t0).total_seconds() * 1000)
            iteration_had_valid_tool = True
            if not _tool_result_is_error(result):
                useful_tool_result_count += 1
            if fn_name == "store_write":
                _record_store_write(this_turn_store_writes, fn_args, result)
            elif fn_name == "get_context":
                attribution = _context_attribution_from_result(result)
                if attribution is not None:
                    context_id, details = attribution
                    resolved_context_attribution[context_id] = details
            # A store_write that neither saved an entry nor staged a report
            # cannot back a claim that something was recorded.
            if fn_name != "store_write" or this_turn_store_writes or _is_staged_write(result):
                executed_tool_names.add(fn_name)

            if verbose:
                loggable = redact_image_bytes_for_log(result)
                preview = loggable[:300] + "..." if isinstance(loggable, str) and len(loggable) > 300 else loggable
                print(f"  [result] {preview}")

            tool_calls_normalized.append({
                "name":          fn_name,
                "arguments":     fn_args,
                "id":            block.id,
                "result":        result,
                "user_message":  user_message_text,
                "thinking_text": thinking_text,
            })

            if tool_log_path is not None:
                _append_tool_log(
                    path=tool_log_path,
                    tool_name=fn_name,
                    arguments=fn_args,
                    result=redact_image_bytes_for_log(result),
                    duration_ms=duration_ms,
                    user_message=user_message_text,
                    thinking_text=thinking_text,
                    iteration=iteration,
                )

        # Sanitize captured assistant content before persistence: malformed
        # tool_use blocks are rewritten to text so the next messages.create
        # call does not replay a name that is not in the declared tools
        # parameter. This also prevents the malformed name from poisoning
        # later user turns (messages persists across SessionRunner turns).
        replay_safe_blocks = (
            _sanitize_assistant_blocks_for_replay(assistant_blocks, known_tool_names)
            if iteration_had_malformed else assistant_blocks
        )
        messages.append({
            "role":           "assistant",
            "tool_calls":     tool_calls_normalized,
            "content_blocks": replay_safe_blocks,
        })

        # Track only iterations where every tool_use was malformed — a mixed
        # iteration (one valid call, one malformed) still shows the model is
        # mostly recovering and should not count as a wasted retry.
        if iteration_had_malformed and not iteration_had_valid_tool:
            consecutive_malformed_iterations += 1
            if consecutive_malformed_iterations > _MAX_MALFORMED_TOOL_RETRIES:
                final = _format_malformed_giveup_message(
                    last_malformed_diagnostic, tool_log_path,
                )
                messages.append({"role": "assistant", "content": final})
                if verbose:
                    print(f"\n{'='*60}\nOPAL: {final}")
                return final, this_turn_store_writes, latest_user_objective
        else:
            consecutive_malformed_iterations = 0

    # Iteration budget exhausted. If no tool call ever returned a usable
    # result, fall back to the historical sentinel — there is nothing to
    # synthesize from. Otherwise make one tool-disabled call so the assistant
    # turn carries a real answer.
    if useful_tool_result_count == 0:
        local_upload_response = _local_attachment_public_url_response(latest_user_objective)
        if local_upload_response is not None:
            messages.append({"role": "assistant", "content": local_upload_response})
            return (
                local_upload_response,
                this_turn_store_writes,
                latest_user_objective,
            )
        return (
            _MAX_ITERATIONS_NO_PROGRESS_SENTINEL,
            this_turn_store_writes,
            latest_user_objective,
        )

    final = _force_final_synthesis(
        client,
        system_prompt=system_prompt,
        messages=messages,
        anthropic_tools=anthropic_tools,
        max_tokens=max_output_tokens,
        reasoning_effort=reasoning_effort,
        source_label=source_label,
        model=model,
    )
    final = _select_response_for_caller(final, response_selector)
    if _promises_persistence_without_store_write(
        final, executed_tool_names, known_tool_names,
    ):
        final = _remove_unfulfilled_persistence_claims(final)
    final = _surface_stored_content_if_needed(final, this_turn_store_writes)
    final = _surface_stored_provenance_if_needed(final, this_turn_store_writes)
    final = _surface_stored_attribution_if_needed(
        final,
        this_turn_store_writes,
        resolved_context_attribution,
    )
    messages.append({"role": "assistant", "content": final})
    if verbose:
        print(f"\n{'='*60}\nOPAL (forced synthesis after budget exhausted): {final}")
    return final, this_turn_store_writes, latest_user_objective


def _select_response_for_caller(
    terminal_response: str,
    response_selector: Callable[[str], str] | None,
) -> str:
    if response_selector is None:
        return terminal_response
    selected_response = response_selector(terminal_response)
    if not isinstance(selected_response, str):
        raise TypeError("agent_loop response_selector must return a string.")
    return selected_response


def _build_api_messages(messages: list[dict]) -> list:
    """Convert normalized messages to Anthropic API format."""
    api_msgs = []
    for msg in messages:
        if msg["role"] == "user":
            api_msgs.append(msg)
        elif msg["role"] == "assistant" and "tool_calls" in msg:
            # Prefer the verbatim block list captured from the API response —
            # it preserves thinking blocks (with signatures) and any text.
            # Fall back to reconstructing from tool_calls if not present.
            if "content_blocks" in msg:
                content = msg["content_blocks"]
            else:
                content = [
                    {
                        "type": "tool_use",
                        "id":    tc["id"],
                        "name":  tc["name"],
                        "input": tc["arguments"],
                    }
                    for tc in msg["tool_calls"]
                ]
            api_msgs.append({"role": "assistant", "content": content})
            # Next user turn: tool_results for valid dispatched tools first
            # (so Anthropic's tool protocol still sees tool_result blocks
            # immediately following the assistant's tool_use blocks), then a
            # trailing text block per malformed entry carrying the corrective
            # directive. Malformed entries do NOT emit a tool_result because
            # their tool_use block was sanitized to text in the assistant
            # message above — there is no tool_use_id left to pair with.
            corrective_texts: list[dict] = []
            tool_results: list[dict] = []
            for tc in msg["tool_calls"]:
                if tc.get("is_malformed"):
                    corrective_texts.append({
                        "type": "text",
                        "text": tc.get("result", ""),
                    })
                    continue
                if "result" in tc:
                    tr = {
                        "type": "tool_result",
                        "tool_use_id": tc["id"],
                        "content": tc["result"],
                    }
                    if tc.get("is_error"):
                        tr["is_error"] = True
                    tool_results.append(tr)
            # tool_result blocks must immediately follow the assistant's
            # tool_use blocks per Anthropic's tool protocol; corrective text
            # for sanitized malformed entries trails after so a mixed
            # iteration (one valid tool + one malformed) still passes the
            # provider's "tool_result immediately follows tool_use" check.
            user_blocks = tool_results + corrective_texts
            if user_blocks:
                api_msgs.append({"role": "user", "content": user_blocks})
        elif msg["role"] == "assistant":
            api_msgs.append(msg)
    return api_msgs


def _most_recent_user_text(messages: list[dict]) -> str:
    """Return the most recent user-role message's text, walking backwards.

    Used as the 'driving question' field on tool-call provenance. On the
    first iteration of an agent loop this is the original goal; on later
    iterations it's typically a tool_result blob (we summarize it).
    """
    for msg in reversed(messages):
        if msg.get("role") != "user":
            continue
        content = msg.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            # tool_result blocks from a prior iteration
            chunks = []
            for b in content:
                if isinstance(b, dict) and b.get("type") == "tool_result":
                    chunks.append(str(b.get("content", "")))
            if chunks:
                joined = " | ".join(chunks)
                return f"[tool_results: {joined[:500]}]"
        return ""
    return ""


def redact_image_bytes_for_log(result: str | list) -> str | list:
    """Strip base64 image payloads out of a tool result before it reaches
    a log file or verbose console output.

    Most tool results are a plain JSON string and pass through unchanged.
    inspect_image(op='vision') is the one executor that returns a list of
    Anthropic content blocks (text + a base64-encoded image) so the model
    can see real pixels -- that raw value is exactly what must keep
    flowing to the API for the conversation to work, but it must never be
    what lands in a persisted log or gets printed to a terminal. Only the
    image block's `data` field is replaced; everything else, including the
    accompanying text block, is preserved as-is.
    """
    if not isinstance(result, list):
        return result
    redacted = []
    for block in result:
        if isinstance(block, dict) and block.get("type") == "image":
            source = block.get("source", {})
            data_length = len(source.get("data", ""))
            redacted.append({
                **block,
                "source": {**source, "data": f"<redacted, {data_length} base64 chars>"},
            })
        else:
            redacted.append(block)
    return redacted


def _append_tool_log(
    *,
    path: Path,
    tool_name: str,
    arguments: dict,
    result: str | list,
    duration_ms: int,
    user_message: str,
    thinking_text: str,
    iteration: int,
) -> None:
    """Append one JSONL line to the per-workspace tool execution audit log."""
    path.parent.mkdir(parents=True, exist_ok=True)
    event = {
        "timestamp":     datetime.now().isoformat(),
        "iteration":     iteration,
        "tool_name":     tool_name,
        "arguments":     arguments,
        "result":        result,
        "duration_ms":   duration_ms,
        "user_message":  user_message,
        "thinking_text": thinking_text,
    }
    with open(path, "a") as f:
        f.write(json.dumps(event) + "\n")
        f.flush()


def _capture_assistant_blocks(blocks) -> list[dict]:
    """Serialize SDK content blocks into JSON-safe dicts that round-trip
    correctly through messages.create on the next iteration. Thinking blocks
    carry their signature; redacted_thinking carries opaque data; tool_use
    keeps id/name/input; text keeps text."""
    out = []
    for b in blocks:
        if b.type == "thinking":
            out.append({
                "type":      "thinking",
                "thinking":  b.thinking,
                "signature": b.signature,
            })
        elif b.type == "redacted_thinking":
            out.append({"type": "redacted_thinking", "data": b.data})
        elif b.type == "tool_use":
            out.append({
                "type":  "tool_use",
                "id":    b.id,
                "name":  b.name,
                "input": b.input,
            })
        elif b.type == "text":
            out.append({"type": "text", "text": b.text})
        # Unknown block types are dropped intentionally — surfacing them
        # silently could let model output drift past schema. Add cases as
        # the SDK gains new block types.
    return out


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def llm_available() -> bool:
    """Check the provider's credentials; for Bedrock, run ``aws sso login`` if the token expired."""
    if _current_workspace_llm() is not None:
        return True
    if _require_workspace_credential() and not _in_server_work():
        return False
    if _llm_provider() == "anthropic":
        return bool(os.getenv("ANTHROPIC_API_KEY"))

    # Bearer token path: no SSO check needed.
    if os.getenv("AWS_BEARER_TOKEN_BEDROCK"):
        return True

    # If project config requires bearer token, do not fall back to SSO.
    if _require_bearer_token():
        return False

    import subprocess
    import botocore.session

    profile = _BEDROCK_PROFILE
    if not profile:
        return False
    try:
        session = botocore.session.Session(profile=profile)
        session.get_credentials().get_frozen_credentials()
        return True
    except Exception:
        pass

    # Token expired or missing — attempt interactive SSO login
    try:
        subprocess.run(
            ["aws", "sso", "login", "--profile", profile],
            check=True,
            timeout=120,
        )
        # Verify after login
        session = botocore.session.Session(profile=profile)
        session.get_credentials().get_frozen_credentials()
        return True
    except Exception:
        return False


def get_api_call_count() -> int:
    with _COUNTER_LOCK:
        return api_call_counter


def get_token_counts() -> dict:
    with _COUNTER_LOCK:
        if reasoning_token_counter is None:
            reasoning_pct = None
        else:
            reasoning_pct = f"{reasoning_token_counter / max(output_token_counter, 1) * 100:.1f}%"
        return {
            "input_tokens": input_token_counter,
            "output_tokens": output_token_counter,
            "reasoning_tokens": reasoning_token_counter,
            "total_tokens": input_token_counter + output_token_counter,
            "reasoning_pct": reasoning_pct,
        }
