#!/usr/bin/env python3
"""Check that this server can reach Claude with its configured provider and credentials.

The server makes its own Claude calls through the Anthropic API or AWS Bedrock
(OPAL_LLM_PROVIDER). This script loads the repository's .env the way the
systemd unit does, reports the provider, model and which credential variables
are set (names only, never values), and checks that the provider's host
answers over HTTPS. Unless --reachability-only is given, it then sends one
short request through the server's own llm_call, with adaptive thinking on,
and explains a failure in plain words.

With --workspace, it checks that workspace's own credential instead (ADR-022):
the provider and credential its project.yaml names, read from the credentials
directory, or the server's shared credential when it names none.

Entry point: python scripts/check_llm.py [--workspace ID] [--reachability-only] [--env-file PATH]
The one request is a real, billed LLM call, and llm_call records it in the
usage ledger under the configured data root. Exit status 0 means it worked.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CREDENTIAL_VARIABLES = {
    "anthropic": ("ANTHROPIC_API_KEY",),
    "bedrock": ("AWS_BEARER_TOKEN_BEDROCK", "AWS_PROFILE"),
}


def load_env_file(path: Path) -> list[str]:
    """Set KEY=VALUE lines from an .env file that the environment does not already set.

    Returns the names it set. Values already in the environment win, as they
    would for a shell that exported them. Lines may start with `export` and
    values may be quoted; comments and blank lines are skipped.
    """
    if not path.is_file():
        return []
    loaded = []
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.removeprefix("export ").split("=", 1)
        name, value = name.strip(), value.strip().strip("'\"")
        if name and name not in os.environ:
            os.environ[name] = value
            loaded.append(name)
    return loaded


def provider_host(provider: str, region: str) -> str:
    if provider == "anthropic":
        return "api.anthropic.com"
    return f"bedrock-runtime.{region}.amazonaws.com"


def host_answers(host: str) -> tuple[bool, str]:
    """Any HTTP status counts as reachable; only a network failure does not."""
    try:
        with urllib.request.urlopen(f"https://{host}/", timeout=10) as response:
            return True, f"HTTP {response.status}"
    except urllib.error.HTTPError as error:
        return True, f"HTTP {error.code}"
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        return False, str(getattr(error, "reason", error))


def explain_failure(error: Exception, provider: str) -> str:
    """Name the likely cause of a failed request in words an owner can act on."""
    import anthropic

    status = getattr(error, "status_code", None)
    if isinstance(error, RuntimeError) and not isinstance(error, anthropic.AnthropicError):
        return f"Configuration: {error}"
    if isinstance(error, (anthropic.APITimeoutError, anthropic.APIConnectionError)):
        return "Network: the request did not reach the provider. Check outbound HTTPS and any proxy."
    if status == 401:
        return "Credential rejected: the API key or Bedrock token is wrong, expired or revoked."
    if status == 403:
        if provider == "bedrock" and _bedrock_rejected_token(error):
            return "Credential rejected: Bedrock refused the token as malformed, expired or invalid."
        if provider == "bedrock":
            return "Not allowed: the token works but lacks Bedrock access, or the model is not enabled in this region."
        return "Not allowed: the API key works but this account may not use this model."
    if status == 404:
        return "Model not found: check the model name, and for Bedrock that it is enabled in this region."
    if status == 400:
        return "Request refused (400). The provider's message below names the reason, for example billing or an unsupported option."
    if status == 429 or status == 529:
        return "Reachable and accepted, but rate-limited or overloaded right now. Try again shortly."
    return f"Unexpected error ({type(error).__name__})."


def _bedrock_rejected_token(error: Exception) -> bool:
    """Bedrock answers a bad bearer token with 403, not 401; only its message tells the two apart."""
    message = str(error).lower()
    return any(phrase in message for phrase in ("invalid api key", "security token", "bearer token", "expired"))


def workspace_project_dir(workspace_id: str) -> Path:
    """The distro folder when the workspace has one, else the root config it falls back to."""
    distro = REPO_ROOT / "distros" / workspace_id
    return distro if (distro / "project.yaml").is_file() else REPO_ROOT


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workspace", help="check this workspace's own credential instead of the server's")
    parser.add_argument("--reachability-only", action="store_true", help="check the provider's host only; no LLM call")
    parser.add_argument("--env-file", type=Path, default=REPO_ROOT / ".env", help="the .env to load (default: the repo's)")
    args = parser.parse_args()

    loaded = load_env_file(args.env_file)
    sys.path.insert(0, str(REPO_ROOT / "src"))
    from opal import core_utils
    from opal.project_config import ProjectConfig

    print(f"env file:     {args.env_file} ({len(loaded)} variables loaded)")
    project_config = None
    if args.workspace:
        project_dir = workspace_project_dir(args.workspace)
        print(f"workspace:    {args.workspace} (config {project_dir / 'project.yaml'})")
        project_config = ProjectConfig(str(project_dir))
    try:
        with core_utils.workspace_llm_scope(args.workspace, project_config):
            return check_current_credential(core_utils, args.reachability_only)
    except RuntimeError as error:
        print(f"FAIL: Configuration: {error}")
        return 1


def check_current_credential(core_utils, reachability_only: bool) -> int:
    """Report and test whichever credential the current workspace scope selects."""
    workspace_llm = core_utils._current_workspace_llm()
    provider = workspace_llm.provider if workspace_llm else core_utils._llm_provider()
    region = (workspace_llm.region if workspace_llm else None) or core_utils._BEDROCK_REGION
    model = core_utils._BEDROCK_MODEL
    if provider == "anthropic":
        model = core_utils._api_model_id(model)
    print(f"provider:     {provider}")
    print(f"model:        {model}")
    if provider == "bedrock":
        print(f"region:       {region}")
    if workspace_llm is not None:
        print(f"credential:   the workspace's own, {workspace_llm.credential!r}")
    else:
        for name in CREDENTIAL_VARIABLES[provider]:
            print(f"credential:   {name} {'is set' if os.getenv(name) else 'is not set'}")

    host = provider_host(provider, region)
    reachable, detail = host_answers(host)
    print(f"reachable:    {host} {'answers' if reachable else 'does not answer'} ({detail})")
    if not reachable:
        print("FAIL: the provider's host cannot be reached from this machine. Check outbound HTTPS and any proxy.")
        return 1
    if reachability_only:
        print("OK: the provider's host answers. No LLM call was made.")
        return 0

    started = time.monotonic()
    try:
        reply = core_utils.llm_call("Reply with the single word: ok", reasoning_effort="high", max_output_tokens=4096)
    except Exception as error:  # noqa: BLE001 - every failure is reported, then the script exits non-zero
        print(f"FAIL: {explain_failure(error, provider)}")
        print(f"      {type(error).__name__}: {str(error)[:300]}")
        return 1
    print(f"OK: {provider} answered in {time.monotonic() - started:.1f}s: {reply.strip()[:40]!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
