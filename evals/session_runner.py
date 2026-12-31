"""
Session Runner — one conversation from OPAL's side, driven by the real
tool-calling agent loop.

This is the single place that produces an OPAL response for a user turn.
Everything non-MCP should go through it: the CLI harness, the sprint
simulator, and any future local driver. The only production path that
doesn't use SessionRunner is the MCP server itself, because the wire
boundary (FastMCP decorators) sits outside the agent loop — the outer
LLM is Claude Chat, running in Anthropic infrastructure, not in this
process.

The sim mimics that outer loop using Opus via core_utils.agent_loop, with
the same TOOL_DEFINITIONS, the same session-wrapped executors, and the
same project_instructions.md as the system prompt. That's the closest
we can get without pretending this process is Claude Chat itself.

Why this matters: before SessionRunner existed, the simulator's "OPAL"
was a single-shot `llm_call` with no tools. It measured "what a prompted
LLM hallucinates OPAL would say," not what OPAL actually does. Every
sprint-grade signal was contaminated. SessionRunner closes that gap.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from opal.distributed.federation_access import unverified_caller
from opal.distributed.federation_readers import shared_work
from opal.agentic_analysis.artifact_contracts import artifact_completion_corrective
from opal.core_utils import agent_loop, server_llm_scope
from opal.tool_executors import (
    SESSION_LIFECYCLE_TOOL_NAMES,
    TOOL_DEFINITIONS,
    build_tool_executors,
    wrap_for_session,
)
from opal.workspace import WorkspaceContext

log = logging.getLogger(__name__)


def _render_system_prompt(
    instructions_template: str,
    workspace_id: str,
    user_id: str,
) -> str:
    """Substitute the FILL_IN placeholders in project_instructions.md.

    Claude Chat reads this file with the user pasting their IDs in; the
    runner does the same substitution programmatically. Fails loudly if
    the template doesn't contain the expected placeholders — drift there
    is exactly the kind of silent divergence we're trying to eliminate.
    """
    required = ["FILL_IN_YOUR_WORKSPACE_ID", "FILL_IN_YOUR_USER_ID"]
    missing = [p for p in required if p not in instructions_template]
    if missing:
        raise ValueError(
            f"project_instructions.md is missing expected placeholders "
            f"{missing}. Update the template or the SessionRunner "
            f"substitution logic — they must stay aligned."
        )
    return (
        instructions_template
        .replace("FILL_IN_YOUR_WORKSPACE_ID", workspace_id)
        .replace("FILL_IN_YOUR_USER_ID", user_id)
    )


class SessionRunner:
    """Runs one OPAL-side conversation for a (workspace, user) pair.

    Usage:
        runner = SessionRunner(workspace, user_id="jeff",
                               data_dir=..., schema_dir=...,
                               instructions_path=...)
        greeting = runner.start()          # may be None on first ever session
        for user_msg in input_messages:
            response = runner.turn(user_msg)
            if runner.session_closed:
                break
        runner.end()                       # safe to call even if already closed

    Each turn invokes core_utils.agent_loop with the production tool set,
    writing every tool call (full args + full result) to the session file.
    Bye detection closes the session from inside turn() — subsequent
    turns raise.
    """

    def __init__(
        self,
        workspace: WorkspaceContext,
        user_id: str,
        *,
        data_dir: str,
        schema_dir: str,
        instructions_path: str | Path,
        verbose: bool = False,
        max_iterations: int = 10,
        conversation_id: str = "default",
    ):
        self._workspace = workspace
        from opal.knowledge.knowledge_store import KnowledgeStore
        self._federation_store = workspace.store if isinstance(workspace.store, KnowledgeStore) else None
        workspace.session_mgr.enable_automatic_review()
        self._user_id = user_id
        self._conversation_id = conversation_id
        self._conversation_arguments = {"conversation_id": conversation_id} if conversation_id != "default" else {}
        self._verbose = verbose
        self._max_iterations = max_iterations
        self._tool_log_path = workspace.root / "tool_executions.jsonl"

        all_executors = build_tool_executors(
            workspace.store,
            data_dir=data_dir,
            schema_dir=schema_dir,
            project_config=getattr(workspace, "project_config", None),
        )
        public_tool_names = {
            definition["function"]["name"]
            for definition in TOOL_DEFINITIONS
        }
        raw_executors = {
            name: executor
            for name, executor in all_executors.items()
            if name in public_tool_names
        }
        self._executors = wrap_for_session(
            raw_executors,
            store=workspace.store,
            session_mgr=workspace.session_mgr,
            user_id=user_id,
            conversation_id=conversation_id,
            data_dir=data_dir,
        )

        instructions_template = Path(instructions_path).read_text()
        self._system_prompt = _render_system_prompt(
            instructions_template, workspace.workspace_id, user_id,
        )

        self._messages: list[dict] = []
        self._started = False
        self._closed = False
        self._start_greeting: str | None = None
        self._idle_requested = False
        self._end_requested = False
        self._declared_assistant_response: str | None = None

    @property
    def user_id(self) -> str:
        return self._user_id

    @property
    def workspace_id(self) -> str:
        return self._workspace.workspace_id

    @property
    def session_closed(self) -> bool:
        return self._closed

    @property
    def session_id(self) -> str | None:
        """Currently-active SessionManager-minted session_id for this user.

        Returns the same UTC-timestamp string SessionFileWriter writes into
        every event in this session's JSONL file and into the
        metadata.session_id field on every intent_review-produced entry.
        Returns None before start() runs or after end() has finalized the
        lifecycle. Surfaced for callers (notably the sprint simulator) that
        need to scope post-session work to entries created by THIS session,
        independent of which other sessions completed during the same wall
        clock window."""
        return self._workspace.session_mgr.active_session_id(self._user_id, **self._conversation_arguments)

    def _check_transport(self):
        if self._federation_store is None:
            return
        with self._federation_store.locked():
            if self._federation_store._index.has_protected_editions():
                self._messages.clear()
                self._start_greeting = None
                raise PermissionError("Workspace unavailable on this transport")

    @unverified_caller()
    def start(self) -> str | None:
        """Open the session. Returns the greeting, or None if no prior history."""
        if self._started:
            raise RuntimeError(f"Session already started for {self._user_id}.")
        self._check_transport()
        self._started = True
        with server_llm_scope(self.workspace_id):
            self._start_greeting = self._workspace.session_mgr.start_session(self._user_id, **self._conversation_arguments)
        return self._start_greeting

    @shared_work
    def turn(self, user_message: str) -> str:
        """Process one user message, return OPAL's response.

        Raises if called before start() or after the session has closed
        (via explicit end()). A simulated session is development work, so its
        LLM calls, and the intent review of the session, use the server's
        credential (ADR-022).
        """
        with server_llm_scope(self.workspace_id):
            return self._turn(user_message)

    def _turn(self, user_message: str) -> str:
        if not self._started:
            raise RuntimeError(f"Session not started for {self._user_id}. Call start() first.")
        if self._closed:
            raise RuntimeError(f"Session for {self._user_id} is already closed.")

        self._check_transport()
        prepared_updates = self._workspace.session_mgr.record_user_turn(
            self._user_id, user_message, **self._conversation_arguments)
        from opal.agentic_analysis.context_execution import initial_context, context_message
        packet = initial_context(self._workspace.store, self._user_id, user_message)
        self.last_context_packet = packet
        self._messages = _bounded_completed_history(self._messages)
        received = _with_prepared_updates(user_message, prepared_updates)
        user_record = {"role": "user", "content": received}
        self._messages.append(user_record)
        user_record['content'] = received + '\n\n' + context_message(packet)
        self._record_context_packet('initial')
        self._declared_assistant_response = None
        current_turn_start = len(self._messages)

        try:
            response = agent_loop(
                system_prompt=self._system_prompt,
                messages=self._messages,
                tools=TOOL_DEFINITIONS,
                tool_executor=self._execute_tool,
                max_iterations=self._max_iterations,
                verbose=self._verbose,
                tool_log_path=self._tool_log_path,
                completion_check=artifact_completion_corrective,
                response_selector=self._select_canonical_response,
            )
        except Exception as error:
            packet['trace']['execution_error'] = type(error).__name__
            self._record_context_packet('failed')
            raise
        finally:
            user_record['content'] = received
        from opal.agentic_analysis.context_execution import record_context_use
        record_context_use(packet, final_answer=response or '')
        self._record_context_packet('completed')
        self._align_current_turn_history(current_turn_start, response)

        # agent_loop appends the assistant message into self._messages as it
        # runs. We still record it at the session-manager level so the
        # session log reflects the turn boundary.
        self._workspace.session_mgr.record_assistant_turn(self._user_id, response or "", **self._conversation_arguments)
        if self._idle_requested:
            self._workspace.session_mgr.mark_idle(self._user_id, **self._conversation_arguments)
            self._idle_requested = False
        if self._end_requested:
            self.end()
        return response

    def _record_context_packet(self, phase):
        recorder = getattr(self._workspace.session_mgr, 'record_context_packet', None)
        if recorder is not None:
            recorder(self._user_id, self.last_context_packet, phase=phase, **self._conversation_arguments)

    def _select_canonical_response(self, terminal_response: str) -> str:
        """Consume the latest declaration so a corrective pass can replace it."""
        declared_response = self._declared_assistant_response
        if declared_response is None:
            return terminal_response
        self._declared_assistant_response = None
        return declared_response

    def _align_current_turn_history(self, current_turn_start: int, response: str) -> None:
        """Keep the current turn's plain assistant history aligned with persistence."""
        current_turn_messages = self._messages[current_turn_start:]
        for message in reversed(current_turn_messages):
            if message.get("role") != "assistant" or "tool_calls" in message:
                continue
            message["content"] = response
            return
        self._messages.append({"role": "assistant", "content": response})

    def end(self) -> None:
        """Close the session. Idempotent. Intent review dispatches async;
        the result lands in the knowledge store, not here."""
        if self._closed:
            return
        self._closed = True
        with server_llm_scope(self.workspace_id):
            self._workspace.session_mgr.end_session(self._user_id, **self._conversation_arguments)

    # ------------------------------------------------------------------
    # Tool dispatch
    # ------------------------------------------------------------------

    def _execute_tool(self, name: str, arguments: dict) -> str:
        """Dispatch a tool call from agent_loop to the wrapped executor.

        Unknown tools are a loud error: if the outer LLM hallucinates a
        tool that isn't in TOOL_DEFINITIONS it's a real bug worth seeing,
        not something to paper over.
        """
        lifecycle_result = self._execute_lifecycle_tool(name, arguments)
        if lifecycle_result is not None:
            return lifecycle_result

        executor = self._executors.get(name)
        if executor is None:
            raise KeyError(
                f"Unknown tool '{name}' — not in TOOL_DEFINITIONS. "
                f"Known tools: {sorted(self._executors.keys())}"
            )
        return executor(**arguments)

    def _execute_lifecycle_tool(self, name: str, arguments: dict) -> str | None:
        if name not in SESSION_LIFECYCLE_TOOL_NAMES:
            return None
        if not isinstance(arguments, dict):
            raise ValueError(
                f"Lifecycle tool {name!r} requires an argument object."
            )
        if "user_id" not in arguments:
            raise ValueError(f"Lifecycle tool {name!r} requires user_id.")

        requested_user = arguments["user_id"]
        if requested_user != self._user_id:
            raise ValueError(
                f"SessionRunner is scoped to {self._user_id!r}, not "
                f"{requested_user!r}."
            )
        if name == "session_start":
            result = json.dumps({
                "greeting": self._start_greeting,
                "message": "SessionRunner already opened this session.",
            })
        elif name == "session_record_turn":
            self._capture_declared_assistant_response(arguments)
            result = json.dumps({
                "recorded": True,
                "message": "SessionRunner records turn boundaries automatically.",
            })
        elif name == "session_mark_idle":
            self._idle_requested = True
            result = json.dumps({"status": "idle_pending_assistant_turn"})
        else:
            self._end_requested = True
            result = json.dumps({"status": "close_pending_assistant_turn"})

        self._workspace.session_mgr.log_tool_call(
            user_id=self._user_id,
            tool_name=name,
            arguments=dict(arguments),
            result=result,
            duration_ms=0,
            **self._conversation_arguments,
        )
        return result

    def _capture_declared_assistant_response(self, arguments: dict) -> None:
        """Retain the latest declaration after lifecycle user validation."""
        content = arguments.get("content")
        if arguments.get("role") != "assistant":
            return
        if not isinstance(content, str) or not content.strip():
            return
        self._declared_assistant_response = content


def _with_prepared_updates(user_message: str, prepared_updates: str) -> str:
    """The user's message as the agent receives it, followed by any prepared updates the turn's pull showed.

    The pull has already marked them shown, and in production the chat model reads them in
    session_record_turn's result. Here the runner records the turn itself, so it hands them to the agent with
    the message, where they stay in the history as a tool result would.
    """
    if not prepared_updates:
        return user_message
    return (user_message + '\n\nsession_record_turn returned prepared_updates for this turn. Present them as you '
            'would a greeting:\n' + prepared_updates)


def _bounded_completed_history(messages: list[dict]) -> list[dict]:
    # Keep recent dialogue when bulky tool transcripts exceed the prompt budget.
    # Full tool evidence remains in the authoritative unified session log.
    turns = []
    for message in messages:
        if message.get('role') == 'user' or not turns:
            turns.append([])
        turns[-1].append(message)
    recent = turns[-8:]
    full_history = [message for turn in recent for message in turn]
    if len(json.dumps(full_history).encode()) <= 64000:
        return full_history
    recent = [_completed_dialogue(turn) for turn in recent]
    retained = []
    used_bytes = 0
    for turn in reversed(recent):
        size = len(json.dumps(turn).encode())
        if used_bytes + size > 64000:
            break
        retained.append(turn)
        used_bytes += size
    history = []
    for turn in reversed(retained):
        history.extend(turn)
    return history


def _completed_dialogue(turn: list[dict]) -> list[dict]:
    user = next((message for message in turn if message.get('role') == 'user'), None)
    final = next((message for message in reversed(turn)
                  if message.get('role') == 'assistant' and not message.get('tool_calls')
                  and isinstance(message.get('content'), str)), None)
    dialogue = []
    if user is not None:
        dialogue.append(dict(role='user', content=user.get('content', '')))
    if final is not None:
        dialogue.append(dict(role='assistant', content=final['content']))
    return dialogue
