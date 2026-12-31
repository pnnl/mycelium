"""Run one LLM-driven background investigation against a TaskScope and
write the resulting finding plus an audit-only Jupyter notebook to the
workspace.

Strategy: hand the agent its goal and the production analysis tools, then
let agent_loop drive — the LLM sees each intermediate tool result and
decides what to call next, so we do not pre-plan the execution graph. When
the agent writes a finding via store_write, render the message trail as a
Jupyter notebook at {workspace_root}/notebooks/{task_id}.ipynb and stamp the
finding's metadata with task_id, notebook_path, and tool_chain so retrieval
tools can locate the audit transcript without scanning disk. If the agent does
not call store_write, the notebook remains the audit trail but no durable
finding is created.

Entry points:
  TaskScope                       dataclass describing what to investigate.
  BackgroundInvestigator.investigate(scope)
                                  drive one investigation end-to-end.
  BackgroundInvestigator.investigate_all(scopes)
                                  run a batch with error isolation.
  BackgroundInvestigator.for_planning(capability, check)
                                  bind one workspace-scoped worker grant.

Attribution policy (per ADR-008): explicit scopes (user-triggered) flip
source_user to the reader and stamp metadata.system_generated=True;
inferred scopes (system-spotted) keep source_user='system' and stamp
metadata.pending_review=True plus metadata.derived_from_user=<consumer>.
The reader is the person whose view of the store the investigation reads
with: `requested_by` when someone asked on the owner's behalf, else the
consumer. Delivery, which the worker writes, always goes to the consumer.
Planned jobs use only workspace-shared evidence. They preserve the real
requester separately from the beneficiary, including on the initial write.
"""

import json
import logging
import secrets
from copy import copy
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from opal.distributed.federation_readers import shared_basis, shared_work
from opal.core_utils import agent_loop, redact_image_bytes_for_log
from opal.knowledge import planning_report

log = logging.getLogger(__name__)


@dataclass
class TaskScope:
    """Description of one background investigation: what to investigate,
    who benefits, what data is needed, and whether the user asked
    explicitly or the system inferred the task. The LLM decides HOW to
    execute at run time. Produced by bounded recorded-session review, persisted as a
    background_task entry with pending_investigation=True, and executed
    by the background worker. Session startup never executes queue work.
    """
    description: str
    consumer: str            # user_id of the person who benefits
    benefit: str             # why this matters, phrased for the consumer
    required_data: list[str] # entry_ids the executor needs (may be empty)
    estimated_cost: str      # "light" / "moderate" / "heavy"
    source: str              # "explicit" (user-tagged) or "inferred" (implicit)
    requested_by: str | None = None  # who asked, when that is not the consumer
    imported_trial: bool = False     # requires pinned trial inputs on the confined execution route


def investigation_reader(scope) -> str:
    """The person whose view the investigation reads with and who an explicit request credits: who asked, else the owner.

    Read with getattr because test doubles stand in for TaskScope without requested_by; every production caller builds a TaskScope.
    """
    return getattr(scope, "requested_by", None) or scope.consumer


_SYSTEM_PROMPT = """\
You are a background investigator. You have an investigation goal and a
workspace-resolved set of specialist tools. Plan and execute.

Evidence contract:
- Treat provided datasets as authoritative inputs. Do not repair, regenerate,
  normalize, transform, or substitute a dataset unless the task scope explicitly
  asks for that operation. If you create a derived file, report it as a
  pending-review artifact and do not treat it as a replacement for the original.
- Resolve named entities from the workspace's own annotation and identifier
  columns before consulting providers or model knowledge. A workspace mapping
  outranks an external or remembered mapping. If the requested table has only
  systematic identifiers, inspect the workbook's other sheets and available
  annotation tables for the symbol-to-identifier mapping before declaring it
  unavailable. A missing symbol column is not evidence that the entity is absent.
  If the mapped entity is absent
  from the requested table, report the absence; never substitute another entity.
- For functional-family counts, resolve the codes actually present against
  annotated definitions or the relevant reference provider. A remembered subset
  of ontology codes does not establish exhaustive coverage. Report unresolved
  classifications explicitly instead of presenting a partial count as complete.
- Follow the constraints supplied with the enabled specialist capabilities.
- Ground every conclusion in tool output and preserve material uncertainty,
  provenance, validation state, and source links.

When you have a result, write it via `store_write` with:
  entry_type    = "finding"
  source_user   = "system"
  derived_from  = comma-separated EXISTING knowledge-store entry IDs only.
                  Never pass a filename or path. When the source is only a raw
                  workspace file with no dataset entry, omit derived_from and
                  name the file precisely in content instead.
  content       = a precise, structured finding citing actual values from
                  tool outputs, with material caveats and provenance.
  metadata_json = a JSON string with at least:
                    {"tldr": "<3-10 line conclusion-first summary, max ~500 chars>"}
                  The tldr is the ONLY thing other agents will read when
                  ranking findings in retrieval. Lead with the conclusion
                  and the key entities (specific identifiers, categories,
                  mechanisms, and effect sizes). If the tldr omits the
                  conclusion, the finding becomes invisible to retrieval.

Do not fabricate results. If a tool errors, report that as the finding."""


def _system_prompt(workspace_instructions: list[str] | None) -> str:
    instructions = [
        instruction.strip()
        for instruction in (workspace_instructions or [])
        if isinstance(instruction, str) and instruction.strip()
    ]
    if not instructions:
        return _SYSTEM_PROMPT

    rendered = "\n".join(f"- {instruction}" for instruction in instructions)
    return f"{_SYSTEM_PROMPT}\n\nWorkspace-specific constraints:\n{rendered}"


def _defined_tool_names(tool_definitions: list[dict]) -> frozenset[str]:
    """Return valid function names from the investigator's advertised surface."""
    names: set[str] = set()
    for definition in tool_definitions:
        function = definition.get("function")
        if not isinstance(function, dict):
            continue
        name = function.get("name")
        if isinstance(name, str) and name:
            names.add(name)
    return frozenset(names)


# ---------------------------------------------------------------------------
# Notebook rendering — folded in here because the investigator is the only
# producer.  Extract to a sibling module if a second producer ever appears.
# ---------------------------------------------------------------------------

def _mint_task_id() -> str:
    """Stable, sortable task identifier. Format: task_<utc-iso8601>_<8hex>.

    Sortable by timestamp; collision-resistant via the suffix (32 bits =
    ~4B values; >100 ids per second per workspace would still be safe).
    Cross-workspace federation will lift this into
    `{workspace_id}/{user_id}/{task_id}` at federation time without re-keying.
    """
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"task_{ts}_{secrets.token_hex(4)}"


def _summarize_result(result: Any, max_len: int = 200) -> str:
    """One-line summary of a tool result for ipynb text/plain output."""
    s = result if isinstance(result, str) else str(result)
    flat = s.replace("\n", " ").strip()
    return flat if len(flat) <= max_len else flat[: max_len - 3] + "..."


def _render_cell_source(name: str, args: dict) -> list[str]:
    """Render a tool call as readable code-cell source.

    Special case `run_python`: the `code` argument *is* the Python source
    the agent ran. Embed it verbatim so a human (or another LLM) reading
    the notebook sees executable Python, not a JSON-encoded string-of-
    Python wrapped inside a fake function call. Indentation is preserved
    because we don't transform the string.

    For every other tool, render a multi-line function call. Both forms
    are prefixed with `# tool: <name>` so the tool name is visible in the
    rendered cell without inspecting cell metadata.
    """
    if name == "run_python":
        code = (args or {}).get("code", "") or ""
        other = {k: v for k, v in (args or {}).items() if k != "code"}
        # Other args (timeout_s, etc.) become a comment header.
        if other:
            other_str = ", ".join(f"{k}={json.dumps(v)}" for k, v in other.items())
            header = f"# tool: run_python  ({other_str})\n"
        else:
            header = "# tool: run_python\n"
        body = code.strip("\n")
        if not body:
            return [header]
        # Split into lines so notebook viewers honour line-by-line rendering.
        lines = [header, "\n"]
        for ln in body.splitlines(keepends=True):
            lines.append(ln if ln.endswith("\n") else ln + "\n")
        # Strip trailing newline padding to keep the cell tight.
        while lines and lines[-1] == "\n":
            lines.pop()
        return lines

    # Other tools: function-call rendering. Multi-line if args are long.
    if not args:
        return [f"# tool: {name}\n", f"{name}()\n"]
    rendered = [(k, json.dumps(v)) for k, v in args.items()]
    total_len = sum(len(k) + len(v) for k, v in rendered)
    if total_len <= 80 and len(rendered) <= 2:
        body = f"{name}(" + ", ".join(f"{k}={v}" for k, v in rendered) + ")\n"
        return [f"# tool: {name}\n", body]
    lines = [f"# tool: {name}\n", f"{name}(\n"]
    for k, v in rendered:
        lines.append(f"    {k}={v},\n")
    lines.append(")\n")
    return lines


def _render_cell_outputs(name: str, result: Any, step: int) -> list[dict]:
    """Render a tool result as notebook cell outputs.

    Special case `run_python`: the result is `{stdout, stderr, error?}`.
    Map stdout to a `stream(name='stdout')` output and stderr to
    `stream(name='stderr')` so the notebook viewer shows them naturally
    (not as a JSON blob). On error, also include the error payload.

    For other tools, attach the full result as `application/json` (when
    parseable) plus a one-line `text/plain` summary, so the structured
    data is available to chat-tier readers without truncation while the
    rendered cell stays scannable.
    """
    if name == "run_python":
        try:
            payload = json.loads(result) if isinstance(result, str) else result
        except (json.JSONDecodeError, TypeError):
            payload = None

        if isinstance(payload, dict):
            outs: list[dict] = []
            stdout = payload.get("stdout")
            stderr = payload.get("stderr")
            err    = payload.get("error")
            if stdout:
                outs.append({"output_type": "stream", "name": "stdout",
                             "text": [stdout]})
            if stderr:
                outs.append({"output_type": "stream", "name": "stderr",
                             "text": [stderr]})
            if err:
                outs.append({
                    "output_type":  "error",
                    "ename":        "ToolError",
                    "evalue":       str(err),
                    "traceback":    [str(err)],
                })
            if not outs:
                # Empty payload — show the raw JSON so the cell isn't blank.
                outs.append({"output_type": "stream", "name": "stdout",
                             "text": [json.dumps(payload, indent=1)]})
            return outs
        # Not a dict — fall through to generic handling.

    # Generic: prefer execute_result with application/json; fall back to stream.
    # inspect_image(op='vision') returns a list of content blocks rather than
    # a JSON string (already redacted of raw image bytes by the caller) --
    # treat that the same as parsed JSON rather than falling through to a
    # Python repr() dump.
    parsed = None
    if isinstance(result, str) and result.strip().startswith(("{", "[")):
        try:
            parsed = json.loads(result)
        except (json.JSONDecodeError, ValueError, TypeError):
            parsed = None
    elif isinstance(result, (list, dict)):
        parsed = result

    if parsed is not None:
        # text/plain carries the FULL pretty-printed JSON (not a summary)
        # so any renderer that falls back to text/plain — or any user who
        # expands a truncated cell — sees the actual data, not a stub.
        pretty = json.dumps(parsed, indent=2)
        return [{
            "output_type":     "execute_result",
            "execution_count": step,
            "metadata":        {},
            "data": {
                "application/json": parsed,
                "text/plain":       [pretty],
            },
        }]
    text = result if isinstance(result, str) else str(result)
    return [{"output_type": "stream", "name": "stdout", "text": [text]}]


def _extract_tool_calls_from_messages(messages: list[dict]) -> list[dict]:
    """Pull {name, arguments, result} from an agent_loop message trail.

    Used by the live investigation path (messages are in memory). Results
    are redacted here, once, at the one point where a raw image-bearing
    result (inspect_image(op='vision')) still carries actual base64 pixel
    bytes -- the notebook this feeds is a durable, citable, disk-persisted
    artifact, so those bytes must never reach it.
    """
    out = []
    for msg in messages:
        for tc in msg.get("tool_calls", []) or []:
            out.append({
                "name":      tc.get("name", "?"),
                "arguments": tc.get("arguments", {}) or {},
                "result":    redact_image_bytes_for_log(tc.get("result", "")),
            })
    return out


def _extract_tool_calls_from_log(log_path: Path) -> list[dict]:
    """Pull {name, arguments, result} from a tool_executions.jsonl file.

    Used by backfill / replay paths when only the on-disk audit log
    survives. Each line has keys {tool_name, arguments, result, iteration,
    timestamp, duration_ms, thinking_text, user_message}.
    """
    out = []
    for line in log_path.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        out.append({
            "name":      rec["tool_name"],
            "arguments": rec.get("arguments", {}) or {},
            "result":    rec.get("result", ""),
        })
    return out


def _build_notebook(
    task_id: str,
    scope: TaskScope,
    tool_calls: list[dict],
    finding_entry_id: str | None,
) -> dict:
    """Render a list of tool calls as a Jupyter notebook.

    `tool_calls` is a sequence of {name, arguments, result} dicts. Use
    `_extract_tool_calls_from_messages` for live runs and
    `_extract_tool_calls_from_log` for offline replay/backfill.

    Cells:
      0          markdown — TaskScope description + benefit + task_id
      1..N       code     — one cell per tool call, args rendered as
                            pseudo-Python, result attached as
                            execute_result with application/json + text/plain
      N+1        markdown — pointer to the persisted finding entry (if any)

    The notebook is the canonical artifact for "how was this finding produced":
    citable by task_id, drilled into per-cell, no truncation of tool results.
    """
    cells: list[dict] = []

    # ---- Cell 0: Audit-only disclaimer ----
    cells.append({
        "cell_type": "markdown",
        "id":        "audit_disclaimer",
        "metadata":  {"opal": {"role": "disclaimer"}},
        "source": [
            "> ⚠️ **Audit transcript — DO NOT RUN.**\n",
            ">\n",
            "> This notebook is a record of an Agent's background execution "
            "and provided for auditability. DO NOT run / run-all as the "
            "steps are designed for execution by an Agent in a "
            "pre-configured environment.\n",
            ">\n",
            "> Non-`run_python` cells are pseudo-Python representations of "
            "OPAL tool calls (no importable functions). `run_python` cells "
            "ran in the agent's sandboxed subprocess, not in a Jupyter "
            "kernel — cells do not share kernel state.\n",
        ],
    })

    # ---- Cell 1: TaskScope ----
    src = [f"## Investigation goal\n\n{scope.description}\n"]
    if scope.benefit:
        src.append(f"\n## Why this matters\n\n{scope.benefit}\n")
    src.append(
        "\n---\n"
        f"\n- **Consumer:** {scope.consumer}\n"
        f"- **Estimated cost:** {scope.estimated_cost}\n"
        f"- **Source:** {scope.source}\n"
        f"- **Task ID:** `{task_id}`\n"
    )
    cells.append({
        "cell_type": "markdown",
        "id":        "task_scope",
        "metadata":  {"opal": {"role": "task_scope", "task_id": task_id}},
        "source":    src,
    })

    # ---- Code cells: one per tool call ----
    tool_chain: list[str] = []
    for step, tc in enumerate(tool_calls, start=1):
        name   = tc.get("name", "?")
        args   = tc.get("arguments", {}) or {}
        result = tc.get("result", "")
        tool_chain.append(name)

        cells.append({
            "cell_type":       "code",
            "id":              f"step_{step:03d}",
            "execution_count": step,
            "metadata":        {"opal": {"tool": name, "step": step}},
            "source":          _render_cell_source(name, args),
            "outputs":         _render_cell_outputs(name, result, step),
        })

    # ---- Final marker cell ----
    if finding_entry_id:
        cells.append({
            "cell_type": "markdown",
            "id":        "finding_link",
            "metadata":  {
                "opal": {
                    "role":     "finding_link",
                    "entry_id": finding_entry_id,
                    "task_id":  task_id,
                },
            },
            "source": [
                f"## Finding\n\nPersisted to knowledge store as entry "
                f"`{finding_entry_id}`. See its `metadata.tldr` for the "
                f"conclusion-first summary and `content` for the full body.\n"
            ],
        })

    return {
        "nbformat":       4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec":    {"name": "python3", "display_name": "Python 3"},
            "language_info": {"name": "python"},
            "opal": {
                "kind":             "audit_transcript",
                "executable":       False,
                "task_id":          task_id,
                "consumer":         scope.consumer,
                "estimated_cost":   scope.estimated_cost,
                "source":           scope.source,
                "finding_entry_id": finding_entry_id,
                "tool_chain":       tool_chain,
            },
        },
        "cells": cells,
    }


# ---------------------------------------------------------------------------
# Investigator
# ---------------------------------------------------------------------------

class BackgroundInvestigator:
    """Drive one investigation per TaskScope using the production tool
    executors and agent_loop. Each instance is bound to one workspace's
    KnowledgeStore and writes its notebooks under that workspace's
    notebooks/ directory.
    """

    def __init__(
        self,
        tool_executors: dict[str, Callable[..., str]],
        tool_definitions: list[dict],
        knowledge_store: Any,
        workspace_instructions: list[str] | None = None,
        finding_content_normalizer: Callable[[str], str] | None = None,
        context_mode: str = "network",
    ):
        if context_mode not in ("none", "solo", "network"):
            raise ValueError("context_mode must be none, solo, or network")
        self._context_mode = context_mode
        self._executors = tool_executors
        self._tool_defs = tool_definitions
        self._allowed_tool_names = _defined_tool_names(tool_definitions)
        self._store = knowledge_store
        # Per-workspace artifact roots. None when knowledge_store is None
        # (component tests that exercise pure logic without disk state).
        if knowledge_store is not None:
            self._workspace_root = Path(knowledge_store.store_path).parent
            self._tool_log_path  = self._workspace_root / "tool_executions.jsonl"
            self._notebooks_dir  = self._workspace_root / "notebooks"
            self._notebooks_dir.mkdir(parents=True, exist_ok=True)
        else:
            self._workspace_root = None
            self._tool_log_path  = None
            self._notebooks_dir  = None
        self.last_final_answer: str | None = None
        self.last_notebook_path: str | None = None
        # The finding this run saved, kept when the run then raises.
        self.last_finding_id: str | None = None
        self.last_tool_chain: list[str] = []
        self.last_audience_basis = {}
        self.last_runtime_seconds: float | None = None
        self._system_prompt = _system_prompt(workspace_instructions)
        self._finding_content_normalizer = finding_content_normalizer
        self._planning = None

    def for_planning(self, capability: str | None, check: Callable[[], None]):
        """Return a one-job investigator. The worker must supply a live grant check that raises on drift."""
        from opal.agentic_analysis.planning_investigator import PlanningInvestigation

        scoped = copy(self)
        scoped._planning = PlanningInvestigation(self._store, capability, check)
        scoped._tool_defs, scoped._executors = scoped._planning.tools(
            self._tool_defs, self._executors, self._allowed_tool_names
        )
        scoped._allowed_tool_names = frozenset(scoped._executors)
        return scoped

    def _read_as(self, scope):
        # Shared reports cannot rely on the requester's, beneficiary's or system's private records.
        return "" if self._planning else investigation_reader(scope)

    def _initial_context(self, scope, reader):
        from opal.agentic_analysis.context_execution import initial_context

        if self._planning and self._planning.capability not in (None, "get_network_context"):
            return dict(status="skipped", entries=[], routes=[],
                        trace=dict(reason="outside approved capability", retrieved=[], injected=[], used=[], model_calls=0))
        return initial_context(self._store, reader, self._build_goal(scope), mode=self._context_mode)

    def _investigation_input(self, scope, reader):
        from opal.agentic_analysis.context_execution import context_message
        from opal.agentic_analysis.premise_checkpoint import PremiseCheckpoint
        from opal.distributed.current_guidance import GuidanceCheckpoint, guidance_text

        checkpoint = GuidanceCheckpoint(self._store, reader)
        if self._planning:
            planning_report.observe_guidance(self._store, checkpoint.rows)
        packet = self._initial_context(scope, reader)
        self._premise_checkpoint = PremiseCheckpoint(self._store, reader, self._context_mode)
        changed = self._premise_checkpoint.begin(scope, packet)
        goal = self._build_goal(scope) + changed + guidance_text(checkpoint.rows) + "\n\n" + context_message(packet)
        if self._planning:
            planning_report.observe_context(self._store, packet)

        def execute(name, arguments):
            previous = checkpoint.rows
            result = checkpoint.execute(self._execute_tool, name, arguments)
            if self._planning and checkpoint.rows != previous:
                planning_report.observe_guidance(self._store, checkpoint.rows)
            return result

        return dict(role="user", content=goal), packet, execute

    def _require_ordinary_scope(self, scope):
        from opal.distributed.linux_execution import require_scoped_python
        if getattr(scope, "imported_trial", False):
            raise RuntimeError("declared_trial_inputs_required")
        if self._planning:
            self._planning.begin(scope)
        if require_scoped_python() and self._store is not None:
            for key in scope.required_data:
                record = self._store.get_visible_entry(key.removeprefix("ctx:"), self._read_as(scope))
                if record is not None and record.source_user == "remote_import":
                    raise RuntimeError("declared_trial_inputs_required")

    @shared_work
    def investigate(
        self,
        scope,
        *,
        max_iterations: int = 20,
        verbose: bool = False,
        reasoning_effort: str = "high",
    ) -> str | None:
        """Mint a task_id, run agent_loop against the scope's goal until the
        agent writes a finding (or hits max_iterations), render the full
        message trail as an .ipynb, then stamp the finding's metadata with
        task_id, notebook_path, tool_chain, and runtime_seconds plus the
        attribution fields (source_user / system_generated / pending_review /
        derived_from_user) that the explicit-vs-inferred policy requires.
        Returns the finding's entry_id, or None if the agent never wrote one.
        A no-store_write run never creates a fallback finding; the notebook
        and last_* attributes are the audit trail for callers that need to
        surface the final text inline.
        """
        import time as _time

        self._require_ordinary_scope(scope)
        self.last_final_answer = None
        self.last_notebook_path = None
        self.last_finding_id = None
        self.last_tool_chain = []
        self.last_runtime_seconds = None
        self.last_audience_basis = {}

        task_id = _mint_task_id()
        reader = self._read_as(scope)
        log.info(
            "investigation start: task_id=%s consumer=%s requested_by=%s desc=%s",
            task_id, scope.consumer, getattr(scope, "requested_by", None), scope.description[:80],
        )

        from opal.agentic_analysis.context_execution import record_context_use
        t0 = _time.monotonic()
        goal, packet, execute = self._investigation_input(scope, reader)
        messages = [goal]
        execution_error = None
        final_answer = ''
        try:
            final_answer = agent_loop(
                system_prompt=self._system_prompt,
                messages=messages,
                tools=self._tool_defs,
                tool_log_path=self._tool_log_path,
                tool_executor=execute,
                max_iterations=max_iterations,
                verbose=verbose,
                reasoning_effort=reasoning_effort,
            )
        except Exception as error:
            execution_error = error
        runtime_seconds = round(_time.monotonic() - t0, 2)

        entry_id = self._extract_entry_id(messages)
        self.last_finding_id = entry_id
        tool_calls = _extract_tool_calls_from_messages(messages)

        finding = self._store.get_visible_entry(entry_id, reader) if entry_id and self._store else None
        record_context_use(packet, finding=finding, final_answer=final_answer or '')
        notebook = _build_notebook(task_id, scope, tool_calls, entry_id)
        notebook['metadata']['opal']['network_context'] = packet
        if execution_error is not None:
            notebook['metadata']['opal']['execution_error'] = type(execution_error).__name__

        self.last_audience_basis = shared_basis(self._store) if self._store is not None else {}
        # Always write the notebook, including for runs that didn't persist
        # a finding — the transcript is the audit trail either way.
        notebook_rel: str | None = None
        if self._notebooks_dir is not None:
            notebook_path = self._notebooks_dir / f"{task_id}.ipynb"
            notebook_path.write_text(json.dumps(notebook, indent=1))
            notebook_rel = str(notebook_path.relative_to(self._workspace_root))
            log.info("notebook written: %s", notebook_path)

        self.last_final_answer = final_answer
        self.last_notebook_path = notebook_rel
        self.last_tool_chain = notebook["metadata"]["opal"]["tool_chain"]
        self.last_runtime_seconds = runtime_seconds

        # Stamp the finding entry with task_id + notebook_path + tool_chain
        # + runtime_seconds so chat-tier retrieval tools can locate the
        # transcript, rank findings, and report investigation cost without
        # scanning the filesystem.
        if entry_id and self._store is not None:
            updates = dict(task_id=task_id, tool_chain=self.last_tool_chain,
                           runtime_seconds=runtime_seconds, producer='investigator',
                           validation_status='generated', **self.last_audience_basis,
                           network_context=packet['trace'], network_context_status=packet['status'])
            if notebook_rel is not None:
                updates['notebook_path'] = notebook_rel
            self._finish_report(entry_id, scope, updates)

        if execution_error is not None:
            raise execution_error
        return entry_id

    def _finish_report(self, entry_id, scope, updates):
        if self._planning:
            with self._store.locked():
                self._planning.check()
                planning_report.bind_exposures(updates)
                updates.update(self._planning.attribution())
                self._store.finalize_entry(entry_id, updates, source_user=self._planning.scope.requested_by)
            return
        reader = investigation_reader(scope)
        updates["requester"] = reader
        author = reader if getattr(scope, "source", "explicit") == "explicit" and reader else None
        if author:
            updates["system_generated"] = True
        else:
            author = "system"
            updates.update(derived_from_user=scope.consumer, pending_review=True)
        self._store.finalize_entry(entry_id, updates, source_user=author)

    def run_imported_python(self, task_id, code, inputs, *, timeout_s=60, invocation=None):
        """Execute regenerated trial code using only the trusted caller's pinned byte declarations."""
        from opal.distributed.linux_execution import run_confined_python
        if self._workspace_root is None:
            raise RuntimeError("restricted_task_evidence_required")
        return run_confined_python(self._workspace_root / "confined-trials", task_id, code, inputs,
                                   timeout_s=timeout_s, invocation=invocation)

    def run_imported_notebook(self, task_id, notebook, inputs, *, timeout_s=60, invocation=None):
        """Run ordinary Python code cells in order in one confined interpreter."""
        from opal.distributed.imported_trial_queue import notebook_code
        return self.run_imported_python(task_id, notebook_code(notebook), inputs, timeout_s=timeout_s,
                                        invocation=invocation)

    def investigate_browser(self, ctx, task_id, scope, *, inputs, guidance_ids, output_scope):
        """Run an explicitly enqueued computation with durable exposure tracking."""
        from opal.optimization.browser_investigation import investigate_browser
        return investigate_browser(self, ctx, task_id, scope, inputs=inputs,
                                   guidance_ids=guidance_ids, output_scope=output_scope)

    def investigate_all(self, scopes: list) -> list[dict]:
        """Run investigate() on every scope in order, swallowing exceptions
        per scope so one failure does not block the rest. Returns one
        result dict per scope with description, entry_id, status
        ('completed' / 'no_finding' / 'failed'), and error.
        """
        results = []
        for scope in scopes:
            try:
                entry_id = self.investigate(scope)
                results.append({
                    "description": scope.description,
                    "entry_id":    entry_id,
                    "status":      "completed" if entry_id else "no_finding",
                    "error":       None,
                })
            except Exception as e:
                log.warning("Investigation failed: %s — %s", scope.description[:80], e)
                results.append({
                    "description": scope.description,
                    "entry_id":    None,
                    "status":      "failed",
                    "error":       str(e),
                })
        return results

    def _execute_tool(
        self,
        name: str,
        arguments: dict,
        *,
        viewer: str = "",
    ) -> str:
        if name not in self._allowed_tool_names:
            return json.dumps({
                "error": f"Tool is not enabled for this investigator: {name}"
            })
        if self._planning:
            viewer = ""
            self._planning.recheck()
            planning_report.check_exposures()
        checkpoint = getattr(self, '_premise_checkpoint', None)
        if checkpoint and (update := checkpoint.refresh()):
            return update
        executor = self._executors.get(name)
        if not executor:
            return json.dumps({"error": f"Unknown tool: {name}"})
        from opal.agentic_analysis.context_execution import MEMORY_TOOLS, SCOPED_CONTEXT_TOOLS
        if self._context_mode == 'none' and name in MEMORY_TOOLS:
            return json.dumps(dict(status='skipped', reason='no-fetch execution policy'))
        if self._context_mode == 'solo' and name in MEMORY_TOOLS - SCOPED_CONTEXT_TOOLS:
            return json.dumps(dict(status='restricted', reason='Use discover or read_entries under strict-solo policy'))
        call_arguments = dict(arguments)
        if name in SCOPED_CONTEXT_TOOLS:
            call_arguments['mode'] = self._context_mode
        ignored_source_files: list[str] = []
        if (
            name == "store_write"
            and self._finding_content_normalizer is not None
            and isinstance(call_arguments.get("content"), str)
        ):
            call_arguments["content"] = self._finding_content_normalizer(
                call_arguments["content"]
            )
        if name == "store_write":
            derived_from = str(call_arguments.get("derived_from") or "")
            references = [ref.strip() for ref in derived_from.split(",") if ref.strip()]
            retained_references = []
            for reference in references:
                is_raw_file = bool(Path(reference).suffix)
                exists_in_store = False
                if self._store is not None:
                    try:
                        self._store.get_entry(reference.removeprefix("ctx:"))
                        exists_in_store = True
                    except KeyError:
                        pass
                if is_raw_file and not exists_in_store:
                    ignored_source_files.append(reference)
                    continue
                retained_references.append(reference)
            if ignored_source_files:
                call_arguments["derived_from"] = ",".join(retained_references)
        if name in {
            "discover",
            "read_entries",
            "get_network_context",
            "store_write",
            "store_read",
            "store_get",
            "store_summary",
            "search_findings",
            "get_finding",
            "get_project_memory",
            "get_scientific_model",
            "get_context",
            "get_context_evidence",
        }:
            call_arguments["user_id"] = viewer
        if self._planning and name == "store_write":
            with self._store.locked():
                self._planning.check()
                try:
                    call_arguments = self._planning.report_arguments(call_arguments)
                except (ValueError, TypeError) as error:
                    return json.dumps({"error": str(error)})
                result = self._invoke(executor, call_arguments)
        else:
            result = self._invoke(executor, call_arguments)
        from opal.tool_executors import ImageBearingToolResult
        if isinstance(result, ImageBearingToolResult):
            return result.model_content()
        if self._planning:
            planning_report.observe_tool(self._store, name, result)
        if checkpoint:
            checkpoint.observe_result(name, result)
        if not ignored_source_files:
            return result
        try:
            parsed_result = json.loads(result)
        except (json.JSONDecodeError, TypeError):
            return result
        if not isinstance(parsed_result, dict):
            return result
        parsed_result["ignored_non_entry_source_files"] = ignored_source_files
        return json.dumps(parsed_result)

    @staticmethod
    def _invoke(executor, arguments):
        try:
            return executor(**arguments)
        except Exception as error:
            return json.dumps({"error": f"{type(error).__name__}: {error}"})

    @staticmethod
    def _build_goal(scope) -> str:
        parts = [f"## Investigation goal\n{scope.description}"]
        if scope.benefit:
            parts.append(f"## Why this matters\n{scope.benefit}")
        if scope.required_data:
            parts.append(f"## Source data entry IDs\n{json.dumps(scope.required_data)}")
        return "\n\n".join(parts)

    @staticmethod
    def _extract_entry_id(messages: list[dict]) -> str | None:
        """Walk messages backward to find the last store_write result."""
        for msg in reversed(messages):
            tool_calls = msg.get("tool_calls")
            if not tool_calls:
                continue
            for tc in reversed(tool_calls):
                if tc.get("name") == "store_write" and "result" in tc:
                    try:
                        result = json.loads(tc["result"])
                        return result.get("entry_id")
                    except (json.JSONDecodeError, TypeError):
                        pass
        return None
