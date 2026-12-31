"""Drain background tasks and enqueue configured Pollinate workspaces.

Strategy: run as a daemon thread inside the MCP server. Each tick walks every
workspace and dispatches by content flag — pending_investigation runs
BackgroundInvestigator, pending_pollination runs the pollinate dispatcher.
Entries move through a claim cycle (None/pending → executing → completed |
failed) tracked on per-flag status fields (investigation_status,
pollination_status) so a mixed queue stays correctly typed. An investigation
that raises for the first time, having saved no finding, returns to pending
and runs once more; one that raises again, or after saving a finding, is
marked failed and not flagged stale, so its consumer's next session pull
reports it once. If an investigation crashes mid-execution its claim ages out
and returns to pending without counting an attempt. A stale Pollinate claim
instead opens the workspace circuit and becomes failed, because replaying an
unknown partial LLM workflow is unsafe. Pollinate configuration is re-read
every tick. A positive interval_minutes enables incremental scheduling with a
one-hour minimum; without it, the existing daily_at schedule remains
unchanged. Both schedules share one enqueue path and cannot queue empty or
active duplicate work. Pollinate is default-deny: both
``background_worker.pollinate_enabled`` and the workspace's
``pollinate.enabled`` must be exactly ``true``. Configuration is re-read for
every workspace tick, and interval schedules are clamped to a minimum of one
hour. The one-workspace operator bypasses the automatic Pollinate schedule
and keeps the planning switch, execution budget and circuit breaker.

Germinate and explicit planning modes use one Mycelium worker. Enabling
Germinate alone permits observation, with no execution or communication
grant. Germinate journals proposals from durable changes and due waits.
Signal can act only in active mode with explicit authorization. Removing
the activated switch pauses work, including after a restart.

A Pollinate-only workspace that has never used planning queues one routing
task per roster chunk after publishing a material result. Each tick also
queues any versions released by review and drains one delivery task.

When a workspace sets ``mycelium_model.enabled``, a completed, non-skipped
Pollinate drain is followed by one scientific-model batch, and every tick
recovers saved model runs, applies approval/retry requests and drains pending
model input even when no Pollinate task ran. Model failures are logged and
recorded in their run receipts; they never change a Pollinate result.

An unreadable or invalid configuration leaves its workspace unclaimed.
Other workspaces still run.

Entry points:
  BackgroundWorker(registry, build_investigator, config=None)
                                  construct.
  BackgroundWorker.start()        spawn the daemon thread.
  BackgroundWorker.stop(timeout)  signal shutdown and join.
  BackgroundWorker.tick()         one poll cycle; returns tasks completed.
  BackgroundWorker.run_pollination_once(workspace_id)
                                  drain one named workspace and reconcile
                                  pending work under its configured mode.

This worker is the sole queue consumer. Session start only reads already
published results and active lifecycle status from the Knowledge Store.
"""

from __future__ import annotations

import json
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, time as dtime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

from opal.knowledge import mycelium_model_runtime
from opal.networking import pollinate as pollinate_mod
from opal.networking import planning_runtime
from opal.distributed.federation_readers import shared_work
from opal.agentic_analysis.background_investigator import BackgroundInvestigator, TaskScope
from opal.networking.germinate_history import historical_job
from opal.core_utils import workspace_llm_scope
from opal.llm_credentials import WorkspaceCredentialError
from opal.networking.inbox import InboxStore
from opal.networking.pollinate_delivery_work import queue_deliveries, queue_unhandled_routing, released_thread_versions
from opal.session_updates import INVESTIGATION_RESULT, delivery_metadata


log = logging.getLogger(__name__)


# Default config; override via project.yaml: background_worker.* keys.
DEFAULTS = {
    "enabled":           True,
    "pollinate_enabled": False,
    "poll_interval_s":   300,        # 5 min
    "stale_threshold_s": 1800,       # 30 min — reclaim stuck "executing"
    "max_workspace_workers": 3,
}

# An investigation runs at most this many times; the last failure is reported to its consumer.
INVESTIGATION_ATTEMPTS = 2


class BackgroundWorker:
    """Drain pending background_task entries across every workspace the
    registry knows about. One instance per MCP server process. The
    build_investigator factory is called per workspace so each tick sees
    a BackgroundInvestigator bound to that workspace's KnowledgeStore.
    """

    def __init__(
        self,
        registry: Any,                                # WorkspaceRegistry
        build_investigator: Callable[[Any], BackgroundInvestigator],
        config: dict | None = None,
        clock: Callable[[], datetime] | None = None,
        raise_workspace_errors: bool = False,
    ):
        """`raise_workspace_errors` makes a workspace's tick error propagate instead of being logged and skipped;
        harnesses that drive one workspace and must fail loudly set it, and production leaves it off."""
        cfg = {**DEFAULTS, **(config or {})}
        self._raise_workspace_errors = raise_workspace_errors
        self._registry = registry
        self._build_investigator = build_investigator
        self._poll_interval   = cfg["poll_interval_s"]
        self._stale_threshold = cfg["stale_threshold_s"]
        self._enabled         = cfg["enabled"]
        self._pollinate_enabled = cfg["pollinate_enabled"]
        self._max_workspace_workers = max(1, int(cfg["max_workspace_workers"]))
        self._clock           = clock or (lambda: datetime.now(timezone.utc))
        # Workspaces whose completion hook already attempted a model batch this tick.
        self._model_batch_attempted: set[str] = set()
        self._model_batch_guard = threading.Lock()
        self._active_browser_tasks = set()
        self._browser_guard = threading.Lock()

        self._thread:   threading.Thread | None = None
        self._shutdown: threading.Event = threading.Event()
        self._wake: threading.Event = threading.Event()
        register_waker = getattr(self._registry, "set_background_waker", None)
        if register_waker is not None:
            register_waker(self.wake)

    # ----------------------------------------------------------- lifecycle

    def start(self) -> None:
        if not self._enabled:
            log.info("BackgroundWorker disabled by config; not starting.")
            return
        if self._thread is not None:
            return
        self._shutdown.clear()
        self._thread = threading.Thread(
            target=self._loop, name="opal-bg-worker", daemon=True,
        )
        self._thread.start()
        log.info(
            "BackgroundWorker started (poll=%ss, stale_threshold=%ss)",
            self._poll_interval, self._stale_threshold,
        )

    def stop(self, timeout: float = 5.0) -> None:
        self._shutdown.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout)
            self._thread = None

    def wake(self) -> None:
        """Interrupt the poll wait after a new background task is appended."""
        self._wake.set()

    # ---------------------------------------------------------------- loop

    def _loop(self) -> None:
        while not self._shutdown.is_set():
            self._wake.clear()
            try:
                self.tick()
            except Exception as e:
                log.exception("BackgroundWorker tick failed: %s", e)
            self._wake.wait(self._poll_interval)

    def tick(self) -> int:
        """For every workspace in the registry, in order: reclaim any
        stale-executing claims on both status fields, possibly enqueue
        one due interval or daily Pollinate task, then drain at most one pending
        investigation and at most one pending pollination. Returns the
        number of tasks that completed successfully (failures don't
        count). The one-per-workspace cap keeps LLM cost predictable
        even when many tasks pile up. An error in one workspace's tick is
        logged with its traceback and skips only that workspace.
        """
        self._reload_global_pollinate_switch()
        contexts = list(self._registry.iter_contexts())
        if len(contexts) <= 1 or self._max_workspace_workers == 1:
            return sum(self._tick_workspace_isolated(ws_id, ctx) for ws_id, ctx in contexts)
        worker_count = min(self._max_workspace_workers, len(contexts))
        with ThreadPoolExecutor(
            max_workers=worker_count,
            thread_name_prefix="opal-bg-workspace",
        ) as executor:
            futures = [
                executor.submit(self._tick_workspace_isolated, ws_id, ctx)
                for ws_id, ctx in contexts
            ]
            return sum(future.result() for future in futures)

    def _tick_workspace_isolated(self, ws_id: str, ctx: Any) -> int:
        """One workspace's tick; an error is logged with its traceback and that workspace does nothing more this tick.

        With `raise_workspace_errors` the error propagates instead.
        """
        try:
            return self._tick_workspace(ws_id, ctx)
        except Exception:
            if self._raise_workspace_errors:
                raise
            log.exception("Workspace tick failed and was skipped: ws=%s", ws_id)
            return 0

    def _tick_workspace(self, ws_id: str, ctx: Any) -> int:
        """Drain bounded work for one workspace, billed to its own credential.

        A workspace whose declared credential cannot be used is skipped, not
        failed: its queued work waits, unclaimed, until the owner fixes it.
        """
        try:
            config = self._current_project_config(ws_id, ctx)
        except Exception:
            log.exception("Skipping workspace %s: its project config could not be read", ws_id)
            return 0
        try:
            with workspace_llm_scope(ws_id, config):
                return self._drain_workspace(ws_id, ctx, config)
        except WorkspaceCredentialError as error:
            log.error("Skipping workspace %s: %s", ws_id, error)
            return 0

    def _current_project_config(self, ws_id: str, ctx: Any) -> Any:
        reload = getattr(self._registry, "reload_project_config", None)
        if reload is None:
            return getattr(ctx, "project_config", None)
        return reload(ws_id)

    def _drain_workspace(self, ws_id: str, ctx: Any, config) -> int:
        # Use the credential-bound configuration throughout planning. Claims
        # reject drift until the next tick can bind the new declaration.
        store = ctx.store
        planning = planning_runtime.activate(ctx, config)
        if planning and planning["mode"] == "paused":
            return 0
        with self._model_batch_guard:
            self._model_batch_attempted.discard(ws_id)
        session_manager = getattr(ctx, 'session_mgr', None)
        if session_manager is not None:
            session_manager.enable_automatic_review()
            session_manager.schedule_recorded_reviews(now=self._clock())
        ran = 0
        self._reclaim_stale(store, ws_id, "investigation_status", ctx=ctx)
        from opal.networking import planning_jobs
        if planning and any(planning_jobs.planned(e) and e.metadata.get("request_origin") == "imported_trial"
                            for e in store.read_work_queue("investigation", ("pending",))):
            from opal.distributed.trial_budget import recover_trial_charge
            recover_trial_charge(ctx)
        from opal.distributed.imported_trial_queue import recover_trial_findings
        recover_trial_findings(ctx)
        if planning:
            planning_jobs.recover_submissions(ctx, config, self._now)
        from opal.distributed.release_basis import recover_edition_decision
        recover_edition_decision(ctx, self)
        from opal.distributed.relay_release import publish_workspace_changes
        publish_workspace_changes(ctx)
        from opal.distributed.relay_receiver import receive_workspace_pages
        relay_current = receive_workspace_pages(ctx)

        from opal.distributed.federation_exchange import drain_questions
        ran += int(drain_questions(ctx))
        from opal.distributed.federation_access import installed
        from opal.distributed.federation_dispatch import task_ready

        def eligible(entry):
            return self._investigation_allowed(entry) and planning_jobs.ready(ctx, config, entry, self._now_iso())

        if getattr(ctx, "root", None) and installed(ctx.root):
            decisions = {}
            inv_entry = store.next_investigation(now=self._now_iso(), permitted=lambda entry:
                                                 eligible(entry) and task_ready(ctx, entry, decisions=decisions))
        elif relay_current is False:
            from opal.distributed.relay_work import independent_local_work
            inv_entry = store.next_investigation(now=self._now_iso(), permitted=lambda entry:
                                                 eligible(entry) and independent_local_work(ctx, entry))
        elif planning:
            inv_entry = store.next_investigation(now=self._now_iso(), permitted=eligible)
        else:
            inv_entry = self._find_one_pending(store, "pending_investigation", "investigation_status")
        if inv_entry is not None and planning_jobs.planned(inv_entry):
            ran += int(planning_jobs.execute(self, ctx, config, inv_entry))
        elif inv_entry is not None and inv_entry.metadata.get("request_origin") == "browser":
            prior = inv_entry.metadata.get("investigation_status")
            state = self.run_browser_task(ctx, inv_entry.entry_id, relay_current=relay_current)
            ran += int(prior == "pending" and state == "completed")
        elif inv_entry is not None and self._claim(store, inv_entry, ws_id, "investigation_status"):
            try:
                completed = self._execute_investigation(ctx, inv_entry, ws_id)
                ran += int(completed is not False)
            except Exception as error:
                self._fail_investigation(store, inv_entry, str(error))
                log.exception("Investigation failed: ws=%s entry=%s", ws_id, inv_entry.entry_id)

        if relay_current is False:
            return ran

        if self._pollinate_enabled is True:
            pollinate_config = self._read_pollinate_config(ws_id)
            if pollinate_config.get("enabled") is True:
                self._reclaim_stale(store, ws_id, "pollination_status")
                self._maybe_enqueue_scheduled_pollinate(ctx, ws_id, pollinate_config)
                if planning:
                    result = self._drain_one_pollination(ctx, ws_id, planning=planning, config=config)
                else:
                    result = self._drain_one_pollination(ctx, ws_id)
                if result["status"] == "completed":
                    ran += 1
                    # Queue the next bounded backlog slice immediately; the next tick
                    # still drains at most one organization job for this workspace.
                    pollinate_mod.run_pollinate_impl(ctx.store, ctx.root, 'backlog-continuation')
                if not planning:
                    self._queue_released_routing(ctx, ws_id)
                    self._drain_thread_delivery(ctx, ws_id)
            if planning:
                self._reconcile_planning(ctx, planning, config)
        with self._model_batch_guard:
            batch_already_attempted = ws_id in self._model_batch_attempted
        self._run_model_step(ctx, ws_id, attempt_batch=not batch_already_attempted)
        return ran

    def _reconcile_planning(self, ctx, planning, config):
        return planning_runtime.reconcile(self, ctx, planning, config)

    def _pollinate_only_config(self, ctx, workspace_id):
        """Recheck before routing because a model call can outlast the workspace's delivery policy."""
        config = self._registry.reload_project_config(workspace_id)
        return None if planning_runtime.settings(config, ctx.store) else config

    def _queue_released_routing(self, ctx, workspace_id) -> int:
        """Queue each reviewed version for the Pollinate-only roster."""
        config = self._pollinate_only_config(ctx, workspace_id)
        users = sorted(getattr(config, 'pollinate_user_profiles', {}) or {})
        if not users:
            # With no one to route to nothing is published, so a released version would be found again every tick.
            return 0
        queued = 0
        for result_id, thread_entry_id in released_thread_versions(ctx.store):
            queued += len(queue_deliveries(ctx.store, result_id, users, thread_entry_ids=[thread_entry_id]))
            log.info("Routing queued for a released thread: ws=%s result=%s thread_version=%s",
                     workspace_id, result_id, thread_entry_id)
        return queued

    def _drain_thread_delivery(self, ctx, workspace_id):
        from opal.networking.pollinate_delivery_work import drain_one_delivery
        config = self._pollinate_only_config(ctx, workspace_id)
        if config is None:
            return

        def complete(prompt, schema, stage):
            answer = pollinate_mod._complete_pollinate_structured(stage, prompt, schema=schema, reasoning_effort="high")
            if self._pollinate_only_config(ctx, workspace_id) is None:
                raise PermissionError("Planning mode changed during routing")
            return answer

        with pollinate_mod._pollinate_call_budget(1):
            return drain_one_delivery(ctx.store, workspace_id=workspace_id,
                recipient_profiles=dict(getattr(config, 'pollinate_user_profiles', {}) or {}),
                inbox_store=InboxStore(ctx.root, getattr(ctx, 'sessions_dir', ctx.root / 'sessions')),
                complete=complete)

    @staticmethod
    def _germinate_enabled(config) -> bool:
        return planning_runtime.germinate_enabled(config)

    def _reload_global_pollinate_switch(self) -> None:
        reload_root = getattr(self._registry, "reload_root_project_config", None)
        if reload_root is None:
            return
        try:
            root_config = reload_root()
        except Exception:
            log.exception("root project_config reload failed")
            self._pollinate_enabled = False
            return
        worker_config = getattr(root_config, "background_worker", {}) or {}
        self._pollinate_enabled = worker_config.get("pollinate_enabled") is True

    def run_pollination_once(self, workspace_id: str) -> dict:
        """Drain one named workspace and reconcile planning or Pollinate-only delivery even on a quiet tick."""
        ctx = self._registry.get(workspace_id)
        config = self._current_project_config(workspace_id, ctx)
        with workspace_llm_scope(workspace_id, config):
            planning = planning_runtime.activate(ctx, config)
            if planning and planning["mode"] == "paused":
                return {"status": "paused", "task_entry_id": None}
            from opal.distributed.relay_receiver import receive_workspace_pages
            if receive_workspace_pages(ctx) is False:
                return {"status": "awaiting_peer_changes", "task_entry_id": None}
            self._reclaim_stale(ctx.store, workspace_id, "pollination_status")
            result = self._drain_one_pollination(ctx, workspace_id, planning=planning, config=config)
            if planning:
                result.update(self._reconcile_planning(ctx, planning, config))
                return result
            self._drain_thread_delivery(ctx, workspace_id)
            return result

    def _drain_one_pollination(self, ctx: Any, workspace_id: str, *, planning=None, config=None) -> dict:
        circuit = pollinate_mod.pollinate_circuit_status(ctx.root)
        if circuit.get("open") is True:
            return {
                "status": "circuit_open",
                "task_entry_id": circuit.get("task_entry_id"),
                "reason": circuit.get("reason", ""),
            }
        from opal.distributed.federation_pollination import pollination_entry
        pending = self._find_one_pollination_ready(ctx.store)
        if planning:
            result = planning_runtime.drain_pollination(self, ctx, pending, config, planning)
            if result["status"] == "completed":
                with self._model_batch_guard:
                    self._model_batch_attempted.add(workspace_id)
                self._run_model_step(ctx, workspace_id, attempt_batch=True)
            return result
        entry = pollination_entry(ctx, pending)
        if entry is None:
            return {"status": "awaiting_peer_changes" if pending else "no_pending_task",
                    "task_entry_id": pending.entry_id if pending else None}
        if self._is_unsupported_pollination_task(entry):
            self._quarantine_unsupported_pollination_task(ctx.store, entry)
            return {"status": "quarantined", "task_entry_id": entry.entry_id}
        claimed = self._claim(
            ctx.store,
            entry,
            workspace_id,
            "pollination_status",
        )
        if not claimed:
            return {"status": "claim_lost", "task_entry_id": entry.entry_id}
        try:
            result = self._execute_pollination(ctx, entry, workspace_id)
        except Exception as error:
            self._mark_failed(
                ctx.store,
                entry.entry_id,
                str(error),
                "pollination_status",
                "pollination_error",
            )
            log.exception(
                "Pollination failed: ws=%s entry=%s",
                workspace_id,
                entry.entry_id,
            )
            return {
                "status": "failed",
                "task_entry_id": entry.entry_id,
                "error": str(error),
            }
        if not result.get("skipped"):
            with self._model_batch_guard:
                self._model_batch_attempted.add(workspace_id)
            self._run_model_step(ctx, workspace_id, attempt_batch=True)
        return {
            "status": "completed",
            "task_entry_id": entry.entry_id,
            "result": result,
        }

    def _run_model_step(self, ctx: Any, workspace_id: str, *, attempt_batch: bool) -> None:
        """Run scientific-model work in isolation: a failure is logged and never alters Pollinate."""
        try:
            config = self._registry.reload_project_config(workspace_id)
            with workspace_llm_scope(workspace_id, config):
                outcome = mycelium_model_runtime.run_model_step(
                    ctx.store, ctx.root, config, workspace_id, attempt_batch=attempt_batch)
            if outcome["status"] == "ran":
                log.info("Scientific-model step: ws=%s batch=%s requests=%s resumed=%s", workspace_id,
                         outcome["batch"].get("status"), len(outcome["requests"]), len(outcome["resumed"]))
        except Exception:
            log.exception("Scientific-model step failed: ws=%s", workspace_id)

    def _find_one_pollination_ready(self, store) -> Any | None:
        return self._find_one_pending(
            store,
            "pending_pollination",
            "pollination_status",
        )

    @staticmethod
    def _is_unsupported_pollination_task(entry) -> bool:
        try:
            data = json.loads(entry.content)
        except (json.JSONDecodeError, TypeError):
            return True
        return data.get("pollinate_task_version") != pollinate_mod.POLLINATE_TASK_VERSION

    def _quarantine_unsupported_pollination_task(self, store, entry) -> None:
        store.update_entry_metadata_fields(entry.entry_id, {
            "pollination_status": "quarantined",
            "completed_at": self._now_iso(),
            "pollination_error": "unsupported Pollinate task version",
        })
        store.flag_stale(
            entry.entry_id,
            "unsupported Pollinate task version",
            entry.entry_id,
        )

    # -------------------------------------------------------- claim helpers

    def _now(self) -> datetime:
        now = self._clock()
        if now.tzinfo is None:
            raise ValueError("BackgroundWorker clock must return a timezone-aware datetime")
        return now

    def _now_iso(self) -> str:
        return self._now().astimezone(timezone.utc).isoformat()

    def _investigation_allowed(self, entry) -> bool:
        """Keep historical step jobs readable without claiming them or restarting an interrupted run."""
        return not historical_job(entry.metadata)

    def _find_one_pending(self, store, content_flag: str, status_field: str) -> Any | None:
        kind = status_field.removesuffix('_status')
        if kind == 'investigation':
            return store.next_investigation(now=self._now_iso(), permitted=self._investigation_allowed)
        tasks = store.read_work_queue(kind, ('pending',), limit=1)
        return tasks[0] if tasks else None

    def _claim(self, store, entry, ws_id: str, status_field: str) -> bool:
        """Atomically claim one pending entry within this server process."""
        try:
            claimed = store.compare_and_update_entry_metadata(
                entry.entry_id,
                expected={status_field: (None, "", "pending")},
                updates={
                    status_field: "executing",
                    "started_at": self._now_iso(),
                },
            )
            if not claimed:
                return False
            log.info("Claimed background_task: ws=%s entry=%s field=%s",
                     ws_id, entry.entry_id, status_field)
            return True
        except KeyError:
            # Entry vanished (concurrent flag_stale? race?) — skip silently.
            return False

    def _reclaim_stale(self, store, ws_id: str, status_field: str, *, ctx=None) -> None:
        """Requeue stale investigations but fail and circuit stale Pollinate work."""
        threshold = self._stale_threshold
        now = self._now().timestamp()
        kind = status_field.removesuffix('_status')
        for e in store.read_work_queue(kind, ('executing',)):
            if e.stale or (kind == "investigation" and not self._investigation_allowed(e)):
                continue
            md = e.metadata or {}
            if md.get(status_field) != "executing":
                continue
            started = md.get("started_at")
            if not started:
                continue
            try:
                age = now - datetime.fromisoformat(started).timestamp()
            except ValueError:
                continue
            if age > threshold:
                from opal.networking.planning_jobs import planned
                if status_field == "investigation_status" and planned(e):
                    store.compare_and_update_entry_metadata(
                        e.entry_id, {"investigation_status": ("executing",), "started_at": (started,)},
                        {"investigation_status": "held", "issue_code": "reconcile_execution"})
                    continue
                if status_field == "investigation_status" and md.get("request_origin") == "browser":
                    if ctx is not None:
                        self._recover_browser_claim(ctx, e)
                    continue
                if status_field == "pollination_status":
                    if md.get("planning_claim"):
                        store.compare_and_update_entry_metadata(
                            e.entry_id, {"planning_claim": (md["planning_claim"],),
                                         "pollination_status": ("executing",)},
                            {"pollination_status": "planning_retry"})
                        continue
                    self._fail_stale_pollination_claim(store, e, ws_id, age)
                    continue
                log.warning(
                    "Reclaiming stale claim: ws=%s entry=%s field=%s age=%.0fs",
                    ws_id, e.entry_id, status_field, age,
                )
                store.update_entry_metadata(e.entry_id, status_field, "pending")

    def _fail_stale_pollination_claim(self, store, entry, ws_id: str, age: float) -> None:
        try:
            task_data = pollinate_mod._task_payload(entry)
        except (ValueError, TypeError):
            task_data = {}
        candidate_ids = list(task_data.get("candidate_entry_ids", []))
        fingerprint = task_data.get("candidate_fingerprint")
        if not fingerprint:
            fingerprint = pollinate_mod._candidate_fingerprint(candidate_ids)
        reason = f"stale executing claim detected after {age:.0f}s; automatic replay blocked"
        context = self._registry.get(ws_id)
        pollinate_mod._open_pollinate_circuit(
            context.root,
            reason=reason,
            task_entry_id=entry.entry_id,
            candidate_fingerprint=fingerprint,
        )
        self._mark_failed(
            store,
            entry.entry_id,
            reason,
            "pollination_status",
            "pollination_error",
        )

    # ------------------------------------------------ scheduled enqueue

    def _maybe_enqueue_scheduled_pollinate(
        self,
        ctx: Any,
        ws_id: str,
        cfg: dict | None = None,
    ) -> None:
        """Queue one due interval or daily run through the shared enqueue path."""
        cfg = cfg if cfg is not None else self._read_pollinate_config(ws_id)
        if cfg.get("enabled") is not True:
            return

        interval_valid, interval_minutes = self._read_interval_minutes(cfg, ws_id)
        if not interval_valid:
            return

        now = self._now()
        timing = pollinate_mod.pollinate_schedule_state(ctx.root)
        if not self._minimum_schedule_check_is_due(timing, now, ws_id):
            return
        interval_due = self._interval_is_due(
            timing,
            interval_minutes,
            now,
            ws_id,
        )
        daily_trigger_date = self._daily_trigger_date(cfg, timing, now, ws_id)
        if not interval_due and daily_trigger_date is None:
            return

        log.info(
            "Scheduled pollinate due: ws=%s interval_due=%s daily_due=%s",
            ws_id,
            interval_due,
            daily_trigger_date is not None,
        )
        checked_at = now.astimezone(timezone.utc).isoformat()
        pollinate_mod.record_pollinate_schedule_check(ctx.root, checked_at)
        try:
            ack = pollinate_mod.run_pollinate_impl(
                store=ctx.store,
                workspace_root=ctx.root,
                triggered_by="scheduler",
                session_id=None,
            )
        except Exception:
            log.exception("Scheduled pollinate enqueue failed: ws=%s", ws_id)
            return

        if not ack.get("queued"):
            log.info("Scheduled pollinate not queued: ws=%s reason=%s", ws_id, ack.get("message"))
            return

        interval_trigger_at = checked_at if interval_minutes is not None else None
        pollinate_mod.record_pollinate_schedule_trigger(
            ctx.root,
            interval_trigger_at=interval_trigger_at,
            scheduled_trigger_date=daily_trigger_date,
        )
        log.info(
            "Scheduled pollinate enqueued: ws=%s task=%s candidates=%s",
            ws_id,
            ack.get("task_entry_id"),
            ack.get("candidates"),
        )

    @staticmethod
    def _minimum_schedule_check_is_due(
        timing: dict,
        now: datetime,
        ws_id: str,
    ) -> bool:
        last_check = timing.get("last_schedule_check_at")
        if last_check is None:
            return True
        try:
            last_check_at = datetime.fromisoformat(last_check)
        except (TypeError, ValueError):
            log.warning(
                "pollinate last_schedule_check_at invalid for ws=%s: %r",
                ws_id,
                last_check,
            )
            return True
        minimum_interval = timedelta(minutes=pollinate_mod.MIN_SCHEDULE_INTERVAL_MINUTES)
        return now >= last_check_at + minimum_interval

    @staticmethod
    def _read_interval_minutes(cfg: dict, ws_id: str) -> tuple[bool, int | None]:
        if "interval_minutes" not in cfg or cfg.get("interval_minutes") is None:
            return True, None
        value = cfg.get("interval_minutes")
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            log.warning(
                "pollinate.interval_minutes invalid for ws=%s: expected a positive integer, got %r",
                ws_id,
                value,
            )
            return False, None
        if value < pollinate_mod.MIN_SCHEDULE_INTERVAL_MINUTES:
            log.warning(
                "pollinate.interval_minutes clamped for ws=%s: %s -> %s",
                ws_id,
                value,
                pollinate_mod.MIN_SCHEDULE_INTERVAL_MINUTES,
            )
            value = pollinate_mod.MIN_SCHEDULE_INTERVAL_MINUTES
        return True, value

    @staticmethod
    def _interval_is_due(
        timing: dict,
        interval_minutes: int | None,
        now: datetime,
        ws_id: str,
    ) -> bool:
        if interval_minutes is None:
            return False
        last_trigger = timing.get("last_schedule_check_at")
        if last_trigger is None:
            last_trigger = timing.get("last_interval_trigger_at")
        if last_trigger is None:
            return True
        try:
            last_trigger_at = datetime.fromisoformat(last_trigger)
        except (TypeError, ValueError):
            log.warning(
                "pollinate last_interval_trigger_at invalid for ws=%s: %r",
                ws_id,
                last_trigger,
            )
            return True
        return now >= last_trigger_at + timedelta(minutes=interval_minutes)

    @staticmethod
    def _daily_trigger_date(
        cfg: dict,
        timing: dict,
        now: datetime,
        ws_id: str,
    ) -> str | None:
        daily_at = cfg.get("daily_at")
        if not daily_at:
            return None
        timezone_name = cfg.get("timezone", "America/Los_Angeles")
        try:
            hour, minute = (int(part) for part in str(daily_at).split(":", 1))
            target_time = dtime(hour, minute)
            local_timezone = ZoneInfo(timezone_name)
        except (ValueError, KeyError) as error:
            log.warning(
                "pollinate.daily_at / timezone invalid for ws=%s: %s",
                ws_id,
                error,
            )
            return None

        now_local = now.astimezone(local_timezone)
        today = now_local.date().isoformat()
        if timing.get("last_scheduled_trigger_date") == today:
            return None
        if now_local.time() < target_time:
            return None
        return today

    def _read_pollinate_config(self, ws_id: str) -> dict:
        """Re-read the workspace's pollinate config from disk. Hot-reloadable."""
        reload = getattr(self._registry, "reload_project_config", None)
        if reload is None:
            return {}
        try:
            pc = reload(ws_id)
        except Exception:
            log.exception("project_config reload failed: ws=%s", ws_id)
            return {}
        return getattr(pc, "pollinate", {}) or {}

    # ----------------------------------------------------------- execution

    def run_browser_task(self, ctx, task_id: str, *, relay_current=None) -> str:
        """Drain exactly one named browser task on the caller's workspace store, returning its durable state.

        Unknown and non-browser IDs raise KeyError. A completed task rechecks its local release decisions.
        A timed-out claim with unknown side effects becomes blocked and is never relaunched.
        """
        store = ctx.store
        key = (ctx.workspace_id, task_id)
        with store.locked():
            entry = store.get_entry(task_id)
            if entry.entry_type != "background_task" or entry.metadata.get("request_origin") != "browser":
                raise KeyError("not_found")
            state = entry.metadata.get("investigation_status")
            if entry.stale or not self._investigation_allowed(entry):
                return state
            if state == "completed":
                config = self._registry.reload_project_config(ctx.workspace_id)
                self._finish_browser_decisions(ctx, entry, config)
                return state
            if state == "executing":
                return self._recover_browser_claim(ctx, entry)
            if state == "pending":
                from opal.distributed.relay_receiver import receive_workspace_pages
                from opal.distributed.relay_work import independent_local_work
                if relay_current is None:
                    from opal.distributed.federation_access import installed
                    from opal.distributed.federation_subscriptions import configuration
                    persisted = getattr(ctx, "root", None) and installed(ctx.root)
                    if not persisted and configuration(ctx) is None:
                        relay_current = receive_workspace_pages(ctx)
                from opal.distributed.federation_dispatch import task_ready
                if not task_ready(ctx, entry):
                    return state
                if relay_current is False and not independent_local_work(ctx, entry):
                    return state
            if state != "pending" or not self._claim(store, entry, ctx.workspace_id, "investigation_status"):
                return store.get_entry(task_id).metadata["investigation_status"]
            entry = store.get_entry(task_id)
            with self._browser_guard:
                self._active_browser_tasks.add(key)
        try:
            self._execute_browser_task(ctx, entry, ctx.workspace_id)
            return store.get_entry(task_id).metadata["investigation_status"]
        finally:
            with self._browser_guard:
                self._active_browser_tasks.discard(key)

    def _recover_browser_claim(self, ctx, entry):
        from opal.optimization.browser_queue import completed_browser_publication

        store, workspace_id = ctx.store, ctx.workspace_id
        started = entry.metadata.get("started_at")
        try:
            age = (self._now() - datetime.fromisoformat(started)).total_seconds()
        except (ValueError, TypeError):
            return "executing"
        with self._browser_guard:
            active = (workspace_id, entry.entry_id) in self._active_browser_tasks
        if not active and age > self._stale_threshold:
            store.recover_pending_append()
            config = self._registry.reload_project_config(workspace_id)
            finding = completed_browser_publication(ctx, entry, config)
            outcome = (dict(investigation_status="completed", investigation_finding_id=finding)
                       if finding else dict(investigation_status="blocked", issue_code="execution_interrupted"))
            if finding:
                from opal.distributed.release_basis import queue_edition_decisions
                queue_edition_decisions(ctx, entry, config)
            updated = store.compare_and_update_entry_metadata(
                entry.entry_id, expected={"investigation_status": ("executing",), "started_at": (started,)},
                updates={**outcome, "completed_at": self._now_iso()},
            )
            if updated and finding:
                self._finish_browser_decisions(ctx, store.get_entry(entry.entry_id), config)
        return store.get_entry(entry.entry_id).metadata["investigation_status"]

    def _execute_browser_task(self, ctx, entry, workspace_id):
        from opal.optimization.browser_queue import BrowserTaskBlocked, completed_browser_publication, execute_browser_task

        store = ctx.store
        expected = {"investigation_status": ("executing",), "started_at": (entry.metadata["started_at"],)}
        try:
            config = self._registry.reload_project_config(workspace_id)
            result = execute_browser_task(ctx, entry, config, self._build_investigator)
            with store.locked():
                task = store.get_entry(entry.entry_id)
                config = self._registry.reload_project_config(workspace_id)
                if task.stale or result != completed_browser_publication(ctx, task, config):
                    raise BrowserTaskBlocked("output_restricted")
                # This compare-and-swap is the single point at which all readers gain
                # access. A cancelled, blocked or superseded claim cannot reopen itself.
                from opal.distributed.release_basis import queue_edition_decisions
                queue_edition_decisions(ctx, task, config)
                updated = store.compare_and_update_entry_metadata(
                    task.entry_id, expected, dict(investigation_status="completed",
                    investigation_finding_id=result, completed_at=self._now_iso()))
                if updated:
                    self._finish_browser_decisions(ctx, store.get_entry(task.entry_id), config)
                return int(updated)
        except BrowserTaskBlocked as error:
            outcome = dict(investigation_status="blocked", issue_code=str(error))
        except Exception:
            outcome = dict(investigation_status="failed", issue_code="execution_failed")
        store.compare_and_update_entry_metadata(entry.entry_id, expected, {**outcome, "completed_at": self._now_iso()})
        return 0

    @staticmethod
    def _finish_browser_decisions(ctx, task, config):
        from opal.distributed.release_basis import evaluate_configured_editions
        from opal.knowledge.browser_basis import sha256
        finding = task.metadata.get('investigation_finding_id')
        if finding and evaluate_configured_editions(ctx, task.source_user, finding, config):
            if not getattr(ctx, 'root', None):
                return
            pending = Path(ctx.root) / 'release-decisions-pending' / sha256(task.entry_id.encode())
            pending.unlink(missing_ok=True)

    @shared_work
    def _execute_investigation(self, ctx, entry, ws_id: str) -> bool | None:
        store = ctx.store
        with store.locked():
            if not store._index.federation_permits(entry.entry_id, ""):
                raise PermissionError("Shared investigation inputs are unavailable")
            entry = store.get_entry(entry.entry_id)
        data  = json.loads(entry.content)
        scope = TaskScope(**data["scope"])
        if scope.imported_trial is not False or entry.metadata.get("request_origin") == "imported_trial":
            from opal.distributed.imported_trial_queue import execute_imported_task
            return execute_imported_task(ctx, entry, self._build_investigator, self._now_iso)

        investigator = self._build_investigator(ctx)
        finding_id = None
        try:
            finding_id = investigator.investigate(scope)
        finally:
            self._record_investigation_execution(store, entry.entry_id, investigator, finding_id)
        if not finding_id:
            raise RuntimeError("Investigation produced no saved report; inspect its audit notebook")
        finding = store.get_entry(finding_id)
        if finding.entry_type != "finding" or not finding.content.strip():
            raise RuntimeError("Investigation returned an invalid saved report")

        completed_at = self._now_iso()
        store.update_entry_metadata_fields(finding_id, {
            "delivery": delivery_metadata(
                kind=INVESTIGATION_RESULT,
                recipient_user_ids=[scope.consumer],
                available_at=completed_at,
                source_task_id=entry.entry_id,
            ),
        })
        store.update_entry_metadata_fields(entry.entry_id, {
            "investigation_status": "completed",
            "completed_at": completed_at,
        })
        store.flag_stale(entry.entry_id, "investigation executed by worker", entry.entry_id)
        log.info(
            "Completed background_task: ws=%s entry=%s finding=%s",
            ws_id, entry.entry_id, finding_id,
        )

    @staticmethod
    def _record_investigation_execution(store, entry_id, investigator, finding_id):
        """Stamp the run's notebook, outcome and saved finding on the task, whether the run returned or raised."""
        metadata = {}
        notebook = getattr(investigator, "last_notebook_path", None)
        outcome = getattr(investigator, "last_outcome", None)
        saved_finding_id = finding_id or getattr(investigator, "last_finding_id", None)
        if saved_finding_id:
            metadata["investigation_finding_id"] = saved_finding_id
        if notebook is not None:
            metadata["investigation_notebook_path"] = notebook
        if outcome is not None:
            metadata["investigation_outcome"] = outcome
        if metadata:
            metadata.update(getattr(investigator, "last_audience_basis", {}))
            store.update_entry_metadata_fields(entry_id, metadata)

    def _execute_pollination(self, ctx, entry, ws_id: str) -> dict:
        """Publish and queue a Pollinate-only result once, even if the roster changes before a replay."""
        store = ctx.store
        pc = self._registry.reload_project_config(ws_id)
        result = pollinate_mod.dispatch_pollinate_task(
            store=store,
            workspace_root=ctx.root,
            workspace_id=ws_id,
            project_description=getattr(pc, "project_description", ""),
            project_objectives=list(getattr(pc, "project_objectives", ())),
            task_entry=entry,
        )
        routes = not result.get("skipped") and result["material_thread_updates"] > 0
        routing = self._pollinate_only_config(ctx, ws_id) if routes else None
        if routing is not None:
            users = sorted(getattr(routing, "pollinate_user_profiles", {}) or {})
            queue_unhandled_routing(store, [result["organization_entry_id"]], users)
        common_updates = {
            "pollination_llm_calls": result.get("llm_calls_used", 0),
            "pollination_candidate_fingerprint": result.get("candidate_fingerprint", ""),
        }
        completed_updates = {
            **common_updates,
            "pollination_status": "completed",
            "completed_at": self._now_iso(),
            "pollination_candidates": result.get("candidates", 0),
            "pollination_events": result.get("events", 0),
            "pollination_threads_persisted": result.get("thread_updates_persisted", 0),
        }
        if result.get("skipped"):
            completed_updates["pollination_skip_reason"] = result.get("reason", "")
        store.update_entry_metadata_fields(entry.entry_id, completed_updates)
        store.flag_stale(entry.entry_id, "pollination executed by worker", entry.entry_id)
        log.info(
            "Completed pollination: ws=%s entry=%s candidates=%s events=%s threads=%s skipped=%s",
            ws_id, entry.entry_id, result.get("candidates"), result.get("events"),
            result.get("thread_updates_persisted"), result.get("skipped"),
        )
        return result

    def _fail_investigation(self, store, entry, error: str) -> None:
        """Return a first failure to pending for one more run; record a second as failed, not stale, so the
        consumer's next pull reports it.

        A run that saved a finding before it raised is recorded as failed at once, since a retry would save a second
        finding beside it. The first run's `started_at` stays on a pending task, so an inferred task's retry waits
        out the hourly throttle from its first launch.
        """
        metadata = store.get_entry(entry.entry_id).metadata or {}
        attempts = metadata.get("investigation_attempts", 0) + 1
        if attempts < INVESTIGATION_ATTEMPTS and not metadata.get("investigation_finding_id"):
            store.update_entry_metadata_fields(entry.entry_id, {
                "investigation_status": "pending",
                "investigation_attempts": attempts,
                "investigation_error": error[:500],
            })
            return
        store.update_entry_metadata_fields(entry.entry_id, {
            "investigation_status": "failed",
            "investigation_attempts": attempts,
            "completed_at": self._now_iso(),
            "investigation_error": error[:500],
        })

    def _mark_failed(self, store, entry_id: str, error: str, status_field: str, error_field: str) -> None:
        store.update_entry_metadata_fields(entry_id, {
            status_field: "failed",
            "completed_at": self._now_iso(),
            error_field: error[:500],
        })
        store.flag_stale(entry_id, f"{status_field.split('_')[0]} failed: {error[:80]}", entry_id)
