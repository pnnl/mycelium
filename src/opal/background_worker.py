"""Drain background tasks and enqueue configured Pollinate workspaces.

Strategy: run as a daemon thread inside the MCP server. Each tick walks
every workspace and dispatches by content flag — pending_investigation
runs BackgroundInvestigator, pending_pollination runs the pollinate
dispatcher. Entries move through a claim cycle (None/pending → executing
→ completed | failed) tracked on per-flag status fields
(investigation_status, pollination_status) so a mixed queue stays
correctly typed. If an investigation crashes mid-execution its claim ages out
and returns to pending. A stale Pollinate claim instead opens the workspace
circuit and becomes failed, because replaying an unknown partial LLM workflow
is unsafe. Pollinate configuration is re-read every tick. A positive
interval_minutes enables incremental scheduling with a one-hour minimum;
without it, the existing daily_at schedule remains unchanged. Both schedules
share one enqueue path and cannot queue empty or active duplicate work.
Pollinate is default-deny: both ``background_worker.pollinate_enabled`` and
the workspace's ``pollinate.enabled`` must be exactly ``true``. Configuration
is re-read for every workspace tick, and interval schedules are clamped to a
minimum of one hour. The one-workspace operator path bypasses activation but
retains the execution budget and circuit breaker.

Entry points:
  BackgroundWorker(registry, build_investigator, config=None)
                                  construct.
  BackgroundWorker.start()        spawn the daemon thread.
  BackgroundWorker.stop(timeout)  signal shutdown and join.
  BackgroundWorker.tick()         one poll cycle; returns tasks completed.
  BackgroundWorker.run_pollination_once(workspace_id)
                                  drain one named workspace without scanning.

This worker is the sole queue consumer. Session start only reads already
published results and active lifecycle status from the Knowledge Store.
"""

from __future__ import annotations

import json
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, time as dtime, timedelta, timezone
from typing import Any, Callable
from zoneinfo import ZoneInfo

from opal import pollinate as pollinate_mod
from opal.background_investigator import BackgroundInvestigator, TaskScope
from opal.core_utils import workspace_llm_scope
from opal.llm_credentials import WorkspaceCredentialError
from opal.inbox import InboxStore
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
    ):
        cfg = {**DEFAULTS, **(config or {})}
        self._registry = registry
        self._build_investigator = build_investigator
        self._poll_interval   = cfg["poll_interval_s"]
        self._stale_threshold = cfg["stale_threshold_s"]
        self._enabled         = cfg["enabled"]
        self._pollinate_enabled = cfg["pollinate_enabled"]
        self._max_workspace_workers = max(1, int(cfg["max_workspace_workers"]))
        self._clock           = clock or (lambda: datetime.now(timezone.utc))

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
        even when many tasks pile up.
        """
        self._reload_global_pollinate_switch()
        contexts = list(self._registry.iter_contexts())
        if len(contexts) <= 1 or self._max_workspace_workers == 1:
            return sum(self._tick_workspace(ws_id, ctx) for ws_id, ctx in contexts)
        worker_count = min(self._max_workspace_workers, len(contexts))
        with ThreadPoolExecutor(
            max_workers=worker_count,
            thread_name_prefix="opal-bg-workspace",
        ) as executor:
            futures = [
                executor.submit(self._tick_workspace, ws_id, ctx)
                for ws_id, ctx in contexts
            ]
            return sum(future.result() for future in futures)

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
                return self._drain_workspace(ws_id, ctx)
        except WorkspaceCredentialError as error:
            log.error("Skipping workspace %s: %s", ws_id, error)
            return 0

    def _current_project_config(self, ws_id: str, ctx: Any) -> Any:
        reload = getattr(self._registry, "reload_project_config", None)
        if reload is None:
            return getattr(ctx, "project_config", None)
        return reload(ws_id)

    def _drain_workspace(self, ws_id: str, ctx: Any) -> int:
        store = ctx.store
        session_manager = getattr(ctx, 'session_mgr', None)
        if session_manager is not None:
            session_manager.enable_automatic_review()
            session_manager.schedule_recorded_reviews(now=self._clock())
        ran = 0
        self._reclaim_stale(store, ws_id, "investigation_status")

        inv_entry = self._find_one_pending(store, "pending_investigation", "investigation_status")
        if inv_entry is not None and self._claim(store, inv_entry, ws_id, "investigation_status"):
            try:
                self._execute_investigation(ctx, inv_entry, ws_id)
                ran += 1
            except Exception as error:
                self._mark_failed(
                    store,
                    inv_entry.entry_id,
                    str(error),
                    "investigation_status",
                    "investigation_error",
                )
                log.exception("Investigation failed: ws=%s entry=%s", ws_id, inv_entry.entry_id)

        if self._pollinate_enabled is True:
            pollinate_config = self._read_pollinate_config(ws_id)
            if pollinate_config.get("enabled") is True:
                self._reclaim_stale(store, ws_id, "pollination_status")
                self._maybe_enqueue_scheduled_pollinate(ctx, ws_id, pollinate_config)
                result = self._drain_one_pollination(ctx, ws_id)
                if result["status"] == "completed":
                    ran += 1
                    # Queue the next bounded backlog slice immediately; the next tick
                    # still drains at most one organization job for this workspace.
                    pollinate_mod.run_pollinate_impl(ctx.store, ctx.root, 'backlog-continuation')
                self._drain_thread_delivery(ctx, ws_id)
        return ran

    def _drain_thread_delivery(self, ctx, workspace_id):
        from opal.pollinate_delivery_work import drain_one_delivery
        config = self._registry.reload_project_config(workspace_id)
        with pollinate_mod._pollinate_call_budget(1):
            return drain_one_delivery(ctx.store, workspace_id=workspace_id,
                recipient_profiles=dict(getattr(config, 'pollinate_user_profiles', {}) or {}),
                inbox_store=InboxStore(ctx.root, getattr(ctx, 'sessions_dir', ctx.root / 'sessions')),
                complete=lambda prompt, schema, stage: pollinate_mod._complete_pollinate_structured(
                    stage, prompt, schema=schema, reasoning_effort='high'))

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
        """Drain at most one Pollinate task from exactly one named workspace."""
        ctx = self._registry.get(workspace_id)
        config = self._current_project_config(workspace_id, ctx)
        with workspace_llm_scope(workspace_id, config):
            self._reclaim_stale(ctx.store, workspace_id, "pollination_status")
            return self._drain_one_pollination(ctx, workspace_id)

    def _drain_one_pollination(self, ctx: Any, workspace_id: str) -> dict:
        circuit = pollinate_mod.pollinate_circuit_status(ctx.root)
        if circuit.get("open") is True:
            return {
                "status": "circuit_open",
                "task_entry_id": circuit.get("task_entry_id"),
                "reason": circuit.get("reason", ""),
            }
        entry = self._find_one_pollination_ready(ctx.store)
        if entry is None:
            return {"status": "no_pending_task", "task_entry_id": None}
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
            return {
                "status": "completed",
                "task_entry_id": entry.entry_id,
                "result": result,
            }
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

    def _find_one_pending(self, store, content_flag: str, status_field: str) -> Any | None:
        kind = status_field.removesuffix('_status')
        if kind == 'investigation':
            return store.next_investigation(now=self._now_iso())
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

    def _reclaim_stale(self, store, ws_id: str, status_field: str) -> None:
        """Requeue stale investigations but fail and circuit stale Pollinate work."""
        threshold = self._stale_threshold
        now = self._now().timestamp()
        kind = status_field.removesuffix('_status')
        for e in store.read_work_queue(kind, ('executing',)):
            if e.stale:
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
                if status_field == "pollination_status":
                    self._fail_stale_pollination_claim(store, e, ws_id, age)
                    continue
                log.warning(
                    "Reclaiming stale claim: ws=%s entry=%s field=%s age=%.0fs",
                    ws_id, e.entry_id, status_field, age,
                )
                store.update_entry_metadata(e.entry_id, status_field, "pending")

    def _fail_stale_pollination_claim(self, store, entry, ws_id: str, age: float) -> None:
        try:
            task_data = json.loads(entry.content)
        except (json.JSONDecodeError, TypeError):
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

    def _execute_investigation(self, ctx, entry, ws_id: str) -> None:
        store = ctx.store
        data  = json.loads(entry.content)
        scope = TaskScope(**data["scope"])

        investigator = self._build_investigator(ctx)
        try:
            finding_id = investigator.investigate(scope)
        finally:
            self._record_investigation_execution(store, entry.entry_id, investigator)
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
        task_updates = {
            "investigation_status": "completed",
            "completed_at": completed_at,
        }
        if finding_id:
            task_updates["investigation_finding_id"] = finding_id
        store.update_entry_metadata_fields(entry.entry_id, task_updates)
        store.flag_stale(entry.entry_id, "investigation executed by worker", entry.entry_id)
        log.info(
            "Completed background_task: ws=%s entry=%s finding=%s",
            ws_id, entry.entry_id, finding_id,
        )

    @staticmethod
    def _record_investigation_execution(store, entry_id, investigator):
        metadata = {}
        notebook = getattr(investigator, "last_notebook_path", None)
        outcome = getattr(investigator, "last_outcome", None)
        if notebook is not None:
            metadata["investigation_notebook_path"] = notebook
        if outcome is not None:
            metadata["investigation_outcome"] = outcome
        if metadata:
            store.update_entry_metadata_fields(entry_id, metadata)

    def _execute_pollination(self, ctx, entry, ws_id: str) -> dict:
        store = ctx.store
        pc = self._registry.reload_project_config(ws_id)
        result = pollinate_mod.dispatch_pollinate_task(
            store=store,
            workspace_root=ctx.root,
            workspace_id=ws_id,
            project_description=getattr(pc, "project_description", ""),
            project_objectives=list(getattr(pc, "project_objectives", ())),
            task_entry=entry,
            recipient_profiles=dict(getattr(pc, "pollinate_user_profiles", {}) or {}),
            inbox_store=InboxStore(
                ctx.root,
                getattr(ctx, "sessions_dir", ctx.root / "sessions"),
            ),
        )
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
            "pollination_messages_enqueued": result.get("recipient_decisions_enqueued", 0),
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

    def _mark_failed(self, store, entry_id: str, error: str, status_field: str, error_field: str) -> None:
        store.update_entry_metadata_fields(entry_id, {
            status_field: "failed",
            "completed_at": self._now_iso(),
            error_field: error[:500],
        })
        store.flag_stale(entry_id, f"{status_field.split('_')[0]} failed: {error[:80]}", entry_id)
