"""
Network Simulator — heartbeat-based multi-user session orchestrator.

Runs a sequence of sessions across simulated users. Each session uses the
SAME code path as a production Claude Chat session:

  * SessionRunner drives the OPAL side: reads project_instructions.md,
    runs core_utils.agent_loop with the shared TOOL_DEFINITIONS, and
    invokes the session-wrapped executors (auto-capture + session log).
  * UserAgent drives the researcher side: LLM-generated messages,
    conditioned on the agent's persona, a per-session scenario, and the
    full in-session transcript so far.

The sim is not a perfect Claude Chat reproduction — Claude Chat's outer
loop is in Anthropic infrastructure — but the tool surface, the agent
loop shape, and the system prompt are all the same as production. Any
drift is in one place (core_utils.agent_loop + project_instructions.md)
and fixing it fixes both sides.

Each run lives in its own workspace under $data_root, named
sim/{simulation.name}_<UTC-ts> by default.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import yaml

from opal.project_config import ProjectConfig
from evals.session_runner import SessionRunner
from opal.tool_executors import BACKGROUND_TOOL_DEFS, build_tool_executors
from opal.workspace import WorkspaceRegistry, validate_workspace_id

from evals.simulator.user_agent import UserAgent, UserAgentConfig

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclass
class SessionTranscript:
    """Full record of one simulated session."""
    session_id: str
    user_id: str
    simulated_time: str
    scenario: str                  # the researcher's goal for this session
    turns: list[dict]              # [{role, content}]
    greeting: str | None
    post_session_summary: dict | None
    duration_turns: int
    store_entries_created: list[dict] = field(default_factory=list)


@dataclass
class SimulationRun:
    """Output of a full simulation."""
    name: str
    config_path: str
    sessions: list[SessionTranscript]
    store_snapshot: list[dict]     # all entries at end of simulation
    metrics: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Session-scoping helper
# ---------------------------------------------------------------------------

def _entry_belongs_to_session(entry: dict, runner_session_id: str | None) -> bool:
    """Decide whether a newly-written store entry belongs to this session.

    An entry belongs when either (a) its metadata.session_id matches the
    SessionManager-minted session_id this runner used, or (b) it lacks
    session_id metadata entirely. The "missing" branch is the fall-through
    for direct-agent store_write calls that did not pass session_id through
    metadata_json; those are synchronous to the agent loop and so they
    cannot belong to a different session by construction.

    runner_session_id is None when the runner was never started (e.g. a
    test path); in that case every newly-written entry passes the filter
    so behavior matches the historical "entry_id novelty" rule.
    """
    if runner_session_id is None:
        return True
    metadata_session_id = entry.get("metadata", {}).get("session_id")
    if metadata_session_id is None:
        return True
    return metadata_session_id == runner_session_id


# ---------------------------------------------------------------------------
# Network simulator
# ---------------------------------------------------------------------------

class NetworkSimulator:
    """Heartbeat-based multi-user session orchestrator.

    Each simulation run lives in its own workspace under
    project_config.data_root. Everything the run produces —
    knowledge_store.jsonl, sessions/, and any grader output the driver
    writes — lands inside that single workspace directory.

    Session scenarios are required. Each entry in schedule.sessions must
    include a `scenario` string describing what the researcher is trying
    to accomplish in that specific session. The UserAgent uses it plus
    its persistent (cross-session) memory to generate messages.
    """

    def __init__(
        self,
        config_path: str,
        project_root: str,
        workspace_id: str | None = None,
    ):
        with open(config_path) as f:
            self._config = yaml.safe_load(f)

        self._validate_config(config_path)

        self._project_root = project_root
        self._instructions_path = Path(project_root) / "src" / "project_instructions.md"
        self._data_dir = os.path.join(project_root, "data")
        self._schema_dir = os.path.join(project_root, "schemas")

        project_config = ProjectConfig(project_root)

        if workspace_id is None:
            ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            workspace_id = f"sim/{self._config['simulation']['name']}_{ts}"
        validate_workspace_id(workspace_id)
        self._workspace_id = workspace_id

        def factory(store, project_config=project_config, **_registry_kwargs):
            # WorkspaceRegistry.get() passes per-workspace data_dir /
            # schema_dir that resolve to empty store/sim/<run>/{data,schemas}
            # directories. Accept those kwargs for signature compatibility
            # but ignore them: the simulator must point at the project-wide
            # inputs (self._data_dir, self._schema_dir) so the agents see
            # real CSV/XLSX files and existing schemas. Per-workspace input
            # seeding can be added later if a run needs it explicitly.
            return build_tool_executors(
                store,
                data_dir=self._data_dir,
                schema_dir=self._schema_dir,
                project_config=project_config,
            )

        registry = WorkspaceRegistry(
            data_root=project_config.data_root,
            build_tool_executors=factory,
            tool_definitions=BACKGROUND_TOOL_DEFS,
            project_config=project_config,
        )
        self._workspace = registry.get(workspace_id)
        self._seed_workspace_if_configured(project_root)

        # Load user agents
        self._agents: dict[str, UserAgent] = {}
        for user_cfg in self._config["users"]:
            agent_config = UserAgentConfig.from_yaml(
                os.path.join(project_root, user_cfg["config"])
            )
            self._apply_user_agent_overrides(agent_config)
            self._agents[agent_config.user_id] = UserAgent(agent_config)

        self._visibility_delay_hours = (
            self._config.get("concurrency", {}).get("visibility_delay_hours", 4)
        )
        self._opal_max_iterations = (
            self._config.get("simulation", {}).get("opal_max_iterations", 10)
        )

    @property
    def workspace_id(self) -> str:
        return self._workspace_id

    @property
    def workspace_root(self) -> Path:
        return self._workspace.root

    # ------------------------------------------------------------------
    # Config validation — fail loudly on malformed sim configs.
    # ------------------------------------------------------------------

    def _validate_config(self, config_path: str) -> None:
        sessions = self._config.get("schedule", {}).get("sessions", [])
        if not sessions:
            raise ValueError(f"{config_path}: schedule.sessions is empty.")
        for i, spec in enumerate(sessions):
            for key in ("user_id", "simulated_time", "scenario"):
                if key not in spec or not spec[key]:
                    raise ValueError(
                        f"{config_path}: schedule.sessions[{i}] is missing required field "
                        f"'{key}'. Each session must specify user_id, simulated_time, and "
                        f"scenario (what the researcher is trying to do this session)."
                    )

    def _seed_workspace_if_configured(self, project_root: str) -> None:
        seed_path = self._config.get("simulation", {}).get("seed_knowledge_store")
        if not seed_path:
            return

        source = Path(seed_path)
        if not source.is_absolute():
            source = Path(project_root) / source
        if not source.is_file():
            raise ValueError(f"Configured seed_knowledge_store does not exist: {source}")

        target = self._workspace.store.store_path
        if target.exists() and target.read_text().strip():
            raise ValueError(
                f"Refusing to seed non-empty workspace store at {target}. "
                f"Use a fresh workspace or omit simulation.seed_knowledge_store."
            )
        shutil.copyfile(source, target)

    def _apply_user_agent_overrides(self, agent_config: UserAgentConfig) -> None:
        overrides = self._config.get("user_agent_overrides", {})
        session_behavior = overrides.get("session_behavior", {})
        if session_behavior:
            agent_config.session_behavior.update(session_behavior)

    # ------------------------------------------------------------------
    # Run orchestration
    # ------------------------------------------------------------------

    def run(self) -> SimulationRun:
        """Execute the full simulation schedule."""
        transcripts = []

        for i, session_spec in enumerate(self._config["schedule"]["sessions"], 1):
            user_id = session_spec["user_id"]
            simulated_time = session_spec["simulated_time"]
            scenario = session_spec["scenario"]
            scripted_messages = session_spec.get("scripted_user_messages")
            agent = self._agents[user_id]

            total = len(self._config["schedule"]["sessions"])
            print(f"[{i}/{total}] starting session: user={user_id} time={simulated_time}")
            log.info("Starting session %d/%d for %s at %s", i, total, user_id, simulated_time)
            transcript = self._run_session(
                agent, simulated_time, scenario, scripted_messages
            )
            transcripts.append(transcript)
            print(f"[{i}/{total}] done: {transcript.duration_turns} user turns")

        store_snapshot = [e.to_dict() for e in self._workspace.store.read_entries()]

        return SimulationRun(
            name=self._config["simulation"]["name"],
            config_path="",
            sessions=transcripts,
            store_snapshot=store_snapshot,
        )

    def _run_session(
        self,
        agent: UserAgent,
        simulated_time: str,
        scenario: str,
        scripted_user_messages: list[str] | None = None,
    ) -> SessionTranscript:
        """Run one session: UserAgent generates user messages, SessionRunner
        produces OPAL responses via the real agent loop + real tools."""
        agent.start_new_session(scenario)
        user_id = agent.user_id
        before_entries = [e.to_dict() for e in self._workspace.store.read_entries()]
        before_ids = {e["entry_id"] for e in before_entries}

        runner = SessionRunner(
            workspace=self._workspace,
            user_id=user_id,
            data_dir=self._data_dir,
            schema_dir=self._schema_dir,
            instructions_path=self._instructions_path,
            verbose=False,
            max_iterations=self._opal_max_iterations,
        )

        turns: list[dict] = []
        greeting = runner.start()
        # Captured immediately after start() so the session_id is read while
        # the lifecycle is still active. After runner.end() the SessionManager
        # has cleared the active map and runner.session_id flips to None.
        runner_session_id = runner.session_id
        if greeting:
            agent.observe_assistant(greeting)

        user_messages = (
            list(scripted_user_messages)
            if scripted_user_messages is not None
            else None
        )

        while not runner.session_closed:
            if user_messages is not None:
                if not user_messages:
                    break
                user_msg = user_messages.pop(0)
            elif agent.is_done():
                break
            else:
                user_msg = agent.generate_message()
            turns.append({"role": "user", "content": user_msg})

            opal_response = runner.turn(user_msg)
            # Bye detection inside turn() may close the session before OPAL
            # generates a response; record what we have either way.
            if runner.session_closed:
                break
            turns.append({"role": "assistant", "content": opal_response})
            if user_messages is None:
                agent.observe_assistant(opal_response)

        post_session = None
        result = runner.end()
        if result is not None:
            post_session = {
                "completed": result.summary.completed,
                "open_questions": result.summary.open_questions,
                "tasks_queued": len(result.pending_entry_ids),
            }

        # Block until THIS session's async intent_review job finishes so
        # the after_entries snapshot includes the cross_user_links,
        # implicit_intents, new_statements, and task_scope entries this
        # session produced. Without the wait, the snapshot races the
        # background worker thread and per-thread graders see an empty
        # store_entries_created for sessions whose review hasn't landed.
        self._workspace.session_mgr.wait_for_reviews(raise_errors=True)

        session_id = f"{user_id}_{simulated_time.replace(':', '-')}"
        after_entries = [e.to_dict() for e in self._workspace.store.read_entries()]
        # Filter created entries to those this session is responsible for.
        # Background intent_review threads from a prior session can land
        # entries inside this session's wall-clock window; metadata.session_id
        # is the authoritative tag because intent_review stamps it on every
        # entry it writes. Entries that legitimately lack session_id (e.g.
        # direct-agent store_write that did not pass it through metadata_json)
        # fall through the filter so this session is not credited as missing
        # work it actually produced.
        created_entries = [
            e for e in after_entries
            if e["entry_id"] not in before_ids
            and _entry_belongs_to_session(e, runner_session_id)
        ]
        return SessionTranscript(
            session_id=session_id,
            user_id=user_id,
            simulated_time=simulated_time,
            scenario=scenario,
            turns=turns,
            greeting=greeting,
            post_session_summary=post_session,
            duration_turns=len([t for t in turns if t["role"] == "user"]),
            store_entries_created=created_entries,
        )
