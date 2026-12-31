"""
User Agent — LLM-driven simulated researcher.

Each UserAgent has:
  * A persona (role, expertise, background, interaction style) — static.
  * Cross-session memory (what findings were shown, which recs were acted
    on, which tags were used) — persistent across sessions in a run.
  * A scenario for the current session (what this researcher is trying
    to do today) — set at start_new_session().
  * The full in-session transcript — built up turn by turn, fed back to
    the generator so later turns coherently build on earlier ones.

The agent produces text messages. It does NOT call OPAL tools. The
NetworkSimulator routes its messages into a SessionRunner, which runs
the real production agent loop with real tools and returns OPAL's
response. The agent then observes that response and generates the next
message.
"""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass, field
from typing import Any

import yaml

from opal.core_utils import llm_call

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Cross-session memory — what the researcher remembers between sessions.
# ---------------------------------------------------------------------------

@dataclass
class AgentMemory:
    """Persistent memory across sessions.

    Deliberately summary-level, not full-transcript: a researcher
    remembers the outcomes and commitments, not the verbatim turns of
    last week's conversation. Within a session, coherence is the job of
    the session transcript (see UserAgent._transcript).
    """
    session_count: int = 0
    findings_seen: list[str] = field(default_factory=list)
    own_results: list[str] = field(default_factory=list)
    open_questions: list[str] = field(default_factory=list)
    tags_used: list[dict] = field(default_factory=list)
    recommendations_received: list[str] = field(default_factory=list)
    recommendations_acted_on: list[str] = field(default_factory=list)
    recommendations_ignored: list[str] = field(default_factory=list)

    def summary(self) -> str:
        parts = []
        if self.own_results:
            parts.append(f"My results so far: {'; '.join(self.own_results[-5:])}")
        if self.open_questions:
            parts.append(f"Open questions: {'; '.join(self.open_questions[-3:])}")
        if self.findings_seen:
            parts.append(f"Findings from others: {'; '.join(self.findings_seen[-3:])}")
        if self.recommendations_received:
            parts.append(f"Recent recommendations: {'; '.join(self.recommendations_received[-3:])}")
        return "\n".join(parts) if parts else "No prior context."


# ---------------------------------------------------------------------------
# Agent config
# ---------------------------------------------------------------------------

@dataclass
class UserAgentConfig:
    """Loaded from a YAML config file."""
    user_id: str
    role: str
    expertise: str
    datasets: list[str]
    research_background: str
    current_goals: list[str]
    interaction_style: dict
    session_behavior: dict

    @classmethod
    def from_yaml(cls, path: str) -> "UserAgentConfig":
        with open(path) as f:
            data = yaml.safe_load(f)
        return cls(
            user_id=data["user_id"],
            role=data["role"],
            expertise=data["expertise"],
            datasets=data["datasets"],
            research_background=data["research_background"],
            current_goals=data["current_goals"],
            interaction_style=data.get("interaction_style", {}),
            session_behavior=data.get("session_behavior", {}),
        )


# ---------------------------------------------------------------------------
# Prompt template
# ---------------------------------------------------------------------------

_USER_AGENT_SYSTEM = """\
You are role-playing as a researcher interacting with an AI data science assistant (OPAL).
You are NOT the assistant — you are the HUMAN USER.

## Your persona
Name: {user_id}
Role: {role}
Expertise: {expertise}
Background: {research_background}

## Your standing research goals
{standing_goals}

## Your plan for THIS session
{scenario}

## Your interaction style
- Verbosity: {verbosity}
- You {followup_style} ask follow-up questions
- You {challenge_style} challenge surprising results
- You {tag_style} use hashtag commands (#share, #result, #idea, #question, #note)

## What you remember from prior sessions
{memory_summary}

## What to do
Generate a single realistic message that this researcher would type next.
Use the full conversation below to stay coherent with what you've already
said or asked this session. Do not repeat yourself; build on prior turns.

Possible actions:
- Ask an analytical question ("Run PCA on proteomics", "Compare Low nitrogen vs Control")
- React to a finding ("Interesting, that confirms my hypothesis about...")
- Tag something (#share this finding, #result ceramide pathway drops)
- Ask about another researcher's work ("What did Jeff find?")
- Provide feedback on a recommendation ("Good idea, let's do that" or "Not relevant right now")
- Sign off when you feel done ("{bye_style}")

Output ONLY the message text. No role labels, no markdown, no explanation."""


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------

class UserAgent:
    """LLM-driven simulated researcher."""

    def __init__(self, config: UserAgentConfig):
        self.config = config
        self.memory = AgentMemory()
        self._scenario: str = ""
        self._transcript: list[dict[str, str]] = []  # [{role, content}] within current session
        self._turn_count = 0
        self._max_turns = self._roll_max_turns()

    # ------------------------------------------------------------------
    # Session lifecycle
    # ------------------------------------------------------------------

    def start_new_session(self, scenario: str) -> None:
        """Reset per-session state. scenario describes what the researcher
        is trying to accomplish today — required."""
        if not scenario or not scenario.strip():
            raise ValueError(
                f"UserAgent.start_new_session requires a non-empty scenario for {self.user_id}. "
                f"Each session must describe what the researcher is trying to do."
            )
        self._scenario = scenario
        self._transcript = []
        self.memory.session_count += 1
        self._turn_count = 0
        self._max_turns = self._roll_max_turns()

    def is_done(self) -> bool:
        """Whether the agent wants to end the session."""
        return self._turn_count >= self._max_turns

    @property
    def user_id(self) -> str:
        return self.config.user_id

    # ------------------------------------------------------------------
    # Message generation
    # ------------------------------------------------------------------

    def generate_message(self) -> str:
        """Generate the researcher's next message, conditioned on persona,
        cross-session memory, this session's scenario, and the full
        in-session transcript so far."""
        if not self._scenario:
            raise RuntimeError(
                f"UserAgent.generate_message called before start_new_session for {self.user_id}."
            )
        self._turn_count += 1

        if self._turn_count >= self._max_turns:
            bye = self.config.session_behavior.get("bye_style", "bye")
            self._transcript.append({"role": "user", "content": bye})
            return bye

        system = self._build_system_prompt()
        user_prompt = self._build_user_prompt()

        response = llm_call(
            task_prompt=user_prompt,
            sys_prompt=system,
        ).strip()

        self._transcript.append({"role": "user", "content": response})
        return response

    def observe_assistant(self, response: str) -> None:
        """Record OPAL's response in the in-session transcript and update
        cross-session memory heuristics."""
        self._transcript.append({"role": "assistant", "content": response})

        lower = response.lower()
        if any(phrase in lower for phrase in
               ["suggest", "recommend", "you could", "next step", "consider"]):
            self.memory.recommendations_received.append(response[:200])
        if any(phrase in lower for phrase in
               ["found", "result", "significant", "p-value", "enrichment"]):
            self.memory.findings_seen.append(response[:200])

    def observe_own_tag(self, tag: str, content: str) -> None:
        """Record that this agent used a tag (for memory continuity)."""
        self.memory.tags_used.append({"tag": tag, "content": content[:200]})

    # ------------------------------------------------------------------
    # Prompt assembly
    # ------------------------------------------------------------------

    def _build_system_prompt(self) -> str:
        style = self.config.interaction_style
        return _USER_AGENT_SYSTEM.format(
            user_id=self.config.user_id,
            role=self.config.role,
            expertise=self.config.expertise,
            research_background=self.config.research_background.strip(),
            standing_goals="\n".join(f"- {g}" for g in self.config.current_goals),
            scenario=self._scenario.strip(),
            verbosity=style.get("verbosity", "normal"),
            followup_style="frequently" if style.get("asks_followups") else "rarely",
            challenge_style="sometimes" if style.get("challenges_results") == "sometimes" else "rarely",
            tag_style="actively" if style.get("uses_tags") else "rarely",
            memory_summary=self.memory.summary(),
            bye_style=self.config.session_behavior.get("bye_style", "bye"),
        )

    def _build_user_prompt(self) -> str:
        """Format the current in-session conversation for the LLM.

        Empty transcript → this is the opening message; give the agent a
        hint it's starting. Otherwise → show the full conversation so far
        and ask for the next turn."""
        if not self._transcript:
            return (
                f"This is the start of session #{self.memory.session_count} with OPAL. "
                f"Generate your opening message as {self.config.user_id}, grounded in "
                f"your plan for this session."
            )

        lines = []
        for turn in self._transcript:
            role = "OPAL" if turn["role"] == "assistant" else self.config.user_id
            lines.append(f"{role}: {turn['content']}")
        transcript_block = "\n\n".join(lines)

        return (
            f"=== CONVERSATION SO FAR ===\n{transcript_block}\n=== END CONVERSATION ===\n\n"
            f"Generate your next message as {self.config.user_id}. "
            f"Keep it coherent with what you've already said; don't restate things; "
            f"make progress toward this session's plan."
        )

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _roll_max_turns(self) -> int:
        base = self.config.session_behavior.get("turns_per_session", 6)
        var = self.config.session_behavior.get("turn_variance", 2)
        return base + random.randint(-var, var)
