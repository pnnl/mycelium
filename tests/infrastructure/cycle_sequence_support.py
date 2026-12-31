"""A counting stand-in for the model stages a sequence replay calls, shared by the sequence harness's gate tests.

Strategy: synthesis files every new record in the batch into one new thread, routing prepares one message
for a named recipient about the first thread in the prompt, and Germinate proposes no change, or gives a named
person, or the agent, one step on the first thread shown. It records each stage and prompt, and decides nothing a model would.
Entry points: CountingModel.
"""

from __future__ import annotations

import json
import re

import yaml


def allow_dispatch(copy, **grants):
    """Give only the named permissions in a disposable test snapshot."""
    config = yaml.safe_load((copy / "workspace.yaml").read_text())
    config["planning"] = dict(mode="active", signal=True, **grants)
    (copy / "workspace.yaml").write_text(yaml.safe_dump(config))
    # Inferred questions require review. An authorized dispatch fixture starts
    # with a human question instead of implicitly accepting a model suggestion.
    author = next(iter(grants.get("contacts") or grants["agent_jobs"]))
    withheld = yaml.safe_load((copy / "withheld.yaml").read_text())
    withheld.append(dict(name="records-question", entry_type="open_question", source_user=author,
                         content="Which records support the change?"))
    (copy / "withheld.yaml").write_text(yaml.safe_dump(withheld))
    sequence = yaml.safe_load((copy / "sequence.yaml").read_text())
    sequence["steps"][0]["append"].append("records-question")
    (copy / "sequence.yaml").write_text(yaml.safe_dump(sequence))


class CountingModel:
    """Record each requested stage. Give one named actor a proposed task per scripted decision."""

    def __init__(self, recipient: str | None = None, failing_stage: str | None = None,
                 objective_ids: tuple[str, ...] = ("redox",), step_actors: tuple[str, ...] = (),
                 agent_result_for: str | None = None):
        self.recipient = recipient
        self.failing_stage = failing_stage
        self.objective_ids = objective_ids
        self.step_actors = list(step_actors)
        self.agent_result_for = agent_result_for
        self.stages: list[str] = []
        self.prompts: list[str] = []

    def __call__(self, prompt: str, *, schema: dict, **_options) -> dict:
        self.prompts.append(prompt)
        stage = _stage(schema)
        self.stages.append(stage)
        if stage == self.failing_stage:
            raise RuntimeError(f"stand-in {stage} failure")
        if stage == "germinate_decision":
            if self.step_actors:
                return _proposal(prompt, self.step_actors.pop(0), self.agent_result_for)
            return dict(questions=[], tasks=[], queue=[])
        if stage == "signal_decision":
            return dict(deliveries=[], escalations=[])
        if schema.get("title") == "Mycelium Pollinate v5":
            data = json.loads(prompt.split("\n", 1)[1])["data"]
            keys = [row["entry_id"] for row in data["inputs"]]
            change = dict(new_thread_key=f"batch-{len(self.prompts)}", synthesis="The record changes the question.",
                          update_summary="New evidence.", change_type="new_connection",
                          open_question="Which record should we check?", material_evidence_ids=keys,
                          objective_ids=list(self.objective_ids))
            return dict(inputs=[], changes=[change])
        if stage == "recipient_message_policy":
            return self._prepare_one_message(prompt)
        return self._file_into_new_thread(prompt)

    def _file_into_new_thread(self, prompt: str) -> dict:
        aliases = sorted(set(re.findall(r'"entry_id": "(E\d{3})"', prompt)))
        key = f"replay-batch-{len(self.prompts)}"
        return {
            "entry_decisions": [
                {"entry_id": alias, "action": "material_update", "thread_id": None,
                 "new_thread_key": key, "reason": "The record changes the redox question."}
                for alias in aliases
            ],
            "thread_updates": [{
                "thread_id": None, "new_thread_key": key,
                "title": f"Redox batch {len(self.prompts)}",
                "synthesis": "The zwf deletion changes NADPH supply.",
                "open_question": "Does GND1 restore NADPH after the zwf deletion?",
                "change_type": "new_connection",
                "update_summary": f"Batch {len(self.prompts)} adds redox evidence.",
                "material_evidence_ids": aliases,
                "objective_ids": [self.objective_ids[0]],
                "novelty": 0.8, "scientific_importance": 0.8, "actionability": 0.7,
                "remaining_gap": "Measure NADPH after perturbing GND1.",
            }],
            "objective_progress": [{
                "objective_id": objective_id, "status": "active",
                "summary": "Redox evidence is accumulating.",
                "unresolved_gaps": ["Perturb GND1."],
                "evidence_entry_ids": aliases,
            } for objective_id in self.objective_ids],
        }

    def _prepare_one_message(self, prompt: str) -> dict:
        thread_id = re.search(r'"thread_id": "(thread_[0-9a-f]+)"', prompt).group(1)
        evidence_id = re.search(r'"entry_id": "([0-9a-f-]{36})"', prompt).group(1)
        return {"decisions": [{
            "recipient_user_id": self.recipient, "action": "enqueue", "thread_id": thread_id,
            "utility": 0.9, "target_advanced": self.objective_ids[0], "reason": "It bears on the NADPH question.",
            "message": "GND1 overexpression restores NADPH in the zwf deletion strain.",
            "evidence_entry_ids": [evidence_id], "alternative_thread_ids": [], "alternative_summary": "",
        }]}


def _proposal(prompt, actor, beneficiary):
    data = json.loads(prompt.split("\n", 1)[1])["data"]
    thread, item = next((key, row) for key, row in data["records"].items() if row["type"] == "thread")
    sources = [thread, *item["material"]]
    question = dict(ref="q", action="add", text="Which records support the change?",
                    settlement="Identify dated evidence.", objectives=[data["objectives"][0]["id"]], sources=sources, reason="Check the evidence.")
    known = data["plan"]["questions"]
    target = next(iter(known), "q")
    additions = [] if known else [question]
    instruction = dict(owner=actor, questions=[target], inputs=[], output="Record list", check="Each record dated")
    task = dict(ref="work", action="add", sources=sources, reason="Check the dates.", thread_entry_id=thread,
                instruction=instruction)
    if actor == "agent":
        instruction.update(beneficiary=beneficiary, reviewer=beneficiary)
        return dict(questions=additions, tasks=[task], queue=["work"])
    invite = dict(ref="work", action="invite", sources=sources, reason="Supply dates.", thread_entry_id=thread)
    return dict(questions=additions, tasks=[task, invite], queue=[])


def _stage(schema: dict) -> str:
    """Distinguish the three planning operators and the Pollinate-only routing schema."""
    names = {"Mycelium Germinate v5": "germinate_decision", "Mycelium Pollinate v5": "thread_batch_synthesis",
             "Mycelium Signal v5": "signal_decision"}
    if schema.get("title") in names:
        return names[schema["title"]]
    return "recipient_message_policy" if "decisions" in schema["properties"] else "thread_batch_synthesis"
