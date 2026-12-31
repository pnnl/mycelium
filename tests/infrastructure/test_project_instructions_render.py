"""Test contract: rendered Claude project instructions stay in sync with the Jinja template.

How: render the runtime prompt and each tracked distro user prompt in memory,
then compare the result with the checked-in files. The renderer also runs on
copies of the tracked distro configurations, whose declared users decide which
instruction files must exist.
Out of scope: untracked local distros, so developer scratch work does not make
the gate red; whether another passage of the template contradicts a checked
phrase; and whether a model follows the instructions.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from evals.session_runner import _render_system_prompt
from opal.capability_registry import PATHWAY_GRAPH, background_capabilities
from opal.tool_executors import TOOL_DEFINITIONS
from scripts import render_project_instructions

pytestmark = pytest.mark.gate

REPO_ROOT = Path(__file__).resolve().parents[2]

NON_TOOL_CODE_REFERENCES = {
    "background_task",
    "conversation_id",
    "event_id",
    "available_details",
    "confirmed",
    "context_id",
    "dataset",
    "derived_from",
    "encrypted_pdf",
    "entry_id",
    "entry_type",
    "experiment_proposal",
    "finding",
    "hypothesis",
    "malformed_docx",
    "malformed_pdf",
    "no_extractable_text",
    "investigation_notebook",
    "markdown_link",
    "notebook_path",
    "observation",
    "open_question",
    "prepared_updates",
    "provenance_summary",
    "profile_state",
    "read_guidance",
    "recommendation",
    "related_to",
    "since",
    "semantic_details",
    "semantic_summary",
    "source_user",
    "task_id",
    "user",
    "user_id",
    "uncertainties",
    "workspace_id",
    "write",
}


def test_project_instruction_renders_are_current():
    """Render every tracked prompt target and fail if any checked-in output is stale or missing."""
    rendered = _render_expected_project_instructions()
    stale = _find_stale_rendered_files(rendered)

    assert not stale, _format_stale_render_report(stale)


def test_instruction_files_are_exactly_those_of_the_declared_users(tmp_path: Path):
    """Each tracked distro configuration declares its users, and this test reads them without the
    renderer's help. It passes when the renderer, run on copies of the configurations, writes one file
    for every declared user and no other, and when the tracked instruction files are those files and the
    runtime prompt, so that none is missing and none is left over from a removed user."""
    declared = _instruction_files_of_declared_users()

    written = _instruction_files_written_by_the_renderer(tmp_path)

    tracked = _git_ls_files("src/project_instructions*.md") + _git_ls_files("distros/*project_instructions*.md")
    assert written == declared
    assert set(tracked) == declared | {"src/project_instructions.md"}


def test_project_instructions_describe_initial_packet_and_continuing_reads():
    """Owned clients reuse their packet and discover new evidence without treating previews as sources."""
    template_text = _normalized_template_text()

    assert "do not repeat the initial retrieval" in template_text
    assert "call `get_network_context(task)`" in template_text
    assert "call `discover(task)`" in template_text
    assert "`read_entries(context_ids)`" in template_text
    assert "Discovery previews alone are not evidence" in template_text
    assert "Call `get_context(context_id)` when you need the authoritative body" in template_text


def test_start_protocol_records_before_optional_external_retrieval():
    """External startup records the opening turn before requesting relevant prior evidence. No public tool
    but `session_start` is named in the protocol before the one that records the turn, in code style or
    by a name with an underscore; a plain word such as "discover" may be ordinary English."""
    template_text = (REPO_ROOT / "src" / "project_instructions.md.j2").read_text()
    start_protocol = _section(template_text, "**At the start of every conversation:**", "**Conversation capture:**")
    public_tools = {definition["function"]["name"] for definition in TOOL_DEFINITIONS}
    before_recording = start_protocol.split("session_record_turn", 1)[0]
    named_before = _backticked_identifier_names(before_recording) | set(re.findall(r"\w+_\w+", before_recording))

    assert public_tools & named_before == {"session_start"}
    assert start_protocol.index("`session_start`") < start_protocol.index("`session_record_turn`")
    assert start_protocol.index("`session_record_turn`") < start_protocol.index("`get_network_context(task)`")
    assert "Skip it for plainly operational or self-contained requests" in start_protocol
    assert "routing summary as a clue, never as scientific evidence" in start_protocol


def test_project_memory_prompt_preserves_relevance_and_lifecycle_contracts():
    """The prompt keeps client-side restraint, attribution, logging, and close rules explicit."""
    template_text = _normalized_template_text()
    required_contracts = [
        "It is valid to select no key",
        "Do not dump the snapshot or force a memory item",
        "Never quote, paraphrase, contrast, or otherwise expose an unselected summary",
        "without calling `get_project_memory()` again",
        "Call it only when computation is material",
        "Attribute peer hypotheses, interpretations, and recommendations",
        "Routing summaries are never evidence",
        "Build the answer from resolved context only",
        "Exclude irrelevant routes silently",
        "delete any sentence whose only source is an unselected Project Memory summary",
        "including its `ctx:` prefix",
        "OPAL-owned clients record turns at the application boundary",
        "Only text actually sent is available",
        "Users do not need to say goodbye",
        "Both are optional signals",
    ]

    assert all(contract in template_text for contract in required_contracts)


def test_project_instructions_route_unnamed_literature_questions_to_pubmed():
    """Claude is told to call the bounded PubMed specialist from user intent, preserve attribution, and relay provider limits."""
    template_text = _normalized_template_text()

    assert "what papers, publications, or prior literature report" in template_text
    assert "call `literature_search(question)` directly" in template_text
    assert "even when the user does not name PubMed or the tool" in template_text
    assert "Finding, selecting, summarizing, or citing multiple papers is still a direct literature request" in template_text
    assert "do not route it through `run_investigation`" in template_text
    assert "a literature-only request" in template_text
    assert "non-literature reference providers" in template_text
    assert "Preserve each returned PMID or DOI and canonical URL" in template_text
    assert "Treat no-results statuses and provider errors as explicit outcomes" in template_text
    assert "never replace missing records with fabricated citations" in template_text


def test_project_instructions_route_images_to_bounded_deterministic_inspection():
    """Uninspected TIFF/PNG/JPEG files use the image tool's metadata ops without
    implying semantic vision, and op='vision' is the one path where real visual
    interpretation is expected — with guidance to cache what was found."""
    template_text = _normalized_template_text()

    assert "call `inspect_image(op='metadata', ...)` for TIFF/OME-TIFF/PNG/JPEG images" in template_text
    assert "`inspect_image(op='metadata'|'plane_summary'|'thumbnail')` provides deterministic metadata" in template_text
    assert "do not claim biological or semantic image interpretation" in template_text
    assert "call `inspect_image(op='vision', ...)` to see the real image pixels yourself" in template_text
    assert "save what you found as `semantic_summary`/`semantic_details` on a draft file profile" in template_text
    assert any(
        definition["function"]["name"] == "inspect_image"
        for definition in TOOL_DEFINITIONS
    )


def test_project_instructions_route_documents_to_bounded_deterministic_inspection():
    """Uninspected PDF/DOCX files use the document tool without claiming unreturned content."""
    template_text = _normalized_template_text()

    assert "`inspect_document(op='metadata', ...)` for PDF or DOCX documents" in template_text
    assert "`inspect_document` extracts real paragraph, table, and page text only" in template_text
    assert "do not claim to have read a page or table it did not actually return" in template_text
    assert any(
        definition["function"]["name"] == "inspect_document"
        for definition in TOOL_DEFINITIONS
    )


def test_project_instructions_route_pathway_graph_work_through_investigation():
    """Rendered instructions route graph work through the investigator and qualify workspace availability."""
    template_text = _normalized_template_text()
    graph_capabilities = background_capabilities((PATHWAY_GRAPH,))

    assert "PathwaySeeker" in template_text
    assert "Route requested specialist work through `run_investigation`" in template_text
    assert "only when that workspace enables the pathway-graph specialist pack" in template_text
    assert "not connected — proceeding with AI model knowledge" not in template_text
    assert {"pathway_summary", "pathway_neighbors", "pathway_path"} <= graph_capabilities


def test_project_instructions_preserve_material_tabular_row_distinctions():
    """Relayed investigations retain duplicate rows and missing-value distinctions that affect the answer."""
    template_text = _normalized_template_text()

    assert "duplicate condition rows" in template_text
    assert "measured zero versus missing/NaN" in template_text
    assert "Never collapse those distinctions into one clean value" in template_text


def test_every_prompt_named_callable_exists_on_both_public_surfaces():
    """Every callable referenced by the prompt exists in FastMCP and SessionRunner definitions."""
    import server

    template_text = (REPO_ROOT / "src" / "project_instructions.md.j2").read_text()
    fastmcp_names = set(server.mcp._tool_manager._tools)
    session_runner_names = {
        definition["function"]["name"] for definition in TOOL_DEFINITIONS
    }
    known_names = fastmcp_names | session_runner_names
    prompt_names = {
        name for name in known_names
        if re.search(rf"\b{re.escape(name)}\b", template_text)
    }
    code_references = _backticked_identifier_names(template_text)
    unknown_code_references = code_references - known_names - NON_TOOL_CODE_REFERENCES

    assert not unknown_code_references, (
        "Prompt contains unclassified callable-looking names: "
        f"{sorted(unknown_code_references)}"
    )
    assert prompt_names <= fastmcp_names, (
        f"Prompt tools missing from FastMCP: {sorted(prompt_names - fastmcp_names)}"
    )
    assert prompt_names <= session_runner_names, (
        "Prompt tools missing from SessionRunner TOOL_DEFINITIONS: "
        f"{sorted(prompt_names - session_runner_names)}"
    )


def test_prompt_name_extraction_catches_bare_backticked_tool_typos():
    """A bare misspelled tool reference remains visible to the parity classification."""
    references = _backticked_identifier_names("Use `analyse_schema` before answering.")

    assert references - NON_TOOL_CODE_REFERENCES == {"analyse_schema"}


def test_memory_tool_parameters_and_descriptions_distinguish_the_hierarchy():
    """Index, context, and evidence definitions expose distinct inputs and responsibilities."""
    definitions = {
        definition["function"]["name"]: definition["function"]
        for definition in TOOL_DEFINITIONS
    }

    assert set(definitions["get_project_memory"]["parameters"]["properties"]) == {"limit"}
    assert set(definitions["get_context"]["parameters"]["properties"]) == {
        "context_id",
        "include_provenance",
    }
    assert set(definitions["get_context_evidence"]["parameters"]["properties"]) == {
        "context_id",
        "cells",
    }
    assert "routing snapshot" in definitions["get_project_memory"]["description"]
    assert "current full visible entry" in definitions["get_context"]["description"]
    assert "notebook evidence" in definitions["get_context_evidence"]["description"]
    assert "get_context(context_id='ctx:<entry_id>')" in definitions["search_findings"]["description"]
    assert "legacy compatibility read" in definitions["search_findings"]["description"]
    assert "legacy compatibility read" in definitions["get_finding"]["description"].lower()
    assert "current visibility, staleness" in definitions["get_finding"]["description"]


def test_project_instructions_route_search_candidates_through_current_context():
    """Selected search results resolve through current context while legacy reads stay exceptional."""
    prompt_text = _normalized_template_text().replace("`", "")
    definitions = {
        definition["function"]["name"]: definition["function"]
        for definition in TOOL_DEFINITIONS
    }
    search_description = definitions["search_findings"]["description"]

    context_route = "get_context(context_id='ctx:<entry_id>')"
    legacy_boundary = "Do not use get_finding for ordinary current retrieval"

    assert context_route in prompt_text
    assert context_route in search_description
    assert legacy_boundary in prompt_text
    assert legacy_boundary in search_description


def test_runtime_prompt_construction_preserves_ids_and_memory_protocol():
    """SessionRunner can construct a scoped prompt containing the hierarchy without placeholders."""
    runtime_template = (REPO_ROOT / "src" / "project_instructions.md").read_text()

    prompt = _render_system_prompt(runtime_template, "test-memory", "lummy")

    assert "workspace_id: test-memory" in prompt
    assert "user_id: lummy" in prompt
    assert "FILL_IN_YOUR_" not in prompt
    assert "call `get_network_context(task)`" in prompt


def _render_expected_project_instructions() -> dict[Path, str]:
    template = render_project_instructions._template()
    rendered = {
        REPO_ROOT / "src" / "project_instructions.md": template.render(
            workspace_id="FILL_IN_YOUR_WORKSPACE_ID",
            user_id="FILL_IN_YOUR_USER_ID",
        )
    }
    for distro_yaml in _tracked_distro_project_yamls():
        distro_dir = distro_yaml.parent
        workspace_id = distro_dir.name
        for user_id in render_project_instructions._users(distro_yaml):
            rendered[distro_dir / f"project_instructions_{user_id}.md"] = template.render(
                workspace_id=workspace_id,
                user_id=user_id,
            )
    return rendered


def _instruction_files_of_declared_users() -> set[str]:
    """The repository path of the file that each user in a tracked distro configuration should have."""
    files = set()
    for distro_yaml in _tracked_distro_project_yamls():
        for user_id in yaml.safe_load(distro_yaml.read_text())["users"]:
            files.add(f"distros/{distro_yaml.parent.name}/project_instructions_{user_id}.md")
    return files


def _instruction_files_written_by_the_renderer(scratch: Path) -> set[str]:
    """The files the renderer leaves beside a copy of each tracked configuration, as repository paths."""
    files = set()
    for distro_yaml in _tracked_distro_project_yamls():
        distro_copy = scratch / distro_yaml.parent.name
        distro_copy.mkdir()
        shutil.copy2(distro_yaml, distro_copy)
        render_project_instructions.render_for_distro(distro_copy)
        files.update(f"distros/{distro_copy.name}/{written.name}" for written in distro_copy.glob("*.md"))
    return files


def _backticked_identifier_names(text: str) -> set[str]:
    return set(re.findall(r"`([a-z][a-z0-9_]*)(?:\([^`]*\))?`", text))


def _section(text: str, start: str, end: str) -> str:
    return text.split(start, 1)[1].split(end, 1)[0]


def _normalized_template_text() -> str:
    template_text = (REPO_ROOT / "src" / "project_instructions.md.j2").read_text()
    return " ".join(template_text.split())


def _tracked_distro_project_yamls() -> list[Path]:
    files = _git_ls_files("distros/*/project.yaml")
    return [REPO_ROOT / file for file in files]


def _git_ls_files(pattern: str) -> list[str]:
    result = subprocess.run(
        ["git", "ls-files", pattern],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return [line for line in result.stdout.splitlines() if line]


def _find_stale_rendered_files(rendered: dict[Path, str]) -> list[str]:
    stale = []
    for path, expected in sorted(rendered.items()):
        if not path.exists():
            stale.append(f"missing: {path.relative_to(REPO_ROOT)}")
            continue
        actual = path.read_text()
        if actual != expected:
            stale.append(f"stale: {path.relative_to(REPO_ROOT)}")
    return stale


def _format_stale_render_report(stale: list[str]) -> str:
    details = "\n".join(f"- {item}" for item in stale)
    return (
        "Rendered project instruction files are out of sync with "
        "src/project_instructions.md.j2. Run:\n"
        "  venv/bin/python scripts/render_project_instructions.py\n"
        f"Out-of-sync files:\n{details}"
    )
