"""Test contract: each deployed workspace receives only its selected specialists.

How: load the synthetic reference distros through one production registry,
check advertised investigator tools, and attempt disabled calls against sentinel
executors. These checks cover routing and isolation, not provider or model quality.
"""

import json
from pathlib import Path

import pytest

from opal.background_investigator import BackgroundInvestigator
from opal.adaptive_investigator import AdaptiveInvestigator
from opal.project_config import ProjectConfig
from opal.tool_executors import (
    TOOL_DEFINITIONS,
    background_tool_definitions,
    build_tool_executors,
)
from opal.workspace import RetiredWorkspaceError, WorkspaceRegistry
from workspace_setup.prepare_workspace import load_definition, render_project_yaml

pytestmark = pytest.mark.gate
PROJECT_ROOT = Path(__file__).resolve().parents[2]
REFERENCE_DISTROS = PROJECT_ROOT / "evals/capabilities/fixtures/public_reference_workspace/distros"
SPECIALISTS = {"genome_scale_modeling", "biocyc_query", "pathway_summary",
               "pathway_neighbors", "pathway_path", "afm_pfm"}


def _registry(tmp_path):
    return WorkspaceRegistry(
        data_root=tmp_path / "store",
        data_inputs_root=tmp_path / "data",
        schema_inputs_root=tmp_path / "schemas",
        build_tool_executors=build_tool_executors,
        tool_definitions=TOOL_DEFINITIONS,
        project_config=ProjectConfig(str(PROJECT_ROOT)),
        distros_dir=REFERENCE_DISTROS,
    )


def _unexpected_provider_call(**kwargs):
    pytest.fail("A disabled provider executor was reached")


def test_shared_registry_keeps_each_workspace_specialists_isolated(tmp_path):
    """The modeling workspace exposes only modeling and PubMed; loading workspaces with other packs cannot enable their providers in it."""
    registry = _registry(tmp_path)
    expected = {
        "reference_modeling": {"genome_scale_modeling"},
        "reference_pathways": {"biocyc_query", "pathway_summary", "pathway_neighbors", "pathway_path"},
        "reference_biocyc": {"biocyc_query"},
        "reference_all_providers": SPECIALISTS - {"afm_pfm"},
    }
    # Revisit the cached modeling context after loading the other workspaces.
    for workspace_id in [*expected, "reference_modeling"]:
        context = registry.get(workspace_id)
        definitions = background_tool_definitions(context.project_config)
        names = {definition["function"]["name"] for definition in definitions}
        investigator = BackgroundInvestigator(
            {name: _unexpected_provider_call for name in SPECIALISTS},
            definitions, context.store, context_mode="none",
        )
        rejected = [json.loads(investigator._execute_tool(name, {}))
                    for name in SPECIALISTS - expected[workspace_id]]

        assert names & SPECIALISTS == expected[workspace_id]
        assert {"literature_search", "run_differential"} <= names
        assert all("not enabled" in result["error"] for result in rejected)


def test_modeling_generated_configuration_matches_reviewed_definition():
    """Regeneration preserves the modeling workspace's selected pack without adding other providers."""
    distro = REFERENCE_DISTROS / "reference_modeling"
    definition = load_definition(distro / "workspace_definition.yaml")

    generated = render_project_yaml(definition)

    assert (distro / "project.yaml").read_text() == generated


@pytest.mark.parametrize("workspace_id", [
    "reference_modeling", "reference_pathways", "reference_biocyc",
    "reference_all_providers",
])
def test_direct_investigation_retains_workspace_selection(tmp_path, monkeypatch, workspace_id):
    """The public investigation executor passes its workspace's actual tool selection to the nested investigator."""
    context = _registry(tmp_path).get(workspace_id)
    expected = {definition["function"]["name"]
                for definition in background_tool_definitions(context.project_config)}
    received = []

    def inspect_investigator(investigator, scope, **kwargs):
        received.append(investigator._allowed_tool_names)
        return None

    monkeypatch.setattr(BackgroundInvestigator, "investigate", inspect_investigator)
    monkeypatch.setattr(AdaptiveInvestigator, "investigate", inspect_investigator)
    executors = build_tool_executors(
        context.store, data_dir=str(context.data_dir),
        schema_dir=str(context.schema_dir), project_config=context.project_config,
    )

    executors["run_investigation"](question="Inspect the configured specialist surface.", user_id="analyst")

    assert received == [expected]


def test_retired_workspace_is_not_reactivated(tmp_path):
    """Selecting providers for active workspaces must not bypass a distro's RETIRED marker."""
    registry = _registry(tmp_path)

    with pytest.raises(RetiredWorkspaceError):
        registry.get("reference_retired")
