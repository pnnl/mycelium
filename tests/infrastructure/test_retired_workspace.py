"""Test contract: a versioned RETIRED marker makes a workspace inaccessible.

How: construct a registry around a marked distro and verify every context-loading
entry point fails before creating runtime directories, then mark a distro whose
context is already loaded and verify none of them returns it.
Out of scope: operating-system access to preserved workspace files outside OPAL.
"""

from pathlib import Path

import pytest

from opal.workspace import RetiredWorkspaceError, WorkspaceRegistry


pytestmark = pytest.mark.gate


class _RootConfig:
    hub_id = "local"


def _registry(tmp_path: Path) -> WorkspaceRegistry:
    distro = tmp_path / "distros" / "retired-campaign"
    distro.mkdir(parents=True)
    (distro / "RETIRED").write_text("retired\n")
    return WorkspaceRegistry(
        data_root=tmp_path / "store",
        build_tool_executors=lambda store, **kwargs: {},
        tool_definitions=[],
        project_config=_RootConfig(),
        distros_dir=tmp_path / "distros",
        data_inputs_root=tmp_path / "data",
        schema_inputs_root=tmp_path / "schemas",
    )


def test_retired_workspace_is_rejected_before_context_construction(tmp_path: Path) -> None:
    """Getting a retired workspace raises and creates no store, data, or schema paths."""
    registry = _registry(tmp_path)

    with pytest.raises(RetiredWorkspaceError, match="retired and cannot be accessed"):
        registry.get("retired-campaign")

    assert not (tmp_path / "store" / "retired-campaign").exists()
    assert not (tmp_path / "data" / "retired-campaign").exists()
    assert not (tmp_path / "schemas" / "retired-campaign").exists()


def test_retired_workspace_rejects_cached_and_reload_entry_points(tmp_path: Path) -> None:
    """Telemetry lookup and config reload reject the marker just like a normal get."""
    registry = _registry(tmp_path)

    with pytest.raises(RetiredWorkspaceError, match="retired and cannot be accessed"):
        registry.get_cached("retired-campaign")
    with pytest.raises(RetiredWorkspaceError, match="retired and cannot be accessed"):
        registry.reload_project_config("retired-campaign")


def test_workspace_retired_while_loaded_is_no_longer_served(tmp_path: Path) -> None:
    """A context loaded before the marker appears stays in the registry's cache; no entry point returns it afterwards."""
    registry = _registry(tmp_path)
    marker = tmp_path / "distros" / "retired-campaign" / "RETIRED"
    marker.unlink()
    loaded = registry.get("retired-campaign")
    assert registry.get_cached("retired-campaign") is loaded

    marker.write_text("retired\n")

    with pytest.raises(RetiredWorkspaceError, match="retired and cannot be accessed"):
        registry.get("retired-campaign")
    with pytest.raises(RetiredWorkspaceError, match="retired and cannot be accessed"):
        registry.get_cached("retired-campaign")
    with pytest.raises(RetiredWorkspaceError, match="retired and cannot be accessed"):
        registry.reload_project_config("retired-campaign")
