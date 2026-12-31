"""Tests for workspace_setup/setup_workspace.py — workspace bootstrap script."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.gate

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "workspace_setup"))

from setup_workspace import _copy_template, setup_workspace  # noqa: E402


MINIMAL_TEMPLATE_YAML = """\
project:
  name: "Template project"
  workspace_id: "template-original"
  hub_id: "local"

paths:
  data: "./data"
  schemas: "./schemas"
  data_root: "./store"

users:
  alice:
    role: "experimentalist"
  bob:
    role: "computational biologist"

conditions: [A, B]
timepoints: [1, 2]
"""


@pytest.fixture
def fake_repo(tmp_path: Path) -> Path:
    """A tempdir laid out like the repo, with one template distro."""
    template_distro = tmp_path / "distros" / "template-original"
    template_distro.mkdir(parents=True)
    (template_distro / "project.yaml").write_text(MINIMAL_TEMPLATE_YAML)
    return tmp_path


def test_creates_full_layout(fake_repo: Path):
    paths = setup_workspace(
        "test-ws", template="template-original", repo_root=fake_repo,
    )

    assert (fake_repo / "distros/test-ws/project.yaml").exists()
    assert (fake_repo / "store/test-ws/knowledge_store.jsonl").exists()
    assert (fake_repo / "store/test-ws/sessions").is_dir()
    assert (fake_repo / "data/test-ws").is_dir()
    assert (fake_repo / "schemas/test-ws").is_dir()

    yaml_text = (fake_repo / "distros/test-ws/project.yaml").read_text()
    assert 'workspace_id: "test-ws"' in yaml_text
    assert "template-original" not in yaml_text

    ks = fake_repo / "store/test-ws/knowledge_store.jsonl"
    assert ks.read_text() == ""

    instr_files = list(paths["instructions"])
    names = sorted(p.name for p in instr_files)
    assert names == ["project_instructions_alice.md", "project_instructions_bob.md"]
    for f in instr_files:
        text = f.read_text()
        assert "test-ws" in text
        user = f.stem.removeprefix("project_instructions_")
        assert user in text


def test_rejects_bad_workspace_id(fake_repo: Path):
    with pytest.raises(ValueError, match="invalid segment"):
        setup_workspace("../escape", template="template-original", repo_root=fake_repo)


def test_rejects_missing_template(fake_repo: Path):
    with pytest.raises(ValueError, match="template not found"):
        setup_workspace("test-ws", template="does-not-exist", repo_root=fake_repo)


def test_idempotent_when_project_yaml_matches(fake_repo: Path):
    setup_workspace("test-ws", template="template-original", repo_root=fake_repo)
    distro_yaml = fake_repo / "distros/test-ws/project.yaml"
    edited = distro_yaml.read_text().replace(
        'name: "Template project"', 'name: "User customised"',
    )
    distro_yaml.write_text(edited)

    setup_workspace("test-ws", template="template-original", repo_root=fake_repo)

    assert 'User customised' in distro_yaml.read_text()


def test_force_overwrites_distro_but_preserves_store(fake_repo: Path):
    """A forced rerun replaces a hand-edited project.yaml with a fresh copy of the template under the workspace's
    own ID, and leaves the existing store's records alone."""
    setup_workspace("test-ws", template="template-original", repo_root=fake_repo)

    distro_yaml = fake_repo / "distros/test-ws/project.yaml"
    edited = distro_yaml.read_text().replace("Template project", "User customised")
    distro_yaml.write_text(edited + 'notes: "added by hand"\n')
    ks = fake_repo / "store/test-ws/knowledge_store.jsonl"
    ks.write_text('{"entry_id": "existing"}\n')

    setup_workspace(
        "test-ws", template="template-original", force=True, repo_root=fake_repo,
    )

    fresh_copy = yaml.safe_load(MINIMAL_TEMPLATE_YAML)
    fresh_copy["project"]["workspace_id"] = "test-ws"
    assert ks.read_text() == '{"entry_id": "existing"}\n'
    assert yaml.safe_load(distro_yaml.read_text()) == fresh_copy


def test_workspace_id_mismatch_creates_no_directories(fake_repo: Path):
    """Conflict validation runs before any directory is created, so a refused
    setup leaves no empty data, schema, or store tree behind for the operator to
    clean up. Only the pre-existing distro remains.
    """
    distro_dir = fake_repo / "distros/test-ws"
    distro_dir.mkdir(parents=True)
    (distro_dir / "project.yaml").write_text(
        'project:\n  workspace_id: "something-else"\nusers:\n  alice:\n    role: x\n'
    )

    with pytest.raises(ValueError, match="workspace_id is 'something-else'"):
        setup_workspace("test-ws", template="template-original", repo_root=fake_repo)

    for relative in ("data", "schemas", "store"):
        assert not (fake_repo / relative / "test-ws").exists()


def test_copy_template_fails_loudly_on_missing_workspace_id(tmp_path: Path):
    src = tmp_path / "src.yaml"
    src.write_text("project:\n  name: 'no id here'\n")
    dest = tmp_path / "dest.yaml"
    with pytest.raises(ValueError, match="no `workspace_id"):
        _copy_template(src, dest, "any")


def test_default_template_is_the_root_project_yaml(tmp_path: Path):
    """With no distros at all, setup starts from the repository's real root
    project.yaml: the new config names the workspace, drops the server-wide
    paths, auth, and background_worker sections, and keeps the rest. The root
    file has no users, so no instruction files are written yet."""
    (tmp_path / "project.yaml").write_text((REPO_ROOT / "project.yaml").read_text())

    paths = setup_workspace("new-lab", repo_root=tmp_path)

    config = yaml.safe_load(paths["distro_yaml"].read_text())
    assert config["project"]["workspace_id"] == "new-lab"
    assert not {"paths", "auth", "background_worker"} & set(config)
    assert "capabilities" in config
    assert paths["instructions"] == []
    assert (tmp_path / "store/new-lab/knowledge_store.jsonl").exists()


def test_default_template_writes_instructions_once_users_are_added(tmp_path: Path):
    """A root template that already lists users gets one instruction file per
    user, exactly like a cloned distro."""
    root = yaml.safe_load((REPO_ROOT / "project.yaml").read_text())
    root["users"] = {"alice": {"role": "experimentalist"}}
    (tmp_path / "project.yaml").write_text(yaml.safe_dump(root))

    paths = setup_workspace("new-lab", repo_root=tmp_path)

    assert [path.name for path in paths["instructions"]] == ["project_instructions_alice.md"]


def test_missing_root_template_is_reported(tmp_path: Path):
    """Without --template and without a root project.yaml, setup refuses and
    creates nothing."""
    with pytest.raises(ValueError, match="template not found"):
        setup_workspace("new-lab", repo_root=tmp_path)

    assert not (tmp_path / "distros").exists()
