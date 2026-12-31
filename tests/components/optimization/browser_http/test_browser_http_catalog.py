"""Verify that browser workspace lookup binds store, input files and membership to one copy.

Build a small MW-39 directory layout and use the production registry and
membership loader. Scientific computation and projection are tested separately.
"""
import json

import pytest
import yaml

from opal.optimization.browser_http_catalog import LocalCatalog


pytestmark = pytest.mark.gate


@pytest.fixture
def copy_root(tmp_path):
    root = tmp_path / "replica"
    root.mkdir(mode=0o700)
    for area in ("data", "schemas", "store", "distros"):
        (root / area / "team").mkdir(parents=True)
    (root / "store/team/knowledge_store.jsonl").touch()
    cfg = {"paths": {"data": str(root / "data/team"), "schemas": str(root / "schemas/team"),
                     "data_root": str(root / "store")}, "project": {"name": "test"}, "users": {"a": {}}}
    (root / "distros/team/project.yaml").write_text(yaml.safe_dump(cfg))
    (root / "replay-manifest.json").write_text(json.dumps({"source": str(tmp_path / "source"), "workspace": "team"}))
    return root


def test_live_membership_and_config(copy_root):
    """Revoking membership on disk changes both the membership check and the next request's config."""
    catalog = LocalCatalog([copy_root])
    ctx = catalog.context("team")
    assert ctx.root == copy_root / "store/team" and catalog.member("team", "a")
    path = copy_root / "distros/team/project.yaml"
    config = yaml.safe_load(path.read_text())
    config["users"] = {"b": {}}
    path.write_text(yaml.safe_dump(config))
    assert not catalog.member("team", "a") and catalog.member("team", "b")
    assert set(catalog.context("team").project_config.users) == {"b"}


def test_external_copy_reference(copy_root):
    """A distro configured to use a store outside the writable evaluation copy cannot start."""
    path = copy_root / "distros/team/project.yaml"
    config = yaml.safe_load(path.read_text())
    config["paths"]["data_root"] = str(copy_root.parent)
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="Evaluation paths"):
        LocalCatalog([copy_root])


def test_missing_store(copy_root):
    """Reject a copy missing its authoritative JSONL before any registry can create a replacement."""
    store = copy_root / "store/team/knowledge_store.jsonl"
    store.unlink()
    with pytest.raises(ValueError, match="existing independent knowledge store"):
        LocalCatalog([copy_root])
    assert not store.exists()
