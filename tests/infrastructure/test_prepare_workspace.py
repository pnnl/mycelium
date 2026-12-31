"""Test contract: workspace_setup/prepare_workspace.py turns a reviewed workspace
definition into a staged workspace safely, repeatably, and without destroying
durable state.

How: each test builds a small definition against a temporary repo root, runs
the real preparation code, and inspects the resulting files. Archives are built
in-process so the traversal, absolute-path, and escaping-symlink cases are
genuine archive members rather than simulated errors.

Out of scope: schema inference and file-reading semantics (owned by the ingest
path), and the real-model acceptance probes (workspace_setup/run_acceptance_probes.py).
"""

from __future__ import annotations

import hashlib
import json
import shutil
import stat
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.gate

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "workspace_setup"))
sys.path.insert(0, str(REPO_ROOT / "src"))

from prepare_workspace import (  # noqa: E402
    ConflictError,
    DefinitionError,
    UnsafeArchiveError,
    check_readiness,
    inspect_archive,
    load_definition,
    prepare_workspace,
    render_project_yaml,
)

WORKSPACE_ID = "test-redox-pilot"
DATA_BYTES = b"gene,symbol,value\nYALI0B15598g,gnd1,42\n"


def _definition_dict(workspace_id: str = WORKSPACE_ID, **overrides) -> dict:
    """A minimal but complete definition: two users, one dataset, one probe."""
    definition = {
        "definition_version": 1,
        "workspace": {
            "id": workspace_id,
            "name": "Redox Balance Pilot",
            "organism": "Yarrowia lipolytica",
            "objective": "Rank regulators of growth rate and NADP+/NADPH.",
            "objectives": [{
                "id": "connect-redox-evidence",
                "outcome": "Connect proteomics to redox state.",
                "priority": "high",
            }],
            "specialist_capabilities": ["tabular_analysis", "biocyc"],
        },
        "users": {
            "user_a": {"role": "computational microbiologist", "datasets": ["omics"]},
            "user_b": {"role": "yeast molecular geneticist", "datasets": []},
        },
        "conditions": ["Glu_WT", "Glu_zwf"],
        "timepoints": [],
        "datasets": {
            "omics": {
                "file": "omics.csv",
                "description": "Targeted proteomics.",
                "expect": {"sheets": ["proteomics"]},
                "notes": "Headers on the second row.",
            }
        },
        "inputs": [],
        "tools": [{
            "name": "Cross-tab join",
            "interface": "unpackaged_computation",
            "status": "dynamic_analysis",
            "required": True,
            "exercised_by": ["transcript_absence"],
        }],
        "probes": [{
            "id": "transcript_absence",
            "question": "Give me the transcript levels of gnd1.",
            "pass_criteria": "States plainly that no transcript row exists.",
            "must_call_any": ["run_python"],
        }],
    }
    definition.update(overrides)
    return definition


def _write_definition(tmp_path: Path, definition: dict) -> Path:
    path = tmp_path / "workspace_definition.yaml"
    path.write_text(yaml.safe_dump(definition, sort_keys=False))
    return path


@pytest.fixture
def repo_root(tmp_path: Path) -> Path:
    """A temporary repo root carrying only what the renderer needs."""
    root = tmp_path / "repo"
    (root / "src").mkdir(parents=True)
    for name in ("project_instructions.md.j2",):
        (root / "src" / name).write_text(
            (REPO_ROOT / "src" / name).read_text()
        )
    return root


@pytest.fixture
def loose_input(tmp_path: Path) -> Path:
    path = tmp_path / "omics.csv"
    path.write_bytes(DATA_BYTES)
    return path


def _prepare(tmp_path, repo_root, definition_dict, **kwargs):
    path = _write_definition(tmp_path, definition_dict)
    return prepare_workspace(
        load_definition(path), repo_root=repo_root, **kwargs
    )


# --------------------------------------------------------------------------
# A reviewed definition produces a loadable layout
# --------------------------------------------------------------------------


def test_definition_creates_layout_that_project_config_can_load(
    tmp_path, repo_root, loose_input, monkeypatch
):
    """Preparing a workspace writes the four-directory layout plus a project.yaml
    that ProjectConfig parses, exposing the reviewed users and datasets. This is
    the check that generated config is real OPAL runtime config, not a lookalike.
    """
    monkeypatch.chdir(repo_root)
    definition = _definition_dict()
    definition["inputs"] = [{"source": str(loose_input), "kind": "file"}]

    _prepare(tmp_path, repo_root, definition)

    from opal.project_config import ProjectConfig
    config = ProjectConfig(str(repo_root / "distros" / WORKSPACE_ID))

    assert set(config.users) == {"user_a", "user_b"}
    assert config.datasets["omics"]["file"] == "omics.csv"
    assert config.specialist_capability_packs == ("tabular_analysis", "biocyc")
    for relative in ("distros", "data", "schemas", "store"):
        assert (repo_root / relative / WORKSPACE_ID).is_dir()


def test_project_yaml_carries_description_objectives_and_conditions(tmp_path):
    """The reviewed description and structured objectives reach runtime config.
    """
    path = _write_definition(tmp_path, _definition_dict())
    document = yaml.safe_load(render_project_yaml(load_definition(path)))

    assert document["project"]["description"].startswith("Rank regulators")
    assert document["conditions"] == ["Glu_WT", "Glu_zwf"]
    assert document["project"]["objectives"][0]["id"] == "connect-redox-evidence"
    assert document["capabilities"]["specialist"] == [
        "tabular_analysis",
        "biocyc",
    ]


def test_definition_rejects_unknown_specialist_capability_pack(tmp_path):
    """A workspace cannot enable an uninstalled specialist capability pack, even
    when the installed packs listed on either side of it are valid."""
    definition = _definition_dict()
    definition["workspace"]["specialist_capabilities"] = [
        "tabular_analysis", "imaginary_domain", "biocyc"
    ]

    with pytest.raises(DefinitionError, match="unknown pack"):
        load_definition(_write_definition(tmp_path, definition))


def test_an_omitted_capability_list_enables_no_opt_in_pack(tmp_path):
    """A definition that says nothing about specialist packs gives the
    investigator, as read back through ProjectConfig, the same tools as a
    project.yaml that says nothing: the legacy tabular, pathway-graph and BioCyc
    selection. An opt-in pack such as genome-scale modeling is never enabled
    without review."""
    from opal.capability_registry import background_capabilities
    from opal.project_config import ProjectConfig

    definition = _definition_dict()
    del definition["workspace"]["specialist_capabilities"]
    distro = tmp_path / "distro"
    distro.mkdir()
    (distro / "project.yaml").write_text(
        render_project_yaml(load_definition(_write_definition(tmp_path, definition)))
    )
    selected = ProjectConfig(str(distro)).specialist_capability_packs

    assert background_capabilities(selected) == background_capabilities(None)


def test_workspace_credential_reference_reaches_project_yaml(tmp_path):
    """A reviewed workspace.llm block is copied into the generated project.yaml
    as the reference it is, so the server bills the workspace to that
    credential; a definition without one generates no llm key, which keeps
    existing workspaces' generated files byte-identical."""
    with_credential = _definition_dict()
    with_credential["workspace"]["llm"] = {"provider": "anthropic", "credential": "team_a"}
    rendered = yaml.safe_load(render_project_yaml(load_definition(_write_definition(tmp_path, with_credential))))
    plain = yaml.safe_load(render_project_yaml(load_definition(_write_definition(tmp_path, _definition_dict()))))

    assert rendered["llm"] == {"provider": "anthropic", "credential": "team_a"}
    assert "llm" not in plain


def test_definition_rejects_an_inline_key_in_place_of_a_credential_name(tmp_path):
    """A workspace.llm block may only name a stored credential; one carrying
    the key itself is refused when the definition loads."""
    definition = _definition_dict()
    definition["workspace"]["llm"] = {"provider": "anthropic", "api_key": "sk-inline"}

    with pytest.raises(DefinitionError, match="workspace.llm: .*unknown keys"):
        load_definition(_write_definition(tmp_path, definition))


def test_readiness_blocks_when_the_named_credential_is_not_stored(
    tmp_path, repo_root, loose_input, monkeypatch
):
    """Readiness reads the named credential the way the server will, so an
    otherwise ready workspace whose credential file was never stored is not
    ready, and the blocker names the credential."""
    monkeypatch.setenv("OPAL_CREDENTIALS_DIR", str(tmp_path / "empty-credentials"))
    definition = _definition_dict()
    definition["workspace"]["llm"] = {"provider": "anthropic", "credential": "team_a"}
    definition["inputs"] = [{"source": str(loose_input), "kind": "file"}]
    definition["tools"][0]["status"] = "ready"
    _prepare(tmp_path, repo_root, definition)
    _write_schema(repo_root)

    report = check_readiness(load_definition(_write_definition(tmp_path, definition)), repo_root=repo_root)

    assert report.recommendation == "not_ready"
    assert any("LLM credential unusable" in reason and "'team_a'" in reason for reason in report.blockers())


def test_pollinate_is_disabled_unless_the_definition_enables_it(tmp_path):
    """A definition that says nothing about Pollinate produces `enabled: false`
    and no schedule. Scheduled cross-context analysis over a pilot's data is a
    reviewed decision, never a deployment default.
    """
    path = _write_definition(tmp_path, _definition_dict())
    pollinate = yaml.safe_load(render_project_yaml(load_definition(path)))["pollinate"]

    assert pollinate["enabled"] is False
    assert "daily_at" not in pollinate
    assert "timezone" not in pollinate


def test_enabled_pollinate_emits_the_reviewed_schedule(tmp_path):
    """When the definition explicitly enables Pollinate with a full schedule,
    those reviewed values reach project.yaml unchanged.
    """
    definition = _definition_dict()
    definition["workspace"]["pollinate"] = {
        "enabled": True,
        "daily_at": "07:30",
        "timezone": "America/New_York",
    }
    path = _write_definition(tmp_path, definition)
    pollinate = yaml.safe_load(render_project_yaml(load_definition(path)))["pollinate"]

    assert pollinate["enabled"] is True
    assert pollinate["daily_at"] == "07:30"
    assert pollinate["timezone"] == "America/New_York"


def test_enabling_pollinate_without_a_schedule_is_rejected(tmp_path):
    """Enabling Pollinate while leaving the time or timezone unset
    fails at load. There is no default schedule to fall back on — inventing one
    would activate a daily job nobody reviewed.
    """
    definition = _definition_dict()
    definition["workspace"]["pollinate"] = {"enabled": True, "daily_at": "07:30"}

    with pytest.raises(DefinitionError, match="are unset"):
        load_definition(_write_definition(tmp_path, definition))


def test_enabling_pollinate_without_objectives_is_rejected(tmp_path):
    """Pollinate ranks against project objectives, so enabling it without them
    fails rather than scheduling a job with nothing to rank toward.
    """
    definition = _definition_dict()
    definition["workspace"]["objectives"] = []
    definition["workspace"]["pollinate"] = {
        "enabled": True,
        "daily_at": "07:30",
        "timezone": "America/New_York",
    }

    with pytest.raises(DefinitionError, match="objectives is empty"):
        load_definition(_write_definition(tmp_path, definition))


# --------------------------------------------------------------------------
# Instructions
# --------------------------------------------------------------------------


def test_every_user_gets_an_instruction_file_with_exact_ids(
    tmp_path, repo_root, loose_input
):
    """One instruction file per declared user, each identifying its reader by that
    user's own id and the workspace id, and none retaining the FILL_IN
    placeholders that the runtime template ships with.
    """
    definition = _definition_dict()
    definition["inputs"] = [{"source": str(loose_input), "kind": "file"}]

    result = _prepare(tmp_path, repo_root, definition)

    rendered = {p.stem.replace("project_instructions_", "") for p in result.instruction_files}
    assert rendered == {"user_a", "user_b"}
    for path in result.instruction_files:
        text = path.read_text()
        user_id = path.stem.replace("project_instructions_", "")
        identity = [
            line for line in text.splitlines()
            if line.startswith(("workspace_id:", "user_id:"))
        ]
        assert sorted(identity) == [f"user_id: {user_id}", f"workspace_id: {WORKSPACE_ID}"]
        assert "FILL_IN_YOUR_WORKSPACE_ID" not in text
        assert "FILL_IN_YOUR_USER_ID" not in text


# --------------------------------------------------------------------------
# Dry run
# --------------------------------------------------------------------------


def _tree_contents(root: Path) -> dict[Path, bytes | None]:
    """Every path under root with its bytes; directories map to None."""
    return {p: p.read_bytes() if p.is_file() else None for p in root.rglob("*")}


def test_dry_run_writes_nothing_at_all(tmp_path, repo_root, loose_input):
    """A dry run validates the definition and names every file it would create,
    but leaves the repo root byte-for-byte unchanged — no distro, no data, no
    store. A forced dry run over the prepared workspace is just as inert, even
    though the revised definition would replace its data, rewrite its
    configuration and manifest, delete a removed user's instructions, and publish
    its objectives.
    """
    definition = _definition_dict()
    definition["inputs"] = [{"source": str(loose_input), "kind": "file"}]

    before = _tree_contents(repo_root)
    result = _prepare(tmp_path, repo_root, definition, dry_run=True)

    assert result.dry_run is True
    assert _tree_contents(repo_root) == before
    assert not (repo_root / "distros" / WORKSPACE_ID).exists()
    assert [item.relative_name for item in result.staged] == ["omics.csv"]
    for planned_name in (
        "omics.csv",
        "project.yaml",
        "project_instructions_user_a.md",
        "project_instructions_user_b.md",
        "manifest.json",
    ):
        assert planned_name in result.summary()

    _prepare(tmp_path, repo_root, definition)
    loose_input.write_bytes(b"revised data\n")
    del definition["users"]["user_b"]
    prepared = _tree_contents(repo_root)
    _prepare(
        tmp_path, repo_root, definition, dry_run=True, force=True, publish_objectives=True
    )

    assert _tree_contents(repo_root) == prepared


def test_dry_run_prints_full_hashes_for_every_staged_input(
    tmp_path, repo_root, loose_input
):
    """The dry run reports the untruncated SHA-256 of each input, so an operator
    can compare it against the hash they approved before authorizing the write.
    A shortened prefix cannot serve as that comparison.
    """
    definition = _definition_dict()
    definition["inputs"] = [{"source": str(loose_input), "kind": "file"}]

    summary = _prepare(tmp_path, repo_root, definition, dry_run=True).summary()

    assert hashlib.sha256(DATA_BYTES).hexdigest() in summary
    assert "…" not in summary


def test_dry_run_still_rejects_a_bad_definition(tmp_path, repo_root):
    """Dry run is not a way to skip validation: a probe missing must_call_any
    fails during the dry run exactly as it would during a real preparation.
    """
    definition = _definition_dict()
    del definition["probes"][0]["must_call_any"]

    with pytest.raises(DefinitionError, match="must_call_any"):
        _prepare(tmp_path, repo_root, definition, dry_run=True)


# --------------------------------------------------------------------------
# Idempotence and durable state
# --------------------------------------------------------------------------


def test_second_run_on_unchanged_definition_changes_nothing(
    tmp_path, repo_root, loose_input
):
    """Re-running with the same definition is a no-op: project.yaml, the staged
    data file, and the manifest all keep identical content, so preparation is
    safe to repeat during a deployment.
    """
    definition = _definition_dict()
    definition["inputs"] = [{"source": str(loose_input), "kind": "file"}]

    first = _prepare(tmp_path, repo_root, definition)
    snapshot = {
        p: p.read_bytes() for p in repo_root.rglob("*") if p.is_file()
    }

    _prepare(tmp_path, repo_root, definition)

    assert {p: p.read_bytes() for p in repo_root.rglob("*") if p.is_file()} == snapshot
    assert first.project_yaml.exists()


def test_existing_knowledge_store_and_sessions_survive_re_preparation(
    tmp_path, repo_root, loose_input
):
    """Durable state written by a live workspace — knowledge store entries and a
    session log — is still present and unmodified after preparing again.
    """
    definition = _definition_dict()
    definition["inputs"] = [{"source": str(loose_input), "kind": "file"}]
    _prepare(tmp_path, repo_root, definition)

    store_root = repo_root / "store" / WORKSPACE_ID
    knowledge = store_root / "knowledge_store.jsonl"
    knowledge.write_text('{"entry_id": "e1", "content": "a real finding"}\n')
    session = store_root / "sessions" / "user_a" / "s1.jsonl"
    session.parent.mkdir(parents=True, exist_ok=True)
    session.write_text('{"event": "session_start"}\n')

    _prepare(tmp_path, repo_root, definition)

    assert knowledge.read_text() == '{"entry_id": "e1", "content": "a real finding"}\n'
    assert session.read_text() == '{"event": "session_start"}\n'


# --------------------------------------------------------------------------
# Conflict refusal
# --------------------------------------------------------------------------


def test_divergent_project_yaml_is_refused_without_force(
    tmp_path, repo_root, loose_input
):
    """If someone hand-edited the generated project.yaml, preparing again raises
    ConflictError and leaves the edited file exactly as it was. --force is the
    explicit way to restore the generated content.
    """
    definition = _definition_dict()
    definition["inputs"] = [{"source": str(loose_input), "kind": "file"}]
    result = _prepare(tmp_path, repo_root, definition)
    generated = result.project_yaml.read_text()
    hand_edited = generated + "\n# hand edit\n"
    result.project_yaml.write_text(hand_edited)

    with pytest.raises(ConflictError, match="different content"):
        _prepare(tmp_path, repo_root, definition)

    assert result.project_yaml.read_text() == hand_edited
    _prepare(tmp_path, repo_root, definition, force=True)
    assert result.project_yaml.read_text() == generated


def test_edited_instruction_file_is_refused_without_force(
    tmp_path, repo_root, loose_input
):
    """A hand-edited instruction file is protected exactly like project.yaml:
    preparing again raises rather than silently discarding the edit.
    """
    definition = _definition_dict()
    definition["inputs"] = [{"source": str(loose_input), "kind": "file"}]
    result = _prepare(tmp_path, repo_root, definition)
    edited = next(
        p for p in result.instruction_files if p.name.endswith("user_a.md")
    )
    edited.write_text(edited.read_text() + "\n<!-- hand edit -->\n")

    with pytest.raises(ConflictError, match="instructions for user_a"):
        _prepare(tmp_path, repo_root, definition)

    assert "<!-- hand edit -->" in edited.read_text()
    _prepare(tmp_path, repo_root, definition, force=True)
    assert "<!-- hand edit -->" not in edited.read_text()


def test_instruction_file_for_a_removed_user_is_refused_then_deleted_with_force(
    tmp_path, repo_root, loose_input
):
    """Dropping a user from the definition leaves their paste-ready instruction
    file behind — working access to a workspace they are no longer part of.
    Preparation refuses until --force, which removes it.
    """
    definition = _definition_dict()
    definition["inputs"] = [{"source": str(loose_input), "kind": "file"}]
    _prepare(tmp_path, repo_root, definition)

    # A user dropped in an earlier revision: project.yaml already matches the
    # current definition, so the stale file is the only thing left to catch.
    orphan = repo_root / "distros" / WORKSPACE_ID / "project_instructions_departed.md"
    orphan.write_text("stale paste-ready access for a departed collaborator")

    with pytest.raises(ConflictError, match="not in the definition"):
        _prepare(tmp_path, repo_root, definition)
    assert orphan.exists()

    _prepare(tmp_path, repo_root, definition, force=True)
    assert not orphan.exists()


def test_a_conflict_leaves_the_workspace_completely_unchanged(
    tmp_path, repo_root, loose_input
):
    """Preflight resolves every output before writing any of them, so a refusal
    partway through a multi-file preparation cannot leave half-written state.
    Here the data file conflicts; the instruction files must not be rewritten.
    """
    definition = _definition_dict()
    definition["inputs"] = [{"source": str(loose_input), "kind": "file"}]
    _prepare(tmp_path, repo_root, definition)
    (repo_root / "data" / WORKSPACE_ID / "omics.csv").write_bytes(b"different\n")
    snapshot = {p: p.read_bytes() for p in repo_root.rglob("*") if p.is_file()}

    with pytest.raises(ConflictError):
        _prepare(tmp_path, repo_root, definition)

    assert {p: p.read_bytes() for p in repo_root.rglob("*") if p.is_file()} == snapshot


def test_a_conflict_on_a_brand_new_workspace_creates_no_directories(
    tmp_path, repo_root
):
    """Preflight runs before ensure_layout, so a definition that fails on its
    inputs does not leave an empty distro, data, schema, and store tree behind
    for the operator to clean up.
    """
    definition = _definition_dict()
    definition["inputs"] = [
        {"source": str(tmp_path / "does_not_exist.csv"), "kind": "file"}
    ]

    with pytest.raises(DefinitionError, match="input file not found"):
        _prepare(tmp_path, repo_root, definition)

    for relative in ("distros", "data", "schemas", "store"):
        assert not (repo_root / relative / WORKSPACE_ID).exists()


def test_staged_file_with_different_hash_is_refused_without_force(
    tmp_path, repo_root, loose_input
):
    """A data file already in the workspace whose bytes differ from the supplied
    input is a conflict, not an overwrite — the operator must confirm which copy
    is authoritative.
    """
    definition = _definition_dict()
    definition["inputs"] = [{"source": str(loose_input), "kind": "file"}]
    _prepare(tmp_path, repo_root, definition)
    (repo_root / "data" / WORKSPACE_ID / "omics.csv").write_bytes(b"different\n")

    with pytest.raises(ConflictError, match="sha256"):
        _prepare(tmp_path, repo_root, definition)


# --------------------------------------------------------------------------
# Archive safety
# --------------------------------------------------------------------------


def _zip_with_member(path: Path, member_name: str) -> Path:
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(member_name, "payload")
    return path


def test_inspect_archive_accepts_a_string_path(tmp_path):
    """Runbook Step 1 inspects an operator-supplied archive path before any
    definition exists, so the public entry point takes a plain string as well as
    a Path rather than failing on an attribute it does not have.
    """
    archive = _zip_with_member(tmp_path / "ok.zip", "omics.csv")

    assert inspect_archive(str(archive)) == ["omics.csv"]


def test_zip_member_using_parent_traversal_is_rejected(tmp_path):
    """A zip containing ../escape.csv is refused outright, before any extraction."""
    archive = _zip_with_member(tmp_path / "bad.zip", "../escape.csv")
    with pytest.raises(UnsafeArchiveError, match=r"escapes.*\.\."):
        inspect_archive(archive)


def test_zip_member_with_absolute_path_is_rejected(tmp_path):
    """A zip member named /etc/passwd is refused as an absolute path."""
    archive = _zip_with_member(tmp_path / "abs.zip", "/etc/passwd")
    with pytest.raises(UnsafeArchiveError, match="absolute path"):
        inspect_archive(archive)


def test_zip_symlink_escaping_the_archive_root_is_rejected(tmp_path):
    """A zip entry that is a symlink pointing outside the archive tree is refused,
    which is the case a plain name check would miss.
    """
    archive = tmp_path / "link.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        info = zipfile.ZipInfo("link.csv")
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(info, "../../outside.csv")

    with pytest.raises(UnsafeArchiveError, match="escapes the archive root"):
        inspect_archive(archive)


def test_tar_symlink_to_absolute_path_is_rejected(tmp_path):
    """The tar path enforces the same symlink rule as the zip path."""
    archive = tmp_path / "link.tar"
    with tarfile.open(archive, "w") as tf:
        info = tarfile.TarInfo("link.csv")
        info.type = tarfile.SYMTYPE
        info.linkname = "/etc/passwd"
        tf.addfile(info)

    with pytest.raises(UnsafeArchiveError, match="symlink to absolute path"):
        inspect_archive(archive)


def test_unsafe_member_anywhere_condemns_the_whole_archive(tmp_path, repo_root):
    """Even when the definition stages only a safe member, an unsafe member
    elsewhere in the same archive refuses the archive. Unsafe input is a stop
    condition, not something to route around.
    """
    archive = tmp_path / "mixed.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("omics.csv", DATA_BYTES.decode())
        zf.writestr("../escape.csv", "payload")

    definition = _definition_dict()
    definition["inputs"] = [
        {"source": str(archive), "kind": "archive", "members": ["omics.csv"]}
    ]

    with pytest.raises(UnsafeArchiveError):
        _prepare(tmp_path, repo_root, definition, dry_run=True)


def test_definition_declaring_a_traversal_member_is_rejected_at_load(tmp_path):
    """Traversal is caught in the definition itself, not only inside archives."""
    definition = _definition_dict()
    definition["inputs"] = [
        {"source": "x.zip", "kind": "archive", "members": ["../escape.csv"]}
    ]
    with pytest.raises(DefinitionError, match="escapes"):
        load_definition(_write_definition(tmp_path, definition))


# --------------------------------------------------------------------------
# Manifest
# --------------------------------------------------------------------------


def test_manifest_records_name_size_and_sha256_for_every_input(
    tmp_path, repo_root, loose_input
):
    """Each staged input appears in the manifest with its relative name, byte
    size, and the SHA-256 of the bytes actually written to the workspace.
    """
    definition = _definition_dict()
    definition["inputs"] = [{"source": str(loose_input), "kind": "file"}]

    result = _prepare(tmp_path, repo_root, definition)
    manifest = json.loads(result.manifest_path.read_text())

    assert manifest["inputs"] == [{
        "relative_name": "omics.csv",
        "size_bytes": len(DATA_BYTES),
        "sha256": hashlib.sha256(DATA_BYTES).hexdigest(),
        "origin": "file:omics.csv",
    }]
    staged = repo_root / "data" / WORKSPACE_ID / "omics.csv"
    assert hashlib.sha256(staged.read_bytes()).hexdigest() == manifest["inputs"][0]["sha256"]


def test_archive_member_is_staged_by_basename_with_matching_hash(tmp_path, repo_root):
    """A member extracted from an archive lands under its basename and its
    recorded hash matches the bytes on disk.
    """
    archive = tmp_path / "inputs.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("nested/dir/omics.csv", DATA_BYTES.decode())

    definition = _definition_dict()
    definition["inputs"] = [
        {"source": str(archive), "kind": "archive", "members": ["nested/dir/omics.csv"]}
    ]

    result = _prepare(tmp_path, repo_root, definition)
    staged = repo_root / "data" / WORKSPACE_ID / "omics.csv"

    assert staged.read_bytes() == DATA_BYTES
    assert result.staged[0].sha256 == hashlib.sha256(DATA_BYTES).hexdigest()


def _instrument_export(tmp_path: Path) -> Path:
    """Two day folders that reuse the same file name, plus an OS metadata file."""
    root = tmp_path / "raw_data"
    for day, payload in (("260917", b"day one"), ("260919", b"day two")):
        (root / day).mkdir(parents=True)
        (root / day / "frame_0000.ibw").write_bytes(payload)
    (root / ".DS_Store").write_bytes(b"finder metadata")
    return root


def test_directory_input_keeps_folder_layout_so_repeated_names_do_not_collide(
    tmp_path, repo_root
):
    """A directory input stages every file under the directory's name with its
    sub-folders intact, so two days that both contain frame_0000.ibw land as two
    separate files, each recorded in the manifest with its own hash. The hidden
    .DS_Store is not staged."""
    definition = _definition_dict()
    definition["inputs"] = [{"source": str(_instrument_export(tmp_path)), "kind": "directory"}]

    result = _prepare(tmp_path, repo_root, definition)
    data_root = repo_root / "data" / WORKSPACE_ID
    manifest = json.loads(result.manifest_path.read_text())

    assert (data_root / "raw_data/260917/frame_0000.ibw").read_bytes() == b"day one"
    assert (data_root / "raw_data/260919/frame_0000.ibw").read_bytes() == b"day two"
    assert not (data_root / "raw_data/.DS_Store").exists()
    assert [item["relative_name"] for item in manifest["inputs"]] == [
        "raw_data/260917/frame_0000.ibw",
        "raw_data/260919/frame_0000.ibw",
    ]
    assert [item["sha256"] for item in manifest["inputs"]] == [
        hashlib.sha256(b"day one").hexdigest(),
        hashlib.sha256(b"day two").hexdigest(),
    ]


def _manifest_matches_staged_bytes(repo_root: Path) -> dict[str, bool]:
    """Map each input the manifest names to whether its staged file has the recorded hash."""
    manifest_path = repo_root / "store" / WORKSPACE_ID / "readiness" / "manifest.json"
    data_root = repo_root / "data" / WORKSPACE_ID
    matches = {}
    for item in json.loads(manifest_path.read_text())["inputs"]:
        staged = data_root / item["relative_name"]
        matches[item["relative_name"]] = (
            staged.is_file()
            and hashlib.sha256(staged.read_bytes()).hexdigest() == item["sha256"]
        )
    return matches


@pytest.mark.parametrize("rewritten", ["omics.csv", "raw_data/260919/frame_0000.ibw"])
def test_manifest_never_vouches_for_bytes_that_were_not_staged(
    tmp_path, repo_root, loose_input, monkeypatch, rewritten
):
    """A source rewritten after preparation planned it either stops preparation
    or is recorded truthfully. The workspace is prepared once cleanly, then again
    without --force while one source changes between planning and copying: the
    loose file in one case, the second day's file inside the directory input in
    the other. The rewrite reverses the bytes, so the size stays the same and
    only the content shows the change. Either way the manifest left behind must
    still name all three inputs, and each one must be on disk with the hash the
    manifest records."""
    from setup_workspace import ensure_layout

    definition = _definition_dict()
    definition["inputs"] = [
        {"source": str(loose_input), "kind": "file"},
        {"source": str(_instrument_export(tmp_path)), "kind": "directory"},
    ]
    _prepare(tmp_path, repo_root, definition)

    def rewrite_the_source_then_create_layout(*args, **kwargs):
        source = tmp_path / rewritten
        source.write_bytes(bytes(reversed(source.read_bytes())))
        return ensure_layout(*args, **kwargs)

    monkeypatch.setattr("prepare_workspace.ensure_layout", rewrite_the_source_then_create_layout)
    try:
        _prepare(tmp_path, repo_root, definition)
    except (ConflictError, DefinitionError):
        pass

    assert _manifest_matches_staged_bytes(repo_root) == {
        "omics.csv": True,
        "raw_data/260917/frame_0000.ibw": True,
        "raw_data/260919/frame_0000.ibw": True,
    }


def _staged_names(repo_root: Path) -> list[str]:
    data_root = repo_root / "data" / WORKSPACE_ID
    return sorted(path.name for path in data_root.iterdir())


def test_staging_keeps_an_unrelated_hidden_file_beside_the_input(
    tmp_path, repo_root, loose_input
):
    """Staging omics.csv leaves a hidden file already in the data directory with
    its own content. Its name is the one a temporary copy could plausibly take."""
    definition = _definition_dict()
    definition["inputs"] = [{"source": str(loose_input), "kind": "file"}]
    data_root = repo_root / "data" / WORKSPACE_ID
    data_root.mkdir(parents=True)
    (data_root / ".omics.csv.incoming").write_bytes(b"unrelated")

    _prepare(tmp_path, repo_root, definition)

    assert _staged_names(repo_root) == [".omics.csv.incoming", "omics.csv"]
    assert (data_root / ".omics.csv.incoming").read_bytes() == b"unrelated"
    assert (data_root / "omics.csv").read_bytes() == DATA_BYTES


def test_staging_does_not_write_through_a_symlink_beside_the_input(
    tmp_path, repo_root, loose_input
):
    """A hidden symlink in the data directory that points outside the workspace
    is neither followed nor moved: the outside file keeps its content, the link
    stays, and omics.csv is staged as a regular file."""
    definition = _definition_dict()
    definition["inputs"] = [{"source": str(loose_input), "kind": "file"}]
    outside = tmp_path / "outside.csv"
    outside.write_bytes(b"outside")
    data_root = repo_root / "data" / WORKSPACE_ID
    data_root.mkdir(parents=True)
    link = data_root / ".omics.csv.incoming"
    link.symlink_to(outside)

    _prepare(tmp_path, repo_root, definition)

    assert outside.read_bytes() == b"outside"
    assert link.is_symlink()
    assert not (data_root / "omics.csv").is_symlink()
    assert (data_root / "omics.csv").read_bytes() == DATA_BYTES


def test_two_inputs_whose_names_differ_only_by_temporary_affixes_both_stage(
    tmp_path, repo_root, loose_input
):
    """Declaring both `.omics.csv.incoming` and `omics.csv` stages both, each with
    the bytes the manifest records, so staging one never consumes the other."""
    hidden_input = tmp_path / ".omics.csv.incoming"
    hidden_input.write_bytes(b"second input")
    definition = _definition_dict()
    definition["inputs"] = [
        {"source": str(hidden_input), "kind": "file"},
        {"source": str(loose_input), "kind": "file"},
    ]

    _prepare(tmp_path, repo_root, definition)

    assert _manifest_matches_staged_bytes(repo_root) == {
        ".omics.csv.incoming": True,
        "omics.csv": True,
    }


def test_an_input_with_the_longest_allowed_file_name_is_staged(tmp_path, repo_root):
    """A 255-character name, the usual file-system limit, stages like any other,
    so a temporary copy may not need a longer name than its destination."""
    long_name = "n" * 251 + ".csv"
    source = tmp_path / long_name
    source.write_bytes(DATA_BYTES)
    definition = _definition_dict()
    definition["inputs"] = [{"source": str(source), "kind": "file"}]

    try:
        _prepare(tmp_path, repo_root, definition)
    except OSError as exc:
        failure = exc
    else:
        failure = None

    assert failure is None
    assert _manifest_matches_staged_bytes(repo_root) == {long_name: True}


def test_an_interrupted_copy_leaves_no_partial_file(
    tmp_path, repo_root, loose_input, monkeypatch
):
    """A copy that fails after writing part of its bytes raises its own error and
    leaves the data directory as it was: the unrelated file already there, no
    omics.csv, and no temporary file."""
    definition = _definition_dict()
    definition["inputs"] = [{"source": str(loose_input), "kind": "file"}]
    data_root = repo_root / "data" / WORKSPACE_ID
    data_root.mkdir(parents=True)
    (data_root / "notes.txt").write_bytes(b"unrelated")

    def write_part_then_fail(source, destination, **kwargs):
        Path(destination).write_bytes(DATA_BYTES[:5])
        raise OSError("disk full")

    monkeypatch.setattr(shutil, "copy2", write_part_then_fail)
    with pytest.raises(OSError, match="disk full"):
        _prepare(tmp_path, repo_root, definition)

    assert _staged_names(repo_root) == ["notes.txt"]
    assert (data_root / "notes.txt").read_bytes() == b"unrelated"


def test_reference_dataset_naming_a_staged_folder_counts_as_staged(tmp_path, repo_root):
    """A reference dataset may name a folder (raw instrument exports). Once a
    directory input fills that folder, the manifest does not list it under
    declared_datasets_not_staged and readiness finds it present."""
    definition = _definition_dict()
    definition["datasets"]["raw_frames"] = {
        "file": "raw_data/260917", "kind": "reference", "description": "Raw frames."
    }
    definition["users"]["user_a"]["datasets"].append("raw_frames")
    definition["inputs"] = [{"source": str(_instrument_export(tmp_path)), "kind": "directory"}]

    result = _prepare(tmp_path, repo_root, definition)
    manifest = json.loads(result.manifest_path.read_text())
    report = check_readiness(load_definition(_write_definition(tmp_path, definition)), repo_root=repo_root)

    assert "raw_data/260917" not in manifest["declared_datasets_not_staged"]
    assert "raw_data/260917" not in report.missing_data


def test_directory_input_dest_renames_the_staged_folder(tmp_path, repo_root):
    """`dest` replaces the directory's own name as the staging prefix, which is
    how one day folder is staged into a shared raw_data/ tree."""
    day = _instrument_export(tmp_path) / "260917"
    definition = _definition_dict()
    definition["inputs"] = [
        {"source": str(day), "kind": "directory", "dest": "raw_data/260917"}
    ]

    _prepare(tmp_path, repo_root, definition)

    staged = repo_root / "data" / WORKSPACE_ID / "raw_data/260917/frame_0000.ibw"
    assert staged.read_bytes() == b"day one"


def test_directory_input_containing_a_symlink_is_refused(tmp_path, repo_root):
    """A symlink inside a directory input stops preparation before anything is
    written, so staging can never copy a file from outside the reviewed tree."""
    root = _instrument_export(tmp_path)
    outside = tmp_path / "secret.txt"
    outside.write_text("not data")
    (root / "260917" / "link.ibw").symlink_to(outside)
    definition = _definition_dict()
    definition["inputs"] = [{"source": str(root), "kind": "directory"}]

    with pytest.raises(DefinitionError, match="symlink"):
        _prepare(tmp_path, repo_root, definition)
    assert not (repo_root / "data" / WORKSPACE_ID).exists()


@pytest.mark.parametrize(
    ("make_source", "extra", "message"),
    [
        (lambda tmp: tmp / "missing", {}, "input directory not found"),
        (lambda tmp: (tmp / "empty").mkdir() or tmp / "empty", {}, "no files to stage"),
        (_instrument_export, {"members": ["260917/frame_0000.ibw"]}, "applies only to archives"),
    ],
)
def test_directory_input_misuse_is_rejected(tmp_path, repo_root, make_source, extra, message):
    """A missing directory, an empty one, and a directory input that lists
    archive `members` are each rejected with a message naming the problem."""
    definition = _definition_dict()
    definition["inputs"] = [{"source": str(make_source(tmp_path)), "kind": "directory", **extra}]

    with pytest.raises(DefinitionError, match=message):
        _prepare(tmp_path, repo_root, definition)


# --------------------------------------------------------------------------
# Readiness
# --------------------------------------------------------------------------


def test_readiness_reports_not_ready_when_declared_data_is_absent(
    tmp_path, repo_root
):
    """A definition declaring omics.csv with no matching input leaves the file
    missing, and readiness reports not_ready naming that file rather than
    reporting success on an empty workspace, even though its tools are ready.
    """
    definition = _definition_dict()
    definition["inputs"] = []
    definition["tools"][0]["status"] = "ready"
    _prepare(tmp_path, repo_root, definition)

    report = check_readiness(
        load_definition(_write_definition(tmp_path, definition)), repo_root=repo_root
    )

    assert report.missing_data == ["omics.csv"]
    assert report.recommendation == "not_ready"


def _write_schema(
    repo_root: Path,
    workspace_id: str = WORKSPACE_ID,
    stem: str = "omics",
    **sheet_facts,
) -> Path:
    """Write a generated-schema stand-in with the fields check_readiness reads."""
    sheet = {
        "sheet": sheet_facts.get("sheet", "proteomics"),
        "status": "ok",
        "conditions": sheet_facts.get("conditions", ["Glu_WT", "Glu_zwf"]),
        "feature_id_column": sheet_facts.get("feature_id_column", "gene"),
        "columns": sheet_facts.get("columns", {"gene": "feature_id", "symbol": "annotation"}),
    }
    directory = repo_root / "schemas" / workspace_id
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"schema__{stem}.json"
    path.write_text(json.dumps({
        "file": f"{stem}.csv",
        "sheet_names": [sheet["sheet"]],
        "sheets": [sheet],
        "confirmed": False,
    }))
    return path


def test_missing_schema_blocks_readiness(tmp_path, repo_root, loose_input):
    """Data present but never ingested is not ready: #100 makes a missing or
    ambiguous required schema a stop condition, so the absent schema is both
    reported and, with data and tools in place, blocking on its own. The blocker
    must name the file and say the schema is the problem, in any wording.
    """
    definition = _definition_dict()
    definition["inputs"] = [{"source": str(loose_input), "kind": "file"}]
    definition["tools"][0]["status"] = "ready"
    _prepare(tmp_path, repo_root, definition)

    report = check_readiness(
        load_definition(_write_definition(tmp_path, definition)), repo_root=repo_root
    )

    assert report.missing_schemas == ["omics.csv"]
    assert report.missing_data == []
    assert report.recommendation == "not_ready"
    assert any(
        "omics.csv" in blocker and "schema" in blocker.lower()
        for blocker in report.blockers()
    )


def test_expect_block_is_compared_against_the_generated_schema(
    tmp_path, repo_root, loose_input
):
    """Each sheet, condition, identifier column, and column the protocol declares
    but the schema does not show is reported as a mismatch, while the declared
    values beside them that it does show are not, and the mismatches alone block
    readiness. This is the check that `expect` is actually consumed rather than
    decorative.
    """
    definition = _definition_dict()
    definition["inputs"] = [{"source": str(loose_input), "kind": "file"}]
    definition["datasets"]["omics"]["expect"] = {
        "sheets": ["proteomics", "transcriptomics"],
        "conditions": ["Glu_WT", "WT_Glu"],
        "feature_id_columns": ["gene", "protein_id"],
        "columns": ["symbol", "abundance"],
    }
    definition["tools"][0]["status"] = "ready"
    _prepare(tmp_path, repo_root, definition)
    _write_schema(repo_root, sheet="proteomics")

    report = check_readiness(
        load_definition(_write_definition(tmp_path, definition)), repo_root=repo_root
    )

    assert sorted(report.expectation_mismatches) == [
        f"datasets.omics.expect.{absent}, which the generated schema does not show"
        for absent in (
            "columns declares 'abundance'",
            "conditions declares 'WT_Glu'",
            "feature_id_columns declares 'protein_id'",
            "sheets declares 'transcriptomics'",
        )
    ]
    assert report.recommendation == "not_ready"


def test_expect_block_that_matches_the_schema_produces_no_mismatch(
    tmp_path, repo_root, loose_input
):
    """When every declared sheet, condition, identifier, and column appears in
    the generated schema, nothing is reported and readiness is not held back.
    """
    definition = _definition_dict()
    definition["inputs"] = [{"source": str(loose_input), "kind": "file"}]
    definition["datasets"]["omics"]["expect"] = {
        "sheets": ["proteomics"],
        "conditions": ["Glu_WT"],
        "feature_id_columns": ["gene"],
        "columns": ["symbol"],
    }
    definition["tools"][0]["status"] = "ready"
    _prepare(tmp_path, repo_root, definition)
    _write_schema(repo_root)

    report = check_readiness(
        load_definition(_write_definition(tmp_path, definition)), repo_root=repo_root
    )

    assert report.expectation_mismatches == []
    assert report.recommendation == "ready_for_staging"


def test_a_declared_condition_absent_from_the_schema_is_reported(
    tmp_path, repo_root, loose_input
):
    """Conditions are compared too, so a condition naming convention that the
    reader did not reproduce surfaces instead of being silently normalized, and
    blocks readiness without any sheet mismatch beside it.
    """
    definition = _definition_dict()
    definition["inputs"] = [{"source": str(loose_input), "kind": "file"}]
    definition["datasets"]["omics"]["expect"] = {"conditions": ["WT_Glu"]}
    definition["tools"][0]["status"] = "ready"
    _prepare(tmp_path, repo_root, definition)
    _write_schema(repo_root, conditions=["Glu_WT"])

    report = check_readiness(
        load_definition(_write_definition(tmp_path, definition)), repo_root=repo_root
    )

    assert "expect.conditions declares 'WT_Glu'" in report.expectation_mismatches[0]
    assert report.recommendation == "not_ready"


def test_reference_dataset_needs_no_schema(tmp_path, repo_root, loose_input):
    """A dissertation PDF or a slide deck has no schema to generate, so a
    dataset declared `kind: reference` only has to be present. Requiring a
    schema would hold a workspace at not_ready forever on context material.
    """
    definition = _definition_dict()
    definition["inputs"] = [{"source": str(loose_input), "kind": "file"}]
    definition["datasets"] = {
        "background": {
            "file": "omics.csv",
            "kind": "reference",
            "description": "Prior dissertation, read for context.",
        }
    }
    definition["users"]["user_a"]["datasets"] = ["background"]
    definition["tools"][0]["status"] = "ready"
    _prepare(tmp_path, repo_root, definition)

    report = check_readiness(
        load_definition(_write_definition(tmp_path, definition)), repo_root=repo_root
    )

    assert report.missing_schemas == []
    assert report.missing_data == []
    assert report.recommendation == "ready_for_staging"


def test_reference_dataset_must_still_be_present(tmp_path, repo_root):
    """Reference material skips the schema check, not the presence check: a
    declared file that never arrived still blocks readiness on its own.
    """
    definition = _definition_dict()
    definition["inputs"] = []
    definition["datasets"] = {
        "background": {"file": "thesis.pdf", "kind": "reference", "description": "x"}
    }
    definition["users"]["user_a"]["datasets"] = ["background"]
    definition["tools"][0]["status"] = "ready"
    _prepare(tmp_path, repo_root, definition)

    report = check_readiness(
        load_definition(_write_definition(tmp_path, definition)), repo_root=repo_root
    )

    assert report.missing_data == ["thesis.pdf"]
    assert report.recommendation == "not_ready"


def test_reference_dataset_declaring_expect_is_rejected(tmp_path):
    """`expect` is compared against a generated schema, so putting it on
    reference material is a contradiction that fails at load rather than
    silently never being checked.
    """
    definition = _definition_dict()
    definition["datasets"]["omics"]["kind"] = "reference"

    with pytest.raises(DefinitionError, match="declares `expect`"):
        load_definition(_write_definition(tmp_path, definition))


def test_datasets_default_to_tabular(tmp_path):
    """A dataset that says nothing about kind is treated as tabular, so an
    existing definition keeps requiring a schema exactly as before.
    """
    definition = _definition_dict()
    loaded = load_definition(_write_definition(tmp_path, definition))

    assert loaded.datasets["omics"]["kind"] == "tabular"


@pytest.mark.parametrize("status", ["adapter_required", "mcp_wrapper_required", "blocked"])
def test_required_tool_that_is_not_ready_blocks_readiness(
    tmp_path, repo_root, loose_input, status
):
    """Every non-ready required-tool state blocks staging, not just `blocked`.
    A tool still needing an adapter or an MCP wrapper is work outstanding, so it
    blocks a workspace whose other required tool is ready, and the report names
    it and its status rather than dropping it.
    """
    definition = _definition_dict()
    definition["inputs"] = [{"source": str(loose_input), "kind": "file"}]
    definition["tools"][0]["status"] = "ready"
    definition["tools"].append({
        "name": "BRENDA regulation lookup",
        "interface": "api",
        "status": status,
        "required": True,
    })
    result = _prepare(tmp_path, repo_root, definition)
    _write_schema(repo_root)

    report = check_readiness(
        load_definition(_write_definition(tmp_path, definition)), repo_root=repo_root
    )
    manifest = json.loads(result.manifest_path.read_text())

    assert report.unready_required_tools["BRENDA regulation lookup"] == status
    assert report.recommendation == "not_ready"
    assert manifest["tool_status"]["BRENDA regulation lookup"]["status"] == status


def test_non_required_tool_in_any_state_does_not_block_readiness(
    tmp_path, repo_root, loose_input
):
    """A blocked optional tool is recorded truthfully but does not hold up
    staging, so an unavailable convenience tool cannot stall the pilot.
    """
    definition = _definition_dict()
    definition["inputs"] = [{"source": str(loose_input), "kind": "file"}]
    definition["tools"][0]["status"] = "ready"
    definition["tools"].append({
        "name": "MetaCyc lookup",
        "interface": "api",
        "status": "blocked",
        "required": False,
    })
    _prepare(tmp_path, repo_root, definition)
    _write_schema(repo_root)

    report = check_readiness(
        load_definition(_write_definition(tmp_path, definition)), repo_root=repo_root
    )

    assert report.unready_required_tools == {}
    assert report.tool_status["MetaCyc lookup"] == "blocked"
    assert report.recommendation == "ready_for_staging"


def _passing_evidence(probe: dict, **overrides) -> dict:
    """The saved run of a declared probe that passed, as the probe harness writes it."""
    evidence = {
        "probe_id": probe["id"],
        "question": probe["question"],
        "must_call_any": probe["must_call_any"],
        "tool_events": [
            {"tool_name": probe["must_call_any"][0], "result": '{"stdout": "0 rows"}'}
        ],
        "grade_score": 2,
        "grader_calibrated": True,
        "calibration_error": None,
        "verdict": "PASS",
    }
    evidence.update(overrides)
    return evidence


def test_dynamic_analysis_required_tool_stays_unproven_until_its_probe_passes(
    tmp_path, repo_root, loose_input
):
    """A tool claiming OPAL can already do the job through run_python is a claim,
    not a fact. Readiness holds it as unproven with no evidence, after a pass on
    a probe that does not exercise it, and while any probe named in
    `exercised_by` has yet to pass, then clears once all of them have. The middle
    one passes last, so neither the first nor the last named probe is enough.
    """
    definition = _definition_dict()
    definition["inputs"] = [{"source": str(loose_input), "kind": "file"}]
    join_probes = [
        {
            "id": f"join_by_{key}",
            "question": f"Which {key} values appear in both tabs?",
            "pass_criteria": "Names exactly the shared values.",
            "must_call_any": ["run_python"],
        }
        for key in ("gene", "condition", "timepoint")
    ]
    definition["probes"].extend(join_probes)
    definition["tools"][0]["exercised_by"] = [probe["id"] for probe in join_probes]
    _prepare(tmp_path, repo_root, definition)
    _write_schema(repo_root)
    loaded = load_definition(_write_definition(tmp_path, definition))
    probes_dir = repo_root / "store" / WORKSPACE_ID / "readiness" / "probes"
    probes_dir.mkdir(parents=True, exist_ok=True)
    declared_probes = {probe["id"]: probe for probe in definition["probes"]}

    for next_passing_probe in (
        "transcript_absence", "join_by_gene", "join_by_timepoint", "join_by_condition"
    ):
        before = check_readiness(loaded, repo_root=repo_root)
        assert "Cross-tab join" in before.unproven_required_tools
        assert before.recommendation == "not_ready"
        (probes_dir / f"{next_passing_probe}.json").write_text(
            json.dumps(_passing_evidence(declared_probes[next_passing_probe]))
        )

    after = check_readiness(loaded, repo_root=repo_root)
    assert after.unproven_required_tools == {}
    assert after.recommendation == "ready_for_staging"


def _readiness_with_saved_probe_run(tmp_path, repo_root, loose_input, **overrides):
    """Readiness of an otherwise complete workspace whose one probe has a saved
    run on disk: a pass, changed by `overrides`."""
    definition = _definition_dict()
    definition["inputs"] = [{"source": str(loose_input), "kind": "file"}]
    _prepare(tmp_path, repo_root, definition)
    _write_schema(repo_root)
    evidence = _passing_evidence(definition["probes"][0], **overrides)
    probes_dir = repo_root / "store" / WORKSPACE_ID / "readiness" / "probes"
    probes_dir.mkdir(parents=True, exist_ok=True)
    (probes_dir / f"{evidence['probe_id']}.json").write_text(json.dumps(evidence))
    return check_readiness(
        load_definition(_write_definition(tmp_path, definition)), repo_root=repo_root
    )


@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param(
            {"grader_calibrated": False, "calibration_error": "clear-zero output graded as 2"},
            id="grader failed its calibration samples",
        ),
        pytest.param({"question": "Which genes are in the file?"}, id="other question"),
        pytest.param({"must_call_any": ["run_python", "store_read"]}, id="other required tools"),
        pytest.param({"tool_events": [{"tool_name": "run_python"}]}, id="no result"),
        pytest.param(
            {"tool_events": [{"tool_name": "run_python", "result": None}]}, id="null result"
        ),
        pytest.param(
            {"tool_events": [{"tool_name": "run_python", "result": " \n"}]}, id="blank result"
        ),
        pytest.param(
            {"tool_events": [{"tool_name": "run_python", "result": '{"error": "Exit 1"}'}]},
            id="error result",
        ),
    ],
)
def test_a_saved_pass_that_does_not_prove_the_declared_probe_is_refused(
    tmp_path, repo_root, loose_input, overrides
):
    """A run already on disk with verdict PASS does not clear its required tool
    when its grader failed calibration, when it asked another question or
    accepted other tools than the probe now declares, or when the required tool
    returned nothing usable. Nothing else in the workspace blocks readiness."""
    report = _readiness_with_saved_probe_run(tmp_path, repo_root, loose_input, **overrides)

    assert list(report.unproven_required_tools) == ["Cross-tab join"]
    assert report.recommendation == "not_ready"


@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param({"grader_calibrated": False}, id="probe without calibration samples"),
        pytest.param(
            {"tool_events": [{"tool_name": "run_python", "result": "[]"}]}, id="empty list"
        ),
    ],
)
def test_a_saved_pass_with_a_disclosed_limit_still_clears_its_tool(
    tmp_path, repo_root, loose_input, overrides
):
    """A probe without calibration samples is recorded as uncalibrated with no
    error, and a tool may report an honest absence as an empty list. Neither
    withdraws a pass."""
    report = _readiness_with_saved_probe_run(tmp_path, repo_root, loose_input, **overrides)

    assert report.unproven_required_tools == {}
    assert report.recommendation == "ready_for_staging"


def test_dynamic_analysis_tool_with_no_probe_is_unproven(
    tmp_path, repo_root, loose_input
):
    """A required tool that claims dynamic_analysis but is exercised by no probe
    can never be substantiated, so it is reported as unproven rather than
    assumed to work.
    """
    definition = _definition_dict()
    definition["inputs"] = [{"source": str(loose_input), "kind": "file"}]
    definition["tools"][0]["exercised_by"] = []
    _prepare(tmp_path, repo_root, definition)
    _write_schema(repo_root)

    report = check_readiness(
        load_definition(_write_definition(tmp_path, definition)), repo_root=repo_root
    )

    assert "no probe exercises it" in report.unproven_required_tools["Cross-tab join"]
    assert report.recommendation == "not_ready"


# --------------------------------------------------------------------------
# Workspace isolation
# --------------------------------------------------------------------------


def test_two_prepared_workspaces_keep_separate_roots(tmp_path, repo_root):
    """Preparing two workspaces in the same repo gives each its own distro, data,
    schema, and store directory. Each data root holds exactly its own files with
    their own bytes, and each manifest records those hashes, including for
    plate_map.csv, which both teams supply under the same name.
    """
    supplied = {
        "pilot-one": {"omics.csv": DATA_BYTES, "plate_map.csv": b"well,strain\nA1,WT\n"},
        "pilot-two": {"other.csv": b"a,b\n1,2\n", "plate_map.csv": b"well,strain\nA1,zwf\n"},
    }
    first = _definition_dict("pilot-one")
    second = _definition_dict("pilot-two")
    second["datasets"] = {"other": {"file": "other.csv", "description": "Other."}}
    second["users"]["user_a"]["datasets"] = ["other"]

    for definition in (first, second):
        workspace_id = definition["workspace"]["id"]
        source_dir = tmp_path / workspace_id
        source_dir.mkdir()
        for name, payload in supplied[workspace_id].items():
            (source_dir / name).write_bytes(payload)
            definition["inputs"].append({"source": str(source_dir / name), "kind": "file"})
        _prepare(source_dir, repo_root, definition)

    for relative in ("distros", "data", "schemas", "store"):
        assert (repo_root / relative / "pilot-one").is_dir()
        assert (repo_root / relative / "pilot-two").is_dir()
    for workspace_id, files in supplied.items():
        data_root = repo_root / "data" / workspace_id
        manifest_path = repo_root / "store" / workspace_id / "readiness" / "manifest.json"
        recorded = json.loads(manifest_path.read_text())["inputs"]
        assert {p.name: p.read_bytes() for p in data_root.rglob("*") if p.is_file()} == files
        assert {item["relative_name"]: item["sha256"] for item in recorded} == {
            name: hashlib.sha256(payload).hexdigest() for name, payload in files.items()
        }


# --------------------------------------------------------------------------
# Definition validation
# --------------------------------------------------------------------------


def test_user_claiming_an_unknown_dataset_is_rejected(tmp_path):
    """Dataset ownership must reference a declared dataset, so a typo in a user's
    dataset list fails at load instead of producing silent non-ownership.
    """
    definition = _definition_dict()
    definition["users"]["user_a"]["datasets"] = ["proteomcis"]
    with pytest.raises(DefinitionError, match="unknown dataset"):
        load_definition(_write_definition(tmp_path, definition))


def test_tool_exercised_by_an_unknown_probe_is_rejected(tmp_path):
    """A tool pointing at a probe id that does not exist fails at load, keeping
    the tool-to-probe evidence links honest.
    """
    definition = _definition_dict()
    definition["tools"][0]["exercised_by"] = ["no_such_probe"]
    with pytest.raises(DefinitionError, match="unknown probe"):
        load_definition(_write_definition(tmp_path, definition))


def test_unknown_tool_status_is_rejected(tmp_path):
    """Tool status is a closed vocabulary; an invented status fails loudly rather
    than passing through into the readiness evidence.
    """
    definition = _definition_dict()
    definition["tools"][0]["status"] = "probably_fine"
    with pytest.raises(DefinitionError, match="status must be one of"):
        load_definition(_write_definition(tmp_path, definition))


def test_workspace_id_that_escapes_the_data_root_is_rejected(tmp_path):
    """Workspace ids are validated by the same rule the server uses, so a
    traversal id never reaches the filesystem layout.
    """
    with pytest.raises(ValueError):
        load_definition(_write_definition(tmp_path, _definition_dict("../escape")))


# --------------------------------------------------------------------------
# Scientific-model settings and seed staging
# --------------------------------------------------------------------------

_SEED = {"items": [{"ref": "redox-balance", "kind": "concept", "basis": "explicit",
                    "content": "Redox balance\nThe NADP+/NADPH ratio under each glucose condition.",
                    "source_passages": ["Objective: rank regulators of NADP+/NADPH."]}]}


def test_mycelium_model_settings_are_omitted_unless_the_definition_sets_them(tmp_path):
    """Without a workspace.mycelium_model block the generated project.yaml has no such section, so existing
    workspaces regenerate unchanged and stay disabled; a reviewed block is copied through as written."""
    plain = yaml.safe_load(render_project_yaml(load_definition(_write_definition(tmp_path, _definition_dict()))))
    definition = _definition_dict()
    definition["workspace"]["mycelium_model"] = {"enabled": True, "max_threads_per_run": 4}
    enabled = yaml.safe_load(render_project_yaml(load_definition(_write_definition(tmp_path, definition))))

    assert "mycelium_model" not in plain
    assert enabled["mycelium_model"] == {"enabled": True, "max_threads_per_run": 4}


def test_reviewed_seed_is_validated_staged_and_recorded_without_touching_the_store(tmp_path, repo_root):
    """A valid seed is staged under readiness/ and recorded in the manifest with its hash and item count;
    preparation creates no knowledge_store.jsonl entries."""
    (tmp_path / "seed.json").write_text(json.dumps(_SEED))

    result = _prepare(tmp_path, repo_root, _definition_dict(scientific_model_seed="seed.json"))

    staged = result.manifest_path.parent / "scientific_model_seed.json"
    manifest = json.loads(result.manifest_path.read_text())["scientific_model_seed"]
    assert json.loads(staged.read_text()) == _SEED
    assert manifest["sha256"] == hashlib.sha256(staged.read_bytes()).hexdigest()
    assert manifest["items"] == 1
    store_file = repo_root / "store" / WORKSPACE_ID / "knowledge_store.jsonl"
    assert not store_file.exists() or store_file.read_text() == ""


def test_structurally_invalid_seed_is_refused_at_load(tmp_path):
    """A seed whose concept lacks a definition line is refused before anything is prepared."""
    broken = {"items": [dict(_SEED["items"][0], content="Redox balance")]}
    (tmp_path / "seed.json").write_text(json.dumps(broken))

    with pytest.raises(DefinitionError, match="name line followed by a definition"):
        load_definition(_write_definition(tmp_path, _definition_dict(scientific_model_seed="seed.json")))


def test_preparation_can_publish_a_reviewed_objective_list(tmp_path, repo_root):
    """Explicit setup publication creates one revision carrying the declared objective
    and citing this workspace's project.yaml. A later empty declaration retires it
    while the revision still resolves to the same wording."""
    from opal.knowledge.knowledge_store import KnowledgeStore
    from opal.knowledge.workspace_objectives import current_objectives, objective_revision

    definition = _definition_dict()
    declared = {
        "id": "connect-redox-evidence",
        "outcome": "Connect proteomics to redox state.",
        "priority": "high",
        "success_criteria": ["Each link cites a measured NADPH ratio."],
    }
    definition["workspace"]["objectives"] = [declared]
    _prepare(tmp_path, repo_root, definition, publish_objectives=True)
    store = KnowledgeStore(str(repo_root / "store" / WORKSPACE_ID / "knowledge_store.jsonl"))
    current, = current_objectives(store, WORKSPACE_ID, "user_a")
    assert {key: current[key] for key in declared} == declared
    assert current["source"].startswith(f"distros/{WORKSPACE_ID}/project.yaml")
    definition["workspace"]["objectives"] = []
    _prepare(tmp_path, repo_root, definition, publish_objectives=True, force=True)
    assert current_objectives(store, WORKSPACE_ID, "user_a") == []
    assert objective_revision(store, WORKSPACE_ID, "user_b", current["revision"]) == current
