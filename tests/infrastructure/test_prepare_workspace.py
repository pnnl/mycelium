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
    """A workspace cannot enable an uninstalled specialist capability pack."""
    definition = _definition_dict()
    definition["workspace"]["specialist_capabilities"] = ["imaginary_domain"]

    with pytest.raises(DefinitionError, match="unknown pack"):
        load_definition(_write_definition(tmp_path, definition))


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


def test_readiness_blocks_when_the_named_credential_is_not_stored(tmp_path, monkeypatch):
    """Readiness reads the named credential the way the server will, so a
    workspace whose credential file was never stored is not ready, and the
    blocker names the credential."""
    monkeypatch.setenv("OPAL_CREDENTIALS_DIR", str(tmp_path / "empty-credentials"))
    definition = _definition_dict()
    definition["workspace"]["llm"] = {"provider": "anthropic", "credential": "team_a"}

    report = check_readiness(load_definition(_write_definition(tmp_path, definition)), repo_root=tmp_path)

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
    """One instruction file per declared user, each containing that user's own id
    and the workspace id, and none retaining the FILL_IN placeholders that the
    runtime template ships with.
    """
    definition = _definition_dict()
    definition["inputs"] = [{"source": str(loose_input), "kind": "file"}]

    result = _prepare(tmp_path, repo_root, definition)

    rendered = {p.stem.replace("project_instructions_", "") for p in result.instruction_files}
    assert rendered == {"user_a", "user_b"}
    for path in result.instruction_files:
        text = path.read_text()
        assert WORKSPACE_ID in text
        assert "FILL_IN_YOUR_WORKSPACE_ID" not in text
        assert "FILL_IN_YOUR_USER_ID" not in text


# --------------------------------------------------------------------------
# Dry run
# --------------------------------------------------------------------------


def test_dry_run_writes_nothing_at_all(tmp_path, repo_root, loose_input):
    """A dry run validates the definition and reports the plan, but leaves the
    repo root byte-for-byte unchanged — no distro, no data, no store.
    """
    definition = _definition_dict()
    definition["inputs"] = [{"source": str(loose_input), "kind": "file"}]

    before = sorted(p for p in repo_root.rglob("*"))
    result = _prepare(tmp_path, repo_root, definition, dry_run=True)
    after = sorted(p for p in repo_root.rglob("*"))

    assert result.dry_run is True
    assert before == after
    assert not (repo_root / "distros" / WORKSPACE_ID).exists()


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
    ConflictError instead of silently discarding the edit. --force is the
    explicit way to overwrite it.
    """
    definition = _definition_dict()
    definition["inputs"] = [{"source": str(loose_input), "kind": "file"}]
    result = _prepare(tmp_path, repo_root, definition)
    result.project_yaml.write_text(
        result.project_yaml.read_text() + "\n# hand edit\n"
    )

    with pytest.raises(ConflictError, match="different content"):
        _prepare(tmp_path, repo_root, definition)

    _prepare(tmp_path, repo_root, definition, force=True)
    assert "# hand edit" not in result.project_yaml.read_text()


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
    assert manifest["inputs"][1]["sha256"] == hashlib.sha256(b"day two").hexdigest()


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
    reporting success on an empty workspace.
    """
    definition = _definition_dict()
    definition["inputs"] = []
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
    reported and blocking.
    """
    definition = _definition_dict()
    definition["inputs"] = [{"source": str(loose_input), "kind": "file"}]
    _prepare(tmp_path, repo_root, definition)

    report = check_readiness(
        load_definition(_write_definition(tmp_path, definition)), repo_root=repo_root
    )

    assert report.missing_schemas == ["omics.csv"]
    assert report.missing_data == []
    assert report.recommendation == "not_ready"
    assert "no generated schema for: omics.csv" in report.blockers()


def test_expect_block_is_compared_against_the_generated_schema(
    tmp_path, repo_root, loose_input
):
    """A sheet the protocol declares but the schema does not show is reported as
    a mismatch and blocks readiness. This is the check that `expect` is actually
    consumed rather than decorative.
    """
    definition = _definition_dict()
    definition["inputs"] = [{"source": str(loose_input), "kind": "file"}]
    definition["datasets"]["omics"]["expect"] = {
        "sheets": ["proteomics", "transcriptomics"]
    }
    _prepare(tmp_path, repo_root, definition)
    _write_schema(repo_root, sheet="proteomics")

    report = check_readiness(
        load_definition(_write_definition(tmp_path, definition)), repo_root=repo_root
    )

    assert report.expectation_mismatches == [
        "datasets.omics.expect.sheets declares 'transcriptomics', "
        "which the generated schema does not show"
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
    reader did not reproduce surfaces instead of being silently normalized.
    """
    definition = _definition_dict()
    definition["inputs"] = [{"source": str(loose_input), "kind": "file"}]
    definition["datasets"]["omics"]["expect"] = {"conditions": ["WT_Glu"]}
    _prepare(tmp_path, repo_root, definition)
    _write_schema(repo_root, conditions=["Glu_WT"])

    report = check_readiness(
        load_definition(_write_definition(tmp_path, definition)), repo_root=repo_root
    )

    assert "expect.conditions declares 'WT_Glu'" in report.expectation_mismatches[0]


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
    declared file that never arrived still blocks readiness.
    """
    definition = _definition_dict()
    definition["inputs"] = []
    definition["datasets"] = {
        "background": {"file": "thesis.pdf", "kind": "reference", "description": "x"}
    }
    definition["users"]["user_a"]["datasets"] = ["background"]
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
    A tool still needing an adapter or an MCP wrapper is work outstanding, and
    the report names it and its status rather than dropping it.
    """
    definition = _definition_dict()
    definition["inputs"] = [{"source": str(loose_input), "kind": "file"}]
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


def test_dynamic_analysis_required_tool_stays_unproven_until_its_probe_passes(
    tmp_path, repo_root, loose_input
):
    """A tool claiming OPAL can already do the job through run_python is a claim,
    not a fact. Readiness holds it as unproven until the probe named in
    `exercised_by` has recorded a passing verdict, then clears.
    """
    definition = _definition_dict()
    definition["inputs"] = [{"source": str(loose_input), "kind": "file"}]
    _prepare(tmp_path, repo_root, definition)
    _write_schema(repo_root)
    loaded = load_definition(_write_definition(tmp_path, definition))

    before = check_readiness(loaded, repo_root=repo_root)
    assert "Cross-tab join" in before.unproven_required_tools
    assert before.recommendation == "not_ready"

    probes_dir = repo_root / "store" / WORKSPACE_ID / "readiness" / "probes"
    probes_dir.mkdir(parents=True, exist_ok=True)
    (probes_dir / "transcript_absence.json").write_text(
        json.dumps({"probe_id": "transcript_absence", "verdict": "PASS"})
    )

    after = check_readiness(loaded, repo_root=repo_root)
    assert after.unproven_required_tools == {}
    assert after.recommendation == "ready_for_staging"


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
    schema, and store directory, and neither one's data file appears under the
    other's data root.
    """
    first_input = tmp_path / "omics.csv"
    first_input.write_bytes(DATA_BYTES)
    second_input = tmp_path / "other.csv"
    second_input.write_bytes(b"a,b\n1,2\n")

    first = _definition_dict("pilot-one")
    first["inputs"] = [{"source": str(first_input), "kind": "file"}]
    second = _definition_dict("pilot-two")
    second["datasets"] = {"other": {"file": "other.csv", "description": "Other."}}
    second["users"]["user_a"]["datasets"] = ["other"]
    second["inputs"] = [{"source": str(second_input), "kind": "file"}]

    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    _prepare(tmp_path / "a", repo_root, first)
    _prepare(tmp_path / "b", repo_root, second)

    for relative in ("distros", "data", "schemas", "store"):
        assert (repo_root / relative / "pilot-one").is_dir()
        assert (repo_root / relative / "pilot-two").is_dir()
    assert (repo_root / "data" / "pilot-one" / "omics.csv").exists()
    assert not (repo_root / "data" / "pilot-two" / "omics.csv").exists()
    assert (repo_root / "data" / "pilot-two" / "other.csv").exists()
    assert not (repo_root / "data" / "pilot-one" / "other.csv").exists()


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
