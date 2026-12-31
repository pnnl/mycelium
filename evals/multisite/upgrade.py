"""Inventory one legacy relay installation before an offline federation upgrade.

Copy quiesced workspace and transport roots into a private checkpoint. Inspect
only copied state, compare byte inventories and pin the exact old identity and
reader references needed for recovery. Use checkpoint to save a rehearsal and
verify_checkpoint to recheck it. Run this with operator access to both archives.
"""

import argparse
from collections import Counter
from contextlib import closing
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import stat
import tempfile
from urllib.parse import urlsplit

from opal.distributed.git_relay_service import _route_key
from opal.knowledge.knowledge_append import has_pending_append
from opal.knowledge.knowledge_store import KnowledgeStore
from opal.distributed.relay_git import OID
from opal.distributed.relay_protocol import ADDRESS, ID, announcement, body, canonical, digest, directory, require


TABLES = ("site_state", "members", "checkpoint_bindings", "feeds", "anchors", "events", "dispositions", "actions",
          "attempts")


def _fingerprint(root):
    require(root.is_dir() and root.absolute() == root.resolve(), "invalid_archive_root")
    files = []
    directories = [(".", stat.S_IMODE(root.stat().st_mode))]
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root).as_posix()
        require(not path.is_symlink(), "archive_symlink")
        mode = stat.S_IMODE(path.stat().st_mode)
        if path.is_dir():
            directories.append((relative, mode))
            continue
        require(path.is_file(), "archive_special_file")
        with path.open("rb") as stream:
            files.append((relative, mode, hashlib.file_digest(stream, "sha256").hexdigest()))
    return dict(files=len(files), directories=len(directories), sha256=digest(canonical([files, directories])))


def _workspace_entries(root):
    source = root / "knowledge_store.jsonl"
    # The live writer's interrupted append receipt names its inode. A copy cannot recover it.
    require(not has_pending_append(source), "recover_knowledge_append_before_checkpoint")
    entries = {}
    with source.open("rb") as stream:
        for line in stream:
            require(line.endswith(b"\n"), "partial_knowledge_record")
            entry = json.loads(line)
            key = entry["entry_id"]
            require(key not in entries, "duplicate_knowledge_id")
            entries[key] = entry
    return entries


def _reviewed_feeds(bindings):
    expected = {"registry_id", "network", "directory_commit", "directory_url", "local_site", "local_workspace",
                "own_feed_url", "feeds"}
    require(set(bindings) == expected, "invalid_upgrade_bindings")
    require(all(ID.fullmatch(bindings[key]) for key in ("registry_id", "network", "local_site", "local_workspace"))
            and OID.fullmatch(bindings["directory_commit"]), "invalid_upgrade_identity")
    require(isinstance(bindings["feeds"], list), "invalid_upgrade_feeds")
    feeds = {}
    for row in bindings["feeds"]:
        require(set(row) == {"site", "workspace", "url", "organization_id", "workspace_id", "feed_id"},
                "invalid_upgrade_feed")
        require(all(ID.fullmatch(row[key]) for key in ("organization_id", "workspace_id", "feed_id")),
                "invalid_upgrade_feed_id")
        site, workspace, url = (row[key] for key in ("site", "workspace", "url"))
        require(directory(f"{site} {workspace} {url}\n".encode(), [urlsplit(url).hostname]) == {site: (workspace, url)},
                "invalid_upgrade_legacy_binding")
        key = _route_key(bindings["network"], site, workspace, url)
        require(key not in feeds, "duplicate_upgrade_legacy_binding")
        feeds[key] = row
    require(len({row["feed_id"] for row in feeds.values()}) == len(feeds), "duplicate_upgrade_feed_id")
    return feeds


def _open_transport(path, scratch):
    for suffix in ("", "-wal"):
        archive = path / ("relay.sqlite" + suffix)
        if suffix and not archive.exists():
            continue
        shutil.copyfile(archive, scratch / archive.name)
    return sqlite3.connect((scratch / "relay.sqlite").as_uri() + "?mode=ro", uri=True)


def _transport_state(db, bindings, feeds):
    state = dict(db.execute("SELECT key, value FROM site_state"))
    local = [bindings[field] for field in ("network", "local_site", "local_workspace", "directory_url", "own_feed_url")]
    require(state.get("identity") == digest(canonical(local)), "wrong_transport_archive")
    require(state.get("directory") == bindings["directory_commit"], "changed_directory_pin")
    counts = {name: db.execute(f"SELECT count(*) FROM {name}").fetchone()[0] for name in TABLES}
    for site, workspace, url in db.execute("SELECT site, workspace, url FROM members"):
        require(_route_key(bindings["network"], site, workspace, url) in feeds, "unmapped_directory_member")
    for table in ("checkpoint_bindings", "feeds", "anchors", "events", "dispositions", "actions"):
        for (key,) in db.execute(f"SELECT DISTINCT binding FROM {table}"):
            require(key in feeds, "unmapped_transport_binding")
    witnesses = []
    for site, witness, key in db.execute("SELECT site,witness,binding FROM checkpoint_bindings ORDER BY site,witness"):
        require(site == feeds[key]["site"], "changed_checkpoint_binding")
        witnesses.append(dict(site=site, witness=witness, legacy_binding=key, feed_id=feeds[key]["feed_id"]))
    pins = []
    for key, anchor, fetched, fault in db.execute("SELECT binding,anchor,fetched,fault FROM feeds ORDER BY binding"):
        pins.append(dict(feed_id=feeds[key]["feed_id"], legacy_binding=key, accepted_commit=anchor, fetched=fetched,
                         fault=fault))
    statuses = {
        table: dict(db.execute(f"SELECT {column},count(*) FROM {table} GROUP BY {column}"))
        for table, column in (("events", "status"), ("dispositions", "status"), ("actions", "state"))
    }
    return dict(counts=counts, statuses=statuses, feed_pins=pins, checkpoint_bindings=witnesses,
                directory_commit=state["directory"], directory_fault=state.get("directory_fault"))


def _receipt_feed(db, feeds, receipt, raw):
    address = receipt["address"]
    pins = db.execute(
        """SELECT d.binding, e.header FROM dispositions d
           JOIN events e ON e.binding=d.binding AND e.seq=d.seq AND e.digest=d.digest
           JOIN anchors a ON a.binding=d.binding AND a.oid=d.oid AND a.count>=d.seq
           WHERE d.oid=? AND d.seq=? AND d.digest=? AND d.status='selected'""",
        (receipt["commit"], receipt["seq"], receipt["digest"]),
    )
    matching = []
    for binding, header in pins:
        row = feeds[binding]
        if row["site"] == address["site"] and row["workspace"] == address["workspace"]:
            require(isinstance(header, str), "missing_import_header")
            header_bytes = header.encode()
            event = announcement(header_bytes, network=receipt["network"], site=row["site"],
                                 workspace=row["workspace"], sequence=receipt["seq"])
            require(digest(header_bytes) == receipt["digest"] and event["kind"] == "page"
                    and all(address[field] == event[field] for field in ADDRESS), "changed_import_pin")
            edition = body(raw, event)
            require(edition["deps"] == receipt["deps"] and edition["links"] == receipt["links"]
                    and edition["text"] == receipt["output"]["content"], "changed_import_output")
            matching.append(row)
    require(len(matching) == 1, "unresolved_import_route")
    return matching[0]


def _alias(receipt, entry, operation, registry_id, feed):
    output = receipt["output"]
    address = receipt["address"]
    metadata = entry["metadata"]
    remote = metadata["remote"]
    require(entry["source_user"] == "remote_import" and metadata["publication_operation"] == operation
            and metadata["publication_output"] == output["output_id"] == "mirror", "changed_mirror_identity")
    require(entry["content"] == output["content"] == receipt["edition"]["text"]
            and entry["entry_type"] == output["entry_type"]
            and metadata["publication_digest"] == digest(json.dumps(output, sort_keys=True).encode())
            and remote["network"] == receipt["network"]
            and all(remote[field] == address[field] for field in ADDRESS), "changed_mirror_content")
    return dict(entry_id=entry["entry_id"], context_id="ctx:" + entry["entry_id"],
                edition=[registry_id, feed["organization_id"], feed["workspace_id"], address["page"], address["version"]],
                route=[registry_id, feed["feed_id"], receipt["commit"], receipt["seq"], receipt["digest"]])


def _workspace_aliases(db, workspace, entries, bindings, feeds):
    aliases = []
    prepared = 0
    for path in sorted((workspace / "relay-imports").glob("*.json")):
        receipt = json.loads(path.read_bytes())
        address = receipt["address"]
        raw = canonical(receipt["edition"])
        key = digest(canonical([receipt["network"], address]))
        require(path.stem == key and receipt["network"] == bindings["network"] and set(address) == ADDRESS
                and digest(raw) == receipt["body_sha256"] == address["version"], "changed_import_receipt")
        feed = _receipt_feed(db, feeds, receipt, raw)
        operation = "relay-import:" + key
        entry_id = KnowledgeStore.publication_entry_id(operation, "mirror", source_user="remote_import")
        if entry_id not in entries:
            prepared += 1
            continue
        entry = entries[entry_id]
        require(entry["source_hub"] == bindings["local_site"], "wrong_mirror_workspace")
        aliases.append(_alias(receipt, entry, operation, bindings["registry_id"], feed))
    expected = {entry["entry_id"] for entry in entries.values() if entry["source_user"] == "remote_import"}
    require({alias["entry_id"] for alias in aliases} == expected, "unresolved_mirror_receipt")
    return aliases, prepared


def _pending_pushes(db, workspace):
    pending = []
    for path in sorted((workspace / "relay-publications").glob("*/*.pending")):
        value = json.loads(path.read_bytes())
        action = {field: value[field] for field in ("publication_id", "commit", "seq")}
        row = db.execute(
            "SELECT state,commit_oid,first_seq FROM actions WHERE id=?", (action["publication_id"],)
        ).fetchone()
        attempt = db.execute(
            "SELECT 1 FROM attempts WHERE id=? AND oid=? AND first_seq=?",
            (action["publication_id"], action["commit"], action["seq"]),
        ).fetchone()
        require(row and (row[1:] == (action["commit"], action["seq"]) or attempt), "unresolved_pending_push")
        pending.append(action | {"transport_state": row[0]})
    return pending


def _workspace_state(db, workspace, entries, bindings, feeds):
    aliases, prepared = _workspace_aliases(db, workspace, entries, bindings, feeds)
    mirrors = {alias["entry_id"] for alias in aliases}
    receiver_bindings = {}
    for row in feeds.values():
        member = {field: row[field] for field in ("site", "workspace", "url")}
        receiver_bindings[digest(canonical(member))] = row["feed_id"]
    cursors = []
    for path in sorted((workspace / "relay-receiver").glob("*/feeds.json")):
        state = json.loads(path.read_bytes())
        keys = set(state.get("bindings", {}).values()) | (state.keys() - {"current", "next", "bindings"})
        for key in sorted(keys):
            require(key in receiver_bindings, "unmapped_receiver_binding")
            cursors.append(dict(legacy_receiver=path.parent.name, feed_id=receiver_bindings[key],
                                cursor=state.get(key, {})))
    pending = _pending_pushes(db, workspace)
    counts = dict(entries=len(entries), mirrors=len(mirrors), prepared_imports=prepared,
                  stale_mirrors=sum(bool(entries[key].get("stale")) for key in mirrors),
                  mirror_citations=sum(len(mirrors.intersection(entry.get("derived_from", []))) for entry in entries.values()),
                  publication_cursors=sum(1 for _ in (workspace / "relay-publications").glob("*/cursor.json")),
                  publication_receipts=sum(1 for path in (workspace / "relay-publications").glob("*/*.json")
                                           if path.name != "cursor.json"), pending_pushes=len(pending),
                  receiver_cursors=len(cursors), replacements=sum(1 for _ in (workspace / "relay-receiver").glob("*/*.replacement")),
                  premise_notices=sum(1 for _ in (workspace / "relay-premise-notices").glob("*.json")),
                  session_logs=sum(1 for _ in (workspace / "sessions").glob("*/*.jsonl")),
                  inbox_logs=sum(1 for _ in (workspace / "inbox").glob("*.jsonl")))
    return dict(counts=counts, aliases=aliases, receiver_cursors=cursors, pending_pushes=pending)


def _report(workspace, transport, bindings):
    feeds = _reviewed_feeds(bindings)
    entries = _workspace_entries(workspace)
    with tempfile.TemporaryDirectory(prefix="relay-sqlite-") as scratch:
        with closing(_open_transport(transport, Path(scratch))) as db:
            transport_state = _transport_state(db, bindings, feeds)
            workspace_state = _workspace_state(db, workspace, entries, bindings, feeds)
    return dict(format=1, bindings_sha256=digest(canonical(bindings)), transport=transport_state, workspace=workspace_state,
                inventory=dict(workspace=_fingerprint(workspace), transport=_fingerprint(transport)))


def checkpoint(workspace: Path, transport: Path, bindings: dict, target: Path) -> dict:
    """Save a byte-verified recovery copy and proposed aliases. Both archives must be quiesced."""
    require(not any(path.is_symlink() for path in (workspace, transport, target)), "invalid_archive_root")
    target = target.resolve()
    workspace = workspace.resolve()
    transport = transport.resolve()
    require(not target.exists() and not target.is_relative_to(workspace) and not target.is_relative_to(transport),
            "invalid_checkpoint_destination")
    require(not transport.is_relative_to(workspace) and not workspace.is_relative_to(transport), "overlapping_archive_roots")
    before = dict(workspace=_fingerprint(workspace), transport=_fingerprint(transport))
    with tempfile.TemporaryDirectory(prefix="relay-checkpoint-", dir=target.parent) as scratch:
        saved = Path(scratch) / "recovery"
        saved.mkdir(mode=0o700)
        shutil.copytree(workspace, saved / "workspace")
        shutil.copytree(transport, saved / "transport")
        report = _report(saved / "workspace", saved / "transport", bindings)
        require(before == report["inventory"] == dict(workspace=_fingerprint(workspace), transport=_fingerprint(transport)),
                "archive_changed_during_copy")
        (saved / "bindings.json").write_bytes(canonical(bindings))
        (saved / "report.json").write_bytes(canonical(report))
        saved.rename(target)
    return report


def verify_checkpoint(target: Path) -> dict:
    """Recompute the dry-run report and refuse a changed recovery copy."""
    require(not target.is_symlink(), "invalid_archive_root")
    target = target.resolve()
    raw = (target / "bindings.json").read_bytes()
    expected = json.loads((target / "report.json").read_bytes())
    require(digest(raw) == expected["bindings_sha256"], "checkpoint_bindings_changed")
    bindings = json.loads(raw)
    inventory = dict(workspace=_fingerprint(target / "workspace"), transport=_fingerprint(target / "transport"))
    require(inventory == expected["inventory"], "checkpoint_bytes_changed")
    report = _report(target / "workspace", target / "transport", bindings)
    require(report == expected, "checkpoint_report_changed")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("checkpoint")
    for argument in ("workspace", "transport", "bindings", "target"):
        create.add_argument(argument, type=Path)
    verify = commands.add_parser("verify")
    verify.add_argument("target", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "checkpoint":
            bindings = json.loads(args.bindings.read_bytes())
            report = checkpoint(args.workspace, args.transport, bindings, args.target)
        else:
            report = verify_checkpoint(args.target)
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error) as error:
        parser.exit(1, f"Upgrade comparison failed ({error}).\n")
    print(json.dumps(dict(workspace=report["workspace"]["counts"], transport=report["transport"]["counts"]), sort_keys=True))


if __name__ == "__main__":
    main()
