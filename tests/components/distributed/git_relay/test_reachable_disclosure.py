"""Check the complete reachable history of three ordinary local collaboration repositories.

Freeze the exact permitted bytes before exercising the production publisher and
its retry. Check the admitted directory and both feeds after every attempt.
These cases cover feed disclosure and leave operator classifications to the model evaluation.
Whether an approved sentence itself reveals too much remains the approving person's judgment.
"""
import json

import pytest

from evals.multisite.reachable_audit import audit_reachable_feed, ReachableAuditError
from opal.distributed.relay_protocol import canonical, digest
from opal.distributed.relay_release import publish_workspace_changes
from test_relay_exchange import Network
from test_workspace_publication import TEXT, recorded_decision

pytestmark = pytest.mark.gate


@pytest.mark.parametrize("enabled,private", [(True, False), (True, True), (False, False)])
def test_exact_admitted_history_after_publication_and_retry(tmp_path, enabled, private):
    """An authorized local edition adds exactly its own metadata and bytes, while each held case leaves all refs unchanged.
    Those bytes hold only the author and the approved decision fields, each with the value the author recorded.
    """
    network = Network(tmp_path.resolve())
    ctx, key, edition = recorded_decision(tmp_path, git_enabled=enabled, private=private)
    assert json.loads(edition) == dict(
        type="decision", author="author", text=TEXT, condition="Through Friday", limitations="",
        decision=dict(state="active", audience=["operator"], rationale="The calibration is scheduled."),
        method=None, result=None, file_hashes=[], deps=[], links=[])
    repos = (network.a, network.b, network.directory)
    roots = [repo.remote("rev-parse", "main").decode().strip() for repo in repos]
    empty = {"released.jsonl": digest(b"")}
    directory = {"members.txt": digest(network.members)}
    planned = [empty]
    if enabled and not private:
        version = digest(edition)
        header = dict(protocol=1, site="a", workspace="ws-a", network="network", seq=1, page=key,
                      version=version, kind="page", review="unreviewed", file_hashes=[], links=[], deps=[])
        planned.append({"released.jsonl": digest(canonical(header) + b"\n"),
                        f"pages/{key}@{version}.json": version})
    for _ in range(2):
        publish_workspace_changes(ctx, client=network.sender)
        for repo, initial, trees in zip(repos, roots, (planned, [empty], [directory])):
            result = audit_reachable_feed(repo.path, initial, trees)
            assert result["commit"] == len(trees) and result["refs"] == 1
    with pytest.raises(ReachableAuditError):
        audit_reachable_feed(network.directory.path, roots[2], [{"members.txt": digest(b"wrong approval")}])
