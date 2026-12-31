"""Test contract: prompt logs from concurrent callers have complete unique files.

How: point the production prompt logger at a temporary directory, issue several
synthetic calls from concurrent workers, and assert that every call produces one
system/user/result triplet with a unique gap-free index. This checks the
observable files but does not claim to make the internal lock load-bearing.
Out of scope: provider calls and the content quality of logged prompts.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pytest

import opal.core_utils as core_utils


pytestmark = pytest.mark.gate


def _log_prompt_batch(worker_id: int) -> None:
    for call_id in range(10):
        core_utils._log_prompt(
            f"worker-{worker_id}-{call_id}",
            "system",
            "user",
            "response",
        )


def test_prompt_logs_from_concurrent_callers_are_complete_and_gap_free(tmp_path, monkeypatch):
    """Eight workers logging ten calls each produce 80 unique sequential
    indices and all 240 expected system, user, and result files.
    """
    log_dir = tmp_path / "prompts"
    log_dir.mkdir()
    monkeypatch.setattr(core_utils, "_LOG_DIR", log_dir)
    monkeypatch.setattr(core_utils, "_CALL_INDEX", 0)

    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(_log_prompt_batch, range(8)))

    system_logs = list(log_dir.glob("*_sys.txt"))
    user_logs = list(log_dir.glob("*_usr.txt"))
    result_logs = list(log_dir.glob("*_ret.txt"))
    indices = sorted(int(path.name.split("_", 1)[0]) for path in system_logs)
    assert indices == list(range(1, 81))
    assert len(system_logs) == 80
    assert len(user_logs) == 80
    assert len(result_logs) == 80
