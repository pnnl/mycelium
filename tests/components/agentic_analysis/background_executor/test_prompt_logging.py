"""Test contract: prompt logs from concurrent callers have complete unique files.

How: point the production prompt logger at a temporary directory, issue several
synthetic calls with distinct texts from concurrent workers, and assert that every
call produces one system/user/result triplet with a unique gap-free index and its
own three texts. This checks the observable files but does not claim to make the
internal lock load-bearing.
Out of scope: provider calls and the content quality of logged prompts.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

import opal.core_utils as core_utils


pytestmark = pytest.mark.gate


def _texts(caller: str) -> tuple[str, str, str]:
    return f"system of {caller}", f"user of {caller}", f"response of {caller}"


def _callers(worker_id: int) -> list[str]:
    return [f"worker-{worker_id}-{call_id}" for call_id in range(10)]


def _log_prompt_batch(worker_id: int) -> None:
    for caller in _callers(worker_id):
        core_utils._log_prompt(caller, *_texts(caller))


def _logged_texts(log_dir: Path, caller: str) -> tuple[str, str, str]:
    system_log, = log_dir.glob(f"*_{caller}_sys.txt")
    call_prefix = system_log.name.removesuffix("_sys.txt")
    return (
        system_log.read_text(),
        (log_dir / f"{call_prefix}_usr.txt").read_text(),
        (log_dir / f"{call_prefix}_ret.txt").read_text(),
    )


def test_prompt_logs_from_concurrent_callers_are_complete_and_gap_free(tmp_path, monkeypatch):
    """Eight workers logging ten calls each produce 80 unique sequential
    indices and all 240 expected system, user, and result files. The three
    files sharing a call's index and name hold that call's own system prompt,
    user prompt and response.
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
    for worker_id in range(8):
        for caller in _callers(worker_id):
            assert _logged_texts(log_dir, caller) == _texts(caller)
