"""Recover bounded intent-review intervals from the authoritative session log.

Review requests fix their input frontier before model execution. Prepared payloads
are fsynced before publication, and completion includes empty results. Restart
rebuilds progress from these events; steady-state readers inspect only new bytes.
SessionReviewJournal selects work, and append_session_event serializes log writes.
"""

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from opal.workspace_writer import writer_for

MAX_REVIEW_CHARS = 32000
MAX_REVIEW_TURNS = 24
MAX_REVIEW_EVENTS = 128


def append_session_event(path: Path, event: dict) -> None:
    """Append and fsync one event without interleaving concurrent session writers."""
    guard = writer_for(path)
    with guard.lock:
        event = {**event, 'timestamp': event.get('timestamp') or datetime.now(timezone.utc).isoformat()}
        fd = os.open(path, os.O_APPEND | os.O_CREAT | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, 'a') as target:
            target.write(json.dumps(event) + '\n')
            target.flush()
            os.fsync(target.fileno())


class SessionReviewJournal:
    def __init__(self, path: Path):
        self.path = path
        self.guard = writer_for(path)
        self.scanned = 0
        self.through = [0, 0]
        self.pending = None
        self.prepared = None
        self.last_result = None
        self.last_activity = None
        self.user_turns = 0
        self.covered_turns = 0
        self.overlap = []
        self.failures = 0
        self.last_failure = None
        self.server_work = False

    def refresh(self):
        if not self.path.exists():
            return
        with self.guard.lock, self.path.open('rb') as source:
            source.seek(self.scanned)
            for line in source:
                if not line.endswith(b'\n'):
                    raise ValueError('Incomplete session log tail requires repair before review')
                event = json.loads(line)
                self._observe(event)
                self.scanned = source.tell()

    def _observe(self, event):
        kind = event.get('event')
        if kind in ('session_start', 'session_end', 'session_idle'):
            self.server_work = self.server_work or event.get('server_work') is True
        elif kind == 'turn':
            self.last_activity = event.get('timestamp')
            if event.get('role') == 'user':
                self.user_turns += 1
        elif kind == 'review_requested':
            self.server_work = self.server_work or event.get('server_work') is True
            self.pending = event
            self.prepared = None
        elif kind == 'review_prepared':
            self.prepared = event
        elif kind == 'review_completed':
            self.through = event['through']
            self.overlap = event.get('overlap', [])
            self.covered_turns = event.get('covered_user_turns', 0)
            self.last_result = event['result']
            self.pending = None
            self.prepared = None
            self.failures = 0
        elif kind == 'review_failed':
            self.failures += 1
            self.last_failure = event['timestamp']

    def append(self, event):
        append_session_event(self.path, event)
        self.refresh()

    def next_interval(self, *, user_id: str, session_id: str):
        """Return the outstanding request or durably fix a new bounded interval."""
        with self.guard.lock:
            self.refresh()
            if self.pending is not None:
                return self.pending
            if not self.path.exists() or self.user_turns == 0:
                return None
            transcript, references, through, covered, authenticated = self._read_interval()
            if through == self.through:
                return None
            if not transcript and not references:
                self.through = through
                self.covered_turns += covered
                return None
            identity = json.dumps([user_id, session_id, self.through, through])
            operation = 'review:' + hashlib.sha256(identity.encode()).hexdigest()
            event = dict(event='review_requested', schema_version=1, recorded_interval=True, operation_id=operation,
                         server_work=self.server_work,
                         start=self.through, through=through, transcript=transcript,
                         references=sorted(references)[:40], overlap=self.overlap,
                         covered_user_turns=self.covered_turns + covered)
            if authenticated:
                event['authenticated_turns'] = authenticated
            self.append(event)
            return self.pending

    def _read_interval(self):
        transcript, references, authenticated = [], set(), {}
        through = list(self.through)
        remaining = MAX_REVIEW_CHARS
        covered = 0
        import re
        with self.path.open('rb') as source:
            source.seek(through[0])
            for _ in range(MAX_REVIEW_EVENTS):
                offset = source.tell()
                line = source.readline()
                if not line:
                    break
                event = json.loads(line)
                kind = event.get('event')
                if kind == 'turn':
                    content = str(event.get('content', ''))
                    start = through[1] if offset == through[0] else 0
                    excerpt = content[start:start + remaining]
                    if excerpt:
                        index = len(transcript)
                        transcript.append(dict(role=event['role'], content=excerpt))
                        if (start == 0 and excerpt == content and event.get('role') == 'user'
                                and event.get('authenticated_member')):
                            authenticated[str(index)] = event['authenticated_member']
                    remaining -= len(excerpt)
                    if start + len(excerpt) < len(content):
                        through = [offset, start + len(excerpt)]
                        break
                    if event.get('role') == 'user':
                        covered += 1
                elif kind in ('tool_call', 'context_packet'):
                    references.update(re.findall(r'\b[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}\b', line.decode()))
                through = [source.tell(), 0]
                if remaining == 0 or len(transcript) >= MAX_REVIEW_TURNS:
                    break
        return transcript, references, through, covered, authenticated

    def complete(self, result: dict):
        request = self.pending
        overlap = request['transcript'][-2:]
        overlap = [dict(role=t['role'], content=t['content'][-600:]) for t in overlap]
        self.append(dict(event='review_completed', schema_version=1, recorded_interval=request.get('recorded_interval', False),
                         operation_id=request['operation_id'], through=request['through'],
                         covered_user_turns=request['covered_user_turns'],
                         overlap=overlap, result=result))
