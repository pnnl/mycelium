"""Issue and revoke opaque credentials for the local evaluation browser.

An operator issues a short-lived grant bound to a viewer, workspace and origin.
Exchange consumes a grant or verifies a renewable demo invitation and stores
only the digest of a fresh session cookie. LocalSessions owns this SQLite file
independently of the scientific store.
"""
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import secrets
import sqlite3
import time


SESSION_LIFETIME = 3600
INVITATION_LIFETIME = 24 * 60 * 60


@dataclass(frozen=True)
class Principal:
    viewer: str
    workspace: str
    other_workspaces: tuple[str, ...] = ()

    @property
    def workspaces(self):
        return (self.workspace, *self.other_workspaces)

    @classmethod
    def from_row(cls, viewer, workspace):
        # Early local sessions stored a single workspace ID verbatim.
        ids = json.loads(workspace) if workspace.startswith("[") else [workspace]
        return cls(viewer, ids[0], tuple(ids[1:]))


def _digest(token: str) -> bytes:
    return sha256(token.encode()).digest()


class LocalSessions:
    def __init__(self, directory: Path, origin: str, *, clock=time.time):
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        if directory.is_symlink() or directory.stat().st_uid != os.getuid() or directory.stat().st_mode & 0o077:
            raise ValueError("Local session directory must be owner-only.")
        self.path = directory / "sessions.sqlite3"
        self.origin = origin
        self.clock = clock
        if self.path.is_symlink():
            raise ValueError("Local session database cannot be a symlink.")
        with self._db() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS credentials (
                digest BLOB PRIMARY KEY, kind TEXT, origin TEXT, viewer TEXT,
                workspace TEXT, expires REAL)""")

    @contextmanager
    def _db(self):
        db = sqlite3.connect(self.path)
        try:
            with db:
                yield db
        finally:
            db.close()

    def _insert(self, db, kind, principal, lifetime):
        token = secrets.token_urlsafe(32)
        db.execute("INSERT INTO credentials VALUES (?, ?, ?, ?, ?, ?)",
                   (_digest(token), kind, self.origin, principal.viewer,
                    json.dumps(principal.workspaces), self.clock() + lifetime))
        return token

    def issue(self, principal: Principal, *, replace_outstanding=False) -> str:
        """Issue a five-minute grant, optionally replacing that viewer's pending grants."""
        with self._db() as db:
            db.execute("DELETE FROM credentials WHERE expires <= ?", (self.clock(),))
            if replace_outstanding:
                db.execute("DELETE FROM credentials WHERE origin=? AND kind='grant' AND viewer=?",
                           (self.origin, principal.viewer))
            return self._insert(db, "grant", principal, 300)

    def exchange(self, token: str, previous: str = "") -> str | None:
        with self._db() as db:
            row = db.execute("""DELETE FROM credentials WHERE digest=? AND origin=?
                AND kind='grant' AND expires>? RETURNING viewer, workspace""",
                (_digest(token), self.origin, self.clock())).fetchone()
            if row is None:
                return None
            db.execute("DELETE FROM credentials WHERE digest=? AND origin=? AND kind='session'",
                       (_digest(previous), self.origin))
            return self._insert(db, "session", Principal.from_row(*row), SESSION_LIFETIME)

    def open_local_guest(self, principal: Principal, previous: str = "") -> str:
        """Issue an opaque session for the caller's explicitly authorized local guest."""
        with self._db() as db:
            db.execute("DELETE FROM credentials WHERE expires <= ?", (self.clock(),))
            db.execute("DELETE FROM credentials WHERE digest=? AND origin=? AND kind='session'",
                       (_digest(previous), self.origin))
            return self._insert(db, "session", principal, SESSION_LIFETIME)

    def issue_invitation(self, principal: Principal) -> str:
        """Issue a reusable, 24-hour invitation for an explicitly configured demo scope."""
        with self._db() as db:
            db.execute("DELETE FROM credentials WHERE expires <= ?", (self.clock(),))
            return self._insert(db, "invitation", principal, INVITATION_LIFETIME)

    def exchange_invitation(self, token: str, previous: str = "") -> tuple[str, int] | None:
        """Open an independent session bounded by the original invitation expiry."""
        with self._db() as db:
            now = self.clock()
            row = db.execute("""SELECT viewer, workspace, expires FROM credentials WHERE digest=?
                AND origin=? AND kind='invitation' AND expires>?""",
                (_digest(token), self.origin, now)).fetchone()
            if row is None:
                return None
            db.execute("DELETE FROM credentials WHERE digest=? AND origin=? AND kind='invited_session'",
                       (_digest(previous), self.origin))
            viewer, workspace, expires = row
            return self._guest_session(db, Principal.from_row(viewer, workspace), expires, now)

    def switch_guest(self, previous: str, principal: Principal) -> tuple[str, int] | None:
        """Rotate the caller's active browser session while retaining its deadline."""
        with self._db() as db:
            now = self.clock()
            row = db.execute("""DELETE FROM credentials WHERE digest=? AND origin=?
                AND kind='invited_session' AND expires>? RETURNING expires""",
                (_digest(previous), self.origin, now)).fetchone()
            if row is None:
                return None
            return self._guest_session(db, principal, row[0], now)

    def _guest_session(self, db, principal, expires, now):
        remaining = min(SESSION_LIFETIME, expires - now)
        token = secrets.token_urlsafe(32)
        db.execute("INSERT INTO credentials VALUES (?, ?, ?, ?, ?, ?)",
                   (_digest(token), "invited_session", self.origin, principal.viewer,
                    json.dumps(principal.workspaces), now + remaining))
        return token, max(1, int(remaining))

    def principal(self, token: str, *, invited=False) -> Principal | None:
        kind = "invited_session" if invited else "session"
        with self._db() as db:
            row = db.execute("""SELECT viewer, workspace FROM credentials WHERE
                digest=? AND origin=? AND kind=? AND expires>?""",
                (_digest(token), self.origin, kind, self.clock())).fetchone()
            return Principal.from_row(*row) if row else None

    def revoke(self, token: str):
        with self._db() as db:
            db.execute("DELETE FROM credentials WHERE digest=? AND origin=?", (_digest(token), self.origin))
