"""Fetch and inspect bounded regular Git blobs through a service-owned bare cache.

Each invocation starts with an explicit environment and a single permitted transport.
The service reads immutable objects at a pinned commit, and can compare any accepted
prefix to a later tree before advancing its durable position. Nothing is checked out.
"""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import os
from pathlib import Path
import re
import signal
import subprocess
import time
import sys
import tempfile

from opal.distributed.relay_protocol import InvalidFeed, MAX_FEED, require


OID = re.compile(r'[0-9a-f]{40}', re.ASCII)
MAX_TREE = 2 * 1024 * 1024
MAX_CACHE = 128 * 1024 * 1024
DEADLINE = ContextVar('relay_git_deadline', default=None)


@contextmanager
def request_deadline(seconds=22):
    token = DEADLINE.set(time.monotonic() + seconds)
    try:
        yield
    finally:
        DEADLINE.reset(token)


@dataclass(frozen=True)
class GitRoute:
    url: str
    local: bool = False
    credential_helper: str | None = None


class BareFeed:
    def __init__(self, cache, route):
        self.cache = Path(cache)
        self.route = route
        self.cache.mkdir(parents=True, mode=0o700, exist_ok=True)
        if self.cache.resolve() != self.cache.absolute() or self.cache.stat().st_mode & 0o077:
            raise InvalidFeed('cache_permissions')
        if not (self.cache / 'HEAD').exists():
            self.run('init', '--bare', '--initial-branch=main', '--template=')

    def run(self, *args, data=None, maximum=128 * 1024, check=True, index=None, pack_trace=None):
        """Run a fixed Git operation with bounded output and per-invocation timeout."""
        git = [
            '/usr/bin/git',
            '--git-dir',
            str(self.cache),
            '-c',
            'protocol.allow=never',
            '-c',
            'protocol.' + ('file' if self.route.local else 'https') + '.allow=always',
            '-c',
            'core.hooksPath=/dev/null',
            '-c',
            'http.followRedirects=false',
            '-c',
            'fetch.recurseSubmodules=false',
            '-c',
            'gc.auto=0',
            '-c',
            'transfer.fsckObjects=true',
            '-c',
            'fetch.unpackLimit=1',
            '-c',
            'transfer.unpackLimit=1',
            '-c',
            'index.threads=1',
            '-c',
            'fetch.writeCommitGraph=false',
            '-c',
            'maintenance.auto=false',
            '-c',
            'credential.helper=',
            '-c',
            'credential.useHttpPath=true',
            '-c',
            'http.lowSpeedLimit=32',
            '-c',
            'http.lowSpeedTime=8',
            '-c',
            'http.sslVerify=true',
        ]
        if sys.platform == 'linux':
            launcher = Path(__file__).with_name('relay_git_exec.py')
            git = [sys.executable, '-I', '-S', str(launcher), str(MAX_CACHE), *git[1:]]
        if self.route.credential_helper:
            git.extend(['-c', 'credential.helper=' + self.route.credential_helper])
        env = {
            'PATH': '/usr/bin:/bin',
            'HOME': '/nonexistent',
            'LC_ALL': 'C',
            'GIT_CONFIG_GLOBAL': '/dev/null',
            'GIT_CONFIG_NOSYSTEM': '1',
            'GIT_TERMINAL_PROMPT': '0',
            'GIT_NO_REPLACE_OBJECTS': '1',
            'GIT_AUTHOR_DATE': '2000-01-01T00:00:00+0000',
            'GIT_COMMITTER_DATE': '2000-01-01T00:00:00+0000',
            'GIT_AUTHOR_NAME': 'Relay',
            'GIT_COMMITTER_NAME': 'Relay',
            'GIT_AUTHOR_EMAIL': 'relay@example.invalid',
            'GIT_COMMITTER_EMAIL': 'relay@example.invalid',
            'GIT_ATTR_NOSYSTEM': '1',
        }
        if pack_trace is not None:
            env['GIT_TRACE_PACKFILE'] = str(pack_trace)
        if index is not None:
            env['GIT_INDEX_FILE'] = str(index)
        # Avoid copying a corrupt or unexpectedly large Git response to Python memory.
        with (
            tempfile.TemporaryFile(dir=self.cache) as out,
            tempfile.TemporaryFile(dir=self.cache) as incoming,
        ):
            if data is not None:
                incoming.write(data)
                incoming.seek(0)
            budget = DEADLINE.get()
            require(budget is None or time.monotonic() < budget, 'request_work_limit')
            try:
                proc = subprocess.Popen(
                    [*git, *args],
                    stdin=incoming,
                    stdout=out,
                    stderr=subprocess.DEVNULL,
                    env=env,
                    close_fds=True,
                    start_new_session=True,
                )
            except OSError:
                raise InvalidFeed('git_unavailable') from None
            deadline = min(time.monotonic() + 12, budget or float('inf'))
            try:
                while True:
                    try:
                        proc.wait(timeout=0.15)
                        break
                    except subprocess.TimeoutExpired:
                        require(time.monotonic() < deadline, 'git_timeout')
                        require(os.fstat(out.fileno()).st_size <= maximum, 'git_output_limit')
                        if args[0] == 'fetch':
                            require(self.cache_bytes() <= MAX_CACHE, 'cache_quota')
            except BaseException:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
                raise
            if check and proc.returncode:
                raise InvalidFeed('git_unconfirmed')
            out.seek(0)
            body = out.read(maximum + 1)
            require(len(body) <= maximum, 'git_output_limit')
            return proc.returncode, body

    def tip(self):
        require(self.cache_bytes() <= MAX_CACHE, 'cache_quota')
        with tempfile.NamedTemporaryFile(dir=self.cache) as pack:
            try:
                self.run(
                    'fetch',
                    '--no-tags',
                    '--no-recurse-submodules',
                    '--no-write-fetch-head',
                    '--',
                    self.route.url,
                    '+refs/heads/main:refs/private/fetched',
                    pack_trace=pack.name,
                )
            finally:
                self.last_pack_bytes = os.fstat(pack.fileno()).st_size
        require(self.cache_bytes() <= MAX_CACHE, 'cache_quota')
        _, raw = self.run('rev-parse', '--verify', 'refs/private/fetched^{commit}')
        tip = raw.strip().decode('ascii')
        require(OID.fullmatch(tip), 'invalid_commit')
        return tip

    def descendant(self, old, new):
        require(OID.fullmatch(old) and OID.fullmatch(new), 'invalid_commit')
        return self.run('merge-base', '--is-ancestor', old, new, check=False)[0] == 0

    def tree(self, commit):
        require(OID.fullmatch(commit), 'invalid_commit')
        _, raw = self.run('ls-tree', '-r', '-z', '-l', commit, maximum=MAX_TREE)
        result = {}
        for line in raw.split(b'\0')[:-1]:
            header, path = line.split(b'\t', 1)
            mode, kind, oid, size = header.split()
            require(size.isdigit() or size == b'-', 'invalid_tree_entry')
            try:
                name = path.decode('ascii')
            except UnicodeError:
                raise InvalidFeed('invalid_tree_path') from None
            require(name not in result, 'duplicate_tree_path')
            result[name] = (oid.decode('ascii'), int(size) if size.isdigit() else -1, mode, kind)
        return result

    def read(self, entry, maximum):
        oid, size, mode, kind = entry
        require(mode == b'100644' and kind == b'blob', 'irregular_blob')
        require(OID.fullmatch(oid) and size <= maximum, 'blob_size')
        _, raw = self.run('cat-file', 'blob', oid, maximum=maximum)
        require(len(raw) == size, 'blob_size')
        return raw

    def validate_history(self, previous, current):
        """Verify the history relation, accepted announcement prefix and every prior body blob."""
        tree = self.tree(current)
        require('released.jsonl' in tree, 'feed_manifest_missing')
        for path, (_, size, _, _) in tree.items():
            if path == 'released.jsonl':
                require(size <= MAX_FEED, 'feed_size')
            else:
                require(
                    re.fullmatch(r'pages/[A-Za-z0-9][A-Za-z0-9_-]{0,127}@[0-9a-f]{64}\.json', path),
                    'invalid_page_path',
                )
        announcements = self.read(tree['released.jsonl'], MAX_FEED)
        require(not announcements or announcements.endswith(b'\n'), 'incomplete_feed')
        if previous:
            require(self.descendant(previous, current), 'rewritten_history')
            old = self.tree(previous)
            require(announcements.startswith(self.read(old['released.jsonl'], MAX_FEED)), 'changed_prefix')
            for path, entry in old.items():
                if path != 'released.jsonl':
                    require(tree.get(path) == entry, 'changed_prior_body')
        return tree, announcements

    def path(self, tree, name, maximum):
        require(name in tree, 'body_unavailable')
        return self.read(tree[name], maximum)

    def revisions(self, previous, tip):
        """Walk protected main in first-parent order, including changes later reverted."""
        if previous == tip:
            return []
        require(not previous or self.descendant(previous, tip), 'rewritten_history')
        _, data = self.run(
            'rev-list',
            '--first-parent',
            '--reverse',
            tip if not previous else previous + '..' + tip,
            maximum=41 * 512,
        )
        commits = data.decode('ascii').splitlines()
        require(commits and len(commits) <= 512, 'history_limit')
        if previous:
            _, parent = self.run('rev-parse', '--verify', commits[0] + '^1')
            require(parent.strip().decode() == previous, 'rewritten_history')
        return commits

    def commit_files(self, parent, files):
        """Construct a neutral single-parent commit directly from the remote tree using a private index."""
        with tempfile.TemporaryDirectory(dir=self.cache) as directory:
            index = Path(directory) / 'index'
            self.run('read-tree', parent, index=index)
            for name, raw in files.items():
                _, oid = self.run('hash-object', '-w', '--stdin', data=raw)
                self.run(
                    'update-index',
                    '--add',
                    '--cacheinfo',
                    '100644,' + oid.strip().decode() + ',' + name,
                    index=index,
                )
            _, tree = self.run('write-tree', index=index)
            _, commit = self.run(
                'commit-tree', tree.strip().decode(), '-p', parent, '-m', 'Publish release'
            )
        return commit.strip().decode()

    def push(self, parent, commit):
        """Advance main only from the exact expected parent to this one new commit."""
        _, actual = self.run('rev-parse', '--verify', commit + '^1')
        require(actual.strip().decode() == parent, 'unapproved_ancestry')
        self.run(
            'push',
            '--no-verify',
            '--porcelain',
            '--force-with-lease=refs/heads/main:' + parent,
            '--',
            self.route.url,
            commit + ':refs/heads/main',
        )

    def cache_bytes(self):
        total = 0
        for root, _, files in os.walk(self.cache):
            for name in files:
                try:
                    total += os.stat(os.path.join(root, name)).st_size
                except FileNotFoundError:
                    continue  # A temporary pack may finish while this poll measures it.
        return total
