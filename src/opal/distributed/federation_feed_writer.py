"""Prepare, confirm and recover a publication to one registry-authorized Git feed.

The transport supplies the verified descriptor and its own bare Git cache. The
existing publication journal retains each attempted commit and resolves a lost
acknowledgement from the remote main history. The caller serializes operations
under the feed lock and refreshes writer authority before every request.
"""
from contextlib import closing
from pathlib import Path
import sqlite3

from opal.distributed.git_relay_service import FeedHistory, SCHEMA
from opal.distributed.relay_protocol import canonical, digest, require
from opal.distributed.relay_publication import publish


def publish_bound_feed(publisher_state_dir, git, feed, wire_network, publication):
    """Run one publication phase for the exact independently pinned writer and readership."""
    state = Path(publisher_state_dir)
    require(isinstance(publication, dict), 'invalid_publication')
    binding = digest(canonical([wire_network, feed['feed_id'], feed['audience'],
                                feed['organization_id'], feed['workspace_id'], feed['writer_identity'],
                                feed['site'], feed['workspace'], feed['url'], feed['initial_commit']]))
    checkpoint = {key: feed[key] for key in ('url', 'workspace')}
    checkpoint['commit'] = feed['initial_commit']
    history = FeedHistory(wire_network, {feed['site']: checkpoint}, required_pins=feed.get('required_pins', ()))
    with closing(sqlite3.connect(state / 'publications.sqlite', timeout=2)) as db:
        db.row_factory = sqlite3.Row
        db.execute('PRAGMA journal_mode=WAL')
        db.executescript(SCHEMA)
        return publish(history, db, binding, feed, git, publication)
