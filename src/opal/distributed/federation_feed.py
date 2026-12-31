"""Read an authenticated publisher's protected Git main in bounded, replayable windows.

The registry chooses the repository, writer, readership and initial commit. Each advance
checks the previous manifest and immutable bodies, the single-parent chain and every new
announcement. Only canonical bytes at a validated commit leave the transport service.
Call read_window with the receiving workspace's last durable commit and sequence.
"""

import base64

from opal.distributed.relay_git import OID
from opal.distributed.relay_protocol import MAX_BODY, MAX_EVENTS, MAX_FEED, announcement, body, digest, require


def _page_path(event):
    return f"pages/{event['page']}@{event['version']}.json"


def _event(raw, feed, network, seq):
    return announcement(raw, network=network, site=feed['site'], workspace=feed['workspace'], sequence=seq)


def _revision(git, feed, network, previous, commit, prior_count):
    _, ancestry = git.run('rev-list', '--parents', '-n', '1', commit)
    require(ancestry.decode().split() == ([commit, previous] if previous else [commit]), 'unreviewed_ancestry')
    tree, manifest = git.validate_history(previous, commit)
    lines = manifest.split(b'\n')[:-1]
    require(prior_count <= len(lines) <= MAX_EVENTS, 'event_limit')
    prior_tree = git.tree(previous) if previous else {}
    added_pages = set(tree) - set(prior_tree) - {'released.jsonl'}
    for seq in range(prior_count + 1, len(lines) + 1):
        event = _event(lines[seq - 1], feed, network, seq)
        if event['kind'] == 'page':
            path = _page_path(event)
            require(path in tree, 'body_unavailable')
            added_pages.discard(path)
    require(not added_pages, 'unannounced_body')
    return tree, lines


def _next_commits(git, previous, head):
    if previous == head:
        return []
    # Git limits the newest results before reversing. Skip the newer commits to return the oldest missing four.
    span = previous + '..' + head
    _, count = git.run('rev-list', '--first-parent', '--count', span, maximum=32)
    length = int(count)
    require(length > 0, 'rewritten_history')
    _, raw = git.run('rev-list', '--first-parent', '--max-count=4', '--skip=' + str(max(0, length - 4)),
                     '--reverse', span, maximum=41 * 4)
    commits = raw.decode('ascii').splitlines()
    require(len(commits) == min(4, length), 'incomplete_git_walk')
    return commits


def _rows(git, feed, network, commit, tree, lines, after, limit):
    rows = []
    for seq in range(after + 1, min(after + limit, len(lines)) + 1):
        raw = lines[seq - 1]
        event = _event(raw, feed, network, seq)
        row = dict(commit=commit, seq=seq, digest=digest(raw), event=event)
        if event['kind'] == 'page':
            data = git.path(tree, _page_path(event), MAX_BODY)
            body(data, event)
            row['body_b64'] = base64.b64encode(data).decode('ascii')
        rows.append(row)
    return rows


def read_window(git, descriptor, registry_id, previous_commit, after, *, limit=8):
    """Fetch at most six pinned bodies. A zero limit compares the exact frontier for dispatch."""
    require(type(after) is int and 0 <= after <= MAX_EVENTS and type(limit) is int and 0 <= limit <= 24
            and (previous_commit is None or OID.fullmatch(previous_commit)), 'invalid_feed_cursor')
    network = descriptor.get('wire_network', registry_id)
    head = git.tip()
    initial = descriptor['initial_commit']
    prior = previous_commit or initial
    require(git.descendant(initial, prior) and git.descendant(prior, head), 'rewritten_history')
    require(previous_commit is not None or after == 0, 'invalid_feed_cursor')
    require(all(git.descendant(pin, head) for pin in descriptor.get('required_pins', ())), 'lost_legacy_pin')
    head_tree = git.tree(head)
    total = git.path(head_tree, 'released.jsonl', MAX_FEED).count(b'\n')
    require(after <= total <= MAX_EVENTS, 'event_limit')
    result = dict(head=head, total=total, commit=previous_commit, after=after, events=[],
                  current=previous_commit == head and after == total, network=network,
                  feed_id=descriptor['feed_id'], organization_id=descriptor['organization_id'],
                  workspace_id=descriptor['workspace_id'], site=descriptor['site'], workspace=descriptor['workspace'])
    if limit == 0 or result['current']:
        return result

    if previous_commit:
        tree = git.tree(previous_commit)
        lines = git.path(tree, 'released.jsonl', MAX_FEED).split(b'\n')[:-1]
        require(after <= len(lines), 'invalid_feed_cursor')
        commits = _next_commits(git, previous_commit, head) if after == len(lines) else []
    else:
        tree, lines = _revision(git, descriptor, network, None, initial, 0)
        commits = _next_commits(git, initial, head) if not lines else []

    # Small commits share a response. Reserving six maximum-size pages bounds the IPC frame.
    for commit in commits:
        tree, lines = _revision(git, descriptor, network, prior, commit, len(lines))
        rows = _rows(git, descriptor, network, commit, tree, lines, result['after'], min(limit, 6) - len(result['events']))
        result['events'].extend(rows)
        result['after'] += len(rows)
        prior = commit
        if result['after'] < len(lines) or len(result['events']) >= min(limit, 6):
            break
    if not commits:
        result['events'] = _rows(git, descriptor, network, prior, tree, lines, after, min(limit, 6))
        result['after'] += len(result['events'])
    result.update(commit=prior, current=prior == head and result['after'] == total)
    return result
