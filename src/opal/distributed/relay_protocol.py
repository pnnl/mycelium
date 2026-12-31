"""Validate the bounded version-one Git relay directory, announcements and immutable bodies.

A reviewed site/workspace pair owns each feed. Validate the canonical wire bytes
and every typed reference before allowing a worker to see a page. Feed history
and local selection are handled by the Git adapter and the importing workspace.
"""

import hashlib
import json
import re
from datetime import datetime
from urllib.parse import urlsplit


MAX_DIRECTORY = 32 * 1024
MAX_MEMBERS = 64
MAX_EVENT = 32 * 1024
MAX_BODY = 128 * 1024
MAX_FEED = 4 * 1024 * 1024
MAX_EVENTS = 8192
ID = re.compile(r'[A-Za-z0-9][A-Za-z0-9_-]{0,127}', re.ASCII)
SHA256 = re.compile(r'[0-9a-f]{64}', re.ASCII)
ADDRESS = {'site', 'workspace', 'page', 'version'}
RELEVANCE = {'file_hashes', 'deps', 'links'}
TYPES = {'finding', 'interpretation', 'hypothesis', 'question', 'decision', 'objective', 'communication_strategy'}
REVIEW = {'unreviewed', 'pending', 'approved'}
EVENT = {'protocol', 'network', 'seq', 'kind', *ADDRESS}


class InvalidFeed(ValueError):
    """A bounded reason code for invalid remote content."""


def require(ok, reason):
    if not ok:
        raise InvalidFeed(reason)


def canonical(value):
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False
    ).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def _object(fields):
    result = {}
    for key, value in fields:
        require(key not in result, 'duplicate_field')
        result[key] = value
    return result


def _unsupported(unused):
    raise InvalidFeed('unsupported_number')


def parse(raw, bound):
    try:
        require(type(raw) is bytes and 0 < len(raw) <= bound, 'blob_size')
        value = json.loads(
            raw.decode('utf-8'),
            object_pairs_hook=_object,
            parse_float=_unsupported,
            parse_constant=_unsupported,
        )
        require(type(value) is dict and canonical(value) == raw, 'noncanonical_blob')
        return value
    except (ValueError, UnicodeError, RecursionError) as error:
        if isinstance(error, InvalidFeed):
            raise
        raise InvalidFeed('invalid_json') from None


def _id(value):
    return type(value) is str and ID.fullmatch(value) is not None


def _sha(value):
    return type(value) is str and SHA256.fullmatch(value) is not None


def _text(value):
    return type(value) is str and bool(value.strip()) and len(value) <= 16384


def _list(value, check, size=128):
    return isinstance(value, list) and len(value) <= size and all(check(x) for x in value)


def _address(ref):
    return (
        type(ref) is dict
        and set(ref) == ADDRESS
        and _sha(ref['version'])
        and all(_id(ref[k]) for k in ('site', 'workspace', 'page'))
        and ref['site'] != 'local'
    )


def _link(item):
    return (
        type(item) is dict
        and set(item) == {'relation', 'target'}
        and item['relation'] in ('challenges', 'refines')
        and _address(item['target'])
    )


def _relevance(record):
    require(
        _list(record['file_hashes'], _sha)
        and _list(record['deps'], _address)
        and _list(record['links'], _link),
        'invalid_relevance',
    )


def _check_method(method):
    require(
        type(method) is dict and set(method) == {'purpose', 'procedure', 'inputs', 'limits', 'parameters'},
        'invalid_method',
    )
    require(
        _text(method['purpose'])
        and all(_list(method[k], _text, 64) for k in ('inputs', 'procedure', 'limits')),
        'invalid_method',
    )
    params = method['parameters']
    require(
        type(params) is dict
        and len(params) <= 64
        and all(_text(k) and (type(v) is int or _text(v)) for k, v in params.items()),
        'invalid_parameters',
    )


def _check_result(result):
    require(
        type(result) is dict
        and set(result) == {'outcome', 'quantity', 'value', 'reference_value', 'unit', 'reason'},
        'invalid_result',
    )
    outcome = result['outcome']
    require(
        outcome in ('reproduced', 'not_reproduced', 'not_applicable')
        and _text(result['quantity'])
        and _text(result['unit']),
        'invalid_result',
    )
    value, reference = result['value'], result['reference_value']
    if outcome == 'not_applicable':
        require(value is None and reference is None and _text(result['reason']), 'invalid_result')
    else:
        require(
            type(value) is int
            and type(reference) is int
            and result['reason'] is None
            and (value == reference) == (outcome == 'reproduced'),
            'invalid_result',
        )


def _scientific_direction(record):
    kind = record['type']
    direction = record[kind]
    fields = {'owner', 'applicability'}
    if kind == 'communication_strategy':
        fields.update({'action', 'recipient_role', 'expires_at'})
    require(type(direction) is dict and set(direction) == fields, 'invalid_scientific_direction')
    require(_text(direction['owner']) and _text(direction['applicability']), 'invalid_scientific_direction')
    if kind == 'communication_strategy':
        require(direction['action'] == 'route_method_question' and _id(direction['recipient_role']),
                'invalid_strategy_action')
        expiry = direction['expires_at']
        require(isinstance(expiry, str) and re.fullmatch(r'[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z', expiry),
                'invalid_strategy_expiry')
        try:
            datetime.strptime(expiry, '%Y-%m-%dT%H:%M:%SZ')
        except ValueError:
            raise InvalidFeed('invalid_strategy_expiry') from None


def body(raw, announcement):
    """Return a validated page at the exact address and relevance metadata of its announcement."""
    record = parse(raw, MAX_BODY)
    require(announcement['kind'] == 'page' and digest(raw) == announcement['version'], 'body_digest')
    kind = record.get('type')
    require(isinstance(kind, str) and kind in TYPES, 'invalid_page')
    typed = kind in ('objective', 'communication_strategy')
    require(
        set(record)
        == {
            'type',
            'author',
            'text',
            'condition',
            'limitations',
            'method',
            'result',
            'decision',
            *RELEVANCE,
        } | ({kind} if typed else set()),
        'body_fields',
    )
    require(
        record['type'] in tuple(TYPES) and _text(record['text']) and _text(record['author']), 'invalid_page'
    )
    require(all(type(record[k]) is str for k in ('condition', 'limitations')), 'invalid_page')
    _relevance(record)
    if typed:
        require(record['method'] is None and record['result'] is None, 'invalid_scientific_direction')
        _scientific_direction(record)
    require(all(record[k] == announcement[k] for k in RELEVANCE), 'header_mismatch')
    if record['method'] is not None:
        _check_method(record['method'])
    if record['result'] is not None:
        _check_result(record['result'])
    decision = record['decision']
    require((decision is not None) == (record['type'] == 'decision'), 'invalid_decision')
    if decision is not None:
        require(
            type(decision) is dict
            and set(decision) == {'state', 'audience', 'rationale'}
            and decision['state'] in ('active', 'resolved', 'reversed')
            and _text(decision['rationale'])
            and _list(decision['audience'], _id)
            and decision['audience'],
            'invalid_decision',
        )
    return record


def announcement(raw, *, network, site, workspace, sequence):
    """Return the validated announcement at this exact feed position."""
    record = parse(raw, MAX_EVENT)
    require(EVENT.issubset(record), 'missing_header')
    require(
        type(record['protocol']) is int
        and record['protocol'] == 1
        and type(record['seq']) is int
        and sequence >= 1
        and record['seq'] == sequence,
        'invalid_position',
    )
    require(
        _id(network)
        and record['network'] == network
        and record['site'] == site
        and record['workspace'] == workspace
        and _address({k: record[k] for k in ADDRESS}),
        'wrong_binding',
    )
    kind = record['kind']
    if kind == 'page':
        require(
            set(record) == EVENT | RELEVANCE | {'review'} and record['review'] in tuple(REVIEW),
            'invalid_page',
        )
        _relevance(record)
    elif kind == 'superseded':
        ref = record.get('replacement')
        require(
            set(record) == EVENT | {'replacement'}
            and _address(ref)
            and ref['site'] == site
            and ref['workspace'] == workspace
            and ref != {k: record[k] for k in ADDRESS},
            'invalid_replacement',
        )
    elif kind == 'qualified':
        require(
            set(record) == EVENT | {'review', 'reason'}
            and record['review'] in tuple(REVIEW)
            and record['reason'] in ('review_updated', 'basis_changed'),
            'invalid_qualification',
        )
    elif kind == 'withdrawn':
        require(
            set(record) == EVENT | {'reason'} and record['reason'] in ('revoked', 'withdrawn'),
            'invalid_withdrawal',
        )
    else:
        raise InvalidFeed('unknown_event')
    return record


def directory(raw, allowed_hosts):
    """Read unique site bindings from the reviewed members.txt bytes on an approved HTTPS host."""
    require(
        type(raw) is bytes and len(raw) <= MAX_DIRECTORY and (not raw or raw.endswith(b'\n')),
        'directory_size',
    )
    try:
        lines = raw.decode('ascii').split('\n')[:-1]
    except UnicodeError:
        raise InvalidFeed('directory_encoding') from None
    require(len(lines) <= MAX_MEMBERS, 'too_many_sites')
    members = {}
    urls = set()
    for line in lines:
        fields = line.split(' ')
        require(len(fields) == 3, 'invalid_member')
        site, workspace, url = fields
        require(_id(site) and site != 'local' and _id(workspace) and site not in members, 'invalid_member')
        try:
            parts = urlsplit(url)
        except ValueError:
            raise InvalidFeed('invalid_url') from None
        require(
            parts.scheme == 'https'
            and parts.netloc in allowed_hosts
            and parts.hostname == parts.netloc
            and re.fullmatch(r'/[A-Za-z0-9_-]+(?:/[A-Za-z0-9_-]+)*\.git', parts.path) is not None
            and url == 'https://' + parts.netloc + parts.path
            and url not in urls,
            'invalid_url',
        )
        members[site] = (workspace, url)
        urls.add(url)
    return members
