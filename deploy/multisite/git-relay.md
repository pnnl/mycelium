# Site Git relay

Install the transport identity, Unix socket and private directories described
in the Linux service profile. Each transport instance owns one network
audience, publisher site/workspace and directory binding. The local worker
has access to the framed operations described below. Provision a reviewed
directory and one repository per member, each with protected main. Start the
directory with `members.txt` and each feed with an empty `released.jsonl`.
Keep the prior directories and caches inaccessible to researchers.

Install the configuration with
`install -o mycelium-transport -g mycelium-transport -m 0600 relay.json /etc/mycelium/transport/relay.json`.
The service reads this regular file as its own UID. Keep the transport
directory at mode 0700 as provisioned by the Linux service profile. The required configuration properties are
`network`, `site`, `workspace`, `directory_url`, `own_feed_url` and the
list `allowed_hosts`. URLs use the canonical form
`https://host/group/repository.git`. Optional `credential_helper` names an
installed absolute Git credential helper executable available to the transport
identity. Give that site's HTTPS credential read access to its approved
audience and write access only to its own feed. The local filesystem route
mapping is available exclusively to the in-process deterministic fixture.

A prepared joiner supplies independently observed commits in the optional
`checkpoints` object. Set `directory` to its observed commit. For each
site ID supply an object with `workspace`, canonical feed `url`, and
`commit` for that reviewed route. An existing site-to-commit string is
bound once to its reviewed directory membership and kept across restarts.
When upgrading a cache that already switched routes while its former feed
had no site headers, give the old witness its explicit workspace and URL.
For a new route, provide a new explicitly scoped checkpoint to verify its
prior history. A first fetch
without a prior witness cannot detect pre-join history replacement. Optional
`close_decisions` maps approved origin sites to arrays of `authors` and
`audiences` authorized for decision reception. The local decision reader
continues to enforce applicability and authority for scientific guidance.

## Worker operations

Call `TransportClient.request(operation, payload)` from the authenticated
worker. The socket carries one length-prefixed request and response. An
unavailable reply or `status=unconfirmed` can follow a successful write.
Keep the stable local publication ID and reconcile its remote commit before
retrying. The service never returns a free-form Git error or accepts a
worker-supplied URL, path, refspec or shell command.

| Operation | Request | Result |
| --- | --- | --- |
| directory | Empty object | Accepted directory commit and site/workspace/URL bindings. A catching-up directory returns an empty member list and `more=true`. |
| scan | `site`; optional integer `after` (exclusive), `limit` (1–24), `ack` | Latest validated pin, ordered headers or rejected-row digests, dispositions and a page cursor indicated by `more`. |
| body | `site, commit, seq, digest, selection` | Selected validated exact `body_b64`, event, pin and all match reasons, or `skipped`, `pending` or `rejected`. |
| publish | `action, publication_id` and operation arguments below | Private preparation, hold, uncertainty, or confirmed remote commit. |
| status | Either `site` or `publication_id` | Feed anchors, counters and dispositions, or the durable action's state, commit and first sequence. |

Each acknowledged item contains `commit, seq, digest, status`. Set status to
`applied` only after the import transaction and deduplicated scientific side
effects have committed. Record `pending` for missing prerequisites, `skipped`
for valid unmatched headers and `rejected` for invalid material. A missing
body at an old pin remains missing at that pin. Rescan the same sequence to
receive a fresh validated pin and retry. On a changed local fingerprint or
new held reference, rescan from earlier sequences and reconsider skipped
headers. Receipts preserve per-pin history. Terminal replays are idempotent.
A page's applied acknowledgement must use the exact receipt at which the
service returned its selected body. Replacement selection uses supersession
notices present at that pin.
A feed history fault suspends further disclosure for the affected feed; restore
its accepted history before resuming. The scanner refreshes directory
membership at each feed operation. A direct in-place rebind is refused.
Remove the old reviewed line, then add the reviewed new binding.

The trusted worker computes `selection` from the local workspace. It accepts
`file_hashes`, exact `held` and `released` addresses, and `replacements` for
held prior pages with an actual pinned supersession notice. A selected body
must be a bounded regular blob at the matching accepted commit, sequence and
digest. Its canonical bytes, digest and relevance fields must match the
validated header. The worker must derive selection facts from its own store
and local files. Trial code and remote content cannot supply these facts.

## Publication

1. Persist the stable local action and its current disclosure policy. Prepare
   with `{action:"prepare", publication_id, event, body_b64?}`. Supply the
   complete version-one event without `seq` and exact canonical bytes for
   each page. For a replacement use ordered `items:[{event,body_b64},{event}]`
   under one publication ID. The first item is the replacement page and the
   second its supersession. A batch contains at most eight entries.
2. The response provides `ticket, approval_sha256, commit, parent, seq,
   events_b64, body_sha256s` and the network/site/workspace. Evaluate every
   decoded canonical announcement, digest and its linked exact body against
   the active destination policy. Commit author and committer are
   `Relay <relay@example.invalid>`, timestamp 2000-01-01 UTC, message
   `Publish release`. The proposed commit's sole parent is the freshly
   accepted remote tip. Each batch is one commit.
3. Under the local release-policy writer lock recheck current approval, then
   submit `{action:"push", publication_id, ticket, approval_sha256}`. Never
   replay an earlier approval on a new attempt. A ticket expires after 60
   seconds and is consumed before pushing. For a hold, send
   `{action:"cancel",publication_id}`. Cancellation retires the local ticket
   during a directory or feed outage. An action with a previous push attempt
   remains uncertain until a retry can check its remote ancestry. Local changes, an expired approval
   or a changed tip require a new prepare and policy evaluation. A lost
   acknowledgement is resolved by ancestry of the locally recorded attempt.
   A reconstructed proposal can receive a different sequence. Each new
   commit starts at the confirmed remote tip, excluding every unpublished
   ancestor.

The transport bounds directory data to 32 KiB and 64 sites, an event to
32 KiB, a body to 128 KiB, a manifest to 4 MiB and 8,192 events, and a tree
listing to 2 MiB. A call advances up to eight protected first-parent commits
and accepts a revision range of up to 512 commits. A catching-up feed must
be polled again. Each operation has a 22-second Git budget, one subprocess
has at most 12 seconds, and a busy feed returns a bounded retry disposition.
The cache budget is 128 MiB per binding and 256 cache directories per site.
Provision a filesystem quota on the private transport state volume for
physical capacity enforcement. On deployment Linux, the subprocess file limit bounds each
Git-created file. Transport status reports fetched and accepted commits,
scanned sequence, compressed Git pack payload bytes, private cache bytes,
cache growth, poll count, last poll duration and separate disposition counts.
The pack payload count excludes protocol and TLS framing.

Operational acceptance requires deployment Linux identity and marker probes,
approved remote credentials and routes, protected-branch permissions and
each publisher's admission authority. Local bare repositories exercise
actual Git history, selection and recovery under equivalent wire bytes.

### Receiving a close project's decisions

Configure both receiving components. The transport's `close_decisions` authorizes it to select a decision body even when its file and relationship references have no local match. In the workspace project configuration, `relay_import.close_projects` designates which selected editions may guide a local recipient. For example, site `lab-a` can authorize the shared audience `instrument-team` for just the local member `reader`.

Transport configuration:

    {"close_decisions":{"lab-a":{"authors":["lead"],"audiences":["instrument-team"]}}}

Workspace configuration within the enabled `relay_import` section:

    close_projects:
      lab-a:
        workspace: measurements
        authors: [lead]
        audiences: [instrument-team]
        accepted_reviews: [approved]
        recipients:
          instrument-team: [reader]

The configured network, local site and workspace must match the running receiver. The local member can receive the complete ruling, including its conditions and exceptions. Other local members and team-wide prompts require their own audience grant.

The [enterprise federation design](../../docs/specifications/enterprise-federation/README.md) describes the enterprise successor to flat directory discovery, project and public subscriptions, and questions addressed to a publishing workspace. The installation and operations above describe the current relay.
