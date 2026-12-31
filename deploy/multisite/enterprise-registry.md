# Enterprise registry installation and recovery

The registry host stores the full enterprise policy in the protected main of `canonical.git`. Each project gets a separate bare repository. The public catalog has its own repository. A projection advances only when its own descriptor changes. Each feed has a distinct physical repository and a single authenticated writer. Enterprise maintainers review the full policy, while participating workspace services fetch only their project projections and feeds. Anonymous clients can fetch the separately cleared public catalog and public feeds.

## Install the host

Use a dedicated registry host account. Install the reviewed OPAL source and its project virtual environment under a root-owned prefix such as `/opt/mycelium`. Install the supported Git executable at `/usr/bin/git`. The host requires local storage with Unix permissions, atomic rename and advisory locks. Create an empty, private directory owned by the registry host account, for example `/var/lib/mycelium-registry` at mode 0700. Keep the policy input, Git directories, transaction journal and administrative shell accessible only to the host's authorized operators and gateway process. Keep this storage outside the HTTP document root.

The host uses the reviewed HTTPS authority in the policy. A TLS terminator must authenticate client credentials, map them to stable service or maintainer principals, and set the CGI variable `REMOTE_USER` from that verified identity. Allow an anonymous identity for public reads. The backend ignores user-supplied HTTP identity headers. Publish only the smart Git CGI route. Disable directory listing, static file service, shell access and other upload-pack or receive-pack endpoints for the repository storage. Give the gateway no arbitrary executable, repository path or environment parameters from the caller. Bound HTTP request size to 8 MiB and apply the site's concurrency and time limits.

Use this executable as the fixed CGI program. Configure the vhost to pass the original repository path, such as `/registry/research.git/info/refs`, as `PATH_INFO`. Set its executable and parent directories root-owned and unwritable by the host account.

```sh
#!/bin/sh
exec /opt/mycelium/venv/bin/python -I /opt/mycelium/scripts/mycelium_registry.py serve-git /var/lib/mycelium-registry
```

A certificate or service credential identifier belongs in the authenticated frontend's principal mapping. No private keys or bearer tokens belong in registry Git. Install a site credential helper under the transport account for outbound HTTPS Git. Limit it to the approved host and repository paths, including rejecting requests for unrelated services or protocols. Keep the host administrator's shell credentials separate from every feed writer. The protected canonical main is readable by the listed maintainer principals. Only the administrative installer can advance it. Project and public projections accept administrative writes through the same installer. Feed pushes must be to protected main, with exactly one parent equal to the previous main and no additional ref updates.

## Review and apply policy

The following is a complete example. The service identities are the exact authenticated principal names the host frontend supplies. A project's `subjects` explicitly enumerate eligible people at the named organization and workspace. A service can receive an authorized feed while its local user has no entitlement.

```json
{
  "registry_id": "enterprise",
  "host": "registry.example",
  "allowed_hosts": ["registry.example", "peer.example"],
  "maintainers": ["registry-maintainer"],
  "projects": {
    "research": [
      {"organization_id":"org-a","workspace_id":"lab-a","service_identity":"service-a","subjects":["methods-lead"],"endpoint":"https://peer.example/lab-a","protocol_versions":[1]},
      {"organization_id":"org-b","workspace_id":"lab-b","service_identity":"service-b","subjects":["sergei"],"endpoint":"https://peer.example/lab-b","protocol_versions":[1]}
    ]
  },
  "feeds": {
    "methods": {"feed_id":"methods","organization_id":"org-a","workspace_id":"lab-a","site":"site-a","workspace":"legacy-a","audience":"research","url":"https://registry.example/feeds/methods.git","writer_identity":"service-a"},
    "open-methods": {"feed_id":"open-methods","organization_id":"org-a","workspace_id":"lab-a","site":"site-a","workspace":"legacy-a","audience":"public","url":"https://registry.example/feeds/open-methods.git","writer_identity":"service-a"}
  }
}
```

Place the reviewed policy in a mode-0600 regular file owned by the operator or root. Run the following as the registry host account. Save the returned canonical and projection pins through the site's trusted enrollment channel.

```sh
/opt/mycelium/venv/bin/python -I /opt/mycelium/scripts/mycelium_registry.py apply /var/lib/mycelium-registry /private/policy.json --expect new --clear-public
```

A later apply requires the previously reviewed canonical commit in `--expect`. Changing a public feed descriptor requires `--clear-public`; this clears the catalog descriptor, including its publisher identity. Each scientific release still needs its own destination-specific approval. Widening or rejoining a previously provisioned project requires `--admit-history research`. This admits the project's entire reachable projection and feed histories, including historical memberships and released bytes. Where that admission is unsuitable, provision a fresh project and fresh feed IDs and publish only newly approved records there. Removing a project or feed disables its HTTP route. Retained repositories remain operator-only until explicitly readmitted.

Changing a bound service identity, peer endpoint or feed URL requires `--approve-rotation` against the reviewed canonical pin. Review the equivalent TLS/key mapping and disable the former identity at the frontend. The policy permanently binds a feed ID to its registry origin, legacy writer and audience, and retains previous service-to-origin and URL-to-feed assignments. A rotated URL addresses the same private repository. A scope change uses a new ID and physical repository.

To roll back a mistaken change, run `rollback /var/lib/mycelium-registry EARLIER_CANONICAL_COMMIT --expect CURRENT_CANONICAL_COMMIT`. Include any current rotation, public or history approvals the change entails. Rollback appends another canonical revision and advances affected projections. An interrupted administrative apply leaves a private pending transaction. While it is pending, the CGI hides all repositories. Retry the identical policy, previous expected pin and flags. Verify the returned main and projection pins and a fresh Git fetch.

## Bootstrap a receiving site

Install one private bootstrap per projection. A project member receives the exact initial commit of the correct projection through an independently authenticated channel. The public observer receives only the public bootstrap. The host URL, registry ID, projection ID and initial Git commit are fixed trust anchors. The subscriber checks live main and its full single-parent advance, the exact scoped schema, sequential projection versions and allowed HTTPS hosts before replacing any grants. An existing accepted pin survives restart. Its observation time never moves forward on an offline load or failed validation.

```json
{
  "registry_id":"enterprise","projection_id":"research",
  "url":"https://registry.example/registry/research.git",
  "initial_commit":"REPLACE_WITH_THE_40_HEX_PROJECTION_COMMIT",
  "allowed_hosts":["registry.example","peer.example"],
  "organization_id":"org-b","workspace_id":"lab-b","service_identity":"service-b",
  "subjects":{"local-sergei":{"organization_id":"org-b","subject_id":"sergei"}},
  "credential_helper":"/opt/mycelium/bin/git-credential-site"
}
```

Use a mode-0600 bootstrap owned by `mycelium-transport`, in its mode-0700 configuration directory. Create one private mode-0700 state directory for this projection beneath `/var/lib/mycelium-transport`. The `subjects` keys are authenticated local viewer IDs. A same-name subject from another organization receives no grant. Establish the site's viewer authentication before enabling restricted local access. Update and revoke the mapping when the site's identity provider disables or reassigns a person.

Install the separate Linux UID profile from the existing multisite deployment instructions. Install these additional unit files and enable the registry socket.

```sh
install -m 0644 deploy/multisite/mycelium-registry.socket /etc/systemd/system/
install -m 0644 deploy/multisite/mycelium-registry@.service /etc/systemd/system/
systemctl daemon-reload
systemctl enable --now mycelium-registry.socket
```

The socket activates a dedicated `mycelium-transport` process. It checks the connecting worker with Linux `SO_PEERCRED`, chooses a preinstalled binding, and performs the Git operation under its own UID. Both the registry and legacy transport units hide the worker and trial stores. The worker sees the resulting feed identities, approved viewer grants, initial feed pins and verified observation time. The transport retains the private full projection, endpoints and repository URLs. The worker validates its root-owned socket and local workspace mapping and then applies grants in its own Knowledge Store workspace. The isolated trial UID has neither socket nor credential access. No service requires a shared writable directory between transport and investigator.

Install the following binding in `/etc/mycelium/transport/federation.json`, owned by `mycelium-transport` with mode 0600. Configure the service account and systemd filesystem restrictions so only the site administrator can change the bootstrap policy or credential helper. The transport unit's system paths are read-only.

```json
{"bindings":[{"workspace_id":"local-lab","registry_id":"enterprise","projection_id":"research","bootstrap":"/etc/mycelium/transport/research.json","state_dir":"/var/lib/mycelium-transport/research"}]}
```

Install the matching local destination in `/etc/mycelium/federation-workspaces.json`, owned by root with mode 0640 and group `mycelium-worker`. Protect its parent directory from group or public writes. Bind each worker workspace and projection explicitly.

```json
{"bindings":[{"workspace_id":"local-lab","registry_id":"enterprise","projection_id":"research","workspace_root":"/var/lib/mycelium-worker/store/local-lab"}]}
```

Run an initial sync as the worker. Schedule periodic sync comfortably inside the five-minute protected-read lease, for example once per minute. An unexpired verified lease covers local protected reads only. A protected dispatch requires an authenticated named task viewer and a new check at dispatch. A new publication verifies the active writer. User routing, endpoint credential validation and exact scientific clearance remain separate checks at their respective call sites.

```sh
sudo -u mycelium-worker /opt/mycelium/venv/bin/python -I /opt/mycelium/scripts/mycelium_registry.py sync-worker /var/lib/mycelium-worker/store/local-lab local-lab enterprise research
```

For an immediate revocation notification, run `transport-revoke BOOTSTRAP STATE_DIR` under the transport identity and immediately run `sync-worker` under the worker identity for every affected binding. The durable local revocation blocks subsequent refresh, restart and action attempts. The receiving worker replaces that projection's grants with an empty set. A disconnected protected reader expires within five minutes of its actual last verification. To restore, independently review current project membership and historical admission, run `transport-restore BOOTSTRAP STATE_DIR` under transport, then sync the worker. Use `status BOOTSTRAP STATE_DIR` as an operator for the last accepted pin and its original observation time. Retain independently delivered historical copies according to the site's policy.

For the isolated MCP callback service, install its independent service and reviewer key enrollments. [Private peer questions](enterprise-peers.md)

## Migrate a verified directory checkpoint

Quiesce the old transport and workspace, recover any incomplete Knowledge Store append and produce and verify the complete #233 checkpoint. Keep the private checkpoint and original repositories available for rollback. Inventory each archive and its uncertain outgoing attempts; a fresh registry does not establish their remote disposition.

1. Review the entire retained Git history for the intended single readership, including blobs, filenames, commit metadata and every previously reachable ref. Have the responsible owner record the approved main tip. For each feed run `stage-legacy-feed HOST_ROOT FEED_ID LOCAL_BARE_REPO APPROVED_TIP` before first enrollment. It copies only the exact approved main, validates the original sequence of regular feed trees and retains the original commits. Software ancestry verification does not establish human approval of the content.
2. Apply a protected project policy that matches every reviewed registry, feed, physical URL, organization, workspace and legacy writer binding in the checkpoint. Keep the original physical URL available at the new host or use its reviewed unchanged logical URL at cutover. Activate an address rotation only after preserving and testing those bindings.
3. Restore the checkpoint's workspace to a fresh, paused, private staging directory. Run `migrate BOOTSTRAP STAGING_TRANSPORT_STATE RESTORED_WORKSPACE CHECKPOINT` under a dedicated migration administrator with a scoped read credential. This offline staging identity may inspect both copies. The operation rejects a modified workspace, stale projection, missing binding, wrong origin or loss of any reviewed Git witness. It preserves the old IDs and scientific bytes, installs aliases, and writes `legacy-migration.json` with the exact original registry directory pin, feed witnesses, receiver cursors, pending actions, network and checkpoint digest.
4. Restore the migrated workspace under its worker UID and the private state, bootstrap and migration receipt under the transport UID. Keep the original archive separate. Install the workspace's `.federation-installed` marker and access database with the workspace. Verify a fresh cross-UID sync before admitting ordinary requests. Check the original `ctx:` UUIDs, membership denial, cursor positions, open actions and retained old main commits independently. Rollback before live traffic can restore the verified original workspace and transport backups together. After new traffic, reconcile resulting publications, receipts and new local records before any recovery cutover.

The migration administrator needs only staging copies. A running workspace worker must never receive transport credentials. The CLI's combined single-identity `refresh`, `revoke`, `restore` and `migrate` commands support isolated rehearsal and recovery. Use the authenticated socket for ordinary deployment.

## Deployment evidence

Run the ordinary server under the restricted multisite worker profile. Set
`MYCELIUM_MULTISITE` service-wide when selecting the scoped Python runner, including
workspaces which share the account with a restricted workspace. Provision the
separate transport and trial UIDs and their filesystem restrictions first.
Retain raw session files and authority receipts under the service account. A
scientist uses an authenticated member view, which rechecks the current grant
when a previously delivered result or dialogue is opened. The loopback browser
tests exercise the application decision. An institutional identity provider
and a running isolated worker must be verified on each intended host.

The component gate runs real bare Git, an anonymous HTTP upload-pack response, authenticated receive-pack requests, rejected writes, separate reachable histories, rollback, local leases, rewrites, recovery and immutable legacy aliases. For field acceptance, each independently administered host must demonstrate its actual TLS service identities, key rotation, revocation notification, Git principals, protected main, UID boundaries and restricted user authentication. Obtain an anonymous public clone, a successful authorized project clone and approved writer push, a denied project clone for the public observer and removed principal, and a denied push under another member credential. Record remote pins and denial outcomes alongside the declared readership. The local tests exercise Git's backend against controlled authenticated CGI identities. Deployment certification requires observing the external authentication and systemd identities on the intended hosts.

## Follow project and public releases

After installing the two socket bindings for **each** allowed projection, enable the receiver in the local workspace's project configuration. Use the actual local site hub ID. Configure a worker poll interval that gives each subscribed feed an appropriate recovery interval. Keep the per-projection authority synchronization scheduled inside the five-minute read lease.

```yaml
enterprise_federation:
  enabled: true
  registry_id: enterprise
  projections: [research, public]
```

Under the configured worker account and the server's workspace environment, list the authorized choices, subscribe and inspect progress. The optional viewer limits an operator action to that subject's current grants. Limit shell access to authorized operators.

```sh
python scripts/mycelium_subscriptions.py --workspace local-lab --viewer local-sergei list
python scripts/mycelium_subscriptions.py --workspace local-lab subscribe research
python scripts/mycelium_subscriptions.py --workspace local-lab subscribe public --feed open-methods
python scripts/mycelium_subscriptions.py --workspace local-lab status
python scripts/mycelium_subscriptions.py --workspace local-lab unsubscribe public --feed open-methods
```

A project automatically includes its newly authorized foreign feeds. A public subscription follows exactly the selected feed. The worker discovers on-disk workspaces at startup. On each regular tick it checks one configured projection and processes up to six events across four successive commits on one subscribed feed. Both rotations persist before the network operation. A failed feed keeps its position, fault and last successful timestamp. An idle receiver catches up on its next scheduled pass even if a notification is lost. Enabling the enterprise receiver supersedes the flat directory receiver in that workspace.

The status output shows the applied Git commit and event sequence, last observed head, event lag, registry and feed faults, and time of the last successful read. Each site currently supports 32 configured projections and 64 explicit subscriptions per workspace. Feed manifests retain the relay's 8,192-event and 4 MiB limits. Provision a newly reviewed feed and keep the earlier feed and its receipts when those limits are approached. Back up the workspace's private `federation/` directory and installation marker with the Knowledge Store. Preserve the transport's accepted roots, private Git caches and verified migration receipt.

Previously imported editions keep the same local ID across overlapping routes. Authorized withdrawal on one feed suppresses access through that feed even after restart or repeated delivery. An origin supersession marks the predecessor stale, while its privileged receipt retains the exact replacement reference. Unsubscribe stops ingestion. Registry refresh still updates entitlements to retained records. A shared worker may dispatch a task with public peer inputs only when it verifies a currently readable feed at the exact locally applied head for each prerequisite. Named, protected peer work requires a separately authorized execution path.

After a legacy cutover the receiver revalidates the staged history from its reviewed root, including the pinned positions in the migration receipt. It can now import authorized editions that the old file matcher skipped. It reuses the verified alias for each already received local UUID. The original cursor, selected delivery receipts, citations and pending outgoing attempts remain available for reconciliation.
