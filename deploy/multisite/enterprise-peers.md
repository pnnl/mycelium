# Private peer questions

The requester runs its ordinary authenticated member workflow. The origin exposes only `ask_about_record` and `get_question_status` on a dedicated Streamable HTTP MCP route. The source can decline, queue or return a separately cleared answer. Each message is signed with a service-specific Ed25519 key and encrypted for its recipient using compact JWE with RSA-OAEP-256 and A256GCM. HTTPS still authenticates the registered host. Independent application key enrollment also protects the scientific payload when services share one gateway. The external route never exposes a local workspace selector or the ordinary research tools.

## Enroll a service

Complete the protected registry, worker identity and investigator isolation installation first. The same independently pinned project projection must describe both workspace services, the source feed, its original publisher, protocol version 1, its exact HTTPS endpoint and the qualified subject acting at the caller. The caller needs its authenticated local viewer mapping. A public subscription alone supplies no callback authority. [Enterprise registry deployment](enterprise-registry.md)

Create a distinct Ed25519 service signing key and a distinct 2048–4096 bit RSA encryption key per service. Exchange their public keys using a site-approved authenticated enrollment channel. Verify the peer's registry, organization, workspace, service identity and key fingerprints with its operator. Keep the reviewer's independent signing private key outside both services. The transport verifies the reviewer's signature again before it sends question or answer bytes.

Install `/etc/mycelium/transport/peer-LOCAL_WORKSPACE.json` at mode 0600 under the existing private transport directory. Use its independently authenticated local workspace ID in the filename. The file must be owned by root or `mycelium-transport` and readable by that transport. Only the transport service needs access to these private service keys. A worker, member, model, reviewer or confined trial receives no private transport keys. Restrict replacement to site administration. Back up the file through the site's credential-management procedure.

The following shows the required structure at the requesting workspace. `signing` in the outer object is the base64-encoded 32-byte raw Ed25519 private seed. Peer and reviewer signing values are base64-encoded 32-byte raw public keys. The outer `encryption` is an unencrypted RSA PKCS #8 PEM string protected by the site's file access controls. Each public encryption value is an RSA SubjectPublicKeyInfo PEM string. Encode PEM newlines as normal JSON string escapes.

```json
{
  "signing": "LOCAL_PRIVATE_ED25519_SEED_BASE64",
  "encryption": "LOCAL_PRIVATE_RSA_PEM",
  "registries": {
    "enterprise": {
      "service-b": {"signing":"LOCAL_PUBLIC_ED25519_BASE64","encryption":"LOCAL_PUBLIC_RSA_PEM"},
      "service-a": {"signing":"SOURCE_PUBLIC_ED25519_BASE64","encryption":"SOURCE_PUBLIC_RSA_PEM"}
    }
  },
  "reviewers": {
    "enterprise": {
      "research": {
        "ask": {"local-sergei":"QUESTION_REVIEWER_PUBLIC_ED25519_BASE64"},
        "answer": {}
      }
    }
  }
}
```

Install the corresponding file at the source, with the source service's own private keys and both public enrollments. In its `answer` map, enroll the source reviewer's local ID and public key. Add an `ask` reviewer there only when the source also needs to initiate questions. Local project settings, current grants, reviewers and decisions must independently authorize the same operation. The endpoint binds service identity and organization-qualified human delegation to a project, feed, exact edition, operation and request payload. Each reply signs the hash of that entire fresh request, including its nonce. Local input manifests, source records, approval files and endpoint suggestions in scientific text remain at their originating site.

## Run the dedicated MCP listener

Install the peer socket and service templates into `/etc/systemd/system`. Incorporate the supplied sysusers group `mycelium-peer-frontend` and grant group membership only to the site's HTTPS frontend account. Install the same reviewed Python source, MCP dependencies, worker workspace configuration and storage paths as the main server. The source's registry socket must be running. The peer service listens on a root-created Unix socket, executes as `mycelium-worker` and may access Unix sockets only. Its systemd profile hides the credential directory and the transport store. Match the worker's protected distro and data path settings in the per-workspace environment file. Adapt `ReadWritePaths` to the actual worker store and schema directories when they differ from the example.

For a workspace named `local-lab`, install a root-controlled `/etc/mycelium/peer-local-lab.env` with the exact currently registered HTTPS endpoint. A matching entry looks like this.

```sh
MYCELIUM_PEER_ENDPOINT=https://peer.example/lab-a
```

Enable its socket with these commands.

```sh
systemctl daemon-reload
systemctl enable --now mycelium-peer@local-lab.socket
```

Terminate site-approved HTTPS for this exact host and path and forward it, preserving its original Host and path, to `/run/mycelium/peer-local-lab.sock`. Disable redirects, request-body logging, caching and unbounded buffering. Restrict the frontend to POST requests with a declared body length of at most 64 KiB. Limit connection rates and concurrent requests. If the installation uses an enterprise certificate authority, install it in the transport's managed Python HTTPS trust bundle. Each peer call opens a fresh SDK session, uses system TLS verification, bypasses environment proxies, and has a 25-second network deadline. The MCP service accepts at most four concurrent peer calls and the registry socket retains its own connection limits.

Encrypted packets expire after 60 seconds. Keep both sites' clocks synchronized. Outage or inconsistent authority withholds the exchange. The requester can reconcile under the same durable request ID. The signed answer contains the exact method edition, text, author and limitation. A source-side reviewer and transport must independently approve it for the exact requester. The member's local status projection controls display. A release to a public Git feed requires its separate publication procedure.

## Rotate, revoke or stop callbacks

For rotation, independently enroll the replacement keys on both sites and review the registry route or service identity transition. Install key files atomically with the documented owner and permissions. A source identity change also changes the outbound question's signed recipient and requires new clearance. For an endpoint rotation of the same service, update the registered route and source listener configuration together. Earlier endpoint assertions fail the source's current route check. Retire old service private keys and remove former pins using site credential procedures. Remove a revoked reviewer from its transport action map and workspace reviewer policy. Propagate registry membership notifications to both sites. Fresh membership, publication and identity checks apply at execution and disclosure.

Stop inbound callbacks by disabling the public peer route and stopping both its systemd socket and active service. Remove the `peer-LOCAL_WORKSPACE.json` credential enrollment to stop transport operations for that local workspace. Disable `enterprise_federation.peer_exchange.enabled` in the corresponding local configuration to stop the member workflow. The registry and Git subscription services have separate controls.

The component gate uses the actual MCP client, server, encrypted envelopes, signatures and independent Git-backed authorities with a local ASGI transport. Field acceptance should additionally record the two installed revisions, service key fingerprints, registry and feed pins, positive and denied membership cases, endpoint rotation, OS socket ownership and UID isolation, and actual gateway/TLS behavior on the approved hosts. Retain private evidence under its authorized audience.

## Review an incoming question

List the source queue with `python scripts/mycelium_peer_review.py WORKSPACE queue`. An authenticated new question remains pending until its deadline while the reviewer considers it. Use the caller key and request ID from that list to prepare the exact local compute document with `python scripts/mycelium_peer_review.py WORKSPACE compute REVIEWER EXPIRES DOCUMENT CALLER REQUEST_ID`. Read the complete document, sign it on the delegated reviewer's account with `scripts/mycelium_release.py sign`, and install the signed envelope with `scripts/mycelium_peer_review.py WORKSPACE install SIGNED_DOCUMENT`. After the worker completes, repeat the prepare/sign/install sequence using `answer` to release the exact reply. Removing an approval stops subsequent disclosure. Unreviewed requests expire. An interrupted provider execution stays quarantined for operator reconciliation.

The default answer mode uses only the exact cleared method. For separately authorized model runs, provision the background worker on the source host with a systemd credential named `peer-bedrock-WORKSPACE.json`. The private JSON document has the source `workspace` and the cost owner's `token`. Install it through the site's protected credential manager and restrict the worker's deployment to the approved workspaces. The signed compute document binds the exact inputs, source credential owner, model, output allowance and regional Bedrock runtime endpoint. The source makes one direct call with certificate verification, disabled environment proxies and zero SDK retries. The dedicated MCP listener accepts Unix traffic only and defers all model work to the worker.
