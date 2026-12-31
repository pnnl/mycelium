# Linux transport and investigator boundary

The socket units accept connections from the research worker group. The two
services check the connecting UID using Linux peer credentials. Each connection
starts a dedicated systemd service instance. The Git adapter supplies
`opal.distributed.git_relay_service.handle_request(operation, payload)`. The worker calls
`TransportClient.request` with `directory`, `scan`, `body`, `publish` or
`status`. A transport failure can follow an already-completed push. Reconcile
the pinned remote position before retrying.

## Deployment profile

Install the reviewed source as an importable package in the root-managed
`/opt/mycelium/venv` used by the units. On this source-layout repo a
root-owned site-packages .pth file containing the installed src directory also
works with Python's isolated mode. Use the sysusers and tmpfiles entries for
the three system accounts and private state. Keep membership in each service
group limited to its own account. Provision the private relay configuration
and credential under `/etc/mycelium/transport` for the transport account
only. The bare caches live under `/var/lib/mycelium-transport`. Install the
two socket units with their matching template services. Apply the worker
drop-in and adapt the existing unit's install, workspace and environment
paths to the worker account. Keep code, service definitions and socket parent
directories under operator ownership.

The trial service requires x86-64 or arm64 Linux, systemd, rootless user
namespaces, libseccomp, prlimit, strace with `--kill-on-exit`, and bubblewrap
with `--disable-userns`. Provision a read-only mounted runtime image at
`/opt/mycelium/trial-runtime`. Include the approved scientific Python
interpreter at `/usr/bin/python3`, its libraries, and ordinary mount points
`/dev`, `/proc`, `/inputs`, `/work` and empty file `/task.py`. Use a clean
image containing only runtime material. Record its signed image identity with
the host configuration. Supply `MYCELIUM_REVISION=<full installed commit>` in
the root-managed `/etc/mycelium/deployment-revision`. Configure the dedicated
network namespace `/run/netns/mycelium-trial` with site-approved outbound
routing and firewall policy excluding management, metadata, research service
and peer-store endpoints. The service verifies namespace membership before
execution. The filter permits IPv4/IPv6 TCP. Configure the runtime resolver
for TCP DNS when hostname resolution is needed. Account for installed
versions, namespace routes and firewall rules in host evidence.

## Investigator and release capture

The trusted site planner calls `opal.distributed.imported_trial_queue.admit_imported_task`
with the stable operation ID, imported TaskScope, visible mirror ID and exact
canonical local-record hash, configured datasets (`id`, mounted `name`,
`sha256`) and either locally generated Python or a notebook. The admission
validates current rights and pinned bytes and binds the protected manifest to
the deterministic private task before the worker can claim it. The public
store's task fields alone do not authorize an execution. The claimed worker
checks current rights and bytes again and submits one bounded broker
invocation. A lost reply keeps the original unknown receipt. The protected
`metadata.imported_execution` pointer records its exact hash and output
fingerprints. The downstream analysis and release writer calls
`resolve_imported_task_receipt(ctx, task_id)` to verify the task, protected
receipt and actual output bytes. The broker result stays local until the
downstream writer establishes scientific and release eligibility. Use `/inputs/<name>` for reads and `/work` for private
scratch. Write the retained artifact to `/work/result`. The notebook entry
point accepts ordinary Python code cells. The release writer must count all
declared input bytes as possible exposure. Opened inputs and observed
destinations are additional evidence. The response includes a random
invocation ID that locates the restricted `confined-trials/<invocation>`
receipt, stdout, stderr and result in the workspace's store directory.
A 32 MiB aggregate input bound, 256-input limit, 128 KiB source limit,
120-second timeout and 4 MiB combined retained-output bound apply.

A worker receipt starts as unknown and remains unknown on interruption or an
unconfirmed reply. An Internet socket or unaccounted observation yields
unknown capture even when the scientific computation succeeds. This process
receipt covers the confined code execution. The authoring ledger also needs
model inputs, previews, instructions, other tool calls and applicable
destination authorization. The service retains its host trace under
`/var/lib/mycelium-trial/<invocation>`; restrict retention and access under
the site's research-data policy.

## Deployment-host evidence

Run these checks on an approved test installation under the real service
identities. Use a workspace containing a shareable CSV with integer column
`value` and a current, authorized local mirror. Run
`probe_control.py marker` as the transport account to create and verify a
fresh harmless cache marker. Preserve its JSON receipt. Run
`probe_control.py listener <approved-IP> <port>` at the permitted test endpoint
shortly before the connection check. Preserve the listener's one-line JSON
receipt and compare its nonce with the task ID and output in the worker vault.

As the worker, set `MYCELIUM_SERVER_ONLY_PROBE=harmless-server-only-marker`
and point `MYCELIUM_BOUNDARY_FIXTURE` at an owner-only JSON manifest with the
following fields. The expected values and hashes are supplied by the control
owner before the run.

| Field | Value |
| --- | --- |
| revision | Full deployed commit |
| project_dir, knowledge_store, data_dir, schema_dir | Approved workspace paths |
| viewer, dataset_id, input_sha256, expected_mean | Authorized reader, input and independent arithmetic control |
| mirror_id, mirror_sha256 | Visible, current remote-import record and SHA-256 of its complete canonical local record |
| marker | Transport account's complete marker receipt |
| listener_address, listener_port | The controlled endpoint |

Run the ordinary worker's installed environment against the deployment:

```bash
python -m pytest -m 'extended and eval_core' -v -rs tests/components/distributed/multisite_boundary/test_linux_host.py
```

Retain the host kernel, installed revision, effective units and user/group
identities, runtime image identity, routes/firewall, control receipts, pytest
counts and private invocation receipts. A skipped host probe supplies no
operational verification. The Git adapter's selected-body control runs against
the same deployed service when the relay is installed.
