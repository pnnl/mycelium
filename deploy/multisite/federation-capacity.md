# Pilot capacity and recovery

Run the provider-free measurement from the repository root in the project venv. Give each run a new results directory. The frozen budget covers three independent repetitions. A result includes the budget digest, Git pack size, disk usage, import timing, callback latency, exact receipt counts and the outcome of a write beyond the manifest limit.

```sh
mkdir -m 700 /tmp/orion-capacity-run-01
MYCELIUM_CAPACITY_RESULTS=/tmp/orion-capacity-run-01 python -m pytest -m 'benchmark and eval_core' -q evals/multisite/federation/test_capacity.py
```

The local workload provisions 16 fictional projects, enrolls 64 members in the subscribed project and subscribes to one project plus one public feed. Eighteen distinct public pages compete with a temporarily offline project. At reconnect the private feed contains a qualification of an already visible scientific record. An independently measured source queue holds seven unreviewed submissions while an eighth request completes a private method callback through the MCP SDK. Import itself records the provider-call counter before and after the burst.

The separate capacity fixture fetches a compressed pack for one committed manifest holding one page and 8,191 qualification events. It validates the first window and the last six notices and attempts event 8,193. This scopes the 8,192-event boundary separately from full-replay throughput, distinct scientific objects, network bandwidth and concurrent callback capacity.

## Operating limits

* Run `python scripts/mycelium_subscriptions.py --workspace WORKSPACE status` to inspect per-feed commit and sequence, remaining event slots, lag, faults and last successful application. Watch both the event count and released manifest bytes on the Git host. The v1 format allows 8,192 events and a 4 MiB manifest. Start a reviewed feed transition before either limit, reserve room on the original feed for outstanding corrections, and monitor each active publisher. The lower of the two limits governs.
* When the writer cannot append under an authorized binding, it retains its unadvanced work. The worker records the last capacity refusal and UTC epoch time under `federation-publication-health/FEED.json`. Page the feed owner on `event_limit`, `feed_size` or `cache_quota`. A hard limit requires a reviewed replacement feed with its own readership and admitted initial history. Keep the original history pinned. Independently clear the replacement editions and verify each receiving cursor, citation and affected decision. When a full feed cannot carry a remaining scientific correction, pause its use and withdraw its registry authority until operators have reconciled the old and replacement records. V1 has no automatic rollover.
* Each subscription tick applies up to six bodies, and each peer authority attempt validates up to four unseen commits before yielding and retaining its verified progress. A pending caller can retry under its existing request ID. Registry projection refresh and legacy publisher cold recovery retain the earlier limit of 512 unseen commits per verification. Monitor accepted pins on those services. If a service exceeds that span, pause affected actions and have its administrator verify archived intermediate anchors and history, catch up through reviewed checkpoints, then restore fresh current grants. Never silently reset the saved pin to the newest branch head.
* A request belongs to one service, delegated person and workspace. The default source quota is eight new questions per caller per 24 hours, 128 queued across callers and 8 KiB of first-disclosed answer bytes per caller per 24 hours. Track pending, executing, review, answered, expired and outcome_unknown counts locally. Quarantine an uncertain provider outcome and reconcile its cost with the source account. Avoid retrying it under a new request ID.
* Operational counters contain identities, positions, sizes and timings. The three source queue measurements used a local released procedure, with no model bill. Measure actual regional latency, authenticated TLS/Git transfer and provider token costs on each authorized deployment.

[Prospective budgets](../../evals/multisite/federation/capacity-budget.json) · [Initial observations](../../artifacts/enterprise-federation-232/capacity/) · [Instrumented repetitions](../../artifacts/enterprise-federation-232/capacity-rerun/)

## Observed operating envelope

Each row reports the range across the three repetitions bound to budget commit `90819a86`. The first exploratory run is retained alongside the instrumented rerun. Its budget file was already written at execution time and entered Git before the instrumented rerun.

| Measurement | Local observation |
| --- | --- |
| First of 18 public pages visible to the member | 1.25–1.47 seconds after the Git push |
| All 18 public pages visible | 3.64–3.94 seconds |
| Project correction applied after reconnection | First recovery tick in all three runs, 0.65–0.72 seconds |
| Registered private method callback with seven other pending requests | 11.12–11.88 seconds, one 379-byte private answer |
| Boundary read | One 26,287-byte Git pack with a 2,055,093-byte manifest. The head stayed fixed after refusal of event 8,193. |
| Local fixture storage and API use during import | At most 1,267,403 bytes of regular-file contents, zero calls to the production inference API |

These observations are for a local machine. Filesystem allocation, 8,192 distinct records, a cold replay of all 8,192 events, concurrent callbacks, and WAN round trips require different workloads.

On the final code revision `270ac42e`, three further repetitions used the same committed budget. The first public record was visible in 1.21–1.49 seconds and all 18 were visible in 3.86–4.03 seconds. The entitled reader saw the project correction on the first recovery tick in each repetition, 0.69–0.80 seconds after reconnect. The callback took 11.08–13.77 seconds with seven other pending questions. Import made zero inference calls in all three runs. [Final measurement receipts](../../artifacts/enterprise-federation-232/capacity-final/) · [Final pytest report](../../artifacts/enterprise-federation-232/capacity-final.xml)
