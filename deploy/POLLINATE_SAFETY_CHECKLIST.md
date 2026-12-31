# Turning on Pollinate safely

Use this checklist when turning on scheduled Pollinate delivery in a workspace.
Turn Pollinate on for one workspace first (the *canary*), and watch it before
turning on more. Run repository and release commands as the account the server
runs as; use `sudo` only for systemd and read-only journal access.

## Before release

- [ ] Decide which commit you will run, and confirm the LLM spend for the canary
      is approved: Pollinate makes real calls.
- [ ] Note root `background_worker.pollinate_enabled`. It ships `true` and is
      the server-wide stop: `false` stops Pollinate in every workspace.
- [ ] Confirm every workspace has `pollinate.enabled: false`.
- [ ] Confirm the canary's `project.yaml` has non-empty structured
      `project.objectives` and reviewed `users` entries (role, expertise).
- [ ] Stop if the server's checkout has local changes other than your
      configuration switches.
- [ ] Back up the canary's `store/<workspace>/knowledge_store.jsonl`, `inbox/`,
      `pollinate/state.json` and `pollinate/batch_state.json` outside Git.

## Deploy with every workspace off

- [ ] Deploy the commit and restart the server (on EC2,
      `deploy/release_ec2.sh`).
- [ ] Confirm the server is running (`sudo systemctl is-active opal-server`
      prints `active`, or `scripts/opalctl status`).
- [ ] Confirm the startup log reports the root switch you expect
      (`pollinate_enabled=True` unless you turned it off).
- [ ] Confirm foreground tools, investigations, and session lifecycle still work.

## One-workspace canary

- [ ] Choose a disposable or explicitly approved low-volume workspace.
- [ ] Set only that workspace's `pollinate.enabled: true`. If the root switch
      is off, turn it on.
- [ ] With no new eligible entries, confirm no task and no Pollinate model call.
- [ ] Add a controlled batch containing material, redundant, and unsafe evidence.
- [ ] Confirm one task locks the whole frontier and uses at most two model calls.
- [ ] Confirm only material thread updates are published and unsafe evidence
      prevents recipient delivery.
- [ ] Confirm recipient-specific inbox items contain at most one primary message
      plus compact alternatives and are idempotent by material version.
- [ ] Start a recipient session. Confirm session start performs no inference,
      deterministically surfaces the unread item, and advances the cursor only
      for the item actually returned.
- [ ] Re-run without new entries. Confirm no replay, duplicate update, or inbox
      duplication.
- [ ] Reproduce one systemic failure. Confirm the circuit opens, the cursor does
      not advance, and unchanged failed evidence is not retried automatically.

## Broader activation

- [ ] Enable workspaces individually after reviewing recent activity, objectives,
      participant profiles, and expected schedule.
- [ ] During rollout, compare `scripts/usage_report.py` with the completed
      Pollinate tasks.

## Rollback

- [ ] Set each canary's `pollinate.enabled: false`. To stop Pollinate in every
      workspace at once, also set root `background_worker.pollinate_enabled:
      false`. Foreground MCP tools remain available.
- [ ] Preserve failed tasks, inbox state, thread entries, and sidecars for audit.
- [ ] If necessary, redeploy the last known-good commit and restart.
- [ ] Keep journal excerpts, task metadata, state and usage for diagnosis,
      without credentials or `.env` contents.
