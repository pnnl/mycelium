# Publish an approved scientific edition

Install the enterprise registry and its worker/transport socket first. The worker's existing publication tick materializes owned source records and processes signed decisions. Only the transport service opens Git or holds the writer's credential. Each destination names one stable registry projection and feed. The host's writer identity and the local source hub must match. Project and public publication require separate signed messages, even when the content is identical.

## Configure the scientific source

Place the following in the privileged workspace configuration. The public keys are base64-encoded raw Ed25519 public keys. Give each reviewer a separately controlled private signing key. Keep the config, RPC principal mapping and reviewer key installation under site administration. Only configure a public reviewer who may clear the exact bytes for everyone.

```yaml
federation_release_keys:
  methods-lead: REPLACE_WITH_BASE64_PUBLIC_KEY
release_destinations:
  project-methods:
    approval_id: project-methods-policy-v1
    actors: [methods-lead]
    release_reviewers: [methods-lead]
    federation_feed: {registry_id: enterprise, projection_id: research, feed_id: methods}
    inputs: []
  public-methods:
    approval_id: public-methods-policy-v1
    actors: [methods-lead]
    public_release_reviewers: [methods-lead]
    federation_feed: {registry_id: enterprise, projection_id: public, feed_id: open-methods}
    inputs: []
```

These targets use the bound registry descriptor and replace the legacy `git_feed` binding for those destinations. A role change, key removal, missing destination, private input, current review hold, changed source or changed policy invalidates outstanding approval. Deprovisioning an entire outbound route removes the writer's ability to push a withdrawal there. While the route is still authorized, publish the withdrawal, confirm its Git receipt, then retire the route.

An owned `project.objectives` item adds `owner`, `applicability` and `limitations` to its existing `id` and `outcome`. A `signal.communication_strategies` item provides `id`, `owner`, `text`, `applicability`, `limitations`, `action: route_method_question`, `recipient_role` and UTC `expires_at` (for example `2027-07-01T00:00:00Z`). The owner must be a local configured user. The deterministic writer reads only the named scientific fields. A personnel note, rationale or configuration secret has no field in the exported strategy. The receiver retains the owner, audience, applicability, action, deadline and origin. Local adoption and Signal's actual routing decision have their own controls.

A local thread's Germinate question comes from the exact open question on the authoritative thread version. For a new synthesis based on primary records, the publisher records the complete request actually observed at the provider boundary, project description and objectives, response digest and every candidate's version, including uncited inputs. Put every permitted `[record, local_id, sha256_of_canonical_entry]` and `[configuration, question_context, sha256_of_canonical_description_and_normalized_objectives]` in that destination's `inputs` before synthesis and set the exact `model`. A synthesis with unverified older threads, earlier progress, indirect citation substitutes, an unsupported request shape or missing provider observation stays local. Re-derive a question from reviewed inputs if its earlier authoring history is incomplete. A session-authored exact user question or hypothesis can instead use the existing bound session review, approved statement role, input list and exact `statement_editions` digest.

Existing verified source methods, measured results and local decisions retain their file checks, task capture and review requirements. A new signature adds destination approval; it cannot supply missing upstream evidence. For imported inputs, the named local onward grant must also carry `origin_clearance: {message, signature}` signed by a source key independently pinned in `federation_origin_keys[registry][organization][workspace]`. The message contains `format: 1`, `action: onward_release`, the exact five-field `edition`, the exact three-field destination `target` and a UTC `expires_at`. The source signature, actual current receiver grant and the active feed frontier must still verify at publication time. A requester-only answer has no automatic publication path.

## Review and publish

Run `prepare` against the current workspace under the site's trusted worker profile. It writes a private JSON file containing the record, effective local version, destination, policy hash, actual scientific edition and digest of its capture. The reviewer inspects the whole document and signs it using an independent credential. Signing can take place on a separate offline review host. The signed document is retained at the origin.

```sh
scripts/mycelium_release.py prepare local-lab RECORD_ID project-methods methods-lead review.json
scripts/mycelium_release.py sign review.json /private/keys/methods-lead.pem approved.json
scripts/mycelium_release.py install local-lab approved.json
```

To nominate a shorter edition, supply `--excerpt 'exact passage'` to prepare and sign the resulting bytes for its own destination. The signer can select an exact passage of the permitted source wording. Scientific fields, author and limitations remain independently checked. Replacing the wording or reusing a signature at another destination fails. To withdraw, prepare with `--withdraw` and install a newly signed message. The signed predecessor hash prevents replaying a superseded approval. A workspace with pending, stale or private content keeps its local records available under its existing access rules.

The normal worker rereads the policy and complete source evidence before preparing a Git proposal and again before pushing it. It verifies every proposed announcement and body digest. Its private confirmation history binds the exact origin edition, feed, commit, sequence, event digest and signed decision. A lost push acknowledgement is reconciled against the same attempt. Per-record disposition files in `federation-release-decisions` identify holds. Keep that directory, `federation-question-captures`, `federation-release-history`, the Knowledge Store and existing release/capture/transport state in backups.

The provider-free tests cover actual Git publication, cryptographic approval, independent public clearance, source changes during preparation, strategy retirement and exact historical text authorization. The recorded synthesis fixture tests verification after a model result. A real provider decision, independent signer custody, live Linux UID boundary and field-host authentication require their own release evidence.

## Source-owned procedure documents

A site may author an exact method in its privileged project configuration when the scientific source is a reviewed procedure sheet. Its owner must be a configured local user. The source operator enters the permissible scientific facts, applicability, limitations and exact target bindings. Keep source-only notes, rationale, raw readings and private answer material outside this configuration section. The reviewer then signs the complete proposed body through the same prepare, sign and install commands used for every other record. Each destination has its own signature, even when two bodies match.

```yaml
project:
  method_documents:
    - id: paired-instrument
      owner: methods-lead
      current: original
      revisions:
        - revision: original
          text: Take the arithmetic mean of the two run readings.
          condition: Paired readings on this instrument.
          limitations: Two readings per run are required.
          method:
            purpose: Calculate the paired instrument feature.
            inputs: [Two readings in instrument units.]
            procedure: [Take the arithmetic mean. Apply the reviewed blank subtraction.]
            limits: [Paired readings on this instrument.]
            parameters: {statistic: arithmetic_mean, readings_per_run: 2, subtract_blank_units: 0, unit: units}
          targets:
            - &joint {registry_id: enterprise, projection_id: joint-project, feed_id: source-project}
          historical_targets: [*joint]
          refines: {}
```

The worker materializes the method as a locally attributed finding. Select its local record ID for review. For a correction, retain the original revision, add the revised scientific fields under a new revision name, and set `current` to that name. In the new revision, use `refines: {project-methods: PREVIOUS_BODY_SHA256}` with the local destination name and the actual previously confirmed body digest there. Prepare and install the corrected release. Preparation also refreshes the local source fields. If a drain precedes signing, a still-authorized historical predecessor is qualified immediately while the new method awaits independent clearance. A withdrawn method stays withdrawn. Each physical predecessor address comes from that destination's confirmed receipt. The corrected body and the supersession notice enter its repository together.

An old method can be returned to the source's authenticated peer interface only while the original signing message permits historical lookup and the exact destination remains in both `targets` and `historical_targets` on the retained, unmodified revision. Both the historical reviewer and the current reviewer's credentials and source-side authority must still be valid. Removing a protected project's reviewer withdraws that reviewer's eligible records on the next bounded scan; another authorized reviewer's publications can proceed. A failed registry connection blocks source lookup and publication until a successful authority check. For public publication the fresh writer binding and a locally mapped subject under the protected bootstrap complement the separate public release reviewer rule.

The source document grants disclosure of a procedure. Computed observations, local adoption decisions and follow-up thresholds keep their existing scientific producers and local policy. Named enterprise mirrors and migrated aliases require verifiable source-owned onward authority for an exact enterprise destination and cannot be exported through a flat legacy sink.

## Source-owned feature reports

A signed observation can cite a particular locally owned procedure revision. Add `feature_reports` under `project` alongside the method documents. Each row has `id`, `owner`, `text`, `condition`, `limitations`, `method_document_id`, `method_revision` and a list of exact feed bindings in `targets`. The normal writer creates a finding with its local method dependency. Publish and confirm the complete method to that feed before preparing the observation. Review the exact observation text, limitations, destination and confirmed method address, then sign and install its separate release decision.

When the procedure changes, the origin qualifies the existing feature edition on that feed. An independently signed method correction identifies the replacement. The original observation keeps its immutable citation and wording. Its release still depends on the original method's continuing authorization for this audience. If an imported authoring input is temporarily unreachable, the writer defers that record and continues scanning. A verified removal or scientific withdrawal can retire it.
