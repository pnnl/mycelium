# Using a peer method at the receiving workspace

The local workspace owner defines the eligible dataset, run and threshold in its protected `project.yaml` before a member applies the method. The following fields extend an already enabled enterprise registry and its existing dataset configuration.

```yaml
enterprise_federation:
  enabled: true
  registry_id: enterprise
  projections: [research]
  followup_rules:
    orion-rule:
      owner: sergei
      dataset: orion
      columns: {run: run, reading: reading, unit: unit}
      run: orion-R
      unit: units
      comparison: strictly_above
      threshold: 11
datasets:
  orion:
    file: readings.csv
    share_scope: private
    source_user: sergei
```

The supported procedure takes an arithmetic mean over the specified number of readings and subtracts an integer blank in the released unit. The local CSV must be UTF-8, at most 1 MiB, and contain the exact number of readings for the selected run. Decimals and the threshold use exact arithmetic. A value equal to the threshold leaves the run off the follow-up list.

After the origin has answered the cleared question, the signed-in member can commit a decision through `POST peer/followup` under the workspace's authenticated browser API. Supply `rule_id`, `method_id`, `claim_id` and `answer_id` from the member's view. The receiver checks the answer against its request journal, verifies the method and claim against current feed heads, and reads the authorized local file. It records the individual readings, file digest, result, rule digest and decision privately. Repeating the same action returns the same record IDs.

`GET peer/followup` lists the owner's rules and visible decisions. After a method correction, a decision with `needs_decision` identifies the owner and changed premises. When one confirmed successor is visible, `correction_id` identifies its local record. Submit `rule_id`, that `method_id`, and the earlier `prior_decision` to reconsider the run. The receiver checks the publisher's exact supersession and requires the same predeclared rule and local data bytes. A historical private answer may require refreshing its original request before its source permits another display. The illustrative readings stay at 10 and 14. M1 yields 12. M2 subtracts a two-unit blank after averaging, yielding 10 and removing the run from follow-up.

A withdrawal on one feed can leave the same edition available through another. A reader who loses the last eligible route sees a generic changed-basis qualification on separately readable claims, local decisions and queued work that cite that premise. The underlying withdrawal and its source details stay within their authorized audience.

A scientific qualification or supersession follows the audience of the feed that released the notice. When an edition arrived on both public and project feeds, a project-only correction immediately qualifies the entitled member’s derived work and blocks new execution against that edition. The public record and project memory retain their previously approved state until the origin releases a public notice. A public qualification changes the basis. A public supersession also marks the predecessor historical. On upgrade, each receiver worker tick repairs up to 32 editions whose earlier imports had stored these flags on the common mirror.

## Objectives and Signal

A current, reviewed foreign objective, question or strategy enters the entitled reader's project memory and Germinate direction. The shared Germinate prompt can use editions available to the shared reader. A foreign objective becomes a local priority only when the receiving project's local owner explicitly adds an adoption to `project.objectives` in the protected workspace configuration. Record the local outcome, authority and workspace scope alongside the exact source edition.

```yaml
project:
  objectives:
    - id: verify-locally
      owner: sergei
      outcome: Validate the local instrument's feature calculation.
      priority: high
      success_criteria: [Compare both local readings with the approved procedure.]
      adopted_from:
        approved_by: sergei
        scope: workspace
        edition: [enterprise, pnnl, source-workspace, objective-record-id, exact-objective-sha256]
```

Replace the sample identifiers with values returned by the source record's edition. An adoption carries into Germinate only while that audience can see the current, reviewed source. A local operator can retire it by removing the configuration row. Republication requires the origin’s separate release authority.

For Signal to apply a foreign strategy to a particular message, the local operator classifies the specific released question under the exact reviewed strategy. Enter the identifiers of the two received editions and copy the source strategy's applicability.

```yaml
signal:
  method_question_rules:
    - owner: sergei
      action: route_method_question
      applicability: Orion calculation questions
      question: [enterprise, pnnl, source-workspace, question-record-id, exact-question-sha256]
      strategy: [enterprise, pnnl, source-workspace, strategy-record-id, exact-strategy-sha256]
users:
  morgan:
    role: methods-lead
```

The source names the proposed recipient role, action and expiry. The local roster must have exactly one person with that role. At receipt selection and display, both released editions must still be current, reviewed and readable by that person. A competing strategy, mismatched applicability, ambiguous role, expiry or withdrawal leaves ordinary inbox selection in effect. Private callbacks use the separately cleared requester and registered endpoint.

To compare independent evidence, a local operator may map verified released file SHA-256 digests to reviewed acquisition labels in `enterprise_federation.reviewed_acquisitions`. Give repeated bytes or alternate outputs from the same acquisition the same label. Separate acquisitions may have different labels even when one site acquired both. The provenance reader follows exact released dependencies, identifies missing ancestry, and exposes comparable groups to Pollinate and Germinate.
