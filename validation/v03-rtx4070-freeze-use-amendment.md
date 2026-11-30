# v0.3 amendment for RTX 4070 carry-over profile use

**Status: approved by ZacharyZcR on 2026-11-29. Rule 3 has not been
calculated.** [Luke's request in issue #27](https://github.com/VirtualGPU/VirtualGPU/issues/27#issuecomment-7249551863)
sets the requirement to register this use before any holdout
prediction. The project owner approved the terms of this amendment.

The first approved terms also required a formal RTX 4070 F3 pass.
[LukeGus objected](https://github.com/VirtualGPU/VirtualGPU/issues/27#issuecomment-7250218833)
that F3 checks the model form and not the profile. The project owner
approved removing F3 as a profile gate on 2026-11-29, with the outcome
of a failed or undecided F3 recheck fixed below.
[LukeGus agreed with that rule](https://github.com/VirtualGPU/VirtualGPU/issues/27#issuecomment-7250248962).
This removes one condition for using the profile. It was decided before
any rule 3, profile or check result existed. No holdout criterion changed.

## Evidence already seen

The [third campaign report](../docs/results/analysis/v0.3-rtx4070-profile-capture-attempts.md)
and [one-time carry-over amendment](../docs/results/analysis/v0.3-rtx4070-carry-over-amendment.md)
record the evidence available to this amendment. It includes the
per-round rule 1 and 2 results and gate receipts, and the published
point variation and round medians for the two failed modes. The
campaign used the frozen `005c64e` binary and schedule. Each of the
other 24 modes has five valid rounds. `launch` has one valid round
and `spill-latency` has none after the allowed supplements. No
across-round comparison for the 24 modes has been seen. At approval,
there was no rule 3 result, Plan A profile, or result for any of the
three Plan A checks (mechanism recheck, F3 and non-MMA). There has
been no Plan A reduction or v0.3 holdout prediction. All four
holdout cohorts are sealed, and their reports and labels remain unopened.

## Conflicts with the current freeze requirements

This amendment calls the one-time RTX 4070 carry-over path **Plan A**.
It concerns only the campaign and source bytes pinned in the RTX 4070
amendment. It does not refer to option A in the GB10 non-MMA amendment.
The [v0.3 preregistration](v03-preregistration.md) and the
[holdout release procedure](v03-holdout-release-draft.md) provide the
requirements addressed by this exception.

| Existing requirement | Conflict and approved treatment |
| --- | --- |
| Each device needs a complete, independently qualified 0.23.0 profile, with a frozen binary and schedules, five valid process rounds, and the applicable gates. | The ordinary RTX 4070 suite failed before rule 3 because two modes lack five valid rounds. A Plan A file would contain 24 freshly qualified modes and two groups of carried fields. This approved exception allows conditional use in the prediction freeze. The profile does not meet the original complete, independently qualified requirement. The campaign failure and provisional entries remain visible. |
| A qualified capture cannot be assembled from modes selected across different sessions or binaries. The ordinary narrow carry-over requires five valid rounds for every mode and exactly one rule 3 failure. | The 24 fresh modes must come from the one pinned campaign. Plan A copies only the explicitly listed fields from the pinned older same-device profile and imports no raw measurements or telemetry from the failed modes. This is a named two-mode exception to the ordinary profile requirement. The ordinary single-mode rule 3 exception cannot be stacked on it. |
| The lead records scope changes in a reviewed amendment while preserving the registered manifests and decisions. | The Plan A amendment limits its own uses to the mechanism recheck, F3 recheck and same-device non-MMA check, and requires a separate registration for later uses. This document is that registration for the prediction freeze. The Plan A amendment remains unchanged. |
| The released capture policy and AOT audit bind the existing policy profile digests. The freeze also identifies the profiles used for prediction. | Replacing the policy files to make the current scorer accept new prediction digests would break existing bindings. Keep both policy files and their released bytes. Name and verify separate prediction profiles before scoring. |

GB10 is a separate case. Its second campaign reached five valid
rounds in all 26 modes. Only `spill-latency` failed rule 3, with four
flags where three were allowed. The ordinary exception kept its old
spill table provisional and admitted the 25 other modes. RTX 4070
failed per-round qualification in two modes before rule 3 could run.
The GB10 outcome cannot qualify Plan A. [GB10 campaign](../docs/results/analysis/v0.3-gb10-second-full-capture.md)
[Long-launch rules](../docs/components/long-launch-capture.md#6-capture-gates-in-collect_profilepy)

## Candidate and mechanism gates

1. After this amendment merges and the one-time evaluation is
   released, apply the existing rule 3 once to the five already
   valid rounds in each of the 24 modes. Bind the source profile,
   binary, schedules, original state and admitted raw hashes to the
   receipt as specified in Plan A. All 24 rule 3 results must pass.
   Publish the full receipt regardless of outcome.
2. Only the passing receipt permits the bound reduction and assembly.
   Require successful assembly, profile validation and provenance
   checks, including the independent device and dispatch receipts.
   Copy only the three registered launch values and the spill table
   from the pinned `0.21.0-posthoc` source. Preserve the provisional
   flags, original failures and receipt provenance.
3. Require a formal RTX 4070 non-MMA **pass**. Apply its registered
   criteria, including the Plan A eligibility and perturbation checks.
   Use the [Plan A numerical check correction](../docs/results/analysis/v0.3-rtx4070-carry-over-amendment.md#numerical-check-correction-2026-11-29)
   for the non-MMA, mechanism and F3 checks. The candidate condition
   and the frozen scorer's decision thresholds are unchanged.
   Run and publish the F3 recheck before the freeze, as described
   below. Its result is not a candidate condition. If any candidate
   condition in items 1 to 3 fails, is
   rejected, remains not decided, is not run, or cannot be completed,
   there is no RTX 4070 candidate and the v0.3 freeze stays blocked.
   Do not substitute the old profile, repeat evaluation, select
   replacement data, add an exception or change this rule after
   seeing results. All other registered freeze prerequisites still
   apply without waiver.

| Check | Required handling |
| --- | --- |
| Mechanism recheck | Complete and publish the full registered report. Apply the Plan A independence or cancellation proof and stability check to the applicable rows. List all errors and summaries available under the registration, and identify every row marked **not rechecked** or **not decided**. The recheck is descriptive, has no standalone pass, and does not separately determine candidate eligibility. |
| RTX 4070 F3 | Run the registered F0/F3 comparison with its thresholds, complete point inventory and the Plan A checks. Publish the full result, pass, fail or not decided, before the freeze. An undecided required component leaves F3 **not decided**. F3 tests a model form, so its result does not decide whether this profile is eligible. If F3 fails or is not decided, the core stays as it is and the full result is published as a known limit before the freeze. The result cannot be used to choose another form, revert F3 or change a criterion for v0.3. It does not reopen the GB10 choice for v0.3. [F3 registration](../docs/results/analysis/v0.3-port-floor-merge-registration.md) |
| RTX 4070 same-device non-MMA | Require qualified same-campaign `mma` and `sfu-shfl`, and pass the Plan A eligibility and perturbation check before invoking the frozen scorer. Keep the two-sided 10% Reading B criterion. An ineligible or missing result is **not decided**. A rejection keeps the field provisional and leaves no candidate. [Non-MMA registration](../docs/results/analysis/v0.3-non-mma-same-device-check-registration.md) [Eligibility amendment](../docs/results/analysis/v0.3-non-mma-same-device-check-amendment.md) |
| Registered spill decision and boundary recheck | The decision remains **not run** on the RTX 4070 and undecided overall. The `spill_l1_boundary` row remains **carried over, not rechecked**. Publish both as known limits without blocking this exception on either status. The carried table supplies no qualified, launch-corrected input to the frozen spill scorer. [Spill registration](../docs/results/analysis/v0.3-spill-decision-registration.md) |

List the approved exception and all four carried fields, their
source profile revision and SHA-256, and their provisional status
in the freeze record, formal evaluation report, and device result.
An assembled and admitted Plan A profile remains a use-specific
exception to the original complete, independently qualified profile
requirement.

## Effect of the carried values on predictions

The [core simulator](../crates/vgpu-core/src/sim.rs) reads the
device launch term and the per-CTA term separately. Its ordinary
draws can perturb measured values, including these fields. The
[workload score](score.py) uses nominal latency for Kendall tau-b and
the top-five shortlist, with configuration ID as the shortlist
tie-breaker. Its core pair verdict requires the registered relative
margin across the same draw IDs.

| Carried value | Code path and possible effect |
| --- | --- |
| `measured.overhead.launch_overhead_us` | `Machine::nominal` converts it to ns and `simulate` adds it once to `makespan_ns` to produce `time_ns`. `core_prediction` uses that `time_ns` as the nominal forecast. For a fixed profile in exact arithmetic, a common additive term does not reorder distinct nominal times within a case, so it preserves nominal tau-b and shortlist membership under that condition. Floating-point additions can collapse close values into ties. The relative 5% pair margin and absolute-latency errors depend on the added term even when the ordering is stable. Roofline and the tile baseline also add this term. The learned fit's target subtracts the launch term in historical training, so freeze its training inputs and coefficients and hold them fixed in the sensitivity analysis. |
| `measured.overhead.per_cta_launch_latency_ns` | Each launched CTA, including a refill, enters `Phase::Launch` with this fixed latency. It contributes to makespan before the device launch term is added. For a spill-free grid fitting in initial residency the synchronized phase can be a common translation, as used in Plan A's mechanism proof. Across general configurations, CTA counts, residency and refills differ. Launch phases can shift occupancy over time and the order of tile events. This term can change nominal ordering, tau-b, shortlist membership and regret, as well as relative pair judgments and timing errors. |
| `measured.overhead.host_launch_overhead_us` | The simulator and the current formal baseline predictors do not consume this field. It remains in the profile with its provenance. Preserve the normal draw scheme and report its sensitivity control without asserting that the other launch fields are invariant. |
| `measured.memory.spill_reload_latency_by_count` | `reload_table` selects the `batch_before_dep` rows in the `l1_hit` and `l2_spill` regimes and reads `extra_ns_vs_zero`. The core looks up by reload count and per-SM footprint, mixes L1 and L2 by the spill miss fraction, and charges it according to spill scope on the CTA's dependent path and in the queued delay. The load-bandwidth charge on the dependent chain also depends on whether a reload latency is charged. Spilled resources, residency, lookup keys and affected phases can differ within a case. The table can change ranking and shortlist membership, including between spilling and spill-free configurations. The old table also retains the launch-cost limitation described in the long-launch protocol. |

[Draws](../crates/vgpu-core/src/draws.rs)
[Core and baseline prediction adapter](v02_predict.py)
[Roofline](baseline.py) [Attention baseline](attention_baseline.py)
[Tile fit](neusight.py)

## Descriptive sensitivity and freeze order

Use twelve launch sensitivity scenarios. Multiply the `value` of
each of the three carried launch fields separately by 0, 0.25 and 4
for nine scenarios. Multiply all three `value` entries together by
each of those factors for three more. Use all twelve for RTX 4070
GEMM and attention, warm and clean-cold. Every other profile field,
including uncertainty and grouping, and every prediction setting
matches the official forecast. Keep the model, IRs, case inventory,
draw setup, and historical fitted coefficients fixed.

Freeze and archive these predictions in the same pre-opening step
as the official forecasts. Bind all inputs and outputs by SHA-256.
Compare predictions only. Report latency, rank, shortlist and pair
prediction changes. Use no labels for sensitivity analysis. These
results cannot replace official forecasts, exclude a case, change
a verdict or influence model or profile choice.

Leave the spill table unchanged. The available evidence supplies
no reliable perturbation range for it. Disclose that limitation
and list the forecasts that use spill.

## Prediction-profile and score-code binding

The currently reviewed [v0.3 scorer](v03_score.py) verifies each
prediction profile against the tagged `profiles/{device}.json`.
The approved [capture path](v03_capture.py) loads those file names
against the manifest release's `capture_profiles` digests.
`profiles/gb10.json` and `profiles/rtx4070.json` keep their
released capture-policy bytes, AOT links and sealed receipt bindings.

Before generating any formal holdout predictions, independently
review and merge a separate pull request that binds the actual
prediction profile path and SHA-256 for each device, records
`score_code_commit`, and binds the formal and sensitivity archives
separately. The scorer may use only the formal archive for the
verdict. The scoring snapshot must be reviewed and bound to the
clean tagged revision while the earlier capture source and policy
bindings stay in force. The separate pull request and freeze record
will identify the paths and `score_code_commit`. The RTX 4070 path
must identify the exact bytes of the candidate that passed the
checks above. This amendment supplies no implementation for that
dependency.

The ordinary order still applies. At the separately authorized
clean `v0.3-final` revision, freeze the model, frontend, toolchain,
profiles, score code and historical fits. Generate and publish
the digest-bound archive for every configuration in all four
cohorts, both cache regimes and all three methods, including
unsupported and failed rows. Publish the sensitivity archive with
the same freeze. Opening requires separate authorization linked
to that published freeze. Verify the frozen inputs and report
digests before reading any label, then score once.

## Decisions and scope

Keep the four sealed cohorts, existing eligibility and oracle,
warm and clean-cold regimes, and whole-device pass rule. Both
families and both cache regimes must pass on each of the two
devices. Keep the median Kendall tau-b margin of at least 0.05
over each baseline, mean top-five regret at most 1% and at most
0.5 percentage points above either baseline, and the missing-core-
shortlist rule. Pair judgments use the registered 5% band.

## Authority for opening and tagging

The [release procedure](v03-holdout-release-draft.md#freeze-scoring-and-opening)
says that the project owner authorizes the final tag, formal release and
label opening. On 2026-11-29 the project owner made two changes to that
authority:

- **Label opening.** The project owner delegated this approval to
  LukeGus. LukeGus gives it publicly on issue #27 after the freeze
  is published, and the approval must name that exact freeze. The existing
  opening record, `validation/v03-label-release.json`, is still required
  and binds the same freeze. No one may open the labels before both exist.
- **`v0.3-final` tag.** The project owner authorized this tag for the
  planned freeze. It may be created only after the preceding steps,
  including the registered prerequisites and the scoring pull request,
  are complete and merged.

The formal release still needs separate approval from the project owner.
All other steps and digest checks in the procedure are unchanged.

## Scope

This amendment approves the specified prediction-freeze use and records
the authority above. Tuning, R1 or barrier predictions, and any other use
are outside this approval. Keep the carried values provisional
until qualified measurements replace them. Register the WSL
launch-timing and launch-cost diagnosis separately before taking
new measurements.

## Result

[RTX 4070 registered results](../docs/results/analysis/v0.3-rtx4070-check-results.md)

[v0.3 freeze conditions amendment](v03-freeze-conditions-amendment.md)
