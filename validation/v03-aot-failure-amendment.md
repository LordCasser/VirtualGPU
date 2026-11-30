# v0.3 prediction artifact failure amendment

**Status: approved by both project owners.** The owners approved the
rule at `3a796b7` before any v0.3 holdout predictions were generated
or timing labels read. This update records approval only.
Implementation still follows merge.

[ZacharyZcR approved `3a796b7`](https://github.com/VirtualGPU/VirtualGPU/pull/86#issuecomment-7266918558).
The [correction](https://github.com/VirtualGPU/VirtualGPU/pull/86#issuecomment-7266929635)
clarified that this approval applied only to the version without a limit.
[LukeGus initially proposed a 10% limit](https://github.com/VirtualGPU/VirtualGPU/pull/86#issuecomment-7266526174),
then [withdrew it and approved `3a796b7`](https://github.com/VirtualGPU/VirtualGPU/pull/86#issuecomment-7267349719)
without an automatic failure-rate threshold.

The [v0.2 CPU prediction archive](README.md#v02-cpu-prediction-archive)
already retained failed and mismatched artifacts. The v0.3 registrations
require failed rows to remain in the archives, but did not specify how to
classify a prediction-time mismatch with released AOT metadata.

## Per-configuration disposition

Use the digest-bound, released AOT record for each manifest
configuration. Compare the normal recompilation with that record
before making a prediction or deriving a comparison IR. Reuse the
[v0.2 artifact comparison](v02_predict.py) and
[shared identity check](score.py). It compares the artifact hash
protocol, compiler and assembler names and versions, compiled target,
PTX digest, launch grid, registers per thread, total shared bytes,
FP fusion, PTX options, and expected assembler optimization setting.
Require both the comparison status to be `matched` and its
`ttgir_match` boolean to be true. Record the differing fields and the
TTGIR result with the failure reason.

The comparison does not independently check `num_warps`,
`num_stages`, the static and dynamic shared-byte split, the static
resource gate, or estimated resident CTAs. It does not compare a cubin
digest. The [published AOT index](v03-holdout-aot-audit.json) binds the
configuration artifact files by digest. Read the comparable fields
from those records.

| Condition | Archived status and stage |
| --- | --- |
| Released capture AOT compilation failed | `failed`, `capture_aot`. Retain the recorded reason. |
| Recompilation or extraction by the frozen frontend failed | `failed`, `frozen_frontend`. Retain the reason, following v0.2. |
| Artifact comparison reported a mismatch or TTGIR did not match | `failed`, `artifact_match`. Retain the comparison reason. |
| Configuration is resource-unsupported under the existing rules | Preserve the existing unsupported disposition and reason. The comparison does not change this rule. |

Every official failure above is a failed row for core, roofline with
wave quantization, and the NeuSight-style baseline in both cache
regimes. The baselines share the frontend failure rather than using a
different artifact or manufacturing a latency. For the twelve
[#66 sensitivity scenarios](v03-rtx4070-freeze-use-amendment.md#descriptive-sensitivity-and-freeze-order)
and both arms of the
[ldmatrix comparison](v03-freeze-conditions-amendment.md#registered-holdout-comparisons),
retain the same failure in each applicable regime, scenario or arm,
using only the methods specified for that archive. In particular,
ldmatrix compares two core variants. Apply the artifact check to the
unmodified recompilation shared by the variants. Retain the registered
transform contract for the legacy variant. Do not replace or omit the
configuration or retry it in any archive.

A failure of the prediction toolchain identity check is run-level,
including a change detected after compilation. Discard that run's
unpublished output and publish no partial archive. Per-configuration
failures above are recorded in an otherwise verified run and do not
trigger a new run-level failure threshold.

## Freeze receipt and scoring

Publish separate archive failure counts by cohort and stage in the
freeze. Identify the counting scope by archive and, as applicable,
scenario or arm, cache regime and method. List every mismatched
`(cohort, case_id, config_id)` with its comparison evidence. Report
the affected archive rows separately from the unique mismatch keys,
since one comparison can affect more than one row. Also report
prediction coverage for each cohort, case, cache regime and method
as the number of successful forecasts divided by the number of
registered configurations. Keep archive roles and applicable scenarios
or arms separate. Bind the receipt to the archive digests.

LukeGus reviews these counts, coverage and reasons before approving
opening and may withhold approval. The approved rule adds no automatic
failure-rate threshold, so an archive with many failures can still
be scored if opening is approved.

The [preregistration](v03-preregistration.md#freeze-and-release)
requires coverage of all four cohorts including failed and unsupported
rows. [Freeze conditions](v03-freeze-conditions-amendment.md#timing-and-archive-isolation)
require full case, configuration and cache-regime coverage and
separate official, sensitivity and control archives. This rule
preserves those inventories. Official scoring still receives only
the official archive. Sensitivity uses no labels. The ldmatrix report
uses the paired predictions available in both arms and separately
reports missing pairs.

The [v0.3 scorer](v03_score.py) uses the existing
[row validation and scoring](v02_score.py). A failed prediction
counts toward status and coverage reporting. It supplies no nominal
latency or draws to ranking, pair prediction or error metrics.
Pairs lacking a forecast are reported as unavailable, and the
rank comparison uses candidates with predictions and eligible
measurements. A prediction failure does not alter measurement
eligibility or remove a hardware-eligible measured candidate from
the oracle.

A missing forecast is not scored as an incorrect forecast. Removing
poor predictions can improve agreement among the remaining directional
calls or lower mean absolute relative error. Losing good predictions
can worsen either metric. When a core shortlist remains, it is drawn
from the remaining eligible candidates with forecasts, and shortlist
results can improve or worsen. The explicit failure for missing
predictions applies when an eligible measured case has no core
shortlist. The existing rule then fails both shortlist criteria.

In the formal scoring report, show coverage denominators, counts and
missing reasons alongside the affected metrics. The scorer already
provides per-case prediction status counts, statuses by missing key,
and measured and scored configuration counts. Use those counts to
distinguish prediction coverage over the manifest from scoring coverage
(scored over eligible measured configurations). Detailed failure stages
and reasons come from the frozen archive, since the scorer emits
statuses for missing forecasts but does not carry their reasons into
the result. Present these data in an independent descriptive report
alongside the official metrics, using the frozen forecasts and the
published score. Keep the
[registered thresholds](v03-preregistration.md#decisions), opening
requirements, eligibility and formal scoring procedure unchanged.
