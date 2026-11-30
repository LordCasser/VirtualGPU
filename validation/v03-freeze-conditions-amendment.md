# v0.3 freeze conditions amendment

Status: registered before any v0.3 holdout prediction. No v0.3 holdout predictions have been generated, and
all four holdout cohorts remain sealed.

LukeGus and ZacharyZcR, both project owners, agreed to option B and its
two conditions. This changes the freeze requirements after the RTX 4070
non-MMA rejection and the GB10 non-MMA result of not decided, before
any holdout prediction. It explicitly supersedes the non-MMA pass and
consequent profile ineligibility in item 3, its non-MMA check row and
the related post-result prohibition in [the #66 freeze-use amendment](v03-rtx4070-freeze-use-amendment.md#candidate-and-mechanism-gates),
and the corresponding GB10 pass requirement in the [preregistration](v03-preregistration.md#profile-and-holdout-freeze-prerequisites).
All other conditions and the recorded outcomes retain their original
force. [LukeGus's freeze decision](https://github.com/VirtualGPU/VirtualGPU/issues/27#issuecomment-7252375945), [selection of option B](https://github.com/VirtualGPU/VirtualGPU/issues/27#issuecomment-7252384496), [ZacharyZcR's agreement to both conditions](https://github.com/VirtualGPU/VirtualGPU/issues/27#issuecomment-7265438823)

Passing the non-MMA check is no longer required to freeze either
device. The specified profiles are eligible with respect to this
requirement only. The change takes effect upon merge and preserves
all other gates. The single non-MMA rate remains the v0.3 model.
The [mix study](../docs/results/analysis/v0.3-mix-issue-rate-static-result.md)
stopped at static qualification and moves to 0.4.0.

The release must include this disclosure verbatim.

> A failed freeze requirement was relaxed before any holdout prediction.

## Prediction profiles and known limits

| Device | Prediction profile path at the tag | SHA-256 |
| --- | --- | --- |
| RTX 4070 | `validation/v03-prediction-profiles/rtx4070-carry-over.json` (to be added in the separate binding PR) | `507149c3f2a56d38eff34eba1561a7a445eb9a35b0b3f1e17c22ab874a84d021` |
| GB10 | [`profiles/gb10-0.23.0.json`](../profiles/gb10-0.23.0.json) | `f5fa8ecccc7900bf409a2c06f6119fd57c1c915c5d97d537d152335612ab0006` |

Keep the exact release-bound bytes at [`profiles/gb10.json`](../profiles/gb10.json)
and [`profiles/rtx4070.json`](../profiles/rtx4070.json). Those paths bind
the capture policies, AOT audit and sealed receipts. Their SHA-256
digests are `10625fa4832c864fcba4d81c9b99480e58f69c81644a9950083b702488442471`
and `3bb13b7307eabb803465a05cbcd939b78a6252bb2c54f3dc761c069ac2a8ed91`,
respectively. [Manifest release](v03-manifest-release.json)

### RTX 4070

The third campaign failed ordinary full-suite qualification. It had
one valid round for `launch` and zero for `spill-latency`. The
one-campaign exception admitted 24 modes, each with five valid rounds
and a passing rule 3 result. The audit validated the bound reduction,
assembly and independent device and dispatch evidence. All four
carried fields remain provisional. They came unchanged from
`profiles/rtx4070.json`, revision `0.21.0-posthoc`, with the
capture-policy digest above.

| Excluded mode | Carried field |
| --- | --- |
| `launch` | `measured.overhead.launch_overhead_us` |
| `launch` | `measured.overhead.host_launch_overhead_us` |
| `launch` | `measured.overhead.per_cta_launch_latency_ns` |
| `spill-latency` | `measured.memory.spill_reload_latency_by_count` |

The registered same-device check rejected the measured non-MMA
field. Reading B predicted the FFMA/LOP3 mix rate 11.700454% higher
than measured, beyond the two-sided 10% limit. The field stays
provisional. Keep the rejection and all four carry-overs in the
freeze record, formal evaluation report and device result. The new
permission covers only the v0.3 freeze forecasts and the #66
prediction-only sensitivity analysis. R1, barrier predictions,
parameter selection and tuning remain outside this permission.
The [training profile amendment](v03-training-profile-amendment.md)
records both owners' approval for narrowly scoped historical training
use, effective on merge. Real feature generation requires a separate
approved and merged numerical and execution registration before the tag.
[One-campaign carry-over](../docs/results/analysis/v0.3-rtx4070-carry-over-amendment.md),
[third campaign](../docs/results/analysis/v0.3-rtx4070-profile-capture-attempts.md#third-campaign),
[registered checks and profile receipt](../docs/results/analysis/v0.3-rtx4070-check-results.md)

### GB10

The profile used five valid rounds in all 26 modes. It takes 25
passing modes from the second campaign and carries the 180 values
of `measured.memory.spill_reload_latency_by_count` provisionally
from `0.22.0-posthoc` (the GB10 capture-policy digest above).
Only `spill-latency` failed rule 3, with four flags and three allowed.
Device query and CTA dispatch came from a separate locked session.
The existing GB10 exceptions retain their original scope.

| Exception | Treatment |
| --- | --- |
| L2 rescan bistability, 0.75 to 1.25 times physical L2 | Excluded from rule 3 only, recorded as `bistable_band`. |
| L2 capacity sweep, 0.75 to 2.0 times physical L2 | Excluded from rule 3 only, recorded separately as `l2_near_capacity_unstable`. |
| Low-in-flight cold DRAM | Contiguous reads up to 256 KiB, strided reads up to 384 KiB, and active-SM targets 1 and 2 are excluded from rules 1 and 3. Rule 2 covers every list. The uncertainty covers both observed clusters. |
| Serial 1 KiB spill boundary | The 8, 32, 68 and 128 reload points are excluded from rules 1 and 3. Rule 2 covers every list. This exception did not clear the separate spill rule 3 failures. |

The second campaign used the registered P3a MLP capture option.
Retain the registered per-point clock and per-cycle provenance
and the rule-exception ranges. [GB10 capture protocol](../docs/components/long-launch-capture.md),
[registered exceptions](v03-preregistration.md#profile-and-holdout-freeze-prerequisites),
[second campaign](../docs/results/analysis/v0.3-gb10-second-full-capture.md),
[spill allocation redo](../docs/results/analysis/v0.3-gb10-spill-allocation-redo-result.md)

GB10's formal Plan A check is **not decided**. The full suite fell
one accepted `l2` round short after the permitted supplements. It
never reached rule 3, profile construction or scoring. The field
remains 8.5734 from `8450ba9`, whose historical check also remains
not decided. The earlier **descriptive** Reading B miss of +8.96%
on the mix illustrates the single-rate limitation. It carries no
formal verdict. [Plan A result](../docs/results/analysis/v0.3-non-mma-same-device-check-gb10-plan-a-result.md),
[earlier descriptive check](../docs/results/analysis/v0.3-non-mma-same-device-check-gb10.md)

## Freeze requirements and status at the registration baseline

The status below is as of `1df16bc`. A completed diagnostic report
can document a failed check, a known limit or an unavailable row.
Such a report fulfills a reporting requirement without establishing
that its mechanism passed.

| Requirement or open item | Status and evidence |
| --- | --- |
| Released split, historical novelty audit, candidate space, review and AOT inventory | **Met.** Use the published manifests, released policy digests, eligibility and all configuration rows as registered. Capture history and prediction-fit training are separate inventories. [Release procedure](v03-holdout-release-draft.md#inventory-and-approved-candidate-design), [manifest release](v03-manifest-release.json) |
| Four sealed cohorts with immutable receipts, approved capture and retry chain | **Met for capture.** All four cohorts are sealed. Preserve the original approval chain, failures, retries and separately approved recovery. Opening checks still remain due. [Four-cohort status](v03-preregistration.md#profile-and-holdout-freeze-prerequisites), [RTX 4070 status](v03-rtx4070-holdout-status.md) |
| GB10 profile capture, independent inputs and registered single-mode exception | **Met under the existing exception.** The full-suite record, query and dispatch, counts and provisional spill carry-over remain required. [GB10 profile](../profiles/gb10-0.23.0.json), [campaign](../docs/results/analysis/v0.3-gb10-second-full-capture.md) |
| RTX 4070 independently qualified full-suite profile | **Ordinary requirement unmet.** The existing #66 one-campaign exception already replaces it for this limited use. The other candidate requirements, including the 24 rule 3 passes, independent inputs, bound reduction, assembly, validation and provenance checks, **are met**. The old block from non-MMA is removed by this amendment only. [Candidate rules](v03-rtx4070-freeze-use-amendment.md#candidate-and-mechanism-gates), [capture and checks](../docs/results/analysis/v0.3-rtx4070-check-results.md#capture-qualification-and-carry-over) |
| Non-MMA pass on both devices and resulting profile eligibility | **Unmet and explicitly relaxed by this amendment.** The RTX 4070 rejection and GB10 not-decided results stand. No scorer, threshold, new rate, replacement dataset or fresh run is authorized. [RTX 4070](../docs/results/analysis/v0.3-rtx4070-check-results.md#same-device-non-mma-check), [GB10](../docs/results/analysis/v0.3-non-mma-same-device-check-gb10-plan-a-result.md) |
| Mechanism rechecks | **Reporting met.** Both profile reports are available. Retain every unavailable row, the RTX 4070 independence or cancellation and stability checks, and the spill boundary as carried over and not rechecked on both devices. #66 specifies no separate mechanism pass. [GB10 recheck](../docs/results/analysis/v0.3-mechanism-recheck-gb10-0.23.0.md), [RTX 4070 recheck](../docs/results/analysis/v0.3-rtx4070-check-results.md#descriptive-mechanism-recheck), [baseline](../docs/results/analysis/v0.3-mechanism-recheck-baseline.md) |
| Port-floor decision and RTX 4070 F3 report | **Reporting met.** GB10 chose F3 by the registered comparison. The RTX 4070 F0/F3 recheck failed and is a known limit. #66 already requires publication rather than a pass and keeps the chosen core form. [F3 registration and GB10 result](../docs/results/analysis/v0.3-port-floor-merge-registration.md#result-f3-is-chosen), [RTX 4070 result](../docs/results/analysis/v0.3-rtx4070-check-results.md#f3-port-floor-recheck) |
| F-dep and the `ldmatrix` correction | **Scope decided, control verification pending.** Keep the merged byte correction and omit F-dep by public owner decision. This departs from the F-dep joint-entry condition. Its RTX 4070 test did not run and its v0.3 holdout control is inapplicable. [Owner decision](https://github.com/VirtualGPU/VirtualGPU/issues/27#issuecomment-7265652412), [registered holdout comparisons](#registered-holdout-comparisons) |
| Registered comparison archives and near-L2 reporting | **Independent cross-device qualification unmet.** A form-c pass was never a prerequisite for prediction freeze. The sealed test determines the standing of the existing change, with the registered six geometry flags reported descriptively and the near-capacity uncertainty kept open regardless of the verdict. The separate H7 archives and reporting support are **pending** as applicable. [Preregistration](v03-preregistration.md#prediction-path-inventory), [near-L2 amendment](v03-holdout-near-l2-amendment.md) |
| Spill decision and boundary | **Decision reporting met.** The scorer was not run for either GPU and the decision is not decided. Long-launch boundary validation is **unmet**. #66 already permits the carry-over with these limitations. The v0.3 core uses the static count. The owners moved the two RTX 4070 executed-count tasks to v0.4.0. They gate neither this prediction freeze nor the release. [Owner record](https://github.com/VirtualGPU/VirtualGPU/issues/27#issuecomment-7265733477) [Spill decision](../docs/results/analysis/v0.3-spill-decision-registration.md), [roadmap](../ROADMAP.md#030-close-the-known-model-gaps) |
| Launch and launch-cost work | **Ordinary RTX 4070 launch qualification unmet.** #66 already registers the carry-over and its required disclosure and sensitivity. Fresh WSL diagnosis or replacement measurements are outside the prediction freeze prerequisites and need their own registration. GB10's accepted launch mode uses the ordinary campaign rules. [Freeze-use amendment](v03-rtx4070-freeze-use-amendment.md#effect-of-the-carried-values-on-predictions), [roadmap](../ROADMAP.md#040-data-center-nvidia-ampere-and-hopper) |
| Other mechanism choices | **No additional measurement gate.** R1 stays off and its speed and cross-device gates belong to later work. Keep the stage sync convention with no adopted per-barrier field. Preserve the preregistered exclusions for H5, H1 and the H3/H4 proposals. The measured local-bandwidth results do not authorize replacing estimated fields for this freeze. Record the exact implementation scope in the final freeze. [Roadmap](../ROADMAP.md#030-close-the-known-model-gaps), [registered work outside the core](v03-preregistration.md#registered-work-outside-the-core) |
| Historical baseline fitting and exact implementation freeze | **Pending.** Freeze one learned fit per family, the same coefficients on both GPUs, and the eligible historical training inputs, their digests, feature builders and profile features. Preserve source, device and split, deduplicate the registered repeated sources, and exclude all v0.3 labels. Freeze the final scope, core, frontend, toolchain, source inputs and formal build ID. Existing v0.2 fit artifacts do not establish a v0.3 freeze. [Hardware and baselines](v03-preregistration.md#hardware-and-baselines), [freeze and release](v03-preregistration.md#freeze-and-release) |
| Reviewed prediction-path and score-code binding | **Pending and required before any prediction.** Merge the separate binding PR below. The original capture source and policy binding remains effective. [#66 binding](v03-rtx4070-freeze-use-amendment.md#prediction-profile-and-score-code-binding) |
| Clean tag, official forecasts and #66 sensitivity archive | **Pending.** Create the authorized clean `v0.3-final` tag after the registered prerequisites and binding PR. Generate the three methods for all four cohorts and both regimes, including unsupported and failed rows. Publish `v03-freeze-amendment.json` with UTC and digest bindings for the release, fits, profiles, seals, score code, formal forecasts and sensitivity archive. [Preregistration freeze order](v03-preregistration.md#freeze-and-release), [#66 freeze order](v03-rtx4070-freeze-use-amendment.md#prediction-profile-and-score-code-binding) |
| Opening, scoring and formal release | **Pending, after prediction freeze.** LukeGus must publicly approve opening on issue #27 after publication and identify the exact freeze. The subsequent `validation/v03-label-release.json` on origin/main must bind the same freeze. Verify all frozen inputs and sealed digests on the clean tagged checkout before parsing any label. Score once. The formal release requires separate project-owner approval. [Opening and tag authority](v03-rtx4070-freeze-use-amendment.md#authority-for-opening-and-tagging), [release procedure](v03-holdout-release-draft.md#freeze-scoring-and-opening) |

## Owner disposition of F-dep and the byte correction

ZacharyZcR and LukeGus, as project owners, approved keeping the
`4c70e03` byte correction and leaving F-dep out of v0.3. This departs from the
F-dep registration's together-or-neither condition. The RTX 4070
F-dep test did not run and its separate holdout comparison is
inapplicable. Compare only the two byte accounts with the same
core and with F-dep absent from both arms. The `ld.shared.v4` rate
proxy remains an assumption.
[ZacharyZcR decision](https://github.com/VirtualGPU/VirtualGPU/issues/27#issuecomment-7265652412),
[LukeGus concurrence](https://github.com/VirtualGPU/VirtualGPU/issues/27#issuecomment-7265733477),
[F-dep registration](../docs/results/analysis/h7-fdep-registration.md),
[byte correction](../docs/results/analysis/h7-ldmatrix-registration.md)

## Registered holdout comparisons

The preregistration, near-L2 amendment and the mechanism registrations
give the following inventory. Both cache regimes means warm and
clean-cold under the registered workload protocol.

| Source and reading | Inputs and coverage | Tooling and freeze treatment |
| --- | --- | --- |
| [Official evaluation](v03-preregistration.md#decisions) | The tagged core, roofline with wave quantization and frozen NeuSight-style fit for both GPUs and families in both cache regimes. This archive supplies the decision. | The `v03_score` path reads this one official archive. The v0.2 predictor is tied to its earlier tag. Add the reviewed CPU v0.3 prediction path and freeze the archive before opening. |
| [H7 byte correction](../docs/results/analysis/h7-ldmatrix-registration.md#judged-quantity-on-the-v03-holdout) | Compare the same core with and without the frontend correction, on GB10 and RTX 4070, GEMM and attention, in both cache regimes. Confirmation uses absolute signed median latency error, also by `num_stages` within attention. A rise for attention stage 2 and the ranking metrics are descriptive. | The frontend records TTGIR tile bytes and PTX `ldmatrix` bytes, while the core consumes the selected `bytes_per_cta` only. The owner approved the alternate construction below. Implementation and independent verification remain pending. The existing predictor generates one core row and the scorer has no paired archive or stage-comparison path. The [v0.2 post-hoc replay](../scripts/posthoc_ldmatrix_bytes.py) is earlier evidence. Freeze both arms before opening. |
| [H7 F-dep](../docs/results/analysis/h7-fdep-registration.md#tests) | Conditional on both changes entering v0.3, compare the byte correction alone with the correction plus F-dep. The registered comparison covers both GPUs and families, using the holdout cache regimes. The judged quantity is absolute signed median error by stage, with mean top-five regret and mean tau reported. GEMM loops without SFU or shuffle should have identical chains. The separate v0.2 counterfactual is historical. | **Inapplicable.** F-dep stays out by owner decision, so this control has no archive entry. |
| [Form c](v03-preregistration.md#prediction-path-inventory) and [near-L2 reporting](v03-holdout-near-l2-amendment.md#descriptive-reporting) | The standing of the existing form follows the official four-cohort test. No separate form-c threshold or old-form v0.3 comparison is registered. Report the six named near-L2 cases descriptively from the official predictions in both cache regimes. The preregistration also calls for geometry flags for GB10 cases near the working-set or resident-wave band before label release. | Retain the same forecast rows and eligibility. Record the flags before opening and produce the descriptive breakdown in the report. Earlier wave-rescan, development and v0.2 comparisons use other data. Neither the flags nor the family decisions close the near-capacity issue in design section 9.3. |
| [#66 sensitivity](v03-rtx4070-freeze-use-amendment.md#descriptive-sensitivity-and-freeze-order) | The official RTX 4070 inputs versus twelve launch-value perturbations for GEMM and attention in both cache regimes, with no timing labels. | Create a separate sensitivity archive in the official freeze step. The current v0.3 path does not generate or bind it. Do not substitute its rows for official or H7 comparison rows. |

The F3, spill-decision and boundary, barrier, R1, H7(a), H5, H1,
H3/H4 and same-device non-MMA registrations use other workloads or
microbenchmarks for their comparisons. The v0.3 workload verdict
uses the chosen core and profiles. Their older prediction artifacts
supply no additional variant for the four v0.3 cohorts.
[F3](../docs/results/analysis/v0.3-port-floor-merge-registration.md),
[spill](../docs/results/analysis/v0.3-spill-decision-registration.md),
[barrier](../docs/results/analysis/v0.3-barrier-sync-form-registration.md),
[R1](../docs/results/analysis/v0.3-l1-reuse-model-registration.md),
[H7(a)](../docs/results/analysis/h7-mma-ilp-registration.md),
[H5 and H1](v03-preregistration.md#registered-work-outside-the-core),
[H3/H4](../docs/results/analysis/v0.3-gb10-h3-h4-posthoc.md),
[non-MMA](../docs/results/analysis/v0.3-non-mma-same-device-check-registration.md)

### Owner-approved alternate IR construction

This owner-approved addition fixes the construction and a stricter
archive deadline before the freeze. The original H7 registration
specified neither the construction nor the deadline.
The original registered metric and thresholds stay in force.

For each unambiguously identified NVIDIA Triton operand `smem_load`
with both diagnostic fields, let `B` be its current `bytes_per_cta`,
`P` its `ptx_ldmatrix_bytes_per_cta` and `T` its
`ttgir_tile_bytes_per_cta`. When `P > 0`, set the uncorrected byte
count to `B - P + T`. Both versions of the frontend add the same
plain PTX `ld.shared` charge, so the subtraction preserves that
charge. With `P = 0`, retain `B`. Reject missing expected or partial
diagnostic fields, negative inputs, `P > B`, and ambiguous op
matches. Classify out-of-scope ops by frontend and role before
handling them. An unexplained nonannotated shared load stops the
construction. No other IR field or prediction setting may change,
including the profile, configuration, draws, seed, frontend cache
identity and artifact inputs. Bind the original and alternate IR
digests, the transform code SHA-256 and the modified op inventory.

In the NVIDIA paths, GEMM emits one `smem_load_AB` and attention
emits one `smem_load_QKV` in its modeled pipeline loop. The
frontends add `ld.shared` and `ldmatrix` from the same selected PTX
body. The TTGIR summary uses the first top-level loop and the PTX
summary prefers a backward-branch body with `cp.async`, then the
largest span. Neither summary establishes separate operand ops for
the main and diagonal causal loops. Commit `ae02278` counts both
loops for resource spill allocation but does not split the operand
IR. The frontend changes at `8bd71b4` are Ascend-specific. Prologue
shared stores, regular shared stores and non-Triton frontends fall
outside this workload comparison. Restore the legacy count on the
one modeled causal op. Preserve the existing loop selection and
spill split in both arms. The
comparison only isolates the byte correction. It does not validate
per-loop physical traffic or detect duplication or omission in the
current single-loop model. Multiple diagnosed shared-load ops in
one workload IR stop the comparison.

Before use, pin the legacy formula from the parent of `4c70e03` in
reviewed code with a SHA-256. Compare its byte count against the
registered transform on the same extraction, op by op. Use only
public v0.2 or development fixtures for both devices and families,
with causal and non-causal attention, multiple stage counts, zero
`ldmatrix` and nonzero `ld.shared`. Use fixed extraction fixtures
and explicit synthetic cases where public per-op values are missing.
Verify equal byte counts on the identical frontend summary using the
legacy formula `(summary.smem_load_bytes_per_iter or tile_fallback)
+ loop_ptx_ld_shared_bytes`. Verify that every other IR field is
byte-identical under the same serialization. Require independent
recomputation and report fixture coverage gaps. If the verification
disagrees, stop the freeze and return to review. No formal tool may
depend on an unpublished Git object.

The verification inputs are the GEMM and attention formulas from
`120724401a721cc5fe4f1b090278e98029e07aa6`, and fixed extraction
fixtures with the same summary, fallback geometry, plain PTX shared
loads and original IR supplied to both paths. Cover both target
architectures. Retain each expected byte count, actual converted
count, complete IR diff and input digest. The public
[v0.2 byte table](../docs/results/analysis/h7-ldmatrix-bytes/v02-ldmatrix-bytes.json)
has SHA-256 `2a15b658b3c6b3e022bdb4850932143e82ec2fd7df78eee54f8ba28ddf99e84d`.
It has 324 GEMM and 228 attention summaries per device, with
nonzero plain shared-load bytes in 60 attention summaries per
device and no zero-`ldmatrix` example. Its aggregate values are
auxiliary evidence. The fixed and synthetic fixtures supply the
missing per-op inputs and zero-`ldmatrix` case.

### Near-L2 geometry artifact

The preregistration describes a band of roughly 0.75 to 1.25 times
the 24 MiB physical L2 on GB10 and calls for flags based on
predicted working-set geometry and the target profile. This
supplement fixes a closed interval of 18 to 30 MiB, evaluated for
both existing model quantities below. Keep the six named cases and
nominal FP16 footprints from #29 as a separate descriptive list.

| Quantity | Existing definition and limits |
| --- | --- |
| W1, peak capacity-fit working set | Take the maximum during the prediction of `active_working_set_bytes + spill_l2_pressure_bytes`, with the core's saturating addition. This sum is the input to the capacity factor for global reads and the spill L2-fit calculation in both warm and clean-cold runs. Active tiles follow the modeled scheduling and occupancy over the whole run. The load contribution counts each identical active chunk key once, with sector-rounded row bytes times rows for one step per active chunk. It does not multiply by the trip count or merge overlapping sectors from distinct keys. Spill pressure is the model's persistent maximum overflow footprint, separately added. The warm rescan curve and cross-wave reuse distance are separate decisions. The latter uses the active read-chunk term as a slope without adding spill. |
| W2, total read footprint for warm rescan | `compute_total_read_footprint` sums the largest full stream per chunk key across every CTA and outer trip, without an occupancy or first-wave restriction. A stride-zero stream contributes one step. Other streams use the applicable inner trip count. It uses model sector rounding and exact chunk-key deduplication. It excludes writes, spills and shared memory, and does not merge overlapping sectors of different keys. Report the quantity for both cache regimes, noting that it is used for warm rescan only. |

Neither quantity is a measurement of L2 residency or a union of
tensor sectors. A chunk key includes the tensor, base byte offset,
row shape, row stride and inner-step stride. Keep the two model
quantities separate. Evaluate every declared GB10 GEMM and attention
configuration for warm and clean-cold with the frozen profile and
the nominal prediction. Flag a case if either quantity is in the
closed band for any configuration and record the matching quantity,
configuration and cache regime. Report every footprint, the total
configuration count and all missing, unsupported or uncomputable
rows separately. This includes access maps with explicit blocks that
the core's strided lookup cannot represent. Never treat a missing
quantity as outside the band or substitute a different calculation.

Identify the GB10 resident-wave triplet independently from the
released manifest and published AOT audit's `wave_reference` entries:
`v03-gb10-wave-below`, `v03-gb10-wave-exact` and
`v03-gb10-wave-above`, with 95, 96 and 97 CTAs against a reference
capacity of 96. Report those geometry flags separately from W1,
W2 and the six #29 flags. The interval, parallel metrics,
configuration coverage and flag aggregation are pre-opening
descriptive supplements. No case, eligibility or score changes.
The near-capacity question remains open.

The public prediction interface does not export either this peak
or the warm-rescan footprint. Review a separate diagnostic reader
before the freeze. Reuse the Rust computation or verify each
reproduced quantity exactly against internal Rust values, with
synthetic IR for endpoints, overlap, trip counts, occupancy,
spill and uncomputable cases. Any new diagnostic interface requires
review first and proof of byte-identical official prediction output.
Run those checks on synthetic or development IR before using the
reader. Do not change the official predictor for this annotation.
Publish the configuration-level geometry artifact before labels
with the code, manifest, AOT, IR, profile and result digests.
[Core L2 implementation](../crates/vgpu-core/src/l2/mod.rs),
[original band](v03-preregistration.md#known-limits),
[#29](v03-holdout-near-l2-amendment.md),
[release geometry](v03-holdout-release-draft.md#inventory-and-approved-candidate-design)

### Timing and archive isolation

The H7 registrations prescribe the post-opening comparisons without
an archive deadline. This amendment adds a stricter requirement.
Generate, verify, archive and bind every prediction used by a
registered comparison before any timing label is read. Publish those
bindings with the official freeze. For each applicable comparison,
keep the complete case and configuration inventory, both cache
regimes, failed and unsupported statuses, and any reporting strata.
Bind the exact variant build, IR, profiles, artifacts, settings and
prediction digests. Any method needed to construct a variant must
be reviewed before prediction.

Bind the official forecasts, the twelve prediction-only sensitivity
scenarios, and each applicable registered comparison as separately
identified archives. The formal scorer consumes only the official
forecasts for the verdict. The registered comparison reports use the
same verified label snapshot after authorized opening, with their
own archived inputs. These reports can neither replace formal rows
nor alter eligibility, pass criteria, profile choice or the official
decision. The sensitivity report compares predictions without labels.

## Work required before prediction freeze

No implementation owners are assigned here. A reviewed scope and
binding must precede the final tag, along with the registered
historical training inputs and the two fitted baselines. The formal
build and fit provenance must then bind the tagged inputs before
forecast generation. The freeze is complete only when the archives
are verified and published.

| Order and dependency | Task | Acceptance evidence | Assignee |
| --- | --- | --- | --- |
| 1. Before final scope selection | Record the public H7 scope decision and review the GB10 geometry diagnostics. | Public H7 decision and unrun RTX 4070 test disclosed. Reviewed GB10 method with its footprint scope, test fixtures, input requirements and output schema. | Project owners |
| 2. After the scope disposition and before the tag | Merge the prediction-profile and score-code binding PR and the required comparison support. | Reviewed commit or commits, byte-identical RTX 4070 profile, verified path and digest for each prediction profile, unchanged capture policies and capture source, and passing binding and comparison fixtures. | To be assigned |
| 2. In parallel with the binding work | Review and pin the historical training inventory. | Digest-bound input manifests and source receipts, per-family row census, eligible configurations and regimes, effective sessions and exclusions, deduplication record, and the device and original split for each training row. Include no v0.3 timing labels. | To be assigned |
| 3. After reviewed bindings, scope and inventory | Freeze the exact scope, build and two learned fits. | Reviewed scope and clean authorized `v0.3-final` tag, recorded core and frontend revisions, toolchain and source input digests, formal build identity matching the tag, and GEMM and attention fit digests with frozen feature builders, profile features, transforms and coefficients. Each family uses the same coefficients on both devices. | To be assigned |
| 4. After tagged inputs, builds and fits are verified | Archive and publish the official forecasts and required accompanying comparisons. | Complete cohort and regime coverage, the separately bound #66 sensitivity and all applicable registered comparison predictions, all input and output digests, timestamp and the published freeze record matching the tag. | To be assigned |

The [existing learned fit helper](neusight.py) accepts development
rows only. The v0.3 inventory also calls for already published
historical holdout observations. The fitting work must authorize
those rows through the reviewed historical inventory, preserve their
original splits and prove that v0.3 labels cannot enter training.
[Registered historical inputs](v03-preregistration.md#hardware-and-baselines)

## Work required before formal release

| Task | Status and acceptance evidence | Assignee |
| --- | --- | --- |
| Open and score under the registered procedure | **Pending.** After the verified freeze is public, obtain LukeGus's public approval for that exact freeze and the matching label-release record. Verify the digests before parsing labels. Score once and publish the official results, required comparisons, known limits and release disclosure. | To be assigned |
| RTX 4070 spill counters and dynamic count check | **Moved to v0.4.0 by owner decision.** Neither remains a release gate. The v0.3 core retains the static count and the later results cannot change the frozen forecasts. [Owner record](https://github.com/VirtualGPU/VirtualGPU/issues/27#issuecomment-7265733477), [roadmap](../ROADMAP.md#040-data-center-nvidia-ampere-and-hopper) | v0.4.0 work |
| Authorize the formal release | **Pending.** Obtain separate project-owner approval after the required release work and publish the registered exit report. | Project owners |

## Separate binding PR

Before generating any holdout prediction, independently review and
merge the PR required by #66. Add the exact RTX 4070 prediction
artifact at the path above without editing its bytes. Verify each
prediction profile's path and digest from the tagged tree and bind
them to the formal archive. Introduce a separate score approval on
main after the binding merge. That approval records the reviewed
`score_code_commit`, prediction profile paths and digests and
manifest release digest. Bind the approval digest in the freeze.
Require the score commit to precede the approval and the approval
to be an ancestor of the clean tag. Compare the complete tracked
Python scoring dependency set between the reviewed commit and tag.
Reject later changes to the published approval, even if reverted.
In Git ancestry order require `release.code_commit <=
score_code_commit < approval_commit <= tag_revision < frozen_at <
opened_at` and `plan_commit < approval_commit`. A strict edge
requires distinct commits. The tag must contain the exact approval.
Require full history and exactly one addition of the fixed approval
path on the first-parent history of pinned origin/main. Reject
edits, deletions, renames or reintroductions. If the approved code
changes, stop for a separate owner-approved procedure without
editing or replacing the approval. The approval also binds the
applicable control IDs, which under the H7 decision comprise only
`ldmatrix`. Forecast digests are bound in the later freeze.

Review the full tracked Python dependencies of prediction and of
scoring and reporting separately, including lazy and relative
imports and package initializers. Bind both sets to the approved
commit. Unresolved dynamic imports require a reviewed fixed mapping.
The native core, frontend build and toolchain retain their formal
build, tag and digest checks.

Today [`verified_freeze`](v03_score.py) hardcodes
`profiles/{device}.json` and uses the earlier manifest release's
`code_commit` for its scoring-code comparison. Change the scoring
binding while retaining the released capture chain and its
capture-policy checks. Bind and verify the three archive roles in the
[comparison inventory](#registered-holdout-comparisons) and reject
role, identity or digest substitution before reading any label. Keep
the comparison output outside the formal verdict.

Verify published ancestry and opening, the clean tag, formal build and
score approval, the profiles and fits, then the identity, completeness
and digests of every prediction archive. Each role and ID must be
distinct, with exact required control coverage and distinct in-root
files. Reject symlink paths and file aliases, including hard links.
Check opened file identities and compute the digests and parse the
archives from the same opened files. Verify the seal records and all
report hashes before parsing any timing labels.

Atomically create and sync a write-once scoring marker after those
checks and before the first timing parse. Use the fixed scoring-root
marker for that freeze, independently of the output location. Bind
the freeze, release, opening and score approval, the code and tag,
each report digest and the official output identity. Parse the
verified snapshot once. Publish the official result using a synced
temporary file and `os.link`, which fails with `EEXIST` if the
destination exists. Unlink only the temporary link, then sync the
file and directory. Verify hard-link support before parsing labels.
After interruption, a destination with the published result remains
valid for inspection. If both names exist, their matching device and
inode identify a completed link before temporary-link cleanup. Start the control
report only afterwards, with the same verified snapshot and without
access to the official destination through the reporting interface.
The sensitivity report receives predictions only.

An existing marker blocks a second invocation. Preserve the marker,
temporary outputs and logs if execution stops before publication.
Report the interruption and possible prior timing parse. Recovery
requires separate public owner approval and the identical tag,
code, frozen inputs and report digests, with a record of prior
parsing and how temporary outputs are handled. Provide no general
recovery switch. The local marker constrains the official entry
point and does not establish that no copy or alternate reader exists.

Cover the binding with CPU fixtures for changed profile bytes, path
substitution, policy/prediction swaps, missing or mismatched score
commits, an unclean or different tag, and swapped or mismatched archive
digests. Retain the existing tests for the capture approval chain
and opening order. These are future implementation steps. This
amendment adds no code, profile artifact, tag or prediction.

## Sensitivity and decisions

Keep all twelve #66 launch sensitivity scenarios on RTX 4070 GEMM
and attention, warm and clean-cold. Scale each of the three carried
launch values separately by 0, 0.25 and 4, then scale all three
together by those same factors. Hold all other fields, uncertainty,
model, IRs, cases, draws and historical fit coefficients fixed.
Freeze the sensitivity archive with the official predictions before
opening. Report latency, ranks, shortlists and pair prediction
changes without labels. Keep the spill table fixed, disclose the
absence of a reliable perturbation range and identify forecasts
that use spill. Sensitivity has no effect on the official forecast,
case inclusion, model choice or verdict. [#66 sensitivity rules](v03-rtx4070-freeze-use-amendment.md#descriptive-sensitivity-and-freeze-order)

The four cohorts, manifest eligibility, hardware-eligible oracle,
warm and clean-cold regimes and scoring remain as registered. Both
families and both cache regimes must pass on a device. Keep the
median Kendall tau-b margin of at least 0.05 over each baseline,
mean top-five regret at most 1% and at most 0.5 percentage points
above either baseline, and the missing-core-shortlist rule. Pair
judgments use the existing 5% resolution band. Publish the registered
per-case and aggregate metrics and status counts.
[Registered decisions](v03-preregistration.md#decisions)
