# v0.3 historical training profile scope and freeze order

**Status: scope and freeze order approved by both project owners.** [LukeGus selected option A and requested an
explicit use extension](https://github.com/VirtualGPU/VirtualGPU/pull/89#pullrequestreview-6106343961),
then [confirmed the intended sequence and the carry-over use note,
including the launch term in the target](https://github.com/VirtualGPU/VirtualGPU/issues/27#issuecomment-7267801271).
[ZacharyZcR approved option A, the use extension, the sequence and its
clarification, and the R1 pause until v0.3 scoring](https://github.com/VirtualGPU/VirtualGPU/issues/27#issuecomment-7267852709).
After the conflict in #83 was posted publicly, [LukeGus explicitly
agreed to the clarification](https://github.com/VirtualGPU/VirtualGPU/issues/27#issuecomment-7267875979).
The owners approved the scope and freeze order before any v0.3
holdout prediction, label reading or fit. This amendment grants
no authorization to generate training features, fit, tag, predict,
open labels or release. Before the tag and any real feature
generation, merge a separate numerical and execution registration
approved by both owners. Without it, the run cannot proceed.

## Scope and profile bindings

Use the same device profile bytes for historical feature construction and
official prediction. The training profiles are the tagged
prediction inputs already specified in the
[freeze conditions](v03-freeze-conditions-amendment.md).

| Device | Tagged path | SHA-256 |
| --- | --- | --- |
| GB10 | `profiles/gb10-0.23.0.json` | `f5fa8ecccc7900bf409a2c06f6119fd57c1c915c5d97d537d152335612ab0006` |
| RTX 4070 | `validation/v03-prediction-profiles/rtx4070-carry-over.json` | `507149c3f2a56d38eff34eba1561a7a445eb9a35b0b3f1e17c22ab874a84d021` |

After this amendment merges, the RTX 4070 profile can be used to
generate features for the registered historical observations on that
device in the nine-cohort inventory and for the two resulting fits, one
GEMM fit and one attention fit. The separate registration and run
authorizations still apply. Keep the prior forecast and #66
prediction-only sensitivity permissions. R1, barrier, parameter selection,
tuning and changes to the core remain outside this permission. Keep the
carry-over profile at its registered path outside `profiles/` and retain
the released capture-policy profiles unchanged.

This follows v0.2's use of the same profiles in training and prediction.
The [v0.2 fit](v02-frozen-fit.json) and
[forecast freeze](v02-freeze-amendment.json) agree for every cohort:
GB10 used `6f4c9340e206cc60d05e7557a5acdffd2610e6778ac360ccc22faeb61bc542a1`
and RTX 4070 used
`3bb13b7307eabb803465a05cbcd939b78a6252bb2c54f3dc761c069ac2a8ed91`.
Aligning profiles also aligns the hardware features, resource floors,
and device launch terms used to construct the historical targets with
the corresponding predictors. Choose and bind the pair before fitting.
Do not fit both options for comparison or change profiles after seeing
the coefficients.

## Carry-over effects on training

The RTX 4070 profile still contains four provisional values derived
from the earlier capture-policy profile as documented in
[#83](v03-freeze-conditions-amendment.md#rtx-4070) and the
[carry-over registration](../docs/results/analysis/v0.3-rtx4070-carry-over-amendment.md).
The registered same-device non-MMA check still rejected the measured
field, with the Reading B prediction 11.700454% higher than the
measured FFMA/LOP3 mix rate. The field remains provisional. Preserve
those disclosures in the fit evidence and formal freeze and results.
See the [registered results](../docs/results/analysis/v0.3-rtx4070-check-results.md#same-device-non-mma-check).

The [GEMM builder and fit](neusight.py), [attention builder](attention_baseline.py)
and [residency calculation](baseline.py) give the following direct
dependencies.

| Carried field | Effect on the feature vector, floor and target |
| --- | --- |
| `measured.overhead.launch_overhead_us` | Both builders convert this to `TileFeatures.launch_ns`. It is outside the feature vector and the per-wave compute/memory floor, but is the additive kernel floor term and is subtracted from measured latency before the inverse-efficiency target is formed. It can change which targets hit the clamp, and can change the intercept and coefficients. |
| `measured.overhead.host_launch_overhead_us` | Neither builder nor the fitter reads this field. It supplies no feature, floor or target term. |
| `measured.overhead.per_cta_launch_latency_ns` | This is a core launch-phase input. The historical feature builders and fitter do not use it for residency, waves, floors or targets. |
| `measured.memory.spill_reload_latency_by_count` | The core uses the reload table. The baseline builders use artifact registers and shared bytes for residency and have no input from the spill reload table in their features, floors or targets. |

The non-MMA issue-rate field is also outside the tile features and
target floors. Both builders use the profile's FP16 MMA rates
selected by the artifact's instruction shape. The profile supplies
other inputs used by both builders, including residency limits and
memory rates. A change in such an input can alter feature normalization
or the target floor. The approved use retains all profile bytes
and does not use observed fit coefficients to calibrate the profile.

[#66](v03-rtx4070-freeze-use-amendment.md#descriptive-sensitivity-and-freeze-order)
keeps the final historical coefficients fixed. Its existing twelve
prediction-only scenarios do not measure how perturbing carried
values during training would affect the fitted coefficients.
No new scenario or training sensitivity fit is part of this amendment.

## Clarification of the freeze order

The [opening paragraph in #83](v03-freeze-conditions-amendment.md#work-required-before-prediction-freeze)
says:

> A reviewed scope and binding must precede the final tag, along
> with the registered historical training inputs and the two fitted baselines.

Item 3 of the same table is titled "Freeze the exact scope, build and
two learned fits." Its acceptance evidence groups the clean authorized
tag, the matching formal build identity and the two fit digests.
The [preregistration](v03-preregistration.md#freeze-and-release) says
"At the clean release tag `v0.3-final`, freeze the model, frontend,
toolchain, profiles, scoring implementation and both baseline fits."
[#66](v03-rtx4070-freeze-use-amendment.md#authority-for-opening-and-tagging)
likewise places the historical fits at the clean `v0.3-final` revision.
These directions were [compared publicly in #27](https://github.com/VirtualGPU/VirtualGPU/issues/27#issuecomment-7267821431).

The agreed clarification supersedes only the opening paragraph's
requirement for the **fitted results** to precede the tag. The
binding comes first, then the tag, then the fits on its formal
build, then predictions. The reviewed scope, historical inputs,
profile bytes, fitting and feature code, row and feature order, and
settings must all be merged and fixed before the tag. The fit bundle
names the tag commit, tag object and formal build identity. Its bytes
are generated after tagging and its SHA-256 is bound later by the
prediction freeze. The tagged tree contains the inputs and code, so
neither the tag nor the independent score approval needs the fit
output or its SHA-256. All other #83, #66, #86 and preregistration
requirements continue to apply.

## Fixed fit and execution order

Retain the [audited inventory](v03-historical-fit-inventory.md) of
4,740 rows across nine cohorts, with the original splits, effective
reports, and cache regimes. The 2,692 indexed v0.2 feature rows remain
verification evidence. Rebuild the v0.3 feature matrix using the
permitted profiles and the reviewed raw feature sources. Keep v0.3
holdout predictions and timing labels outside these training inputs.

For reference, [the v0.2 implementation](neusight.py) computes
the target as
`log(max(((measured_ns - launch_ns) / waves) / wave_floor_ns, 1.0))`.
The two divisions run in that order. v0.2 normalizes features by
their mean and population standard deviation, replaces a zero
standard deviation with one, and uses ridge penalty 1.0. Retaining
these numerical choices is a proposal for the separate registration.
The approvals recorded here cover the profile pair, its additional
uses and the order, including the disclosure of the launch term's
effect on the target.

1. Merge this scope and order amendment and the separately approved
   numerical and execution registration. Merge the reviewed
   historical inputs and fitting implementation, the exact prediction
   and training profiles, the scorer, and the binding code. Fix all
   settings, profile and tooling references and fixture checks
   before tag authorization.
2. Publish the independent score approval for the reviewed score
   code, released manifest, profile references and registered
   control IDs. Require Git ancestry
   `release.code_commit <= score_code_commit < approval_commit <= tag_revision < frozen_at < opened_at`
   and `plan_commit < approval_commit`. The approval path appears
   once as an addition on the first-parent history of main and is
   immutable. The score approval contains no fit output reference.
3. Complete all other registered prerequisites. Independently
   verify the H7 ldmatrix transformation on public inputs and finish
   the near-L2 implementation and byte-for-byte comparison on
   public inputs before the tag. Obtain separate authorization and
   create the clean `v0.3-final` tag. Verify the tagged profiles and
   fitting code, approved registration and formal build identity.
4. Under separate authorization, build the ordered feature matrices
   for both families from the bound historical observations on that
   tagged build. Freeze their input references and SHA-256 digests.
   Obtain independent verification before preparing the second
   authorization. This stage stores the target inputs.
5. With a separate authorization naming the verified matrix
   digest, fit GEMM once and attention once on the same tagged
   formal build and in the same numerical environment. Independently
   verify both results, and publish the complete fit bundle and
   evidence before generating predictions.
6. Under the separate authorization for prediction, bind the fit
   SHA-256 along with the official forecasts, registered ldmatrix
   control, twelve #66 prediction-only sensitivity scenarios and
   #86 failure and coverage receipt. Publish the independent GB10
   geometry artifact with W1/W2, the resident-wave triplet and the
   #29 cases reported separately. All are bound before labels are
   opened. The existing opening, scoring and release gates apply.
