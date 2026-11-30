# v0.3 historical training input inventory

The historical timing reports and row census have been verified.
The feature input bindings, fitting code and both v0.3 fits remain open. Source eligibility
comes from the [v0.3 baseline registration](v03-preregistration.md#hardware-and-baselines).
The [novelty inventory](v03-holdout-history.json) supplies manifest
identities and shape exclusions. Its broader coverage does not
authorize every source for training.

| Family | Device | Registered source and preserved split | Required evidence |
| --- | --- | --- | --- |
| GEMM | RTX 4070 | M2 development, original warm and replacement clean-cold | The original warm and distinct clean-cold replacement reports. Preserve both sets of digests and the replacement audit. Keep the original cold samples out. [M2 audit](m2-audit.md) |
| GEMM | RTX 4070 | Phase 1 workload holdout | Original eligible report bytes, public seal and any effective-session receipts. The public scores and baseline notes provide provenance cross-checks. [Phase 1 report](phase1-holdout-report.md) |
| GEMM | GB10 | Phase 2 primary development and secondary holdout | Both original cohorts, with their published identities and effective report inventories. Omit the separate Phase 2 TMA diagnostic. [Phase 2 registration](phase2-preregistration.md), [report](phase2-gb10-report.md) |
| GEMM | RTX 4070 and GB10 | v0.2 GEMM holdouts | Use each device's separate workload manifest and original split. Verify the effective attempts against the published v0.2 seal and retry chain. [v0.2 GEMM manifest](v02-gemm-holdout.json), [v0.2 registration](v02-preregistration.md) |
| Attention | RTX 4070 | Phase 4 development | Original eight development cases, compiled configuration eligibility, valid sessions and both regimes. [Suite](attention-suite.md), [development evidence](../docs/results/analysis/attention-development-diagnosis.md) |
| Attention | RTX 4070 | Phase 4 holdout reused for v0.2 | Map both evaluation references to the same original reports. Include each effective case and configuration once per cache regime. [v0.2 attention manifest](v02-attention-holdout.json), [v0.2 registration](v02-preregistration.md) |
| Attention | GB10 | v0.2 attention holdout | Original GB10 case inventory, AOT eligibility and effective sessions from the released v0.2 evidence. [v0.2 attention manifest](v02-attention-holdout.json), [v0.2 freeze evidence](v02-freeze-amendment.json) |

## Authorized timing report copy

The fixed historical input copy contains 261 reports and the
historical training indexes. Its `SHA256SUMS` digest is
`e0128ad31f379973ea23bc06572dd1040bf4a348670bae1c04ee05dffd26c79b`.
The [input verifier](v03_historical_inputs.py) checks the manifest
digest, each listed file and the complete report set. It verifies
bytes again on read and rejects v0.3 paths below the caller-supplied audit root.
The independent census binds the same report manifest and an audit
manifest with SHA-256
`663fff3cba7bbc53e983f5635ce42b08239397c818bf2577fbd9e45560dc040c`.

| Source | Device | Original split | Reports | Valid rows | Excluded rows | Valid samples | Public binding |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| M2 | RTX 4070 | development | 54 | 510 | 0 | 15,300 | [M2 audit](m2-audit.md), GEMM training index |
| Phase 1 workload | RTX 4070 | holdout | 27 | 648 | 0 | 19,440 | [Seal](holdout-seal.json), `14df3e947b38ea7f7cd9cda9be0ad7bcad33213b75506379ef9e47575f293ce9` |
| Phase 2 primary | GB10 | development | 27 | 510 | 0 | 15,300 | [Phase 2 seal](phase2-gb10-seal.json), `d9a883e0335932673ae93692d65c19eb4ea87f67de9eac5a66e80d08be09651c` |
| Phase 2 secondary | GB10 | holdout | 27 | 648 | 0 | 19,440 | Same Phase 2 seal, secondary cohort |
| Phase 4 development | RTX 4070 | development | 24 | 376 | 80 | 11,280 | [Suite](attention-suite.json), `a1273886f7d48505f90191ce0bbf2df74dd6f9707fe9089551c2e15347ff5cfe`, attention training index |
| Phase 4 and v0.2 attention, reused once | RTX 4070 | holdout | 24 | 376 | 80 | 11,280 | [Seal](attention-holdout-seal.json), `b060f0e9c07dbe8b4df71fcc3135dd3cc8f3c3e3744b60e55865d971267ff9b0` |
| v0.2 GEMM | RTX 4070 | holdout | 27 | 648 | 0 | 19,440 | [Seal](v02-rtx4070-gemm-seal.json), `dd4fb9224bc9502c47b402e12bbceb53a525475089a2ed76dbd376242c710213` and [retry](v02-rtx4070-gemm-retry.json), `c892cc40341263493818806439a9ac4a149a93afc95b231862b6d6f5c80ac0cb` |
| v0.2 GEMM | GB10 | holdout | 27 | 648 | 0 | 19,440 | [Seal](v02-gb10-gemm-seal.json), `64bfa751147d7442fc68210d859b10ad813368a3bd9d6445ec084514f4bce975` |
| v0.2 attention | GB10 | holdout | 24 | 376 | 80 | 11,280 | [Seal](v02-gb10-attention-seal.json), `f1e8b555998a39423a053839d7bc9c0e1737a04313fb08c133a69de73bee4a8a` |

The 4,740 valid rows comprise 3,612 GEMM and 1,128 attention rows,
with 142,200 valid samples. Each row is the median of 30 samples
from three effective sessions with ten blocks. The 240 excluded
rows are launch failures, 80 in each of the three attention cohorts.
M2 contributes 255 original warm rows and 255 replacement clean-cold
rows. Its original cold samples are excluded. The RTX 4070 GEMM
retry replaces the failed session 2 with
`d2670a0c060f85ea6808acbece7c50c2c411bcb15aa19ebdb8b01dec763efc22`.
The reused attention holdout contributes one set of rows. The same
workload on two devices remains two sets of observations.

The old indexes recorded in [v02-frozen-fit.json](v02-frozen-fit.json)
bind all 2,692 historical medians and sample counts with exact
agreement in the independent recomputation.

| Publicly bound historical artifact name | SHA-256 | Verified medians |
| --- | --- | ---: |
| `results/v02-freeze/gemm-training-inputs.json` | `c7924ebec9810b5e112e5df6d76cde48126f175d7905295734db152e2a5323ca` | 2,316 |
| `results/v02-freeze/attention-training-inputs.json` | `7940bd244e576fd0efe24aee96659e0bc7c8d47e83efa603aa4f3fc6bb3ec819` | 376 |
| `results/v02-freeze/fit_historical.py` | `5e59841dc99116f0109e233cf2c67f3d53e8204ffc14ffb961b33a6b9153f65e` |  |

## Feature sources

The [GEMM builder](neusight.py) derives work, footprint and tile features
from M/N/K and the config tile, warps, stages and group size. The
[attention builder](attention_baseline.py) takes batch, query and KV
head counts, sequence length, head dimension, causal status, block M/N,
warps and stages. Both use the actual MMA instruction shape to select
a profile rate, and launch resources to calculate wave occupancy and
the latency floor. Inputs include registers per thread and total shared
bytes. The cache regime supplies the warm feature and modifies the
compulsory-read term. Both builders also need the device profile's
resource capacities, MMA rates, L2 size, L2 and DRAM read rates, and
launch overhead. Each row retains its original split.

| Source | Verified input and feature check |
| --- | --- |
| M2 development | Shape and resource fields from effective reports. Decode tile, warps, stages and group from the configuration key. Use the GEMM index to verify key geometry and full old feature replay for 510 rows. |
| Phase 1 workload holdout | Same GEMM sources and checks for the 648 rows bound to the Phase 1 seal. |
| GB10 Phase 2 primary | Same GEMM sources and checks for the 510 primary development rows, using the indexed GB10 profile for the replay. |
| GB10 Phase 2 secondary | Same GEMM sources and checks for the 648 secondary holdout rows, using the indexed GB10 profile for the replay. |
| Phase 4 attention development | Workload and resources from effective reports with geometry verified by the public [attention suite](attention-suite.json). Infer the old MMA shape from the pinned historical profile and builder, then check all 376 tiles against the attention index. |
| v0.2 RTX 4070 GEMM | Effective reports and [v0.2 GEMM manifest](v02-gemm-holdout.json), SHA-256 `cb00b72be7bf31815b68649dfe1065e9721ae20bd2930cfb219896133a354365`. Verify report tile and warps against the key and manifest. Use the matched public IR resource and MMA data, including the effective retry. |
| v0.2 GB10 GEMM | Same manifest and checks against the separate GB10 effective reports and public IR. |
| Reused RTX 4070 attention holdout | Effective reports and [v0.2 attention manifest](v02-attention-holdout.json), SHA-256 `c5bd04c81ac3469a1e089a1b71ac32d6746d07c2be8bd7f3f765f4556e4f7aea`. Verify workload, block geometry and report warps and stages. Use the matched public IR for resources and MMA shapes. |
| v0.2 GB10 attention | Same manifest and checks against the separate GB10 effective reports and public IR. |

The [v0.2 predictor](v02_predict.py) regenerates attention IR, checks
artifact identity and reads the MMA instruction shapes from its modeled
pipeline ops. For all four v0.2 cohorts,
`ir/<cohort>/<case>/<config>.json` resolves through the
[public v0.2 IR census](../docs/results/analysis/v0.3-r1-speed-ir-sha256.tsv)
with SHA-256 `0e035af50243427b72bc74af85efe9061854f20928c52bef6c465dc0beadb264`.
The census binds 1,104 exact file keys and digests. The
[historical feature adapter](v03_historical_features.py) requires the
existing JIT and IR artifact checks and obtains the instruction shapes
from the matched IR. All 324 eligible configurations per GEMM cohort
and 188 per attention cohort matched, covering 3,072 eligible report
configuration records. Each attention cohort also has 40 public IRs
whose report configurations are `launch_failed`. Those 80 IRs account
for inventory coverage only and are excluded from feature construction
and fitting. The public v0.2 IRs cover the four newer cohorts and none
of the older training-index keys. GB10 reports carry six workload fields
in `shape`, ordered as batch, query heads, KV heads, sequence length,
head dimension and causal flag. The adapter requires the manifest's
named fields and the IR's named fields to agree with that array.
RTX 4070 cases resolve through the SHA-bound `validation/attention-suite.json`
reference in the v0.2 manifest. A missing or altered suite is an error.

The seven GEMM sources use reports with explicit tile, warps, registers,
shared bytes and MMA shape `16x8x16`. The four older cohorts encode
stages and group size in the `m{}n{}k{}-w{}-s{}-g{}` configuration key.
Check tile and warps against the report and all six geometry components
against the index's `values[6:12]` using the exact base-2 logarithms.
Replay the old builders and compare every feature value, the wave floor,
wave count and launch time with the old indexes before constructing any
new features. Old AOT files and old materialized manifests are outside
this input plan.

For Phase 4 attention development the reports lack MMA shapes. The
v0.2 fit identifies commit `e70824b9c3ea5d6818a5bef306ee21c9e5d2d74a`.
Its attention builder is byte-identical to the current source, with
SHA-256 `219805284419f7947da074374872b5a3cadea0827f41032e16fa7499aa7fddd9`.
In that version `target_rates` requires exactly one MMA shape and a
nonempty curve for its FP16 key. The RTX 4070 profile bound to the
successful fit has only the `16x8x16` curve in that class. This pins the
shape for those rows when the resources, suite geometry and original
profile reproduce all indexed values, floors, wave counts and launch
values exactly. An absent curve, version mismatch or replay mismatch
stops feature preparation. No new IR extraction enters this plan.
The old-index replay is a verification step. The independent feature
audit is bound by SHA-256
`135bc5c75664ab2a06f40fd411604fd273860102522aeba59565cd82b26425f9`
and reproduced all 2,692 old feature rows exactly. The final training matrix
will use only features rebuilt with the approved training profiles.

## Training profile and proposed fit protocol

The [baseline registration](v03-preregistration.md#hardware-and-baselines)
requires a fixed feature inventory and one fit per family, using the
same coefficients on both devices. It leaves the training profile
versions unspecified. Both owners must choose the profile pair in
advance, before any fitting or comparison of fitted outcomes.
[LukeGus selected option A](https://github.com/VirtualGPU/VirtualGPU/pull/89#pullrequestreview-6106343961)
and requested an explicit permission extension. Both owners approved
option A and the sequence recorded in the
[training profile amendment](v03-training-profile-amendment.md).
The new uses take effect on merge of that amendment. A separate
numerical and execution registration must be approved and merged
before the tag and any real feature generation. Neither profile
option has been used for a v0.3 fit.

| Candidate | Profiles and implications |
| --- | --- |
| A. Match official prediction profiles | GB10 `profiles/gb10-0.23.0.json`, `f5fa8ecccc7900bf409a2c06f6119fd57c1c915c5d97d537d152335612ab0006`. RTX 4070 `validation/v03-prediction-profiles/rtx4070-carry-over.json`, `507149c3f2a56d38eff34eba1561a7a445eb9a35b0b3f1e17c22ab874a84d021`. This keeps the training feature and target floors aligned with inference. Historical feature generation is outside the explicitly permitted forecast and sensitivity uses of the RTX 4070 profile in [#83](v03-freeze-conditions-amendment.md). This option requires a registered extension of that permission. |
| B. Use the indexed v0.2 profile pair | Named `profiles/gb10.json` and `profiles/rtx4070.json` at `e70824b9c3ea5d6818a5bef306ee21c9e5d2d74a`, with respective SHA-256 `6f4c9340e206cc60d05e7557a5acdffd2610e6778ac360ccc22faeb61bc542a1` and `3bb13b7307eabb803465a05cbcd939b78a6252bb2c54f3dc761c069ac2a8ed91`. The base registration does not preclude this explicitly bound historical snapshot, and the RTX 4070 carry-over permission stays intact. The regressor would train against different hardware feature distributions and launch or wave floors from those used in prediction, changing both feature normalization and the fitted inverse-efficiency target. Rebuild all sources consistently with that pair if chosen. |

Recommend A after explicit registration because one per-device profile
semantics would cover feature generation and inference. Reject choosing
the pair after seeing either fit. The older indexes and coefficients
supply verification evidence only. The #66 sensitivity report keeps
the final historical coefficients fixed.

1. Confirm the input checks and the training-profile choice.
   Review the authorized sources and pin their digests, the feature code,
   both training profiles, the fitter and runtime before generating fits.
2. Produce and bind the sorted source, device, case, config and regime
   inventory with original splits, report digests, effective sessions,
   exclusions and medians. Verify the 4,740-row census. Exercise missing
   and extra inputs, split preservation, retry and M2 replacement,
   source deduplication and feature validation with synthetic fixtures.
3. Freeze the feature matrix and per-row floor, wave and launch values
   using the approved builders and profiles. Pin the target transform,
   normalization and ridge penalty before fitting. The candidate keeps
   the existing inverse-efficiency target and historical ridge penalty
   of 1.0, subject to plan review.
4. After audit and separate authorization, fit each family once.
   Bind outputs and the exact code, inputs, features, profiles,
   coefficients and runtime. Keep the resulting coefficients fixed
   for both devices and the #66 sensitivity scenarios.
   [Freeze conditions](v03-freeze-conditions-amendment.md#work-required-before-prediction-freeze)
