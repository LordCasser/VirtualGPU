# v0.3 numerical and fitting execution rules

**Status: approved.** Both project owners approved these rules
before merge. The [training profile and freeze order amendment](v03-training-profile-amendment.md)
already establishes the profile pair, permitted uses and order. This
proposal specifies how to build, check and bind the historical fits within
that scope. It grants no authority to use real inputs, fit, tag, forecast,
open labels or score. Technical review and stage authorization are
separate from approval of this registration. This text records the
[four decisions confirmed on November 30, 2026](https://github.com/VirtualGPU/VirtualGPU/pull/96#issuecomment-7284436128)
and the [December 3 choice for failure reasons](https://github.com/VirtualGPU/VirtualGPU/issues/27#issuecomment-7385333998).
Both owners approved the complete registration:
[LukeGus](https://github.com/VirtualGPU/VirtualGPU/pull/96#pullrequestreview-6191752815)
and [ZacharyZcR](https://github.com/VirtualGPU/VirtualGPU/pull/96#issuecomment-7418891762).

Introduce this file once on the first-parent history of main using
the path-state rule below and keep its bytes unchanged after merge.
Before merge, both owners must approve the substantive rules that
will be merged. The final file must remove "Proposed" from its title,
update its status, record each decision made in this registration
and link to both owners' public approvals. For each of the eight
items assigned to a code PR, record only the owners' agreement to
delegate it to that PR. The PR must record its own decision by its
registered deadline. If the substantive rules change, obtain renewed
review and approval. The approval records need no SHA of the final
file itself.

## Input rows and serialization

Preserve the registered sources, exclusions and original splits in the
[historical inventory](v03-historical-fit-inventory.md). Use only the
registered copy, public manifests, suite, history, seals and retry receipt,
the bound public IR index and IR, and pinned historical profiles and code.
The historical holdout observations in that inventory are eligible with
their original split. Exclude v0.3 holdout observations, unregistered
sources, failed or excluded rows and raw label fields from the matrix.

| Source | Family | Device | Original split | Reports | Rows | Session and case authority |
| --- | --- | --- | --- | ---: | ---: | --- |
| `gb10-phase2-primary` | GEMM | GB10 | development | 27 | 510 | Primary partition of the [Phase 2 seal](phase2-gb10-seal.json) and public history. |
| `gb10-phase2-secondary` | GEMM | GB10 | holdout | 27 | 648 | Secondary partition of the same seal and history. Exclude the diagnostic cohort. |
| `gb10-v02-gemm` | GEMM | GB10 | holdout | 27 | 648 | [GB10 GEMM seal](v02-gb10-gemm-seal.json) and [GEMM manifest](v02-gemm-holdout.json). |
| `rtx4070-m2-development` | GEMM | RTX 4070 | development | 54 | 510 | [M2 runbook](README.md#run-the-m2-development-sweep), [reader](experiment.py) and [replacement audit](m2-audit.md). Original warm and replacement clean-cold each contribute 255 rows. |
| `rtx4070-phase1-workload` | GEMM | RTX 4070 | holdout | 27 | 648 | [Phase 1 seal](holdout-seal.json) and public history. |
| `rtx4070-v02-gemm` | GEMM | RTX 4070 | holdout | 27 | 648 | [RTX 4070 GEMM seal](v02-rtx4070-gemm-seal.json), GEMM manifest and [effective retry](v02-rtx4070-gemm-retry.json). The authorized retry replaces only the failed session 2 in its original slot. |
| `gb10-v02-attention` | Attention | GB10 | holdout | 24 | 376 | [GB10 attention seal](v02-gb10-attention-seal.json) and inline cases in the [attention manifest](v02-attention-holdout.json). |
| `rtx4070-attention-development` | Attention | RTX 4070 | development | 24 | 376 | [Attention suite](attention-suite.json), [runner](attention_runner.py) and bound old attention index. |
| `rtx4070-attention-holdout` | Attention | RTX 4070 | holdout | 24 | 376 | [Attention seal](attention-holdout-seal.json) and attention manifest's SHA-bound suite reference. Count the reused Phase 4 and v0.2 observations once per regime. |

For each row bind three effective report SHA-256 values in numbered
session order, 1, 2, 3. The file slot determines order, independently of
internal session ID or digest order. The M2 original and replacement
directories each have their own sequence. Use only warm observations
from the first and cold observations from the second. For Phase 4
development, runner slots map to seeds 101, 102 and 103. Use three sessions
of ten eligible blocks to compute each median. For each declared
attention configuration, read the status from all three effective,
SHA-bound reports. Require those statuses to agree and to be either
`ok` or `launch_failed`. A missing status, disagreement or any other
status stops preparation. Determine exclusions from the report bytes.
The old index and the IR inventory are cross-checks. Each of the three
attention sources must have exactly 40 failed case/configuration pairs
and 376 retained rows, 188 per cache regime. The 40 failures in each
source exclude 80 rows across the two regimes, or 240 excluded rows
in total. The producer and independent checker each
reconstruct the exact nine counts and the 3,612 GEMM and 1,128 attention
keys. The 268-member manifest lists 261 reports and seven other members:

- `build_list.py`
- `copy-log.json`
- `copy_reports.py`
- `report-list.json`
- `index/attention-training-inputs.json`
- `index/fit_historical.py`
- `index/gemm-training-inputs.json`

These names describe the bound manifest. They do not establish public
availability or review of the member contents. The public evidence
does not identify every report directory. The producer and checker
code PRs must independently specify and review exact directory
templates for deriving report names from source, case and numbered
session. Include the reviewed implementations in the tag. Before
opening any report in the copy, verify the manifest's registered
SHA-256
`e0128ad31f379973ea23bc06572dd1040bf4a348670bae1c04ee05dffd26c79b`
and compare the complete generated name set with its parsed names.
Directory enumeration rejects missing or extra entries and does not
select inputs. Verify each permitted member's bytes on read.

Group records by the outer family, GEMM then attention. This proposal
fixes Python string tuple order on `(source, case_id, config_id, cache)`
within each family, independently of the old indexes' row order.
Require strictly increasing keys without ties, normalization or locale
ordering. Retain `device` and `original_split` and verify against the source.
A matrix row contains exactly `source`, `device`, `original_split`,
`case_id`, `config_id`, `cache`, `sample_count`, `measured_ns` and `tile`.
The tile keys are `values`, `wave_floor_ns`, `waves` and `launch_ns`.
Require finite binary64 floats for features, measured median, floor and
launch. Require positive measured median and floor, nonnegative launch,
positive integer waves and integer sample count 30. Reject Boolean
integers. Keep 13 GEMM and 14 attention feature positions. The separate
inventory contains the four row keys and a three-entry `report_sha256`
array, in the
same family and row order. Verify matrix and inventory digests and exact
key and count agreement. Stage 1 rows exclude target. Stage 2 joins one
finite, nonnegative binary64 float target per position from each bound
family target array. The bundle carries only those arrays, without a
second row representation.

Use strict UTF-8, rejecting BOM, malformed encodings and non-UTF-8 JSON.
Reject duplicate object members, nonstandard NaN or Infinity tokens,
nonfinite decimal-to-binary64 conversions and parser depth or integer
limit errors. Compare new artifacts against compact, sorted JSON with
default ASCII escaping, finite round-trip numbers and one terminal LF.
The matrix producer and both checkers verify the bound SHA of each
authorized historical report, old index, manifest, seal, retry record,
suite, history file, v0.2 freeze record, v0.2 fit record, profile
and IR before strict parsing according to its format.
A parse failure is invalid input and produces no receipt. This
proposed strengthening may reject syntax accepted by the old
`json.loads`. Keep the existing capture and scoring readers, old file
bytes, and profile bytes and binding rules unchanged. Pre-tag review
records only the SHA and strict validation outcome for the bound
non-sealed legacy files in that review, without rewriting or disclosing
contents. The historical-copy check runs only through its authorized
entry.

Fixed builders and the approved profiles supply all new matrix
features, waves, floors and launch values by recomputation.
Recompute `measured_ns` as the median of 30 valid samples.
Use the old indexes for verification under the registered
numeric comparison. They supply no new matrix values. Store the
computed binary64 fields unchanged, including `-0.0` when produced.
Reject a computed integer in a float field rather than converting it.
Neither implementation changes sign, type or value. Compare the new
values by type and binary64 bits. The public builders' `math.log2`,
`float()` and true division produce float features. Launch uses
multiplication by `1e3`, floor uses true division, and the even sample
median averages the two middle values. This source review explains
the expected types on normal inputs. The actual types must still be
checked. The November 30 decision confirms storing the exact recomputed values
and stopping on a wrong type. Both owners must approve the final
registration text before merge.

### Historical reader checks and limits

Retain all [registered inventory checks](v03-historical-fit-inventory.md)
and old reader checks whose evidence is available within that inventory.
The table summarizes preparation checks. Preserve every old reader
comparison whose operands come from authorized inputs, using the
original expression unless this proposal explicitly replaces or
tightens it, as with Phase 2 UUID and the Phase 1 hash-failure stop.
Checks listed as omitted remain outside the plan. Use source-specific
assertions. A failed check is invalid input, with nonzero exit and no
comparison receipt. The
[November 30 decision](https://github.com/VirtualGPU/VirtualGPU/pull/96#issuecomment-7284436128)
confirms retaining the checks supported by authorized inputs and
listing the rest.

| Sources | Checks using authorized evidence | Checks this plan does not repeat |
| --- | --- | --- |
| M2 | [load_case](experiment.py) report case, shape, split and manifest field against public history, successful keys against the bound index, unique sessions, stable GPU/software/kernel, per-regime clock/timer/L2/blocks and cold eviction, consistent statuses and exact selected unique trials. | Old materialized suite bytes and full declared list, old per-config AOT and artifact verdict. |
| Phase 1 | [Historical seal reader](holdout.py) and [scorer](score.py) checks using receipt name, SHA, time, holdout split, manifest field, same case/GPU/kernel/protocol, unique samples and sampled JIT hash version string `"2"` and truthy PTX digest. A sampled hash failure stops preparation. | Original mode-zero check and permission changes, legacy AOT verdict and old prediction or per-row build checks. |
| Phase 2 primary and secondary | [Historical scorer](phase2_score.py) checks using public history for manifest field, case and shape, inventory for split, seal for names/SHA/time, known release revision and cohort, GPU architecture `sm_121`, UUID, unique sessions and published harness/digest fields. Require seed, cache, ten blocks, at least 60 seconds of warmup, timer, `read_cg` and exact successful keys and finite unique trial census. When any configuration is eligible, require eviction bytes of at least `max(3 * l2_bytes, 128 * 1024**2)`. | Old materialized manifest bytes and full declared list, old AOT/index/TTGIR verdict, original file mode, policy bytes and driver/thermal policy replay, old prediction bytes/global and row build/case/cache/method/config checks. |
| RTX 4070 attention development | [Attention runner](attention_runner.py) and bound suite for case, split, workload, geometry, candidate census, sessions, cache regimes, warmup, seed and valid trials. Derive the old MMA shape from the single registered FP16 curve and confirm the full old replay. | Old capture AOT bytes, header/candidate list and its compile/JIT/TTGIR verdicts. |
| All four v0.2 sources | [Manifest reader](v02_inputs.py), [report reader](v02_score.py) and bound seals, retry, suite and IR evidence. Check published and tagged seal bytes, exact manifests, case and config census, effective receipt SHA/time, recorded AOT digest, shape/split/device, per-device UUID and distinct sessions, cache/timer/eviction/seed/blocks, valid cache probes and eligible trials. Modern seals supply the bound profile and source. Only the reused attention seal supplies its recorded kernel key. | Original modes, old prediction archive and IR-index bytes and verdicts, old capture AOT header/config set, JIT-to-old-AOT verdict or metadata absent from those seals, and original failed retry report bytes. |

Old AOT and old materialized manifests are expressly excluded by the
inventory. Old prediction archives, their ancillary records and the
rejected retry payload lie outside the permitted input set. A copied
report authenticates its bytes against the receipt, while its mode
cannot attest to the sealed original. Never modify the inputs. Checking
a recorded digest or the registered IR is a narrower claim than
replaying the old archive or verifying the old AOT. Retain bound report
fields and all mandatory old feature replays.

The Phase 2 report digest field must equal
`8d1744a806d7b45a1e2e4b86dd74a43dce3c9eca599ca3ee43a808ffc172b635`.
Accept the three full harness commits used by the old reader's
[thermal revision chain](phase2_capture.py):
`d42128eea58ba09d831deb6e62861b59de122bbb`,
`42689c8f9e2a6514eab1a9e23806597bafd3a6c2` and
`fd5c94740f7479356aa4e7e1ea8e3570c19fe1f8`.
The [Phase 2 preregistration](phase2-preregistration.md),
[first thermal audit](phase2-thermal-audit.json) and
[thermal trend audit](phase2-thermal-trend-audit.json) document the chain.
The [public release audit](phase2-gb10-report.md) records actual use of
the first and third. Match the frozen revision to `phase2_aot.REVISION`.
The v0.2 annotated tag binds tagged profiles, builders and historical
metadata. Its annotated object is
`ea2ced7e13023f528b859e7ad8860f9373d773e8`, pointing to
`e70824b9c3ea5d6818a5bef306ee21c9e5d2d74a`. Read the
[v0.2 freeze record](v02-freeze-amendment.json) from
pinned main. Verify the immutable introduction
`6d007ac5074c79e7bdf8b6ee1e988867d38943c8` and original Git blob
`f655ed69fc8b01d42d1e1b02773b55a33ca76b74`. Compare tag and main
where the seal/retry reader requires equality. Do not require a main-only
file at the tag. This proposal omits the historical scorers' remote queries
and their checkout and worktree requirements. The v0.3 entry points retain
the HEAD, status and code checks specified below.

**Separate Phase 2 UUID decision.** After strict parsing, directly read
`report["gpu"]["uuid"]` for the 54 admitted primary and secondary
reports. Missing fields or an invalid object fail preparation without a
receipt. Accept all equal truthy values or all falsy values, using
ordinary Python equality and truthiness. Reject mixtures and unequal
truthy values. Add no string or nonempty gate. The historical traversal
also included diagnostic reports and relied on excluded files. The
stricter rule applies only to the admitted reports and may reject a
population the actual old order accepted. If it stops preparation,
report the result to both owners for review. Preserve the rule and
the report order through that review. The v0.2 per-device
nonempty UUID check remains distinct.

Preserve the old expressions in four categories. Field defaults apply
only on absence: M2 cache states, legacy reused attention receipt and
report status/block fields, missing registered candidate status and the
failed-reports collection's key set. Modern receipts may pass the
preliminary default-complete test but must fail the final gate if status
or blocks is absent. The legacy AOT comparator's internal projection
retains top-level precedence over toolchain, grid normalization, exact
expected-key presence, separate PTX and TTGIR checks, fusion default
true on absence and null on explicit null, and PTX option normalization
on the expected side only. Preserve old false-value tests for pending
and protocol failures without adding fields. Compare JIT MMA and
attention workload when those keys are present, including null. Typed
workload, IR geometry and required suite checks still apply. A source
without applicable evidence supplies no default.

## Formal fit and comparison responsibilities

Replay the five old cohorts against the registered old training indexes
and profiles. Verify source and case keys, geometry, measured medians,
sample counts, all feature values, floor, waves and launch using the
registered numeric comparator. Build the other four from the admitted
reports and SHA-matched public IR. Match artifact hash version and PTX,
normalized grid, registers, total shared memory, compiler/assembler
names and versions, target, FP fusion and PTX/assembler options, and
separately require TTGIR equality. Verify GEMM tile/warps against the
key and manifest. Verify attention workload and typed shape, block
geometry, warps and stages against report, manifest and IR. Pull MMA
from validated IR ops. The producer uses the registered adapter.
The checker repeats the requirements with its own standard-library
implementation, without importing the fitting or historical reader
stack. The approved standard-library copy verifier may be shared.

Actual formulas and float operation order follow the three public
builder blobs at `v0.2-final`, pinned by
[the historical adapter](v03_historical_features.py):

| Builder | SHA-256 |
| --- | --- |
| [baseline.py](baseline.py) | `ba1cc7d6e1798bfdfd66158b3a1c41f0414ba5dd474b05f677fc0862fbbd8766` |
| [neusight.py](neusight.py) | `b1fc317d0357accc103bcf2bbe2b2463f08ecdccf89a91cdbfb3032c7b4e814b` |
| [attention_baseline.py](attention_baseline.py) | `219805284419f7947da074374872b5a3cadea0827f41032e16fa7499aa7fddd9` |

Reject missing MMA curves and nonpositive occupancy as the builders
require. The matrix uses features rebuilt with the approved profile
pair, independently verified before fit. Stage 1 checks target
computability and stores only its raw inputs. In stage 2 calculate
`log(max(((measured_ns - launch_ns) / waves) / wave_floor_ns, 1.0))`
with that exact binary64 division order. Both families' keys and
counts are rechecked before either solve, including independently
rebuilt keys for the reference. Check finite inputs before testing
whether any feature column has equal numerical min and max, with
both zero signs equal. Reject an exact constant. Calculate center and
population std in the frozen operation order, then reject any
nonfinite or nonpositive scale before normalization or solving. Do
not perform the old zero-to-one substitution. This additional guard
can catch std underflow on nonconstant input. It sets no near-zero
threshold and gives no assurance about conditioning. The reference may
compute a positive Decimal scale where producer std underflows.
Producer failure yields no bundle. After a marker, failure preserves
evidence and requires a separate owner recovery decision.

On admitted inputs, record normalization as `feature_mean_population_std`
and use population std, centered target and ridge
penalty 1.0, following the operation order of `neusight.fit`. Preserve
original split in the historical solver and keep the frozen helper
unchanged. Test bit equality of parameters on eligible synthetic
development rows with the source SHA checked, and test rejection of
mixed signed-zero constants, nonfinite inputs and std underflow. Run
GEMM and attention once in that order, with a single atomic bundle
publication only after both complete.

## Independent comparison

The first independent command rebuilds and checks the matrix and
ordered inventory before fit authorization. The second binds that
exact first PASS, both completion indexes, the matrix, inventory and
completed bundle. It computes its own targets and reference fit. Neither
command reruns the official fitter. Both check environments and the
formal build receipt before comparison. Compare all eligible rows in
the same environment for binary64 operations. On an environment
mismatch, stop without substituting a tolerance.

**Class A.** Compare row identities, order, source, original split,
device, sample count, median, every feature, waves, floor and launch.
Use exact string or integer comparison and binary64 bits for floats.
Stage 1 forbids target and stage 2 requires its exact bits. Reject
unknown fields. Check computability including for oversized integers
instead of imposing a new numeric range. Independently test the
Class A comparator's redundant fields even if the full input gate
would already reject such contradictions.

**Class B.** Require exactly finite binary64 `center`, `scale`,
`weights` and `intercept`, correct widths, and positive official scale.
Use a separate standard-library reference with Decimal precision 50,
ROUND_HALF_EVEN, population std and a ridge solution with penalty 1.
A nonpositive reference scale stops. Preserve an isolated snapshot
of all checked rows for predictions and residuals. Do not accept an
extra row argument for comparison. Compare the official binary64
parameters using exact conversion to Decimal. All five limits must
pass with fixed `epsilon = 0.000001`, inclusive:

| Judgment | Measure |
| --- | --- |
| Center | Absolute per-column difference divided by reference scale. |
| Scale | Absolute per-column difference divided by reference scale. |
| Intercept | Absolute difference in log slowdown. |
| Weights | Absolute difference per standardized column. |
| Training prediction | Absolute difference divided by the positive reference prediction, on every snapshot row. |

Check the official binary64 prediction for finiteness and positivity,
then compute both predictions in the same 50-digit Decimal arithmetic
using `launch + waves * floor * exp(max(0, intercept + dot))` on
normalized features. Verify both Decimal results are finite and positive.
Catch overflow and invalid arithmetic as failures. A failed row is not
skipped. Use the first worst row in canonical order for a positive
maximum. With all valid predictions and zero maximum, the worst row is
null and the maximum is zero. With an invalid prediction, both are null
and each affected row is recorded. Report every valid over-limit row
even when another prediction is invalid.

This precision goal is materially below the registered 5% pair band
and the 0.5 percentage point regret margin. It supplies neither a
rounding-error bound nor a guarantee about close rankings or extrapolation.
The parameter checks help expose normalization differences and
coefficient errors hidden by coincident inputs or prediction clamping.
Small differences can pass. Ill-conditioned or high-mean, low-variance
inputs can fail, and recovery needs a separate owner decision. Publish
parameter differences, conditioning and an 80-digit Decimal residual
as descriptive approximations with no additional pass threshold.
A reference-coefficient holdout forecast would need separate authority
and is excluded from this proposal.

**Receipts.** Bad syntax, schema, bindings, rows, source counts,
non-increasing keys, inconsistent matrix/inventory order, invalid
parameters, or a failed reference solve stop with no comparison receipt.
After input validation, stage 1 emits one `coverage` failure per family
whose independent key sequence differs, without tainting comparison
of the other family. Stage 2 reference key disagreement is invalid
input. For aligned valid inputs emit one `value` per mismatching
Class A field and row and one `target` per differing, computable
stage 2 target. For Class B, emit one `B_a`, `B_b` or `B_d` per
affected column, at most one `B_c`, one `B_e` per valid over-limit
row, and one `arithmetic` per invalid prediction pair. Public records
use only these rule names, the registered field or column identifiers,
and row indices when applicable. Class A field identifiers are
`device`, `original_split`, `sample_count`, `measured_ns`,
`tile.waves`, `tile.wave_floor_ns`, `tile.launch_ns` and
`tile.values[N]`. Target uses `target`. Parameter identifiers are
`coefficients.center[N]`, `coefficients.scale[N]`,
`coefficients.intercept` and `coefficients.weights[N]`.

| Failure category | Null field | Null row index |
| --- | --- | --- |
| Coverage | Yes | Yes |
| Prediction | Yes | No |
| Parameter | No | Yes |
| Class A value or target | No | No |

Sort by rule, row index and field, with null first within the last two.
Preserve all distinct failures. Compare the maxima, failed checks and
exact worst-row key to the independent calculation before writing. Decimal-valued
results are decimal strings. A written receipt reports the full
family row count and PASS only when all applicable failure arrays
are empty. A valid FAIL is publishable evidence and exits nonzero.

Each receipt binds its stage authorization and deployment digest,
tag/build and code identities, and its private environment digest.
The first also binds the matrix run and its matrix, inventory and
environment receipt. The second also binds the fit run, same matrix
and inventory, stage 1 PASS, fit environment receipt, completed bundle
and fixed penalty and epsilon. Verify the matrix authorization's build
receipt separately in both checks. Stage 2 binds the already complete
fit bundle. Freeze binds both the bundle and stage 2 receipt, so the
bundle carries no digest of its future receipt.

## Numerical environment and verification

Propose CPython 3.12.3 and NumPy 2.5.5 for the x86-64 producer,
continuing the NumPy version recorded in the [v0.2 fit](v02-frozen-fit.json).
Fix the actual interpreter SHA, exact wheel SHA, library roles and
versions before tag in the reviewed fitting environment record. Bind
the same Git path and executable SHA in the proposed
`validation/v03-fit-environment.json` and
`validation/v03-prediction-toolchain.json` files. Actual wheels, versions, dependency admission
and native file digests remain open until verified. For each wheel
library require an explicit distribution, unique member path and
digest. Confirm the actual loaded path against that member and its
unpacked wheel, including core, linalg and every loaded numerical
dependency when present. Bind system libm separately. Identify
OpenBLAS by the approved member, path and SHA. A basename guess
provides no evidence. Preserve the requirement to reject forbidden
wheel members and unlisted, modified or shadowed executable content.
The forecast/scorer PR fixes any remaining prediction dependencies
after tested imports. No exception for startup or relocation files
is approved.

### Dependencies of the formal wheel

Importing `virtualgpu` loads `virtualgpu.profile`, which imports
`jsonschema`. That import chain needs the six packages below in the
formal fitting runtime. The SHA-256 in each row identifies the exact
wheel archive. Set up each dependency in its own extraction root.
NumPy and the formal VirtualGPU wheel also have separate roots.
Verify each archive, its `RECORD` and member bytes, and the loaded
copies under the matching root.

| Distribution | Version | Wheel filename | Archive SHA-256 |
| --- | --- | --- | --- |
| attrs | 26.1.0 | `attrs-26.1.0-py3-none-any.whl` | `c647aa4a12dfbad9333ca4e71fe62ddc36f4e63b2d260a37a8b83d2f043ac309` |
| jsonschema | 4.26.0 | `jsonschema-4.26.0-py3-none-any.whl` | `d489f15263b8d200f8387e64b4c3a75f06629559fb73deb8fdfb525f2dab50ce` |
| jsonschema-specifications | 2025.9.1 | `jsonschema_specifications-2025.9.1-py3-none-any.whl` | `98802fee3a11ee76ecaca44429fda8a41bff98b00a0f2838151b113f210cc6fe` |
| referencing | 0.37.0 | `referencing-0.37.0-py3-none-any.whl` | `381329a9f99628c9069361716891d34ad94af76e461dcb0335825aecc7692231` |
| rpds-py | 2026.9.1 | `rpds_py-2026.9.1-cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl` | `addeda51556dac7c1a2f14cda62db8b621cd12afba3091d03a96c72932387eab` |
| typing_extensions | 4.16.0 | `typing_extensions-4.16.0-py3-none-any.whl` | `481caa481374e813c1b176ada14e97f1f67a4539ce9cfeb3f350d78d6370c2e8` |

The only native member among these six wheels is
`rpds/rpds.cpython-312-x86_64-linux-gnu.so` in the rpds-py wheel.
Its member SHA-256 is
`1e3c483ab69b4b0637cbcbf0a7e3989e350f8195388724ce4f7d8efe4b6fe05e`.
Verify it against the pinned member and the loaded file. The
independent checker does not import these wheels.

Both producers use the same separately approved private runtime
expectation. Verify it before use and bind its SHA in both public
environment receipts. Require equality before the fit marker,
during the second comparison and at freeze. A digest attests to
using the same record bytes. Each producer also verifies its own
actual observations before and after. The controlled pre-authorization
runtime-observation command and build-receipt command may take only
their reviewed explicit paths. Keep both outside the formal stage
inputs, with no use of future authorizations. Review a post-tag clean
formal build receipt before matrix authorization. Approve the build
receipt command's output root, wheel and private record operands. The
runtime-observation command may take the approved interpreter, NumPy
and formal wheel archives and extraction roots, formal module/member
map, mapped numerical libraries and the private expectation output
directory. It has no alternate checkout or public output operand. The public receipt
binds interpreter identity, tag object and commit, formal wheel and
a private build record digest. Verify loaded wheel bytes and tagged
Python source correspondence. Receipt creation alone does not
authorize use.

Observe the current float64 NumPy add, subtract, multiply, divide
and sqrt selections. Observe minimum/maximum's registered ufunc
selections without treating them as traces of reductions. Require
observed values and actual loaded OpenBLAS configuration, corename
and queried worker count to match the approved record before and
after. The worker count queried from the actual loaded OpenBLAS
library must be one. At both observation boundaries,
`OMP_NUM_THREADS` must equal the string `"1"`. This environment
value provides no measurement of OpenMP workers. Bind the executing Python/libm and loaded numerical
libraries. There is no independent executed-path observation for
sum/mean/std reductions. Python `math.log` uses the checked libm,
not a NumPy dispatch entry. BLAS/LAPACK library identity and
configuration do not identify the internal kernel on every matrix
multiply or solve. These checks detect differences in the observed
boundary values. They cannot establish identical internal execution,
prevent transient changes, or guarantee cross-process bit equality.
Class A exact comparison and Class B epsilon still apply.

Each checker runs offline with an independent standard-library
implementation and records only its own measured environment. It
does not load NumPy or BLAS and does not claim the producer's
dispatch. Match the approved interpreter, architecture and libm
for shared binary64 calculations. The checker receipt binds its own
private record and the separate producer receipt. Test mismatch
and binary64 behavior with synthetic inputs before formal use.

Derive the actual ordered standard-library locations in the approved
isolated interpreter from `stdlib`, `platstdlib` and
`platstdlib/lib-dynload`, removing only exact generated duplicates.
Validate the approved raw list, contents, order, count and no-follow
paths before comparison. Exclude site/dist-packages roots and files,
resolve the active import path independently, and permit a standard
interpreter ZIP entry only when absent. Check both boundaries. This
binds locations and has no claim to hash the entire standard library.
The implementation PRs must test malformed, duplicated and symlinked
paths and unexpected imports.

Public environment and build records contain only the necessary
versions, thread requirements, role-labelled hashes and formal
identities. Keep paths, raw configuration, machine details, dispatch
and mapping observations out of public output. Collect only private
observations needed to substantiate the checks. Bind private records
with their digests and fresh secret nonces of 128 random bits,
written as exactly 32 lowercase hexadecimal characters.
Public digests cannot make private observations independently
verifiable. Even hashes of public executable bytes may identify a
distribution or patch version.

## Stage authorization and write-once outputs

Follow the approved order: merge prerequisites and bindings, publish
the final tag, then operate on the clean tagged build. Before tag,
bind the two registrations, historical inputs, profiles, settings and
reviewed fit and independent checker code maps. The fit bundle is
produced after tag, binds tag object, commit and build, and contains
the two fits, the original sources and splits, matrix and per-row
report inventory refs, targets, input digest, runtime and build
receipts, and exact settings. It binds each registration by its
merged commit, path and byte SHA, with the same bytes in the tag.
Freeze binds the post-tag bundle and its independent PASS by digest.
This order has no tag/fit or fit/receipt self-reference.

Introduce each post-tag authorization once on published main, in
matrix, fit and prediction order at `validation/v03-approvals/matrix.json`,
`validation/v03-approvals/fit.json` and `validation/v03-approvals/prediction.json`. Check exact
publication and immutability along first-parent history, including
mode and bytes.

The November 30 decision uses the fixed path for introduction.
Decide introduction by path state alone: the fixed path is absent in the
first-parent predecessor and is a regular file in the commit. Use no
rename or similarity detection, so a file renamed or copied from another
path counts as that single addition. Reject any later removal, return,
re-addition or change of type, mode or bytes at the fixed path. Apply the
same rule to both registrations. The registered score approval check is
unchanged and continues to reject renames.

Each of the three authorization paths must be absent from the tagged
tree, including when the tag lies on a merged side branch.

The path-state rule cannot distinguish a rename or copy from an ordinary
addition. For the merged scope registration it only verifies the existing
introduction. Its bytes and approvals remain unchanged. The
[November 30 decision](https://github.com/VirtualGPU/VirtualGPU/pull/96#issuecomment-7284436128)
confirms the fixed-path rule. Any replacement requires a deterministic
test in the final text of this file before merge and confirmation that
the merged scope registration's existing introduction satisfies it.
An instruction to reject renames without defining how to identify them
does not specify a test.

Check ordinary graph ancestry for tag precedence
and preserve the registered score approval, tag, freeze and opening
ancestry and time gates. The registered score approval remains separate,
with no fit output reference. Keep its ancestry
`release.code_commit <= score_code_commit < approval_commit <= tag_revision < frozen_at < opened_at`
and `plan_commit < approval_commit`. In that chain, `frozen_at` and
`opened_at` are the distinct commits introducing the freeze and opening
records. Timestamp checks are separate. Matrix approval binds tagged sources,
criteria, environment and clean build evidence and both code maps.
Fit approval binds the completed matrix and exact first PASS.
Prediction approval binds the completed fit and exact second PASS,
with separate forecast and geometry deployment digests. These
stages share the same tag, build, registration and profile identities.
Capture approvals and the existing label-opening format retain
their registered behavior.

Use one approved output root for stage artifacts. Bind its approved
absolute path and digest of an exclusively written, synced fixed
identity file with a random nonce. Use private deployment records
for exact inputs and outputs. Historical input roots use their
approved path and immutable inventory digest. Do not add identity
files to them. Validate raw private path strings and parent
components before path normalization. Reject noncanonical paths,
symlinks, empty, dot and parent components, and a leading plus or
minus on any component. Allow ASCII letters, digits, dot, underscore,
plus and minus within each component. Require exactly one leading
slash for a private absolute path, with no trailing slash. Preserve
separate rules for historical manifest and wheel member paths. Approved parents and inputs must
be regular safe objects of the required type. Hold an opened
descriptor and recheck directory identity within a run. Device and
inode observations apply within that run. Copying a directory and
its identity file is possible. The check cannot verify what other
programs or machines are doing or establish an independent global
attempt count.

Create the authorization-bound attempt marker exclusively before
stage work. Refuse any existing same-stage marker under the root,
even for another authorization digest. Provisioning and prerequisite
checks finish before the marker. After it, publish outputs only once
and publish a separate completion index last, without its own SHA.
Test safe reads, no-follow writes, file and directory sync, atomic
exclusive publication and failure residue. A reported failure can
leave a target in the old directory, a temp file, or already written
private evidence. Preserve the marker and any residue. An error or
FAIL provides no permission to delete, relocate, copy or retry.
Owners handle interrupted attempts separately. Manual deletion or
another program using a copied root can evade local detection.

## Formal entry point acceptance

Use a dedicated ordinary clone with exact standard config bytes,
no alternate object stores, common-directory or gitdir redirection,
symbolic links in place of repository metadata, shallow history,
replacements, grafts, worktree config, extensions or promisor state.
Preserve the registered scorer and capture Git rules. Start new formal
entry points using the approved interpreter with `-I -S -B` and a
standard-library-only bootstrap.
Owners manually verify the checkout and actual interpreter and Git
hashes. Code cannot establish trust on a compromised machine.
Verify authority before importing NumPy, torch, Triton or VirtualGPU
and before using private deployment paths. Matrix, fit and the two
checkers require the tagged checkout with empty status, including
ignored files. Interpreter environment, unpacked wheels, deployments,
private evidence and outputs must be outside it.

Use approved bounded read-only Git commands with a fixed environment,
no shell, and verified objects, parsing full parent ancestry and a
separate unfiltered first-parent chain for once-only file introduction.
Producer and freeze entries make one exact public main-pin query
with no proxy or credentials. The registered remote tag check is
separate. Independent checkers use the local pinned main ref offline
and cannot establish live remote freshness. Freeze rechecks authorities
at its verified main pin. Owner-approved connectivity and byte-exact
config, output limits, malformed object and distinctness fixtures
belong in the implementation PRs. Verify actual reached sources
and wheel members against reviewed tagged closures, including lazy
imports and child programs. Review the real loaded modules and
the standard-library-only bootstrap without rewriting the registered
scorer. Independently exercise binding, input, one-attempt, and
receipt publication with synthetic end-to-end cases.

Before tag also retain the registered public ldmatrix validation and
near-L2 diagnostic comparison prerequisites. Publish the independent
GB10 geometry results before opening, with the W1/W2 marks, resident-wave
triplet and existing case controls reported separately. Formal forecast and
geometry binding and the separate release checks require approval
before opening. No new rule in this document changes numerical
scores, shortlist thresholds or the treatment of measured candidates.

## Failure reasons before publication

Use [option A](https://github.com/VirtualGPU/VirtualGPU/issues/27#issuecomment-7384186130)
from the public decision. Keep the failure reasons verbatim under
the [AOT failure amendment](v03-aot-failure-amendment.md). Use fixed
neutral names for the formal prediction paths, including `HOME`,
the virtual environment, `TMPDIR`, the Triton cache directory and the
temporary directory used by `ptxas`. A traceback can include paths to
installed packages and caches as well as assembler temporary files.
The names must contain no personal or machine information. The
[follow-up decision](https://github.com/VirtualGPU/VirtualGPU/issues/27#issuecomment-7385832975)
applies this rule to the full run environment.

Before publishing any archive, both owners read every failure reason.
If a reason exposes private information, stop publication and register
a fix. Preserve the recorded reason verbatim. Neutral paths reduce
what a traceback can expose. The manual check covers private
information that may appear even with those paths.

## Decisions for reviewers and owners

Both owners approved every item below. Eight items are delegated
and receive their own approval in their code PRs: forecast toolchain expectations and receipts,
official IR indexing, geometry runtime and availability, additional
native roles, geometry expectation scope, freeze publication,
sensitivity report publication and the designated scoring directory.
Their final specifications and approval records, along with other
pending implementation values, stay outside this registration's fixed
bytes. Each relevant PR must be reviewed and explicitly approved
before its registered deadline. This list records their scope without
registering an unreviewed schema, toolchain, environment or implementation.

- [x] **Historical sources and row order.** Approve the nine-source
  plan, source and family censuses, effective numbered reports,
  original splits, row and inventory formats and the recheck of both
  families before either solve.
- [x] **Historical reader scope.** Approve the retained checks and
  documented omissions above. The proposal keeps registered old
  comparisons where their evidence is available and does not replace
  a missing artifact with a purported equivalent.
- [x] **Phase 2 UUID.** Approve the separate order-independent rule
  and its possible rejection of populations accepted in the historical
  order. Apply it after strict parsing with no diagnostic input.
- [x] **Fit and checker closure and input proof.** Approve the safe
  reads, strict parsing, read-only Git and module/wheel binding rules.
  The fit, checker and forecast/scorer PRs must pin actual closures
  and verify the final entry behavior.
- [x] **Positive producer scale.** Approve finite, positive std before
  normalization, with no zero-to-one replacement. Require exact
  coefficient equivalence on eligible synthetic inputs and recognize
  the Decimal reference may keep a positive scale when binary64
  underflows. Apply the write-once failure and recovery rules.
- [x] **Comparison and receipt precision.** Approve Class A, each
  Class B measure and epsilon, decimal-string results, typed public
  failures and complete PASS or FAIL evidence after valid comparison.
- [x] **Numerical environment observations.** Approve producer and
  checker scopes, tagged pins, library role checks, OpenBLAS worker
  check, OMP environment check and the documented gaps.
- [x] **Shared producer runtime expectation.** Approve a single
  private standard for matrix and fit, the controlled observation
  command, and the separate checker with no NumPy or BLAS.
- [x] **Build provisioning and evidence.** Approve the private build
  record and limited build-receipt path operands. The fit/build PR
  must bind the exact build procedure and tools and obtain independent
  evidence review before matrix authorization.
- [x] **Public provenance limits.** Approve the minimal public
  projections. Confirm which file digests may disclose package or
  patch identities, and accept the limits of nonce-bound private
  evidence. Review prediction toolchain fields in its code PR.
- [x] **Stage authority and publications.** Approve the three
  add-only authorities, PASS dependencies, shared identity, private
  deployment bindings and completion indexes. Review prediction and
  geometry edges in their implementation PRs.
- [x] **Root and attempt limits.** Approve the shared output path,
  raw private path checks and output identity file, and accept the
  limits on detecting copies, deletions and separate runs. Approval
  of these limits is separate from the one-attempt policy.
- [x] **Canonical artifacts.** Approve new fit/checker bytes here.
  Forecast/scorer and near-L2 PRs must approve exact new forecast,
  geometry, index, marker, freeze and formal score/control formats and
  check shared publisher callers. Preserve existing artifact bytes,
  scorer inputs, and the registered private scoring marker.
- [x] **Forecast toolchain expectation and receipts.** In the
  forecast/scorer PR approve tagged public pins, authorized private
  deployed paths and observations, and a public receipt of the
  boundary checks. Fix locale/timezone and review interpreter, source,
  standard library, native roles, assembler and exact dependencies.
- [x] **Official IR indexing.** In the forecast/scorer and near-L2 PRs,
  use the official archive as the IR index. Verify every referenced
  hash and reject any unreferenced IR. Preserve the registered
  IR byte-format exception and allow deduplication only within the
  same run.
- [x] **Geometry runtime and availability.** In the near-L2 PR
  independently derive ordered standard-library locations, check
  raw lists and no-follow roots, validate the approved interpreter
  and wheel and match the registered candidate-availability rules.
- [x] **Failure reason publication.** The
  [AOT failure amendment](v03-aot-failure-amendment.md) remains in
  force. Confirm the selected verbatim policy, neutral deployment
  paths and the required manual review. Review the policy and test
  reason handling across forecast, controls, geometry, freeze and
  score before score approval. Verify the actual neutral paths
  before formal prediction. Review every reason before publishing.
- [x] **Additional native roles.** The forecast/scorer and near-L2
  PRs must explicitly review any native role beyond the interpreter.
  Unreviewed loaded libraries provide no grounds for an exception.
- [x] **Bootstrap and Git.** Approve the owner manual trust check,
  paired Git pin, dedicated clone and exact config, rejection of
  common-directory or gitdir redirection and symlinked repository metadata,
  graph and first-parent checks, and absence of all three authorization
  paths from the tagged tree, including merged side-branch tags. Apply the
  [November 30 fixed-path decision](https://github.com/VirtualGPU/VirtualGPU/pull/96#issuecomment-7284436128)
  to the three authorities and both registrations. The registered score
  approval check continues to reject renames. Approve the separate
  producer HTTPS check and offline checkers.
  Exact limits and commands must be reviewed and tested in the
  implementation PRs.
- [x] **Standard-library and import path derivation.** Approve the
  ordered observed lists, boundary checks and absent-only ZIP policy.
  Forecast and geometry PRs must test the actual runtime paths.
- [x] **Runtime record equality.** Approve the public runtime
  expectation SHA in both producer receipts, its pre-fit equality
  gate and the later checker and freeze checks.
- [x] **Wheel member admission.** Approve role-to-member bindings,
  actual dependency wheels and no new member exceptions. Review
  real loading and full wheel checks before score approval.
- [x] **Geometry expectation scope.** The near-L2 PR must approve
  reusing the forecast expectation's interpreter, startup flags
  and fixed environment values. Geometry loads the checked core
  wheel without prediction-only dependencies such as Triton,
  NumPy or the assembler.
- [x] **Freeze publication.** The forecast/scorer PR must approve its
  exact new field set and canonical draft, using the two deployments
  bound by prediction authorization. New exact-key validation belongs
  outside the registered scorer. Keep its current CLI, tolerance of
  extra freeze keys, and opening checks.
- [x] **Sensitivity report publication.** The forecast/scorer PR
  must approve the prediction-only report that uses only the freeze
  draft and its official and sensitivity archives. Publish both in
  one freeze PR and list the exact report SHA in its body and next
  to the freeze SHA in the opening request. Owners manually verify
  both. No extra freeze key, automatic publication gate or label
  release change. Preserve the
  [registered sensitivity scope](v03-rtx4070-freeze-use-amendment.md)
  and its spill disclosure.
- [x] **Designated scoring directory.** The forecast/scorer PR
  must approve one privately fixed directory per freeze after
  authorized opening, populated with byte-identical bound files
  at their registered relative paths and authorized mode-zero
  reports. Keep the existing marker and output behavior. Owners
  enforce the rule against scoring again from a copied directory.
- [x] **New matrix value representation.** Approve recomputed
  values only, preserving exact float types and signed zero, with
  the old indexes used solely for verification. Both owners must
  approve the final rule before this file can merge.

## Open values and implementation evidence

| When fixed | Remaining values and evidence |
| --- | --- |
| In this registration before merge | Both owners' decisions on the numerical and execution rules, the proposed new matrix value representation, and the separate Phase 2 UUID rule. |
| Before score approval | Review the neutral-path deployment policy and test verbatim reason handling. Verify the actual paths before formal forecast and review every reason before publication. |
| Reviewed code PRs before tag and score approval where applicable | Closures, fixed role names and JSON fields, exact Git invocation and format, dependency import and wheel verification, environment and build procedure, full synthetic producer/checker and freeze tests, privacy handling, geometry and sensitivity publication, and scoring-directory preparation. The file and deployment validators, independent comparison program and integration tests still need public code review. |
| In approved files included in the tag | Actual interpreter, Git and remaining wheel/dependency versions and digests, loaded native roles, profile and code bindings, and verified environment/toolchain expectations. Include the six fixed wheel pins above. Public connectivity and actual import/loading evidence remain open. |
| Post-tag and before individual stage approval | Clean build and wheel receipt, approved private runtime and deployment digests, output root identity, exact matrix, inventory, result and PASS receipt digests. Publish only completed outputs in the order above. |
| Before opening and scoring | Actual forecast, geometry, sensitivity report and freeze hashes after publication, plus the privately designated scoring path. The owners verify the public report and freeze SHA records before opening. |

All digest values in later records must come from exact verified bytes.
This proposal assigns no provisional values and reports no formal
environment, implementation or execution result.

Before real feature generation, publish the checker, tests and safe
synthetic results for review. Synthetic requirements include source
and session errors, exact JSON/encoding boundaries, bitwise comparison
including signed zero, constant and underflowing columns, malformed and
overflowing parameters, both invalid prediction sides, and perturbations
on both sides of the reachable epsilon boundary. Test both families,
each parameter position, arithmetic and publication failures, role and
hash substitutions, and repeated attempts. No prior technical review
substitutes for these formal entry point tests or owner approval.

## Reviewed synthetic evidence

Publish a comparison of the synthetic results for both families,
separately from the owner approval record. Show exact row and feature
order, target division order and clamp, illegal phases and fields,
and encoding and publication failures. A division-order fixture must
include a differing bit pattern and a control that rounds to the same
bits. Test nonfinite-input rejection before constant-column rejection
with both faults present, also for invalid target input.

Exercise ordinary, nearly collinear and high-mean, low-variance
matrices, wrong ridge penalties and sample standard deviation instead
of population standard deviation, missing centering, incorrect
intercept and scales, and weight errors in collinear or clamped
predictions. Include a too-large parameter, producer prediction
overflow and invalid predictions from either side. A fixture that can
reach a defensive branch only by violating an earlier input condition
tests that branch in isolation. Document unreachable or untested
conditions separately from exercised failures.

Report every calculable maximum for all five Class B measures on each
fixture, the checks that fired, and the worst row when applicable.
Include both signs of the nominal epsilon weight perturbation at each
of the 13 GEMM and 14 attention positions, for 54 cases. Use the actual
binary64 coefficient after perturbation. Exercise adjacent binary64
inputs on both sides of each attainable limit for every applicable
position. Equality is allowed by the rule. This boundary test does
not claim that an exactly equal metric is attainable from each pair
of binary64 inputs. Report correct fits that fail and incorrect fits
that pass, with reasons. Synthetic outcomes do not select or alter
epsilon. Publish safe results and code for independent review before
formal authorization. Distinguish any review of the numerical core
from uncompleted formal file and authorization tests.
