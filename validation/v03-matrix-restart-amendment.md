# v0.3 matrix restart amendment

**Status: approved.** Both project owners approved these rules before
merge. This amendment records one specific restart after a checker
defect. It grants no authority to build, run a stage, open labels or
score. Technical review and stage authorization are separate from
approval of this amendment.

Both owners approved the complete amendment:
[LukeGus](https://github.com/VirtualGPU/VirtualGPU/pull/106#pullrequestreview-6229105735) and
[ZacharyZcR](https://github.com/VirtualGPU/VirtualGPU/pull/106#issuecomment-7495140046).
The approved text differs from this file only in this status header.

Introduce this amendment once on the first-parent history of main
and keep its bytes unchanged after merge.

Before merge, update the status and title and link both owners' public
approvals of the final restart rules. Introduce this amendment once on
the first-parent history of main and keep its bytes unchanged after
merge. The public comment below records the direction for drafting the
restart. Approval of the complete amendment is pending.

## First attempt

The first attempt used annotated tag object
`4d12c9e6fd0377dcdd54f8b80e61efe67d2c3f32`, named `v0.3-final`,
and commit `549bef71ff2b39f3086382278a343a21bacca868`. Preserve the
tag object and its commit, the original authorization and outputs, the
producer attempt marker, the original build and deployment evidence,
and the independent checker's private failure evidence.

| Record | SHA-256 |
| --- | --- |
| `validation/v03-score-approval.json` | `20f84b8e19cab01d5e604a0d45638cb22e3d671af65ca092608ee835a095eee3` |
| `validation/v03-approvals/matrix.json` | `bec20950e30926f5df4ad696387e1d555e0ee5ec7ca46079ebb6406079d9b2aa` |
| `v03-fit-matrix.json` | `9bc137f56f6f8c27a24ebf295d6404a9b181270cd39cafabbc1eca3e84453f67` |
| `v03-fit-row-inventory.json` | `366a7a5d7f3e495f108bd445ba0491583c4ce22e8d764529c4d772ffcc885988` |
| `v03-matrix-environment-receipt.json` | `cad98292250ed487046881d494819286400ab760b31466ee5e49615834abee10` |
| `v03-matrix-run.json` | `c36888dd90e2d3cd765734698fb7d057e3d1a1fa1d74cdcd6e1ac86ead41c10f` |
| Private stage 1 failure evidence | `db7686b9e6b1a7b648bfc06f175d557ac130f1b3b27b15e78c9253584f021aac` |

Matrix production completed with exit status 0. The independent stage 1
check stopped with exit status 2 before publication of a comparison
receipt. It created no checker attempt marker. The checker looked for
the MMA opcode under `op`. The registered IR names the operation in
`kind`, so the check incorrectly reported no MMA shape. This is a
checker failure, without a completed comparison or a numerical verdict.
Keep the failure details private. The first matrix and authorization
are retired for future execution and remain evidence of a completed
producer attempt. No first-attempt outputs may satisfy a second-attempt
gate.

## Exceptions and active paths

This amendment makes three exceptions to the previously fixed order
and identities for this recovery only. It permits one fresh matrix
attempt after this failure, replaces the active authorization paths
with the exact paths below, and permits a new annotated freeze tag
named `v0.3-final-2` after the new score approval. Keep the first
`v0.3-final` tag at its original object and target. Do not move,
delete or recreate it. Verify both published ref names, tag objects and
peeled commits before starting the second attempt. The second readers
require `v0.3-final-2` and reject a checkout with only the first tag.
An old clone must never be used to resume the first attempt.
[Owner direction on the restart](https://github.com/VirtualGPU/VirtualGPU/pull/105#issuecomment-7470689646)

For attempt 2, every freeze and ancestry requirement in the existing
[preregistration](v03-preregistration.md#freeze-and-release),
[release procedure](v03-holdout-release-draft.md#freeze-scoring-and-opening),
[freeze conditions](v03-freeze-conditions-amendment.md),
[RTX 4070 freeze-use amendment](v03-rtx4070-freeze-use-amendment.md)
and [training profile and freeze order amendment](v03-training-profile-amendment.md)
that refers to `v0.3-final` applies to `v0.3-final-2`. The tagged
revision and tag object in every second-attempt record are those of
the new tag. Historical references to the first attempt keep their
original meaning. The `v0.2-final` legacy tag stays unchanged.

| Record | Active path for the second attempt |
| --- | --- |
| Score approval | `validation/v03-score-approval-attempt-2.json` |
| Matrix authorization | `validation/v03-approvals/attempt-2/matrix.json` |
| Fit authorization | `validation/v03-approvals/attempt-2/fit.json` |
| Prediction authorization | `validation/v03-approvals/attempt-2/prediction.json` |

The first score and matrix approval files remain at their original
paths on main and retain their exact bytes and modes. The old fit and
prediction paths were never added and must stay absent. The second
readers use only the four active paths. The old approval files may be
present in the new tag tree as historical evidence. Only the
three **active** stage authorization paths must be absent from that
tree. The active score approval must be present there with the exact
published bytes. Reject old references, cross-attempt inputs and
fallback to an old authorization path.

The original rule against replacing a published score approval still
protects the first approval file. This amendment permits a separate,
new score approval at the fixed second-attempt path for a separately
reviewed code commit. The scorer's once-only rule, including its
rename-aware check, applies at the new path. Each active authorization
must be introduced once on first-parent published main, with no later
edits, mode or type changes, removals or reintroductions. Use the
registered path-state rule for stage authorizations and the registered
rename-aware rule for score approval.

Scoring rules, thresholds, holdouts, capture inputs, profiles, model,
training population, features, fitting settings and scientific
comparison criteria remain in force. Keep the existing scope and
execution registration bytes. Only the procedural exceptions above,
the independently reviewed checker corrections and necessary binding
code change under this amendment.

## Independent checker alignment

The active tag and path changes adapt the checker to the new attempt.
The [training and execution registration](v03-training-execution-amendment.md#stage-authorization-and-write-once-outputs)
requires each phase to bind the same tag, build and authorization chain.
The registered [formal entry point acceptance](v03-training-execution-amendment.md#formal-entry-point-acceptance)
still requires the clean tagged checkout, fixed Git history, independent
checker, exact refs and the no-fallback authority checks. The new tag
name and new authority paths above are the proposed scope of these
procedural changes. The checker must keep its independent validation
and the same scientific criteria.

The following table ties the correction set to the registered rules.
Line numbers refer to the already merged
[training and execution registration](v03-training-execution-amendment.md).
Where the registration specifies the check but not its literal code,
the independent checker uses the corresponding registered reader or
[historical feature adapter](v03_historical_features.py) as a reference.
It continues to implement the checks with the standard library.

| Checker correction | Registration basis |
| --- | --- |
| Find MMA operations by `kind` and keep the existing shape validation. | Lines 241-245 require MMA from validated IR operations. The public IR schema and historical feature adapter use `kind`. |
| Require expected artifact keys and compare values using the registered comparator, with no extra type-equality predicate for its fields. | Lines 215-227 preserve the legacy comparator's expected-key presence and comparisons. The separate typed attention checks remain in force. |
| For reused RTX 4070 attention holdout, require a typed report shape. If the report has `workload`, compare its six required fields by type and value. An explicit null fails. Extra mapping keys do not affect this fixed projection. | Lines 225-227 require presence-triggered workload checks, including null. Lines 239-245 require typed attention geometry and an independent implementation. |
| For RTX 4070 attention development, compare the report shape to the suite by ordinary Python equality, as in the producer's `_identity_and_protocol`. Keep the report workload mandatory and compare its six required fields by type and value, allowing extra mapping keys. | Line 165 binds this source to the suite for workload and geometry. Lines 225-227 retain typed workload checks. The producer's [historical reader](v03_fit_historical.py) checks the six workload fields at lines 550-555 and uses ordinary equality for the separate development shape comparison. |
| Drop the added timer assertion for attention development. | Lines 162-166 expressly include timer checks for other affected source groups. The attention-development row specifies warmup, seed, valid trials and cache regimes. Its existing source-specific producer does not check this timer field. |
| Verify the six typed attention workload fields in IR metadata against the bound case. | Lines 239-245 require workload and typed shape agreement across report, manifest and IR. The admission comes from the bound case and IR sources. |
| Verify attention IR block sizes, warps and stages against the bound manifest configuration. | Lines 239-245 require block geometry, warps and stages against report, manifest and IR. |
| Verify attention IR target architecture against the fixed device target. | The registration has no separate sentence requiring this attention IR metadata comparison. Lines 242-244 require the checker to reproduce the registered adapter's requirements independently. The [adapter](v03_historical_features.py) compares the IR target to the bound manifest target at line 127. The checker's two fixed device targets match the [bound v0.2 attention manifest](v02-attention-holdout.json). |
| Compare report JIT tile and warps to GEMM key/manifest, and attention warps and stages to the key and manifest or suite. | Lines 239-245 specify these geometry checks. The [historical inventory's feature sources](v03-historical-fit-inventory.md#feature-sources) identifies the report, key and manifest evidence admitted for each source. |
| Compare the existing 19-field JIT projection across effective sessions. Keep top-level precedence over toolchain fields and three-dimensional grid normalization. | The registration has no separate sentence prescribing this 19-field cross-session projection. Lines 242-244 require independent reproduction of the producer requirements. The [producer's projection and session comparison](v03_fit_historical.py), lines 641-700, supply the field set and cross-session rule. Registration lines 220-223 also preserve field precedence and grid normalization. |
| Require the recorded two-second attention development warmup, typed attention development workload, and a typed workload check when the GB10 attention report supplies that key. | Line 165 names the development warmup check without prescribing two seconds. The exact value follows from lines 242-244 and the [producer's warmup check](v03_fit_historical.py) at line 556. Lines 225-227 and 239-245 govern typed workload checks. The [producer's attention adapter](v03_historical_features.py), lines 135-141, checks supplied holdout workload fields. This row does not introduce typed comparison of the separate development report shape. |
| Update the nine-source synthetic fixtures to the admitted schema and exercise the discriminator and binding checks with two public v0.2 IR examples. | Lines 235-245 define the admitted IR shape and independent checks. Lines 619-626 require independent testing with synthetic end-to-end cases. The public examples support the schema tests without adding observations to the training population. |

The existing integer resource guards remain as implemented. The
correction set changes no target formula, row order, Class A or Class B
criterion, and uses no new historical source. Technical checks and code
review do not replace either owner's approval. They provide no proof
about the result of the second formal stage 1 check.

## Order and approvals

1. Both project owners approve this exact amendment and its recovery
   scope publicly. Merge the approved text and independently reviewed
   checker corrections and path-binding code. Demonstrate no changes
   to the scientific rules or frozen inputs. Verify the entire
   authorization chain with synthetic fixtures before formal use.
2. Let `score_code_commit` identify an already merged, independently
   reviewed snapshot that contains the new binding code. Introduce
   the new score approval in a separate main commit. Both owners must
   publicly name its exact SHA-256 and `score_code_commit` before merge.
   It binds the same manifest release, profiles and registered control
   IDs, with no fit output reference.
3. After separate owner authorization, create the annotated
   `v0.3-final-2` tag on the new approval or its descendant.
   Check the whole required source and profile bindings on the final
   tree. Build from that clean tagged revision. Generate and independently
   review a new formal wheel, build receipt and private runtime
   expectation. Hold the old evidence in its old root. Use a separate
   newly provisioned public output root and private evidence roots
   for the second attempt. Reuse only separately verified immutable
   inputs permitted by the registration.
4. Both owners publicly approve the exact new matrix authorization
   SHA-256, after reviewing the new tag, build, environment,
   source maps and deployment. Merge it, produce the matrix once, and
   perform the independent stage 1 comparison only under that authority.
5. After a complete stage 1 PASS, repeat the established fit and
   prediction approval sequence on the new paths. The owners publicly
   approve each exact byte digest before it is merged or used.
   Use the second attempt's receipts and outputs throughout.
6. Freeze and publish only the second attempt's results and evidence.
   Keep the existing freeze and opening paths if they are unused.
   Label opening still requires LukeGus's separate approval for the
   exact published freeze and the matching opening record.

Require the following ancestry, with strict edges denoting distinct
commits:

`release.code_commit <= score_code_commit < score_approval_2 <= tag_2 < matrix_approval_2 < fit_approval_2 < prediction_approval_2 < frozen_at < opened_at`.

The existing `plan_commit < score_approval_2` rule also applies.
The approved amendment, path-binding code and original matrix approval
must precede the new score approval, and the old tagged revision must
be an ancestor of the `v0.3-final-2` revision. Receipts provide additional
dependencies between the Git commits. They do not change the ancestry
checks into timestamp checks.

The second attempt uses the existing once-only mechanisms on new,
digest-bound roots and authorities. Recheck the exact tag object and
commit before each stage, including an operator check before an offline
checker. Preserve any new marker, evidence and residue. A failed
second attempt does not authorize a rerun, a tag move, another tag
name or a third authorization path. Stop for a new public owner decision.
