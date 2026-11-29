# RTX 4070 v0.3 holdout capture status

As of 2026-11-29 UTC, both cohorts are complete and sealed.

| Cohort | Complete slots | Failed attempts | Pending slots | Audit |
| --- | ---: | ---: | ---: | --- |
| GEMM | 27 of 27 | 0 | 0 | [Complete audit](v03-rtx4070-gemm-seal.json) |
| Attention | 24 of 24 | 1 | 0 | [Complete audit](v03-rtx4070-attention-seal.json) |

The release used capture commit
`4ecde308dc086a073f8242c6f35fbb91d96a1161` and the device approval
SHA-256 `65c5ecfbc4a6c49842e035537cb51352fc4daf41e28ff44f41de900d87f3bd10`.
The RTX 4070 capture policy SHA-256 is
`3bb13b7307eabb803465a05cbcd939b78a6252bb2c54f3dc761c069ac2a8ed91`.

The [GEMM receipts](v03-receipts/rtx4070-gemm/) cover all 27 slots,
from 2026-11-27 23:35:58 to 2026-11-28 00:25:10 UTC. The
[attention receipts](v03-receipts/rtx4070-attention/) cover all 24
slots in two windows. The first, from 2026-11-28 00:31:41 to 00:59:09
UTC, completed 17 slots. The second completed the other seven, with
receipts from 2026-11-29 01:17:33 to 01:28:38 UTC. All 51 completed
attempts have unopened local reports listed in the
[mode-zero inventory](v03-receipts/rtx4070-seal-modes.txt). The audits
used receipt contents and file metadata. The
[partial attention audit](v03-rtx4070-attention-partial-seal.json)
from the first window is kept as it was.

## First window stop

Attention stopped after the desktop gate timed out for
[`b2-q20-kv20-s1217-d64-causal`, session 3, attempt 1](v03-receipts/rtx4070-attention/b2-q20-kv20-s1217-d64-causal-session-3.json).
Its receipt SHA-256 is
`9406dcf4b7e2a7488bfe416b6fa9765439c38a87319859798d9556cfedcd335b`.
The attempt left a `protocol_failed` receipt and host sidecar. The
timed session had not started, so the attempt has no sealed report.

## Second window

The slots ran one at a time in this order. Every receipt is `complete`
with 10 blocks.

| Case | Session | Attempt | Receipt written (UTC) |
| --- | ---: | ---: | --- |
| `b2-q20-kv20-s1217-d64-causal` | 3 | 2 | 01:17:33 |
| `b1-q24-kv24-s3840-d128-causal` | 3 | 1 | 01:19:00 |
| `b2-q24-kv6-s1347-d64-full` | 3 | 1 | 01:22:14 |
| `b1-q32-kv4-s3328-d128-full` | 3 | 1 | 01:23:42 |
| `b1-q32-kv8-s1795-d64-causal` | 3 | 1 | 01:25:26 |
| `b2-q24-kv6-s2305-d128-causal` | 3 | 1 | 01:26:53 |
| `b1-q16-kv16-s640-d64-full` | 1 | 1 | 01:28:38 |

- The `b2-q20` retry used its
  [separate approval](v03-approvals/retries/rtx4070/b2-q20-kv20-s1217-d64-causal-session-3-attempt-2.json),
  which names the failed receipt above. The failed receipt is unchanged.
- The first start of `b2-q24-kv6-s1347-d64-full`, session 3, stopped
  before the capture entry. Its wrapper checks twice that the cached
  `origin/main` matches the published branch. The release lead merged
  #54, a documentation change, at 01:19:07 UTC, between the two checks,
  so the second one failed. No start marker, receipt, report or other
  capture artifact existed for the slot. It was then started as
  attempt 1, and the log of the stopped start is kept. #55 was merged
  at 01:23:21 UTC while the next slot was running, and that slot
  completed. #55 changed files on `main` under the paths that the
  capture-code check covers. The capture checkout stayed clean at
  `4ecde30` throughout, and `main` was used only for the published
  plan and approvals, so neither merge changed the code that ran.
- `b1-q16-kv16-s640-d64-full`, session 1, was the pre-timing restart
  from [the amendment](v03-rtx4070-attention-pre-timing-amendment.md),
  with its [separate approval](v03-approvals/pre-timing/rtx4070/b1-q16-kv16-s640-d64-full-session-1-attempt-1.json).
  It ran last through the released capture entry, because the local
  wrapper skips this slot. The original start marker is preserved.

The labels stay unopened until the frozen predictions are archived and
opening is approved.
