# GB10 barrier-pipeline prediction freeze

Predictions were frozen on 2026-11-29T02:55:16+00:00 before formal capture.
The clean formal core was built from `3790afe05c80c18829b9e0b87636d0b163fb3bfd`.
The registered [freeze command](../../../../validation/barrier_sync.py)
ran the unmodified GB10 0.23.0 profile and an in-memory copy with only
`measured.pipeline.barrier_step_ns` added. It used draw 0 for all
96 registered points. There are no exclusions. R1 was left off.

All 32 points with zero or one loop barrier have identical predictions
between the two forms. The registered regression comparison is exact
for eight `fixed_sync_ns`, ten `stage_sync_overhead_ns` and 564
`sync_stage_loop` points. The last set uses the existing recheck IR
without loop barrier ops as specified by [the amendment](../v0.3-barrier-sync-form-amendment.md).

The pilot binary, 96 launch lengths, schedule and SASS receipt are
bound to the [registered design](../v0.3-barrier-sync-form-registration.md).
The pilot schedule and SASS check were reproduced from the archived
pilot output and disassembly. The binary digest is taken from the
matching pilot manifest and SASS receipts.

| Artifact | SHA-256 |
| --- | --- |
| Current profile | `f5fa8ecccc7900bf409a2c06f6119fd57c1c915c5d97d537d152335612ab0006` |
| In-memory form profile | `a1ddca011ef6461c4dc5ecf711eb841747216c4f4d9c1d912300165f002b50d7` |
| Barrier-step judge | `b478862cc0b48f9939ad8943fbbf9eb268a438e969bfd50e474328c489a920bd` |
| Pilot binary | `67864ece5606fcba6e1921b7b7fc72e6a70d7c940a4dd0977cc18f76c95781ea` |
| Pilot input | `5c6f0f57b40508e61bf368eeab4643ef9b29790179752074c74fc105a68e1bb9` |
| Schedule manifest | `5957a0f9b74e92b10f5141b4f3160a0d6853abaedd258e3ee08658af3052205a` |
| Schedule | `f6c275192f8d97bc482f08e3c98fe14ad3769dcd5272cc9f22ea244d34f1210a` |
| Launch freeze record | `348021cca9c8563cf1383174ec1193e617c74a5a528ad98b30686f48f3813d12` |
| SASS check receipt | `fa63faa2a1c6d605e4c32426fed3c8da2527eccbfd59abc0d3524b993771ff01` |
| SASS listing | `574bbb4674a7dddf5d5634822c2af909d2e3a6508abe61fc07f24343fce38b6e` |
| Resource listing | `cfe44dacc62d0bede055a5fb95c2f72578c0a0696dd5477f4c6273d48cc5cec1` |
| Freeze script | `27318af6357cb6ebb0750ca6bf23695e92c64b094c1d1152820c889efbdd9968` |
| Compiled source tree | `7e1b4496d9edb5e47caf8b0899109a9d2998524ab63f3710e356ae9eba82ce6e` |
| [Frozen predictions](gb10-barrier-pipeline-frozen.json) | `be9637680a9eb106f59866e0ba01d03681145fe52e808923e90b6203a4fb06dc` |
