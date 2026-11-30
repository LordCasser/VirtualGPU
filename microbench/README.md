# Microbenchmark suite

CUDA C++ benchmarks that read a GPU's static limits and measure its real rates, latencies and dispatch behavior. `collect_profile.py` runs them all and writes one profile JSON (`schemas/gpu_profile.schema.json`). Nothing here is fitted to GEMM or attention timings.

| File | What it is |
| --- | --- |
| `src/vgpu_bench.cu` | The `vgpu_bench` binary and its subcommands (`dram-bw`, `l2`, `mma`, `cta-dispatch`, `spill-latency` and more) |
| `src/m2_kernels.cuh` | Kernels for the closed loop, pipeline, sync loop, SFU, shuffle and spill benchmarks |
| `src/narrow_kernels.cuh` | Post-hoc narrow-load benchmarks (`gmem-narrow`, `sync-loop-narrow`): 1 to 16 B register-staged loads, aligned and offset rows, from hot L2 and DRAM |
| `src/narrow_validate.cuh` | Follow-ups: new validation points for the DRAM-side narrow request form (`gmem-narrow-validate`, `sync-loop-narrow-validate`) and register staging split into loads and shared memory stores (`stage-narrow`, `stage-narrow-batched` with every load issued before the first store and Triton's swizzled layout, `stage-narrow-validate` and `stage-narrow-k1`, new points for the staging forms), and `h5-dram` and `h5-staging`, the same points under a launch schedule for the GB10 redo (`docs/results/analysis/v0.3-gb10-h5-redo-registration.md`, scored by `validation/h5_redo.py`) |
| `src/barrier_pipeline.cuh` | `barrier-pipeline`: the sync-loop hot-L2 `cp.async` step with 0 to 14 barriers per step, the test points of the per-barrier sync charge (`docs/results/analysis/v0.3-barrier-sync-form-registration.md`, checked and scored by `validation/barrier_sync.py`); runs only under a launch schedule |
| `build.py` | Builds `vgpu_bench` for one architecture |
| `collect_profile.py` | Runs every benchmark and writes the profile |
| `long_launch.py` | Freezes a mode's pilot output into a launch schedule and verifies a capture against it (`--launch-schedule`, also accepted as `--long-read-schedule`) |
| `run_narrow.py` | Repeats a narrow-load benchmark behind the thermal gate; not part of the profile |
| `dram_dispersion.py`, `src/cpu_stream.c` | GB10 DRAM dispersion study: long DRAM launches (`dram-dispersion`) with and without a controlled CPU memory load or a build |
| `host_quiet.py` | Host CPU quiet check for captures on GPUs that share memory with the CPU |

## Build

Install `nvidia-cuda-nvcc` and `nvidia-cuda-runtime` in the project virtual environment, then build for your GPU:

```bash
.venv/bin/python microbench/build.py --arch sm_89
```

Pass `--nvcc <path>` to use a system CUDA toolkit instead.

## Run

```bash
.venv/bin/python microbench/collect_profile.py --output profiles/<gpu>.json
```

Lock clocks first when you can. On WSL2 clocks can't be locked from Linux, so the collector records the observed clocks, sets `clock_policy.locked = false` and widens `rel_uncertainty` for clock sensitive fields.

The full steps, including the checks to run before you open a pull request, are in [contributing a profile](../docs/guides/contributing-a-profile.md).

## Long-launch MLP calibration

Use `python -m microbench.long_mlp reference` to archive the current
profile's per-point expectations. Run `pilot` for `mlp`, `strided-mlp`,
`dram-bw` and `l2` under `flock /tmp/virtualgpu-gpu.lock`. Name the
receipts `<mode>.json` in one pilot directory. `freeze` binds all four
pilot receipts and emits `<mode>.steps` alongside the freeze JSON.
Run `capture` under the same lock, naming the receipts
`<mode>-<repeat>.json` for repeats 1 through 5. Run `audit` offline on
the freeze and capture directory to verify the step counts, durations
and all three shared dispersion checks.
See the [long-launch capture plan](../docs/results/analysis/v0.3-mlp-long-launch-plan.md).

## GB10 barrier-pipeline measurement

Follow the [registration](../docs/results/analysis/v0.3-barrier-sync-form-registration.md)
and [amendment](../docs/results/analysis/v0.3-barrier-sync-form-amendment.md).

1. After measurement approval, acquire `/tmp/virtualgpu-gpu.lock` on Spark 1
   with blocking `flock` before transferring the source bundle. Hold the
   lock through compilation, the assembler check and transfer of its
   evidence back to the local machine. Use the reviewed measurement
   commit and the installed CUDA toolkit to rebuild
   `vgpu_bench` with `microbench/build.py --arch sm_121a --nvcc <path>`.
   Record the source commit, compiler version and new binary SHA-256.
   Keep the binary and its original pathname for capture.
2. From the bundle root, with `BINARY` and `RUN_DIR` set to absolute paths,
   dump and check the new binary.

   ```sh
   mkdir -p "$RUN_DIR"
   python -m validation.barrier_sync sass-check "$BINARY" "$RUN_DIR/sass-check.json"
   ```

   The check archives SASS and resource reports for the same binary.
   It verifies all 24 barrier instances and compares B=2 with the
   four reference cp.async kernels. It reports each emitted step's
   ordered work, operand origins, accumulator groups, complete
   instruction differences and the number of steps per back edge.
   Identical instruction words and launch arguments establish that
   the executed work also matches when the compiler unrolls MMA.
   With different instruction words the comparison is unresolved,
   and the report retains every decoded and encoded instruction change.
   Report any failed or unresolved comparison, including spills, and
   return the evidence for review. After the lead and reviewer 13 have
   reviewed the SASS and cleared the pilot, reacquire the lock and use
   the same binary.

   ```sh
   python microbench/long_capture.py pilot "$BINARY" "$RUN_DIR" --modes barrier-pipeline
   ```

   Check each exit status before proceeding. Preserve the disassembly,
   resource reports, pilot output, frozen schedule and manifest. Release
   the lock after transferring them.
3. Locally, from the clean measurement checkout with its own formal core
   build approved for this comparison, run the freeze command below.
   Both columns use draw 0
   (`draws=0` in the mechanism recheck). With `draws>0`, adding
   `pipeline.barrier_step_ns` inserts a perturbation dimension and
   shifts the random sequence for later dimensions, including on
   kernels with at most one barrier per step. Draw 0 uses the nominal
   profile, so the registered comparison is unaffected by this shift.
   Commit the frozen predictions
   with a pathspec before the first formal process starts. Have reviewer
   12 verify the committed freeze, including the manifest, profile,
   core build and SASS evidence. Wait for capture approval.

   ```sh
   python -m validation.barrier_sync freeze "$RUN_DIR" "$RUN_DIR/sass-check.json" "$FROZEN"
   ```

4. Reacquire the lock on Spark 1 and use the original binary and pilot
   directory. Capture five valid independent rounds with at most two
   extra rounds. Reduce once the rounds finish and preserve every
   attempt and its verdict. Transfer the complete run evidence under
   the lock and release it.

   ```sh
   python microbench/long_capture.py capture "$BINARY" "$RUN_DIR"
   python microbench/long_capture.py reduce "$RUN_DIR"
   ```

5. Locally, run `python -m validation.barrier_sync score "$FROZEN" "$RUN_DIR" "$RESULT"`
   with the committed predictions. Package the source and binary
   provenance, pilot, predictions, raw rounds, gate receipts, reduction
   and score with `SHA256SUMS` and a README. Give reviewer 12 the
   immutable bundle in
   `~/kei-scratch/virtualgpu/audit/10-barrier-pipeline-<measurement-commit7>/`.

The B=2 source follows the hot-L2 reference for the 4 MiB masked
buffer, grid and address stride, copy/commit/wait order, the two
barriers, matrix operand selection, four MMA accumulator groups and
sink indexing. Both modes reduce CUDA event nanoseconds by the frozen
step count. Their JSON timing precision differs (four decimals here,
two in the reference). The dedicated mode uses a 256-step initial pilot
seed (128 in the reference), checks feasible residency and allocates a
sink for its two-CTA-per-SM maximum. It disables step-loop unrolling to
make the barrier count explicit in SASS. The reference leaves step-loop
unrolling to the compiler. Report the observed unrolling with the result.

## Synchronous-load sharing measurements

`sync-load-share` uses the synchronous register-staged loop from
`sync-load-reuse`. The L2 arm has 20 points with 64 KiB regions. The DRAM
arm adds four two-CTA points with 4 MiB regions and a read-only flush.
Sharing is scoped to one SM. In the `a_only` arm, A uses the SM's region
and B uses the CTA's region.

See the [R1 registration](../docs/results/analysis/v0.3-l1-reuse-model-registration.md)
and the [original capture plan](../docs/results/analysis/v0.3-sync-load-gemm-plan.md).
On GB10, the two L2 points at two CTAs per SM with full sharing repeat
the discovery geometry, and those two and the four DRAM points are
descriptive. On the RTX 4070, keep the original 12 `sync-load-reuse`
points and the 20 new L2 points as separate measurement sets under the
approved quiet desktop window.

Before an approved campaign, bind the assembler output for the exact
measurement binary with
`python -m microbench.sync_load_share check-binary BINARY SASS_CHECK.json --arch ARCH`.
For the original point grid, add `--mode sync-load-reuse`. The check
compares default and `.cg` loads, verifies both instances read the SM ID
and have matching barrier, shared-memory and MMA instruction counts,
and rejects stack, local memory and static shared memory use. It stores
the SASS and compiler resource report alongside the receipt.

For any `sync-load-share` pilot or capture JSON, run
`python -m microbench.sync_load_share check-points RAW.json POINT_CHECK.json`.
For the original grid, add `--mode sync-load-reuse`. Keep the raw SM
IDs and the report, including any void point. Launch IDs are recorded
in issue order, including warmups and earlier pilot trials. The checker
validates the grid, region sizes, shared-memory requests, occupancy
and CTA counts for every launch.

The GB10 campaign has separate entry points. For their arguments use
`python -m microbench.r1_gb10_capture pilot --help`,
`python -m validation.r1_gb10 freeze --help`,
`python -m microbench.r1_gb10_capture formal --help` and
`python -m validation.r1_gb10 score --help`.

1. After the registration and implementation merge and the coordinator
   releases the device steps, use the qualified binary and its SASS
   receipt to run `pilot` under the inherited GPU lock. Keep the raw
   pilot in the private archive. The command exports a timing-free
   design, its receipt, the schedule and a separate timing-free
   schedule record. The pilot sizes the points and checks startup
   conditions. Its in-process host check is retained as telemetry.
   Only a formal in-process host failure voids a whole process.
2. Use `freeze` on a CPU with the clean formal core wheel. Pass the
   export, receipt, schedule, binary and matching SASS evidence
   explicitly. The bundle contains both lengths of every point's IR
   and the locked prediction manifest. Publish it for independent
   review before asking for capture approval.
3. After the independently reviewed manifest SHA is approved on main
   and formal capture is released, run `formal` under the inherited GPU
   lock with the exact approved manifest, SHA, static inputs and
   original pilot directory. The schedule comes from that directory.
   Keep every startup receipt and timed process. A startup failure
   requires a new release before `--resume`.
4. Use `score` with the approved freeze and the private formal
   archive. It verifies the input bindings, reduces the formal
   processes and reports only the GB10 decision.

### GB10 pilot release record

The coordinator supplies a private release file and its SHA-256
independently. The pilot accepts that file via `--release` and the
approved digest via `--release-sha256`. The record is a JSON object
with `status: approved`, `phase: pilot`, `device: gb10`, and these
bindings:

| Key | Value |
| --- | --- |
| `run_dir` | Resolved absolute path of the new private pilot archive |
| `registrations` | Repository-relative paths from `validation.r1_gb10.REGISTRATIONS` mapped to the SHA-256 of each file's published bytes |
| `sources` | Repository-relative paths from `validation.r1_gb10.SOURCES` mapped to the SHA-256 of each file's published bytes |
| `static_inputs` | SHA-256 hashes under `binary`, `sass_receipt`, `sass` and `resources` |

Before querying the device, the pilot verifies this release against
the current published `origin/main`, the checkout and the actual
static artifacts. The formal capture instead verifies the separately
approved prediction manifest against `origin/main` before any query
or gate. Both commands check the queried device geometry before
starting a gate or a timed process. The export receipt carries hashes
of the release, timing-free design, schedule and private original.
Keep the release bytes and their private path in the pilot archive.

### Device identity and formal reservation

The same binary queries CUDA device 0 and counts the devices its
runtime can see. Timing explicitly selects CUDA device 0. The wrapper
requires exactly one CUDA device and rejects visibility or ordering
overrides. The pilot's private device record contains the UUID, a
random nonce and the original directory's resolved path, filesystem
device and inode. The export contains only the SHA-256 of the entire
private record. Keep UUIDs and per-query receipts private. The
formal runner checks the same UUID before the gates and again before
timing each process, including after a restart.

The only formal output path is `formal/` under that exact pilot
directory. Preflight verifies all required private pilot artifacts
against the approved freeze. Copied or aliased pilot paths cannot
reserve the session. The runner creates a persistent
`formal-reservation.json` in the bound pilot directory before
creating the formal directory, and always creates both exclusively.
These controls apply to the official entry point. They cannot
establish that someone did not bypass the entry point or remove
local state.

A recorded startup gate failure can be resumed in the same directory
when the coordinator supplies `--resume-release` and the approved
`--resume-sha256` with `--resume`. The private release is a JSON
object with `status: approved`, `phase: formal-resume`, the exact
fields from `formal/capture.json`, `state_sha256` for
`formal/state.json`, and `failure_sha256` for the referenced attempt's
`startup.json`. A consumed release stays in that attempt's
`resume-used.json`. An identity failure stops before timing, and a
process with a start marker can never be replaced after interruption.

### Source and schema bindings

`validation/r1_gb10_sources.py` checks the repository dependency
inventory by walking Python import syntax, including function-local
and relative imports, and C++ include directives starting from the
measurement translation unit. Known path additions are explicit.
The unrelated Triton workers' dynamic module loads are mapped to no
R1 runtime imports and their reviewed source bytes are pinned.
New unresolved imports or includes stop the workflow. The build
driver and project build configuration enter the inventory alongside
the Python and CUDA source files. The compiler, toolkit and build
command belong in the separate static build evidence. Cargo inputs
and the core tree are bound through the clean formal wheel and
compiled-source digest. The manifest binds schemas, profile and
registration separately. Formal capture and scoring compare the
specific approved files against published and local bytes, so an
unrelated change to main has no effect.
