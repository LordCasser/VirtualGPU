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
