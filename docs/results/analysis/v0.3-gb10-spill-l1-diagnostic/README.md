# GB10 spill L1 diagnostic public evidence

Both CSVs are derived from the unmodified formal capture receipt
`capture.json` (SHA-256
`10940528e4e9f1ab65a8b52963ee01f07ddd2597f4bbf223b4e1975cbd1fc34e`).
The internal analysis copy named `capture-input.json` is byte-identical.
The original and associated gate, device, command and stderr receipts
stay in the internal archives. [Result and original artifact hashes](../v0.3-gb10-spill-l1-diagnostic-result.md)

- [Duration samples](duration-samples.csv) retain the process ordinal, group, logical
  point, timing type and all 15 sample durations in nanoseconds in
  acquisition order. Each process contributes 300 reload lists and
  48 S lists. Every S work set has separate launch and in-kernel
  window lists.
- [Flagged lists](flagged-lists.csv) include one row for every Rule 1 or Rule 2
  flag. It gives the ratio as a round-trip decimal representation of
  the computed floating-point value, with no display rounding.
- The exporter retains only those columns and computes the flags from
  the retained timings. It omits all other fields, including
  host-check telemetry and process details, recorded status and flags,
  device and binary bindings, SM placement, clocks, stack and resource
  data, schedule metadata and auxiliary S latency samples. The CSV
  `process` column is the formal attempt number.

Regenerate with `python3 derive-evidence.py CAPTURE_JSON OUTPUT_DIRECTORY`.
The output directory must already exist and contain neither CSV. The
script verifies the original SHA-256 and checks the computed flag
identities against the original receipt before writing.

To verify using only the public samples, compute each list's
minimum, inclusive first and third quartiles and median. Use
`(q3 - q1) / median > 0.10` for Rule 1 and
`max / min > 1.5` for Rule 2. Count flags by process and group, using
allowances of 15 and 45 for reload and 2 and 7 for S, respectively.
Check every duration against 1,000,000 ns. These checks show that
every process clears the floor and every process exceeds the S
Rule 1 allowance. Three voids leave at most two possible valid
processes within the five-process cap, so the registered result is
unresolved.

The CSVs cannot independently establish device identity, runtime
resource and placement checks, thermal stability, host quiet or
in-process host checks, lock ownership, or the correspondence to
the frozen run. Those checks rely on the original receipts and
the internal audits.
