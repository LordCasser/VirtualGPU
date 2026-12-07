"""Verify the historical workflow helpers without a real report or fitted artifact."""

import math
import os
import struct
from copy import deepcopy
from hashlib import sha256

import pytest

from validation import v03_fit_historical as workflow


def matrix_row(case_id, *, cache="warm", split="holdout", device="gb10", family="gemm"):
    return {
        "source": {
            ("gb10", "gemm"): "gb10-v02-gemm",
            ("gb10", "attention"): "gb10-v02-attention",
            ("rtx4070", "gemm"): "rtx4070-m2-development",
        }[device, family],
        "case_id": case_id,
        "config_id": "fixture",
        "cache": cache,
        "device": device,
        "sample_count": 30,
        "measured_ns": 30.0,
        "tile": {
            "values": [1.0] * {"gemm": 13, "attention": 14}[family],
            "launch_ns": 0.0,
            "waves": 1,
            "wave_floor_ns": 2.0,
        },
        "original_split": split,
    }


def by_family(gemm, attention=()):
    return {"gemm": gemm, "attention": attention}


def inventory(rows):
    return {
        family: [
            {
                **{field: row[field] for field in ("source", "case_id", "config_id", "cache")},
                "report_sha256": ["b" * 64, "a" * 64, "c" * 64],
            }
            for row in items
        ]
        for family, items in rows.items()
    }


def test_order_rows_uses_python_string_order_and_keeps_the_original_split():
    rows = [
        matrix_row("case2"),
        matrix_row("case10"),
        matrix_row("case2", cache="cold"),
        matrix_row("Case2"),
        matrix_row("case1", device="rtx4070", split="development"),
        matrix_row("case2", family="attention"),
    ]
    ordered = workflow.order_rows(
        by_family(rows[:5], rows[5:]), inventory(by_family(rows[4::-1], rows[5:]))
    )
    assert list(ordered) == ["gemm", "attention"]
    assert ordered["gemm"] == [rows[i] for i in (3, 1, 2, 0, 4)]
    assert ordered["attention"] == [rows[5]]
    assert rows[0]["original_split"] == "holdout"


@pytest.mark.parametrize("change", ["duplicate", "missing", "extra", "split", "device", "family"])
def test_matrix_inventory_rejects_identity_drift(change):
    expected = [matrix_row("case1"), matrix_row("case2")]
    rows = [dict(row) for row in expected]
    if change == "duplicate":
        rows.append(rows[0])
    elif change == "missing":
        del rows[0]
    elif change == "extra":
        rows.append(matrix_row("case3"))
    else:
        key, value = {
            "split": ("original_split", "development"),
            "device": ("device", "rtx4070"),
            "family": ("family", "attention"),
        }[change]
        rows[0][key] = value
    with pytest.raises(
        ValueError, match="Duplicate|Missing or extra|provenance differs|matrix row fields"
    ):
        workflow.order_rows(by_family(rows), inventory(by_family(expected)))


def test_inventory_with_duplicate_expectations_stops():
    row = matrix_row("case1")
    with pytest.raises(ValueError, match="Duplicate"):
        workflow.order_rows(by_family([row]), inventory(by_family([row, row])))


def test_canonical_json_retains_signed_zero_and_round_trips_binary64():
    numbers = [-0.0, 0.0, 1.0, math.nextafter(1.0, 2.0), math.ulp(0.0)]
    data = {"z": numbers, "a": "\u03bb"}
    raw = workflow.canonical_json(data)
    assert raw.startswith(b'{"a":"\\u03bb","z":[-0.0,0.0,')
    assert raw.endswith(b"]}\n")
    restored = workflow.read_fixed_json(raw, sha256(raw).hexdigest())
    assert [struct.pack(">d", x) for x in restored["z"]] == [struct.pack(">d", x) for x in numbers]


@pytest.mark.parametrize(
    "raw,reason",
    [
        (b'{"a":1,"a":2}\n', "Duplicate JSON key"),
        (b'{"a":NaN}\n', "Nonfinite historical JSON"),
        (b'{"a":Infinity}\n', "Nonfinite historical JSON"),
        (b'{"a":-Infinity}\n', "Nonfinite historical JSON"),
        (b'{"row":{"key":1,"key":2}}\n', "Duplicate JSON key"),
        (b'{"a":1e999}\n', "Nonfinite historical JSON"),
        (b'{"a": 2}\n', "canonical historical JSON"),
        (b'{"a":"\xff"}\n', "UTF-8|utf-8"),
        (b"\xef\xbb\xbf{}\n", "canonical historical JSON"),
        ("{}\n".encode("utf-16"), "canonical historical JSON"),
        ("{}\n".encode("utf-32"), "canonical historical JSON"),
        (b'{"a":' + b"1" * 5000 + b"}\n", "limit"),
    ],
)
def test_invalid_or_noncanonical_matrix_json_is_rejected(raw, reason):
    with pytest.raises(ValueError, match=reason):
        workflow.read_fixed_json(raw, sha256(raw).hexdigest())


def test_wrong_matrix_sha_is_rejected():
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        workflow.read_fixed_json(b"{}\n", sha256(b"[]\n").hexdigest())


def test_fit_order_and_atomic_publication(tmp_path, monkeypatch):
    output = tmp_path / "fit.json"
    marker = tmp_path / "fit.started"
    calls = []

    def solve(rows, *, family):
        assert marker.exists() and not output.exists()
        assert rows[0]["case_id"] == family
        calls.append(family)
        return family

    monkeypatch.setattr(workflow, "fit_historical", solve)
    workflow.publish_once(
        output,
        marker,
        attempt={"stage": "synthetic-fit"},
        build=lambda: workflow.solve_families(
            {
                "attention": [matrix_row("attention", family="attention")],
                "gemm": [matrix_row("gemm")],
            }
        ),
    )
    assert calls == ["gemm", "attention"]
    assert output.read_bytes() == b'{"attention":"attention","gemm":"gemm"}\n'
    assert marker.read_bytes() == b'{"stage":"synthetic-fit"}\n'
    assert set(tmp_path.iterdir()) == {marker, output}


def test_second_family_error_leaves_a_marker_but_no_partial_fit(tmp_path, monkeypatch):
    output = tmp_path / "fit.json"
    marker = tmp_path / "fit.started"
    calls = []

    def solve(rows, *, family):
        assert rows[0]["case_id"] == family
        calls.append(family)
        if family == "attention":
            raise RuntimeError("synthetic failure")
        return "gemm"

    monkeypatch.setattr(workflow, "fit_historical", solve)

    def build():
        return workflow.solve_families(
            by_family([matrix_row("gemm")], [matrix_row("attention", family="attention")])
        )

    with pytest.raises(RuntimeError, match="synthetic failure"):
        workflow.publish_once(output, marker, attempt={}, build=build)
    assert marker.exists() and not output.exists()
    with pytest.raises(FileExistsError):
        workflow.publish_once(output, marker, attempt={}, build=build)
    assert calls == ["gemm", "attention"]


def test_atomic_link_preserves_competing_output_and_attempt(tmp_path, monkeypatch):
    output = tmp_path / "fit.json"
    marker = tmp_path / "fit.started"
    real_link = os.link

    def competing_link(source, target):
        output.write_bytes(b"existing\n")
        real_link(source, target)

    monkeypatch.setattr(workflow.os, "link", competing_link)
    with pytest.raises(FileExistsError):
        workflow.publish_once(output, marker, attempt={}, build=lambda: {"synthetic": True})
    assert output.read_bytes() == b"existing\n"
    assert marker.exists()
    assert [p.read_bytes() for p in tmp_path.glob(".fit.json.*")] == [b'{"synthetic":true}\n']


def test_already_published_output_never_starts_work(tmp_path):
    marker = tmp_path / "fit.started"
    output = tmp_path / "fit.json"
    output.write_bytes(b"existing\n")
    with pytest.raises(FileExistsError):
        workflow.publish_once(
            output, marker, attempt={}, build=lambda: pytest.fail("unexpected fit")
        )
    assert not marker.exists()


def test_interruption_consumes_the_attempt_without_creating_output(tmp_path):
    marker = tmp_path / "matrix.started"
    output = tmp_path / "matrix.json"

    def interrupt():
        assert marker.exists()
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        workflow.publish_once(output, marker, attempt={}, build=interrupt)
    assert marker.exists() and not output.exists()
    with pytest.raises(FileExistsError):
        workflow.publish_once(output, marker, attempt={}, build=lambda: pytest.fail("retry"))


def test_dangling_output_symlink_does_not_start_work(tmp_path):
    marker = tmp_path / "matrix.started"
    output = tmp_path / "matrix.json"
    output.symlink_to(tmp_path / "missing")
    with pytest.raises(FileExistsError):
        workflow.publish_once(output, marker, attempt={}, build=lambda: pytest.fail("work"))
    assert output.is_symlink() and not marker.exists()


def test_order_rows_rejects_unknown_outer_family():
    with pytest.raises(ValueError, match="outer GEMM and attention"):
        workflow.order_rows({"gemm": [], "other": []}, by_family([]))


def test_order_rows_rejects_a_source_in_the_wrong_outer_family():
    row = matrix_row("case", family="attention")
    with pytest.raises(ValueError, match="source provenance"):
        workflow.order_rows(by_family([row]), by_family([]))


@pytest.mark.parametrize("placement", ["file", "parent"])
def test_read_fixed_file_rejects_symlink_components(tmp_path, placement):
    data = b"{}\n"
    real = tmp_path / "real"
    real.mkdir()
    (real / "matrix.json").write_bytes(data)
    if placement == "file":
        link = tmp_path / "matrix.json"
        link.symlink_to(real / "matrix.json")
    else:
        parent = tmp_path / "linked"
        parent.symlink_to(real, target_is_directory=True)
        link = parent / "matrix.json"
    with pytest.raises(ValueError, match="link"):
        workflow.read_fixed_file(link, sha256(data).hexdigest())


def test_read_fixed_file_checks_actual_bytes(tmp_path):
    matrix = tmp_path / "matrix.json"
    matrix.write_bytes(b"{}\n")
    assert workflow.read_fixed_file(matrix, sha256(b"{}\n").hexdigest()) == {}
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        workflow.read_fixed_file(matrix, sha256(b"[]\n").hexdigest())


def test_read_fixed_file_rejects_same_byte_path_replacement(tmp_path, monkeypatch):
    data = b"{}\n"
    matrix = tmp_path / "matrix.json"
    replacement = tmp_path / "replacement.json"
    for path in (matrix, replacement):
        path.write_bytes(data)
    read_regular = workflow.read_regular

    def replace_after_read(directory, name):
        result = read_regular(directory, name)
        if replacement.exists():
            replacement.replace(matrix)
        return result

    monkeypatch.setattr(workflow, "read_regular", replace_after_read)
    with pytest.raises(ValueError, match="replaced while reading"):
        workflow.read_fixed_file(matrix, sha256(data).hexdigest())


def test_synthetic_matrix_publication_feeds_both_numerical_fits(tmp_path):
    rows = by_family(
        [matrix_row(f"case{i}") for i in (2, 0, 1)],
        [matrix_row(f"case{i}", family="attention") for i in (2, 0, 1)],
    )
    for family_rows in rows.values():
        for i, row in enumerate(family_rows):
            row["tile"]["values"] = [float((i + 1) * value) for value in row["tile"]["values"]]
            row["measured_ns"] = float(10 * (i + 1))
    identities = inventory({family: list(reversed(items)) for family, items in rows.items()})
    ordered = workflow.order_rows(rows, identities)
    output = tmp_path / "matrix.json"
    workflow.publish_once(output, tmp_path / "matrix.started", attempt={}, build=lambda: ordered)

    fixed = workflow.read_fixed_file(output, sha256(workflow.canonical_json(ordered)).hexdigest())
    assert all(
        [row["case_id"] for row in items] == ["case0", "case1", "case2"] for items in fixed.values()
    )
    fits = workflow.solve_families(fixed)
    assert list(fits) == ["gemm", "attention"]
    for family, width in (("gemm", 13), ("attention", 14)):
        fit, target = fits[family]
        assert fit.weights.shape == (width,)
        assert all(math.isfinite(weight) for weight in fit.weights)
        assert target.tolist() == [math.log(10), math.log(15), math.log(5)]


def test_zero_scale_in_second_fit_preserves_attempt_without_publishing_bundle(tmp_path):
    rows = by_family(
        [matrix_row(f"case{i}") for i in range(3)],
        [matrix_row(f"case{i}", family="attention") for i in range(3)],
    )
    for family_rows in rows.values():
        for i, row in enumerate(family_rows):
            row["tile"]["values"] = [float(i)] * len(row["tile"]["values"])
    for i, row in enumerate(rows["attention"]):
        row["tile"]["values"][-1] = i * 1e-200

    output, marker = tmp_path / "fit.json", tmp_path / "fit.started"
    with pytest.raises(ValueError, match="finite positive feature scale: column 13$"):
        workflow.publish_once(
            output, marker, attempt={}, build=lambda: workflow.solve_families(rows)
        )
    assert set(tmp_path.iterdir()) == {marker}


@pytest.mark.parametrize("depth", [10_000, 50_000, 100_000])
@pytest.mark.parametrize("start,end", [(b"[", b"]"), (b'{"a":', b"}")], ids=["list", "object"])
@pytest.mark.parametrize("complete", [False, True], ids=["unclosed", "complete"])
def test_deep_matrix_json_is_rejected_without_echoing_input(depth, start, end, complete):
    raw = start * depth
    if complete:
        raw += b"0" + end * depth + b"\n"
    with pytest.raises(ValueError, match="^Historical JSON nesting is too deep$") as error:
        workflow.read_fixed_json(raw, sha256(raw).hexdigest())
    assert error.value.__suppress_context__


def test_canonical_serialization_recursion_error_is_also_rejected(monkeypatch):
    data = 0
    for _ in range(10_000):
        data = [data]
    # Return a parsed tree to exercise recursion in the real encoder independently.
    monkeypatch.setattr(workflow.json, "loads", lambda *args, **kwargs: data)
    raw = b"null\n"
    with pytest.raises(ValueError, match="^Historical JSON nesting is too deep$"):
        workflow.read_fixed_json(raw, sha256(raw).hexdigest())


@pytest.mark.parametrize("start,end", [(b"[", b"]"), (b'{"a":', b"}")], ids=["list", "object"])
def test_deep_but_valid_matrix_json_round_trips(start, end):
    raw = start * 800 + b'[-0.0,5e-324,"\\u03bb"]' + end * 800 + b"\n"
    result = workflow.read_fixed_json(raw, sha256(raw).hexdigest())
    for _ in range(800):
        result = result[0] if start == b"[" else result["a"]
    assert result[0].hex() == "-0x0.0p+0"
    assert result[1].hex() == math.ulp(0.0).hex()
    assert result[2] == "\u03bb"


@pytest.mark.parametrize("family", ["gemm", "attention"])
@pytest.mark.parametrize(
    "case_ids", [("case2", "case10"), ("case2", "case2")], ids=["reversed", "duplicate"]
)
def test_solve_rejects_unordered_rows_in_either_family_before_solving(
    family, case_ids, monkeypatch
):
    rows = {
        name: [
            matrix_row(case, family=name)
            for case in (case_ids if name == family else ("case10", "case2"))
        ]
        for name in ("gemm", "attention")
    }
    monkeypatch.setattr(
        workflow, "fit_historical", lambda *args, **kwargs: pytest.fail("fit called")
    )
    with pytest.raises(
        ValueError, match=f"Historical {family} row keys must be strictly increasing"
    ):
        workflow.solve_families(rows)


def history_fixture():
    gemm_sources = [
        "gb10-phase2-primary",
        "gb10-phase2-secondary",
        "v02-gb10-gemm",
        "rtx4070-m2-development",
        "rtx4070-phase1-workload-holdout",
        "v02-rtx4070-gemm",
    ]
    attention_sources = [
        "v02-gb10-attention",
        "rtx4070-phase4-development",
        "rtx4070-phase4-v02-holdout",
    ]
    gemm = {key: {"cases": {f"g{i}": [128, 256, 128] for i in range(9)}} for key in gemm_sources}
    gemm["v02-rtx4070-gemm"]["cases"]["v02-rtx4070-prefill-1536"] = gemm["v02-rtx4070-gemm"][
        "cases"
    ].pop("g8")
    return {
        "gemm": gemm,
        "attention": {
            key: {"cases": {f"a{i}": 512 for i in range(8)}} for key in attention_sources
        },
    }


def test_report_plan_derives_exact_names_and_preserves_numbered_retry():
    plan, paths = workflow.report_plan(history_fixture())
    assert len(paths) == 261
    assert plan["rtx4070-m2-development"]["g0"]["warm"] == (
        "reports/results/m2/g0-session-1.json",
        "reports/results/m2/g0-session-2.json",
        "reports/results/m2/g0-session-3.json",
    )
    assert plan["rtx4070-m2-development"]["g0"]["cold"] == (
        "reports/results/m2/clean-cold/g0-session-1.json",
        "reports/results/m2/clean-cold/g0-session-2.json",
        "reports/results/m2/clean-cold/g0-session-3.json",
    )
    assert plan["rtx4070-v02-gemm"]["v02-rtx4070-prefill-1536"]["cold"] == (
        "reports/results/v02-rtx4070/gemm/sealed/v02-rtx4070-prefill-1536-session-1.json",
        "reports/results/v02-rtx4070/retry-prefill-1536-session-2/gemm/sealed/"
        "v02-rtx4070-prefill-1536-session-2.json",
        "reports/results/v02-rtx4070/gemm/sealed/v02-rtx4070-prefill-1536-session-3.json",
    )
    assert (
        "reports/results/v02-rtx4070/gemm/sealed/v02-rtx4070-prefill-1536-session-2.json"
        not in paths
    )
    assert "reports/results/phase2-gb10/primary/sealed/g0-session-3.json" in paths
    assert "reports/results/phase2-gb10/secondary/sealed/g0-session-3.json" in paths
    assert "reports/results/attention-fde371d/development/a0-session-2.json" in paths


@pytest.mark.parametrize(
    "fault,message",
    [
        ("substitute", "independent file plan"),
        ("duplicate", "Duplicate historical manifest"),
        ("receipt", "published receipt"),
        ("wrong-manifest-sha", "manifest SHA-256 mismatch"),
    ],
)
def test_manifest_mismatch_precedes_legacy_verifier(tmp_path, monkeypatch, fault, message):
    _, names = workflow.report_plan(history_fixture())
    fixed = {
        "build_list.py",
        "copy-log.json",
        "copy_reports.py",
        "report-list.json",
        "index/attention-training-inputs.json",
        "index/fit_historical.py",
        "index/gemm-training-inputs.json",
    }
    fixture_report = "reports/results/m2/g0-session-1.json"
    files = {name: "b" * 64 for name in names | fixed}
    receipts = {fixture_report: "b" * 64}
    if fault == "substitute":
        files["reports/results/m2/unknown-session-1.json"] = files.pop(fixture_report)
    elif fault == "receipt":
        receipts[fixture_report] = "a" * 64
    raw = "".join(f"{digest}  {name}\n" for name, digest in files.items()).encode()
    if fault == "duplicate":
        raw += raw.splitlines(keepends=True)[0]
    (tmp_path / "SHA256SUMS").write_bytes(raw)
    monkeypatch.setattr(
        workflow,
        "MANIFEST_SHA256",
        "a" * 64 if fault == "wrong-manifest-sha" else sha256(raw).hexdigest(),
    )
    monkeypatch.setattr(
        workflow, "verify_historical_inputs", lambda _: pytest.fail("report opened")
    )
    with pytest.raises(ValueError, match=message):
        workflow._bound_copy(tmp_path, names, receipts)


@pytest.mark.parametrize("read_fails", [False, True])
def test_manifest_directory_cleanup_preserves_the_first_error(tmp_path, monkeypatch, read_fails):
    from validation.v03_artifacts import ReleaseFailed

    directory = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    close = os.close
    closes = []

    def read(descriptor, name):
        assert (descriptor, name) == (directory, "SHA256SUMS")
        if read_fails:
            raise ValueError("Synthetic manifest could not be read")
        return b"{}", None

    def fail_close(descriptor):
        assert descriptor == directory
        closes.append(descriptor)
        close(descriptor)
        raise OSError("Synthetic release error")

    with monkeypatch.context() as patch:
        patch.setattr(workflow, "open_directory", lambda _: directory)
        patch.setattr(workflow, "read_regular", read)
        patch.setattr(os, "close", fail_close)
        error = ValueError if read_fails else ReleaseFailed
        reason = "manifest could not be read" if read_fails else "directory could not be closed"
        with pytest.raises(error, match=reason):
            workflow._declared_copy(tmp_path)
    assert closes == [directory]


def test_planned_synthetic_copy_uses_legacy_verifier(tmp_path, monkeypatch):
    from validation import v03_historical_inputs as legacy

    _, names = workflow.report_plan(history_fixture())
    fixed = {
        "build_list.py",
        "copy-log.json",
        "copy_reports.py",
        "report-list.json",
        "index/attention-training-inputs.json",
        "index/fit_historical.py",
        "index/gemm-training-inputs.json",
    }
    lines = []
    digest = sha256(b"{}\n").hexdigest()
    for name in sorted(names | fixed):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"{}\n")
        lines.append(f"{digest}  {name}\n")
    raw = "".join(lines).encode()
    (tmp_path / "SHA256SUMS").write_bytes(raw)
    for module in (workflow, legacy):
        monkeypatch.setattr(module, "MANIFEST_SHA256", sha256(raw).hexdigest())
    verified = workflow._bound_copy(tmp_path, names, {})
    assert len(verified.files) == 268
    assert verified.read("reports/results/m2/g0-session-1.json") == b"{}\n"


@pytest.mark.parametrize("values", [[None, ""], [False, 0], [["a"], ["a"]], ["same"] * 54])
def test_phase2_uuid_retains_legacy_truthiness_for_admitted_sequences(values):
    workflow._verify_phase2_uuids([{"gpu": {"uuid": value}} for value in values])


@pytest.mark.parametrize(
    "reports",
    [
        [{"gpu": {"uuid": ""}}, {"gpu": {"uuid": "G"}}, {"gpu": {"uuid": "G"}}],
        [{"gpu": {"uuid": "G"}}, {"gpu": {"uuid": ""}}, {"gpu": {"uuid": "G"}}],
        [{"gpu": {"uuid": "G"}}, {"gpu": {"uuid": "H"}}],
        [{"gpu": []}],
        [{"gpu": {}}],
        [{}],
    ],
)
def test_phase2_uuid_rejects_mixed_missing_and_wrong_shape(reports):
    with pytest.raises(ValueError, match="Phase 2 UUID evidence"):
        workflow._verify_phase2_uuids(reports)


def test_historical_sha_is_checked_before_strict_parse():
    malformed = b'{"a":1,"a":2}'
    with pytest.raises(ValueError, match="evidence SHA-256 mismatch"):
        workflow._historical_json(malformed, "a" * 64)
    with pytest.raises(ValueError, match="Duplicate JSON field"):
        workflow._historical_json(malformed, sha256(malformed).hexdigest())


def report_fixture(source):
    family, device, split, _ = workflow.SOURCES[source]
    case = {"case_id": "fixture", "shape": [64, 64, 64], "split": split, "config_ids": ["config"]}
    if family == "attention":
        case.update(batch=1, query_heads=4, kv_heads=2, seq_len=512, head_dim=64, causal=False)
        case["shape"] = [1, 4, 2, 512, 64, False]
    protocol = {
        "cache_states": ["warm", "cold"],
        "order_seed": 101,
        "blocks": 10,
        "cold_flush": "read_cg",
        "timer": "cuda_graph_single_launch",
        "l2_bytes": 100,
        "eviction_bytes": 128 * 1024**2,
        "thermal_warmup_seconds": 60,
        "clock_policy": "record_only",
    }
    if source == "rtx4070-attention-development":
        protocol["thermal_warmup_seconds"] = 2
    receipt = {"timestamp_utc": "2026-01-01T00:00:00+00:00", "sha256": "a" * 64}
    seal = {
        "kernel_key": "attn",
        "source": {"commit": "a" * 40},
        "aot_sha256_by_case": {"fixture": "b" * 64},
        "profile_sha256": "c" * 64,
        "manifest_sha256": "d" * 64,
    }
    report = {
        "case_id": "fixture",
        "split": split,
        "shape": case["shape"],
        "protocol": protocol,
        "session_id": "fixture-session",
        "kernel_sha256": "f" * 64,
        "software": {"python": "3.12"},
        "timestamp_utc": receipt["timestamp_utc"],
        "manifest_sha256": "d" * 64,
        "gpu": {"arch": "sm_121" if device == "gb10" else "sm_89", "uuid": "fixture"},
        "frozen_revision": "129a6f55d3dcbf5c261a8397296400f91f291fe1",
        "cohort": "primary" if source == "gb10-phase2-primary" else "secondary",
        "source": {"commit": "42689c8f9e2a6514eab1a9e23806597bafd3a6c2"}
        if source.startswith("gb10-phase2")
        else seal["source"],
        "prediction_archive_sha256": "8d1744a806d7b45a1e2e4b86dd74a43dce3c9eca599ca3ee43a808ffc172b635",
        "profile_sha256": "c" * 64,
        "aot_sha256": "b" * 64,
        "kernel_key": "attn",
        "cache_control_ns": {"warm": [1.0], "cold": [2.0]},
        "configs": {
            "config": {
                "status": "ok",
                "registers_per_thread": 32,
                "artifact_hash_version": "2",
                "ptx_sha256": "e" * 64,
            }
        },
        "samples": [
            {"cache": cache, "config_id": "config", "block": block, "latency_ns": float(1 + block)}
            for cache in ("warm", "cold")
            for block in range(10)
        ],
    }
    if source != "rtx4070-attention-holdout":
        report.update(complete_blocks=10, collection_status="complete")
    if family == "attention":
        report["workload"] = {
            key: case[key]
            for key in ("batch", "query_heads", "kv_heads", "seq_len", "head_dim", "causal")
        }
    return case, report, receipt, seal


@pytest.mark.parametrize(
    "source",
    [
        "gb10-phase2-primary",
        "gb10-phase2-secondary",
        "gb10-v02-gemm",
        "rtx4070-m2-development",
        "rtx4070-phase1-workload",
        "rtx4070-v02-gemm",
        "gb10-v02-attention",
        "rtx4070-attention-development",
        "rtx4070-attention-holdout",
    ],
)
def test_eligible_report_and_exact_sample_grid_for_each_source(source):
    case, report, receipt, seal = report_fixture(source)
    caches = ("warm",) if source == "rtx4070-m2-development" else ("warm", "cold")
    workflow._identity_and_protocol(source, case, report, 1, caches, "d" * 64, receipt, seal)
    grid = workflow._trial_grid(source, report, caches, {"config"}, {"config"})
    assert len(grid) == 10 * len(caches)
    report["samples"][1]["block"] = report["samples"][0]["block"]
    with pytest.raises(ValueError, match="Invalid or duplicate historical timing sample"):
        workflow._trial_grid(source, report, caches, {"config"}, {"config"})


@pytest.mark.parametrize(
    "source,mutation,error",
    [
        ("rtx4070-m2-development", {"case_id": "different"}, "report identity"),
        (
            "rtx4070-phase1-workload",
            {"timestamp_utc": "2026-01-02T00:00:00+00:00"},
            "report identity",
        ),
        ("gb10-phase2-primary", {"frozen_revision": "b" * 40}, "Phase 2 provenance"),
        ("gb10-phase2-secondary", {"prediction_archive_sha256": "a" * 64}, "Phase 2 provenance"),
        (
            "rtx4070-attention-development",
            {"workload": {"batch": 2}},
            "attention development workload",
        ),
        ("rtx4070-v02-gemm", {"source": {}}, "source or profile"),
        ("gb10-v02-gemm", {"complete_blocks": None}, "completion policy"),
        ("rtx4070-attention-holdout", {"kernel_key": "wrong"}, "reused attention kernel"),
        ("gb10-v02-attention", {"cache_control_ns": None}, "missing warm or cold"),
    ],
)
def test_each_source_rejects_provenance_or_legacy_expression_failure(source, mutation, error):
    case, report, receipt, seal = report_fixture(source)
    report.update(mutation)
    with pytest.raises(ValueError, match=error):
        workflow._identity_and_protocol(
            source, case, report, 1, ("warm", "cold"), "d" * 64, receipt, seal
        )


def test_legacy_absent_cache_states_differs_from_explicit_null():
    source = "rtx4070-m2-development"
    case, report, receipt, seal = report_fixture(source)
    del report["protocol"]["cache_states"]
    workflow._identity_and_protocol(source, case, report, 1, ("warm",), "d" * 64, receipt, seal)
    report["protocol"]["cache_states"] = None
    with pytest.raises(TypeError):
        workflow._identity_and_protocol(source, case, report, 1, ("warm",), "d" * 64, receipt, seal)


def test_cross_session_checks_do_not_choose_a_favored_report():
    _, report, _, _ = report_fixture("rtx4070-phase1-workload")
    different = deepcopy(report)
    different["configs"]["config"]["registers_per_thread"] = 64
    with pytest.raises(ValueError, match="JIT inputs differ"):
        workflow._compare_sessions(
            "rtx4070-phase1-workload", [report, different], {"config"}, ("cold",)
        )


def test_inventory_uses_only_four_identity_keys_and_three_ordered_digests():
    rows = by_family([matrix_row("case")])
    evidence = inventory(rows)
    assert workflow.order_rows(rows, evidence) == {"gemm": rows["gemm"], "attention": []}
    evidence["gemm"][0]["device"] = "gb10"
    with pytest.raises(ValueError, match="inventory row fields"):
        workflow.order_rows(rows, evidence)


def test_new_values_and_report_hash_order_survive_canonical_publication(tmp_path):
    from validation.neusight import TileFeatures

    rows, references = by_family([], []), by_family([], [])
    profile = TileFeatures((-0.0,) + (1.0,) * 12, wave_floor_ns=0.5, waves=1, launch_ns=1.0)
    for source, (family, _, _, count) in workflow.SOURCES.items():
        tile = profile if family == "gemm" else TileFeatures(profile.values + (1.0,), 0.5, 1, 1.0)
        for i in reversed(range(count)):
            row, entry = workflow._new_rows(
                source,
                f"case{i}",
                "config",
                "warm",
                [float(j) for j in range(1, 31)],
                ["b" * 64, "a" * 64, "c" * 64],
                tile,
            )
            rows[family].append(row)
            references[family].append(entry)
    artifacts = workflow.matrix_artifact_bytes(
        rows,
        references,
        identity={},
        fit_code_sha256={},
        environment_receipt={},
    )
    directory = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        workflow.publish_matrix_artifacts(directory, artifacts)
        with pytest.raises(FileExistsError):
            workflow.publish_matrix_artifacts(directory, artifacts)
    finally:
        os.close(directory)
    for name, raw in zip(
        ("v03-fit-matrix.json", "v03-fit-row-inventory.json"), artifacts, strict=True
    ):
        assert (tmp_path / name).read_bytes() == raw
    matrix = workflow.read_fixed_json(artifacts[0], sha256(artifacts[0]).hexdigest())
    receipt = workflow.read_fixed_json(artifacts[1], sha256(artifacts[1]).hexdigest())
    assert matrix["families"]["gemm"][0]["measured_ns"] == 15.5
    assert matrix["families"]["gemm"][0]["tile"]["values"][0].hex() == "-0x0.0p+0"
    assert receipt["families"]["gemm"][0]["report_sha256"] == ["b" * 64, "a" * 64, "c" * 64]
    rows["gemm"][0]["source"] = "gb10-phase2-primary"
    rows["gemm"][0].update(device="gb10", original_split="development", case_id="moved")
    references["gemm"][0].update(source="gb10-phase2-primary", case_id="moved")
    with pytest.raises(ValueError, match="fixed source census"):
        workflow.matrix_artifact_bytes(
            rows, references, identity={}, fit_code_sha256={}, environment_receipt={}
        )


def test_seal_state_and_legacy_receipt_defaults_are_distinct():
    name = "fixture-session-1.json"
    source = "rtx4070-attention-holdout"
    slots = {
        "fixture": {
            cache: tuple(f"root/fixture-session-{n}.json" for n in (1, 2, 3))
            for cache in ("warm", "cold")
        }
    }
    seal = {
        "manifest_sha256": "a" * 64,
        "aot_sha256_by_case": {"fixture": "b" * 64},
        "pending": [],
        "protocol_failures_without_report": None,
        "reports": {
            f"fixture-session-{n}.json": {
                "sha256": "c" * 64,
                "timestamp_utc": "2026-01-01T00:00:00+00:00",
            }
            for n in (1, 2, 3)
        },
    }
    assert len(workflow._planned_receipts(source, slots, seal, "a" * 64)) == 3
    with pytest.raises(ValueError, match="complete 10-block receipt"):
        workflow._planned_receipts("gb10-v02-attention", slots, seal, "a" * 64)
    seal["reports"][name]["status"] = None
    with pytest.raises(ValueError, match="seal is incomplete"):
        workflow._planned_receipts(source, slots, seal, "a" * 64)
    del seal["reports"][name]["status"]
    seal["pending"] = ["fixture"]
    with pytest.raises(ValueError, match="seal is incomplete"):
        workflow._planned_receipts(source, slots, seal, "a" * 64)


def test_retry_uses_numbered_slot_later_receipt_and_published_digest(monkeypatch):
    case = "v02-rtx4070-prefill-1536"
    slot = f"{case}-session-2.json"
    original_path = f"results/v02-rtx4070/gemm/sealed/{slot}"
    replacement = f"results/v02-rtx4070/retry-prefill-1536-session-2/gemm/sealed/{slot}"
    failed = {
        "status": "protocol_failed",
        "sha256": "a" * 64,
        "timestamp_utc": "2026-01-01T00:00:00+00:00",
    }
    complete = {
        "status": "complete",
        "complete_blocks": 10,
        "sha256": "b" * 64,
        "timestamp_utc": "2026-01-02T00:00:00+00:00",
    }
    monkeypatch.setattr(workflow, "_RETRY_DIGEST", "b" * 64)
    retry = {
        "case_id": case,
        "session": 2,
        "order_seed": 102,
        "retry_attempt": 1,
        "original_report": slot,
        "retry_of_sha256": "a" * 64,
        "original_receipt": failed,
        "retry_report": replacement,
        "capture_revision": "d" * 40,
        "manifest_sha256": "e" * 64,
        "profile_sha256": "f" * 64,
        "wave_boundary_sha256": "1" * 64,
        "aot_sha256": "2" * 64,
        "original_seal": "validation/v02-rtx4070-gemm-seal.json",
        "retry_receipt": complete,
    }
    digest = "c" * 64
    seal = {
        "reports": {
            slot: {
                **complete,
                "repeat_of": "a" * 64,
                "order_seed": 102,
                "report_path": replacement,
                "retry_receipt_sha256": digest,
            }
        },
        "failed_reports": {slot: [{"report_path": original_path, "receipt": failed}]},
        "source": {"commit": "d" * 40},
        "manifest_sha256": "e" * 64,
        "profile_sha256": "f" * 64,
        "wave_boundary_sha256": "1" * 64,
        "aot_sha256_by_case": {case: "2" * 64},
    }
    workflow._verify_retry(seal, retry, digest)
    with pytest.raises(ValueError, match="differs from its seal"):
        workflow._verify_retry(seal, {**retry, "session": 3}, digest)
    seal["reports"][slot]["timestamp_utc"] = retry["retry_receipt"]["timestamp_utc"] = failed[
        "timestamp_utc"
    ]
    with pytest.raises(ValueError, match="does not follow"):
        workflow._verify_retry(seal, retry, digest)


def test_inventory_collision_during_publish_leaves_the_completed_matrix(tmp_path, monkeypatch):
    matrix = "v03-fit-matrix.json"
    inventory = "v03-fit-row-inventory.json"
    link = os.link

    def competing_link(source, target, **kwargs):
        if target == inventory:
            (tmp_path / inventory).write_bytes(b"competing output")
        link(source, target, **kwargs)

    monkeypatch.setattr(os, "link", competing_link)
    directory = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        with pytest.raises(FileExistsError):
            workflow.publish_matrix_artifacts(directory, (b'{"matrix":1}\n', b'{"inventory":2}\n'))
    finally:
        os.close(directory)
    assert (tmp_path / matrix).read_bytes() == b'{"matrix":1}\n'
    assert (tmp_path / inventory).read_bytes() == b"competing output"
    assert {path.name for path in tmp_path.iterdir()} == {matrix, inventory}


def test_k15_freeze_identity_is_checked_before_legacy_blob_reads():
    class History:
        pin = "f" * 40

        def __init__(self, observed_tag):
            self.observed_tag = observed_tag

        def legacy_tag(self):
            return self.observed_tag

        def reaches(self, descendant, ancestor):
            assert descendant == self.pin
            assert ancestor == "e70824b9c3ea5d6818a5bef306ee21c9e5d2d74a"
            return True

        def entry(self, revision, path):
            assert revision == self.pin
            assert path == "validation/v02-freeze-amendment.json"
            return b"100644", "a" * 40

    tag = ("ea2ced7e13023f528b859e7ad8860f9373d773e8", "e70824b9c3ea5d6818a5bef306ee21c9e5d2d74a")
    with pytest.raises(ValueError, match="tag identity differs"):
        workflow._fixed_v02_metadata(History(("a" * 40, tag[1])))
    with pytest.raises(ValueError, match="freeze Git identity differs"):
        workflow._fixed_v02_metadata(History(tag))


@pytest.mark.parametrize("reachable", [True, False])
def test_legacy_tag_observation_is_consumed_through_synthetic_history(monkeypatch, reachable):
    tag_object = "ea2ced7e13023f528b859e7ad8860f9373d773e8"
    revision = "e70824b9c3ea5d6818a5bef306ee21c9e5d2d74a"
    addition = "6d007ac5074c79e7bdf8b6ee1e988867d38943c8"
    profile_bytes = {"gb10": b'{"fixture":1}', "rtx4070": b'{"fixture":2}'}
    profiles = {device: sha256(raw).hexdigest() for device, raw in profile_bytes.items()}
    monkeypatch.setattr(workflow, "LEGACY_PROFILES", profiles)
    frozen_fit = workflow.canonical_json(
        {
            "core_revision": revision,
            "tag_object": tag_object,
            "profile_sha256": profiles,
            "fits": {
                "gemm": {
                    "training_inputs_sha256": "c7924ebec9810b5e112e5df6d76cde48126f175d7905295734db152e2a5323ca"
                },
                "attention": {
                    "training_inputs_sha256": "7940bd244e576fd0efe24aee96659e0bc7c8d47e83efa603aa4f3fc6bb3ec819"
                },
            },
        }
    )
    freeze = {
        "result_class": "formal",
        "tag": "v0.2-final",
        "tag_object": tag_object,
        "draws": 32,
        "seed": 17,
        "pair_margin": 0.05,
        "cohort_inputs": dict.fromkeys(
            ("rtx4070-gemm", "gb10-gemm", "rtx4070-attention", "gb10-attention")
        ),
        "build": {"commit": revision, "dirty": False, "result_class": "formal"},
        "binary_sha256": "a" * 64,
        "aot_index_sha256": "b" * 64,
        "prediction_archive_sha256": "c" * 64,
        "fit_sha256": sha256(frozen_fit).hexdigest(),
        "recorded_utc": "2026-01-01T00:00:00Z",
    }

    class History:
        pin = "f" * 40

        def legacy_tag(self):
            return tag_object, revision

        def reaches(self, descendant, ancestor):
            assert descendant in (self.pin, addition) and ancestor == revision
            return reachable

        def entry(self, selected, path):
            assert (
                reachable
                and selected == self.pin
                and path == "validation/v02-freeze-amendment.json"
            )
            return b"100644", "f655ed69fc8b01d42d1e1b02773b55a33ca76b74"

        def introduction(self, path):
            assert path == "validation/v02-freeze-amendment.json"
            return addition

        def blob(self, selected, path):
            return {
                (self.pin, "validation/v02-freeze-amendment.json"): workflow.canonical_json(freeze),
                (self.pin, "validation/v02-frozen-fit.json"): frozen_fit,
                **{
                    (revision, f"profiles/{device}.json"): raw
                    for device, raw in profile_bytes.items()
                },
            }[selected, path]

    history = History()
    if reachable:
        assert workflow._fixed_v02_metadata(history) == (
            freeze,
            profile_bytes,
        )
    else:
        with pytest.raises(ValueError, match="tag identity differs"):
            workflow._fixed_v02_metadata(history)


def test_r05_gemm_uses_registered_artifact_projection(monkeypatch):
    from validation import neusight

    config = {
        "config_id": "m32n32k16-w4-s2-g1",
        "tile": [32, 32, 16],
        "num_warps": 4,
        "num_stages": 2,
        "group_m": 1,
    }
    tools = {
        "artifact_hash_version": "2",
        "ptx_sha256": "a" * 64,
        "ttgir_sha256": "b" * 64,
        "compiler": "triton",
        "compiler_version": "3.9.0",
        "assembler": "ptxas",
        "assembler_version": "13.0",
        "target_sm_compiled": "sm_89",
    }
    jit = {
        "status": "ok",
        "toolchain": tools,
        "tile": [32, 32, 16],
        "num_warps": 4,
        "grid": [1],
        "registers_per_thread": 32,
        "shared_bytes": 64,
        "enable_fp_fusion": True,
        "ptx_options": None,
        "disable_ptxas_opt": False,
        "ttgir_sha256": "b" * 64,
    }
    ir = {
        "metadata": {"toolchain": tools, "config": {}},
        "launch": {"grid": [1, 1, 1], "dynamic_smem_bytes": 16},
        "resources": {"registers_per_thread": 32, "static_smem_bytes": 48},
        "body": {"pipeline_loop": {"ops": [{"kind": "mma", "inst_mnk": [16, 8, 16]}]}},
    }
    report = {"configs": {config["config_id"]: jit}}
    profile = object()

    def builder(shape, fields, supplied_profile, cache):
        assert shape == [64, 64, 64] and cache == "warm" and supplied_profile is profile
        assert fields["shared_bytes"] == 64 and fields["mma_shapes"] == ["16x8x16"]
        return neusight.TileFeatures((1.0,) * 13, 1.0, 1, 1.0)

    monkeypatch.setattr(neusight, "tile_features", builder)
    args = (
        "rtx4070-v02-gemm",
        {"workload": [64, 64, 64]},
        config,
        report,
        ir,
        "warm",
        None,
        None,
        profile,
    )
    assert workflow._rebuilt_ir_tile(*args).waves == 1
    jit["ttgir_sha256"] = "c" * 64
    with pytest.raises(ValueError, match="artifacts differ"):
        workflow._rebuilt_ir_tile(*args)


def test_r04_keeps_old_numeric_comparison_but_rebuilds_new_tile(monkeypatch):
    from validation import neusight, v03_historical_features

    raw_profile = b"{}"
    new_profile = {"fixture": "different profile"}
    monkeypatch.setitem(
        v03_historical_features.LEGACY_PROFILES, "rtx4070", sha256(raw_profile).hexdigest()
    )
    old = {
        "values": [-0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.0, 5.0, 4.0, 2.0, 1.0, 0.0, 1.0],
        "wave_floor_ns": 1.0,
        "waves": 1,
        "launch_ns": 2.0,
    }
    calls = []

    def builder(shape, fields, selected, cache):
        assert shape == [64, 64, 64] and cache == "warm"
        assert fields["registers_per_thread"] == 32 and fields["shared_bytes"] == 64
        calls.append(selected)
        if selected is new_profile:
            return neusight.TileFeatures((13.0,) * 13, 3.0, 2, 5.0)
        return neusight.TileFeatures((0.0, *old["values"][1:]), 1.0, 1, 2.0)

    monkeypatch.setattr(neusight, "tile_features", builder)
    config = "m32n32k16-w4-s2-g1"
    report = {
        "configs": {
            config: {
                "status": "ok",
                "tile": [32, 32, 16],
                "num_warps": 4,
                "mma_shapes": ["16x8x16"],
                "registers_per_thread": 32,
                "shared_bytes": 64,
            }
        }
    }
    result = workflow._rebuilt_legacy_tile(
        "rtx4070-m2-development",
        {"workload": [64, 64, 64]},
        {"config_id": config},
        report,
        "warm",
        old,
        raw_profile,
        new_profile,
    )
    assert calls == [{}, new_profile]
    assert result.values == (13.0,) * 13 and result.launch_ns == 5.0
    old["launch_ns"] = 4.0
    with pytest.raises(ValueError, match="differs from the indexed tile"):
        workflow._rebuilt_legacy_tile(
            "rtx4070-m2-development",
            {"workload": [64, 64, 64]},
            {"config_id": config},
            report,
            "warm",
            old,
            raw_profile,
            new_profile,
        )


def test_reads_exact_ir_index_before_derived_config_reads(monkeypatch):
    expected = {("gb10-gemm", f"case{i}", "config") for i in range(1104)}
    header = b"cohort\tcase\tconfiguration\tir_sha256\n"
    lines = [f"gb10-gemm\tcase{i}\tconfig\t{'a' * 64}\n".encode() for i in range(1104)]
    raw = header + b"".join(lines)
    monkeypatch.setattr(workflow, "_IR_INDEX_SHA", sha256(raw).hexdigest())
    result = workflow._read_ir_index(raw, expected)
    assert len(result) == 1104 and result["gb10-gemm", "case1", "config"] == "a" * 64
    changed = header + lines[0] + b"".join(lines[:-1])
    with pytest.raises(ValueError, match="index SHA-256 mismatch"):
        workflow._read_ir_index(changed, expected)
    monkeypatch.setattr(workflow, "_IR_INDEX_SHA", sha256(changed).hexdigest())
    with pytest.raises(ValueError, match="Duplicate historical IR"):
        workflow._read_ir_index(changed, expected)


def test_k05_k06_k07_checks_specific_protocol_and_eviction():
    source = "gb10-phase2-secondary"
    case, report, receipt, seal = report_fixture(source)
    protocol = report["protocol"]
    protocol["thermal_warmup_seconds"] = 59
    with pytest.raises(ValueError, match="Phase 2 cache policy"):
        workflow._identity_and_protocol(
            source,
            case,
            report,
            1,
            ("warm", "cold"),
            "d" * 64,
            receipt,
            seal,
        )
    protocol["thermal_warmup_seconds"] = 60
    report["source"] = {"commit": "b" * 40}
    with pytest.raises(ValueError, match="Phase 2 provenance"):
        workflow._identity_and_protocol(
            source,
            case,
            report,
            1,
            ("warm", "cold"),
            "d" * 64,
            receipt,
            seal,
        )
    protocol["eviction_bytes"] = 128 * 1024**2 - 1
    with pytest.raises(ValueError, match="eviction is undersized"):
        workflow._trial_grid(source, report, ("warm", "cold"), {"config"}, {"config"})


@pytest.mark.parametrize(
    "patch,error",
    [
        ({"status": "complete", "complete_blocks": 10.0}, "complete 10-block receipt"),
        ({"status": "complete", "complete_blocks": None}, "complete 10-block receipt"),
        ({"status": "failed", "complete_blocks": 10}, "seal is incomplete"),
    ],
)
def test_legacy_receipt_defaults_only_when_keys_absent(patch, error):
    seal = {
        "manifest_sha256": "a" * 64,
        "aot_sha256_by_case": {"fixture": "b" * 64},
        "reports": {
            f"fixture-session-{n}.json": {
                "sha256": "c" * 64,
                "timestamp_utc": "2026-01-01T00:00:00+00:00",
            }
            for n in (1, 2, 3)
        },
    }
    seal["reports"]["fixture-session-2.json"].update(patch)
    slots = {"fixture": {"warm": tuple(f"fixture-session-{n}.json" for n in (1, 2, 3))}}
    with pytest.raises(ValueError, match=error):
        workflow._planned_receipts("rtx4070-attention-holdout", slots, seal, "a" * 64)


def test_phase1_refuses_bad_jit_before_counting_sample():
    _, report, _, _ = report_fixture("rtx4070-phase1-workload")
    report["configs"]["config"]["artifact_hash_version"] = 2
    with pytest.raises(ValueError, match="invalid JIT evidence"):
        workflow._trial_grid(
            "rtx4070-phase1-workload", report, ("warm", "cold"), {"config"}, {"config"}
        )


def old_index_fixture(family):
    specs = (
        (
            ("gb10-phase2-primary", "gb10", "development", 510),
            ("gb10-phase2-secondary", "gb10", "holdout", 648),
            ("rtx4070-m2-development", "rtx4070", "development", 510),
            ("rtx4070-phase1-workload", "rtx4070", "holdout", 648),
        )
        if family == "gemm"
        else (("rtx4070-attention-development", "rtx4070", "development", 376),)
    )
    return {
        "features_sha256": {
            "gemm": "bfc99d573e5bb5dd444fbd67c78866451ce07c3673cfa45355a85e9f8d0665e9",
            "attention": "73d8efd90bcde5d4278038130653349a397bbb6819eeb4adda6a8905ce369ab4",
        }[family],
        "profile_sha256": {
            "rtx4070": "3bb13b7307eabb803465a05cbcd939b78a6252bb2c54f3dc761c069ac2a8ed91",
            "gb10": "6f4c9340e206cc60d05e7557a5acdffd2610e6778ac360ccc22faeb61bc542a1",
        },
        "historical_file_sha256": {"results/old-\u00e9/fixture.json": "f" * 64},
        "rows": [
            {
                **matrix_row(f"fixture-{n:04}", family=family),
                "source": source,
                "device": device,
                "original_split": split,
                "split": "development",
                "measured_ns": 30 if n % 2 else 30.0,
            }
            for source, device, split, count in specs
            for n in range(count)
        ],
    }


def synthetic_old_index(monkeypatch, family, index):
    import json
    from types import SimpleNamespace

    raw = (
        json.dumps(index, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n"
    ).encode()
    digest = sha256(raw).hexdigest()
    monkeypatch.setitem(workflow._INDEX_SHA, family, digest)
    name = f"index/{family}-training-inputs.json"

    def read(request):
        assert request == name
        return raw

    return SimpleNamespace(files={name: digest}, read=read)


@pytest.mark.parametrize(("family", "expected_count"), [("gemm", 2316), ("attention", 376)])
def test_reads_old_index_shape_preserving_both_splits_and_numeric_types(
    monkeypatch, family, expected_count
):
    index = old_index_fixture(family)
    result = workflow._read_legacy_index(synthetic_old_index(monkeypatch, family, index), family)
    assert len(result) == expected_count
    values = list(result.values())
    assert {type(row["measured_ns"]) for row in values} == {int, float}
    assert {row["split"] for row in values} == {"development"}
    assert {row["original_split"] for row in values} == (
        {"development", "holdout"} if family == "gemm" else {"development"}
    )


def test_r04_index_bytes_checked_before_projection(monkeypatch):
    inputs = synthetic_old_index(monkeypatch, "gemm", old_index_fixture("gemm"))
    inputs.read = lambda _name: b'{"fixture":[1]}'
    with pytest.raises(ValueError, match="evidence SHA-256 mismatch"):
        workflow._read_legacy_index(inputs, "gemm")


@pytest.mark.parametrize(
    ("mutate", "reason"),
    [
        (lambda i: i.pop("profile_sha256"), "index fields"),
        (lambda i: i.update(extra=None), "index fields"),
        (lambda i: i.update(features_sha256="b" * 64), "index metadata"),
        (lambda i: i["profile_sha256"].pop("gb10"), "index metadata"),
        (lambda i: i.update(historical_file_sha256={"../fixture": "f" * 64}), "input path"),
        (lambda i: i.update(historical_file_sha256={"results/fixture": 0}), "digest"),
        (lambda i: i.update(rows={}), "row array"),
        (lambda i: i["rows"][0].pop("original_split"), "index row fields"),
        (lambda i: i["rows"][0].update(target=1.0), "index row fields"),
        (lambda i: i["rows"][0].update(split="holdout"), "row provenance"),
        (lambda i: i["rows"][0].update(original_split="holdout"), "row provenance"),
        (lambda i: i["rows"][0].update(device="gb10"), "row provenance"),
        (lambda i: i["rows"][0].update(sample_count=30.0), "index timing"),
        (lambda i: i["rows"][0].update(measured_ns=True), "index timing"),
        (lambda i: i["rows"][0]["tile"].update(values=[1.0]), "index tile"),
        (lambda i: i["rows"][0]["tile"].update(waves=1.0), "index tile"),
        (lambda i: i["rows"].insert(1, deepcopy(i["rows"][0])), "strictly increasing"),
        (lambda i: i["rows"].reverse(), "strictly increasing"),
        (lambda i: i["rows"].pop(), "source census"),
    ],
)
def test_old_index_transport_and_evidence_rejections(monkeypatch, mutate, reason):
    index = old_index_fixture("attention")
    mutate(index)
    inputs = synthetic_old_index(monkeypatch, "attention", index)
    with pytest.raises(ValueError, match=reason):
        workflow._read_legacy_index(inputs, "attention")


@pytest.mark.parametrize(
    ("source", "change", "reason"),
    [
        (source, change, reason)
        for source in (
            "gb10-v02-attention",
            "rtx4070-attention-holdout",
            "rtx4070-attention-development",
        )
        for change, reason in (
            ("none", None),
            ("one-session", "status differs across sessions"),
            ("unregistered-status", "status is not registered"),
            ("missing-config", "configuration census differs"),
            ("swap-after-sha", "evidence SHA-256 mismatch"),
        )
    ]
    + [
        ("gb10-v02-attention", "missing-failed-ir", "missing its IR index entry"),
        ("rtx4070-attention-holdout", "missing-failed-ir", "missing its IR index entry"),
        (
            "rtx4070-attention-development",
            "wrong-development-index",
            "index and report keys differ",
        ),
    ],
)
def test_attention_eligibility_reads_three_bound_sessions(source, change, reason):
    from types import SimpleNamespace

    case, report, receipt, seal = report_fixture(source)
    case["config_ids"].append("failed")
    declared = {"config", "failed"}
    slots = tuple(f"fixture-session-{n}.json" for n in (1, 2, 3))
    files, blobs, receipts = {}, {}, {}
    for ordinal, name in enumerate(slots, 1):
        report["session_id"] = name
        report["protocol"]["order_seed"] = 100 + ordinal
        report["configs"]["failed"] = {"status": "launch_failed"}
        if change == "one-session" and ordinal == 3:
            report["configs"]["failed"]["status"] = "ok"
        if change == "unregistered-status":
            report["configs"]["failed"]["status"] = "protocol_failed"
        if change == "missing-config":
            del report["configs"]["failed"]
        raw = workflow.canonical_json(report)
        files[name] = sha256(raw).hexdigest()
        receipts[name] = {**receipt, "sha256": files[name]}
        blobs[name] = raw
    if change == "swap-after-sha":
        swapped = deepcopy(report)
        swapped["configs"]["failed"]["status"] = "ok"
        swapped["configs"]["config"]["status"] = "launch_failed"
        blobs[slots[-1]] = workflow.canonical_json(swapped)
    keys = {"failed"} if change == "wrong-development-index" else {"config"}

    def collect():
        group = workflow._collect_case(
            SimpleNamespace(files=files, read=blobs.__getitem__),
            source,
            case,
            {"warm": slots},
            {"warm": keys, "cold": keys},
            declared,
            "d" * 64,
            receipts,
            seal,
            {},
            set(),
            {},
        )
        cohort = "gb10-attention" if source == "gb10-v02-attention" else "rtx4070-attention"
        index = {} if change == "missing-failed-ir" else {(cohort, "fixture", "failed"): "a" * 64}
        return group, workflow._attention_excluded(source, "fixture", declared, group, index)

    if reason:
        with pytest.raises(ValueError, match=reason):
            collect()
    else:
        group, count = collect()
        assert count == 1
        for cache in ("warm", "cold"):
            _, report_digests, timings = group[cache]
            assert report_digests == [files[name] for name in slots]
            assert set(timings) == {"config"}
            assert timings["config"] == list(range(1, 11)) * 3


@pytest.mark.parametrize(
    ("retained", "excluded", "reason"),
    [
        (376, 40, None),
        (374, 40, "fixed source census"),
        (376, 39, "exclusion census"),
        (378, 40, "fixed source census"),
        (376, 41, "exclusion census"),
    ],
)
@pytest.mark.parametrize(
    "source", ["gb10-v02-attention", "rtx4070-attention-holdout", "rtx4070-attention-development"]
)
def test_attention_census_requires_376_rows_and_40_excluded_configs(
    source, retained, excluded, reason
):
    if reason is None:
        workflow._verify_source_census(source, retained, excluded)
    else:
        with pytest.raises(ValueError, match=reason):
            workflow._verify_source_census(source, retained, excluded)


@pytest.mark.parametrize("family", ["gemm", "attention"])
def test_frozen_builders_recompute_both_families_with_new_profile(family, monkeypatch):
    from dataclasses import asdict

    from validation import attention_baseline, neusight, v03_historical_features

    old_profile = {
        "specs": {
            "sm_count": 1,
            "warp_size": 32,
            "max_blocks_per_sm": 8,
            "max_threads_per_sm": 1024,
            "max_warps_per_sm": 32,
            "register_alloc_unit_regs": 256,
            "register_alloc_granularity": "warp",
            "registers_per_sm": 32768,
            "reserved_shared_mem_per_cta_bytes": 0,
            "shared_mem_alloc_granularity_bytes": 256,
            "shared_mem_per_sm_bytes": 32768,
            "l2_size_bytes": 4096,
        },
        "measured": {
            "compute": {
                "mma_tflops_per_sm_by_warps": {
                    "mma.sync:f16:f16:f32:16x8x16": [{"tflops_per_sm": {"value": 1.0}}]
                }
            },
            "memory": {"dram_bw_read_gbps": {"value": 0.05}, "l2_bw_read_gbps": {"value": 10.0}},
            "overhead": {"launch_overhead_us": {"value": 2.0}},
        },
    }
    new_profile = deepcopy(old_profile)
    new_profile["measured"]["memory"]["dram_bw_read_gbps"]["value"] = 0.1
    new_profile["measured"]["overhead"]["launch_overhead_us"]["value"] = 4.0
    raw = workflow.canonical_json(old_profile)
    monkeypatch.setitem(v03_historical_features.LEGACY_PROFILES, "rtx4070", sha256(raw).hexdigest())
    fields = {
        "num_warps": 4,
        "num_stages": 2,
        "status": "ok",
        "mma_shapes": ["16x8x16"],
        "registers_per_thread": 32,
        "shared_bytes": 64,
    }
    if family == "gemm":
        source = "rtx4070-m2-development"
        config_id = "m32n32k16-w4-s2-g1"
        config = {**fields, "tile": [32, 32, 16], "group_m": 1}
        workload, builder = [64, 64, 64], neusight
    else:
        source = "rtx4070-attention-development"
        config_id = "m32n64-w4-s2"
        config = {**fields, "block_m": 32, "block_n": 64}
        workload = {
            "batch": 1,
            "query_heads": 8,
            "kv_heads": 2,
            "seq_len": 512,
            "head_dim": 64,
            "causal": False,
        }
        builder = attention_baseline
    old = asdict(builder.tile_features(workload, config, old_profile, "cold"))
    old["values"] = list(old["values"])
    result = workflow._rebuilt_legacy_tile(
        source,
        {"workload": workload},
        {**config, "config_id": config_id},
        {"configs": {config_id: config}},
        "cold",
        old,
        raw,
        new_profile,
    )
    assert len(result.values) == (13 if family == "gemm" else 14)
    assert result.launch_ns == 4000.0 and old["launch_ns"] == 2000.0
    assert result.wave_floor_ns < old["wave_floor_ns"]


@pytest.mark.parametrize(
    "failure",
    (
        None,
        "comparison_fail",
        "retired_matrix_run",
        "after_changes",
        "fit_failure",
        "replace_matrix",
        "replace_inventory",
        "replace_matrix_environment",
        "replace_fit_bundle",
        "replace_fit_environment",
    ),
)
def test_producer_one_attempt_uses_completed_matrix_and_index(tmp_path, monkeypatch, failure):
    from types import SimpleNamespace

    from validation.v03_approvals import (
        APPROVALS,
        REGISTRATION_PATHS,
        STAGE_OUTPUTS,
        AuthorityError,
        open_root,
        provision_root,
        read_run,
    )

    def make_root(name, purpose):
        path = tmp_path / name
        path.mkdir()
        return open_root(
            {"path": str(path), "root_id_sha256": provision_root(str(path), purpose)}, purpose
        )

    output = make_root("public", "public_output")
    matrix_evidence = make_root("matrix-evidence", "private_evidence")
    fit_evidence = make_root("fit-evidence", "private_evidence")
    pub = tmp_path / "public"
    replaced = {
        "replace_matrix": "v03-fit-matrix.json",
        "replace_inventory": "v03-fit-row-inventory.json",
        "replace_matrix_environment": "v03-matrix-environment-receipt.json",
        "replace_fit_bundle": "v03-fit-bundle.json",
        "replace_fit_environment": "v03-fit-environment-receipt.json",
    }.get(failure)
    replacement = b'{"replacement":true}\n'
    written = {}
    publish_output, publish_index = workflow.publish_exclusive, workflow.publish_index

    def write_output(directory, name, raw):
        publish_output(directory, name, raw)
        written[name] = sha256(raw).hexdigest()
        if name == replaced:
            swap = pub / ".fixture-replacement"
            swap.write_bytes(replacement)
            swap.replace(pub / name)

    def check_index(root, stage, marker, expected):
        assert expected == {name: written[name] for name in STAGE_OUTPUTS[stage]}
        return publish_index(root, stage, marker, expected)

    monkeypatch.setattr(workflow, "publish_exclusive", write_output)
    monkeypatch.setattr(workflow, "publish_index", check_index)

    def expect_replaced_output(stage, auth, inputs, evidence, environment):
        with pytest.raises(
            AuthorityError, match="a stage output differs from the bytes its entry published"
        ):
            workflow.produce_stage(stage, auth, inputs, output, evidence, environment)
        assert (pub / replaced).read_bytes() == replacement
        assert (
            pub / (".v03-" + stage + "-" + auth.authorization["sha256"] + ".started.json")
        ).is_file()
        assert not (pub / f"v03-{stage}-run.json").exists()

    identity = {
        "revision": "a" * 40,
        "tag_object": "b" * 40,
        "build": {
            "commit": "a" * 40,
            "dirty": False,
            "result_class": "formal",
            "wheel_sha256": "c" * 64,
        },
        "profiles": workflow.PROFILES,
        "registrations": {
            name: {"commit": "d" * 40, "path": path, "sha256": "e" * 64}
            for name, path in REGISTRATION_PATHS.items()
        },
    }
    build = workflow.canonical_json({"synthetic": "build"})
    (pub / "v03-fit-build-receipt.json").write_bytes(build)
    matrix_record = {
        "deployment_sha256": "1" * 64,
        "historical_inputs_sha256": workflow.MANIFEST_SHA256,
        "fit_code_sha256": {"validation/fixture.py": "2" * 64},
        "comparison_code_sha256": {"validation/separate.py": "3" * 64},
        "build_receipt": {
            "path": "v03-fit-build-receipt.json",
            "sha256": sha256(build).hexdigest(),
        },
    }
    matrix_ref = {
        "path": "validation/v03-approvals/attempt-2/matrix.json",
        "commit": "1" * 40,
        "sha256": "4" * 64,
    }
    auth = SimpleNamespace(
        identity=identity,
        authorizations={"matrix": (matrix_record, matrix_ref)},
        record=matrix_record,
        authorization=matrix_ref,
        deployment_sha256="1" * 64,
        extra={"historical_history": SimpleNamespace(history_sha256="5" * 64)},
        revision=identity["revision"],
    )
    environment = SimpleNamespace()
    environment.require_build = lambda record: (
        record == {"synthetic": "build"} or pytest.fail("wrong build")
    )

    def observe():
        environment.observations += 1
        return environment.observations % 2 if failure == "after_changes" else "unchanged"

    def receipts(stage, before, after):
        if before != after:
            raise ValueError("synthetic runtime mismatch")
        return workflow.canonical_json({"private": stage}), workflow.canonical_json(
            {"stage": stage}
        )

    environment.observations = 0
    environment.observe = observe
    environment.receipts = receipts
    environment.require_receipt = lambda record, stage: (
        record == {"stage": stage} or pytest.fail("wrong producer receipt")
    )

    rows = by_family([], [])
    for source, (family, device, split, count) in workflow.SOURCES.items():
        for n in range(count):
            row = matrix_row(f"example{n:04}", family=family)
            row.update(source=source, device=device, original_split=split, measured_ns=float(n + 6))
            row["tile"]["values"] = [float(n + i + 1) for i, _ in enumerate(row["tile"]["values"])]
            if failure == "fit_failure" and family == "attention":
                row["tile"]["values"][0] = -0.0
            rows[family].append(row)
    row_inventory = inventory(rows)
    plan = (None, None, None, {"synthetic"}, {})
    monkeypatch.setattr(workflow, "_planned_sources", lambda *_: plan)

    def bound_copy(*_):
        assert not (pub / "v03-matrix-run.json").exists()
        assert (pub / (".v03-matrix-" + "4" * 64 + ".started.json")).exists()
        return object()

    monkeypatch.setattr(workflow, "_bound_copy", bound_copy)

    def prepare(*_):
        return rows, row_inventory

    monkeypatch.setattr(workflow, "_prepare_matrix_rows", prepare)
    inputs = {
        "input_roots": {
            "historical_inputs": {"path": "synthetic"},
            "historical_ir": {"path": "synthetic-ir"},
        }
    }
    try:
        if failure == "after_changes":
            with pytest.raises(ValueError, match="runtime mismatch"):
                workflow.produce_stage("matrix", auth, inputs, output, matrix_evidence, environment)
            assert not (pub / "v03-matrix-run.json").exists()
            assert not (pub / "v03-fit-matrix.json").exists()
            with pytest.raises(FileExistsError):
                workflow.produce_stage("matrix", auth, inputs, output, matrix_evidence, environment)
            return
        if replaced in STAGE_OUTPUTS["matrix"]:
            expect_replaced_output("matrix", auth, inputs, matrix_evidence, environment)
            return
        if failure == "retired_matrix_run":
            retired = "validation/v03-approvals/matrix.json"
            active = matrix_ref["path"]
            with monkeypatch.context() as first_attempt:
                first_attempt.setitem(APPROVALS, "matrix", (retired, "matrix_approved"))
                matrix_ref["path"] = retired
                matrix_run = workflow.produce_stage(
                    "matrix", auth, inputs, output, matrix_evidence, environment
                )
            matrix_ref["path"] = active
            auth.record = {"matrix_run": matrix_run}
            with pytest.raises(AuthorityError, match="unexpected authorization reference"):
                workflow._fit_prerequisites(output, auth, environment)
            assert not list(pub.glob(".v03-fit-*.started.json"))
            assert not (pub / "v03-fit-bundle.json").exists()
            return
        matrix_run = workflow.produce_stage(
            "matrix", auth, inputs, output, matrix_evidence, environment
        )
        matrix = read_run(output, "matrix", matrix_run["sha256"])
        assert matrix.reference == matrix_run

        def reference(name):
            return {"path": name, "sha256": sha256(matrix.outputs[name]).hexdigest()}

        fit_record = {
            "matrix_run": matrix_run,
            "matrix": reference("v03-fit-matrix.json"),
            "row_inventory": reference("v03-fit-row-inventory.json"),
        }
        receipt = {
            **fit_record,
            "stage": 1,
            "status": "PASS",
            "identity": identity,
            "timestamp_utc": "2026-01-01T00:00:00.000000+00:00",
            "authorization": matrix_ref,
            "deployment_sha256": "1" * 64,
            "comparison_code_sha256": matrix_record["comparison_code_sha256"],
            "private_environment_sha256": "6" * 64,
            "environment_receipt": reference("v03-matrix-environment-receipt.json"),
            "families": {
                "gemm": {"pass": True, "checked_rows": 3612, "failures": []},
                "attention": {"pass": True, "checked_rows": 1128, "failures": []},
            },
        }
        if failure == "comparison_fail":
            receipt["families"]["attention"]["checked_rows"] = 1127
        raw = workflow.canonical_json(receipt)
        (pub / "v03-fit-stage1-receipt.json").write_bytes(raw)
        fit_record["stage1_receipt"] = {
            "path": "v03-fit-stage1-receipt.json",
            "sha256": sha256(raw).hexdigest(),
        }
        auth.record = fit_record
        auth.authorization = {
            "path": "validation/v03-approvals/attempt-2/fit.json",
            "commit": "2" * 40,
            "sha256": "7" * 64,
        }
        auth.deployment_sha256 = "8" * 64
        fit_marker = pub / (".v03-fit-" + "7" * 64 + ".started.json")
        if replaced in STAGE_OUTPUTS["fit"]:
            expect_replaced_output("fit", auth, inputs, fit_evidence, environment)
            return
        if failure:
            expected = (
                "complete PASS" if failure == "comparison_fail" else "Exact constant feature column"
            )
            with pytest.raises(ValueError, match=expected):
                workflow.produce_stage("fit", auth, inputs, output, fit_evidence, environment)
            assert fit_marker.exists() is (failure == "fit_failure")
            assert not (pub / "v03-fit-bundle.json").exists()
            assert not (pub / "v03-fit-run.json").exists()
            return
        fit_run = workflow.produce_stage("fit", auth, inputs, output, fit_evidence, environment)
        expected = read_run(output, "fit", fit_run["sha256"])
        bundle = workflow.read_fixed_json(
            expected.outputs["v03-fit-bundle.json"],
            sha256(expected.outputs["v03-fit-bundle.json"]).hexdigest(),
        )
        assert (
            bundle["matrix"] == fit_record["matrix"]
            and bundle["build_receipt"] == matrix_record["build_receipt"]
        )
        assert len(bundle["fits"]["gemm"]["target"]) == 3612
        assert len(bundle["fits"]["attention"]["target"]) == 1128
        assert bundle["settings"]["normalization"] == "feature_mean_population_std"
        assert fit_marker.exists()
        with pytest.raises(FileExistsError):
            workflow.produce_stage("fit", auth, inputs, output, fit_evidence, environment)
    finally:
        fit_evidence.close()
        matrix_evidence.close()
        output.close()


def _ir_fixture(root):
    case_dir = root / "ir" / "gb10-gemm" / "case"
    case_dir.mkdir(parents=True)
    raw = b'{"ok":1}\n'
    (case_dir / "eligible.json").write_bytes(raw)
    digest = sha256(raw).hexdigest()
    return case_dir, {
        ("gb10-gemm", "case", "eligible"): digest,
        ("gb10-gemm", "case", "excluded"): "a" * 64,
    }


def test_ir_reader_rejects_symlink_in_root_ancestor(tmp_path):
    root = tmp_path / "actual" / "root"
    _, index = _ir_fixture(root)
    link = tmp_path / "linked"
    link.symlink_to(root.parent, target_is_directory=True)
    with pytest.raises(ValueError, match="through a link"):
        workflow._ir_records(link / "root", index, "gb10-gemm", "case", {"eligible"})


def test_ir_reader_keeps_fifo_error_when_release_fails(tmp_path, monkeypatch):
    import stat

    case_dir, index = _ir_fixture(tmp_path)
    member = case_dir / "eligible.json"
    member.unlink()
    os.mkfifo(member)
    close = os.close
    failures = []

    def close_with_error(descriptor):
        is_fifo = stat.S_ISFIFO(os.fstat(descriptor).st_mode)
        close(descriptor)
        if is_fifo:
            failures.append(descriptor)
            raise OSError("Synthetic FIFO close failure")

    with monkeypatch.context() as patch:
        patch.setattr(os, "close", close_with_error)
        with pytest.raises(ValueError, match="not a regular file") as caught:
            workflow._ir_records(tmp_path, index, "gb10-gemm", "case", {"eligible"})
    assert len(failures) == 1
    assert "Synthetic FIFO close failure" not in str(caught.value)


def test_ir_reader_opens_only_the_eligible_keys(tmp_path):
    _, index = _ir_fixture(tmp_path)
    assert workflow._ir_records(tmp_path, index, "gb10-gemm", "case", {"eligible"}) == {
        "eligible": {"ok": 1}
    }
    assert workflow._ir_records(tmp_path / "absent", index, "gb10-gemm", "case", set()) == {}


@pytest.mark.parametrize("mismatch", ["median", "sample_count"])
def test_old_row_replay_rejects_a_timing_mismatch_with_a_bound_index(
    tmp_path, monkeypatch, mismatch
):
    index = old_index_fixture("attention")
    indexed = index["rows"][0]
    if mismatch == "median":
        indexed["measured_ns"] = 31
    fixed = synthetic_old_index(monkeypatch, "attention", index)
    manifest = "".join(f"{digest}  {name}\n" for name, digest in fixed.files.items()).encode()
    (tmp_path / "SHA256SUMS").write_bytes(manifest)
    monkeypatch.setattr(workflow, "MANIFEST_SHA256", sha256(manifest).hexdigest())
    assert workflow._declared_copy(tmp_path) == fixed.files
    rows = workflow._read_legacy_index(fixed, "attention")
    key = ("rtx4070-attention-development", "fixture-0000", "fixture", "warm")
    effective_samples = [30] * (29 if mismatch == "sample_count" else 30)
    case, report, _, _ = report_fixture(key[0])
    case["case_id"] = key[1]
    group = {"warm": ([report], ["a" * 64] * 3, {"fixture": effective_samples})}
    monkeypatch.setattr(
        workflow, "_rebuilt_legacy_tile", lambda *_: pytest.fail("invalid row rebuilt")
    )
    with pytest.raises(ValueError, match="^Historical replay differs from the indexed timing$"):
        workflow._old_case_rows(key[0], case, {"fixture": {}}, group, rows, b"", {})
