import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from virtualgpu import _core, api
from virtualgpu import profile as profiles
from virtualgpu.cli import main

ROOT = Path(__file__).resolve().parents[2]
PROFILE = ROOT / "profiles" / "rtx4070.json"


@pytest.fixture
def ir():
    example = json.loads((ROOT / "schemas/examples/gemm_sm89.json").read_text())
    example["launch"]["grid"] = [1, 1, 1]
    for access in example["access_map"].values():
        access["entries"] = access["entries"][:1]
    return example


@pytest.mark.parametrize("profile_name,mismatch", [("rtx4090", False), ("gb10", True)])
def test_report_identifies_ir_target_and_exact_profile(ir, profile_name, mismatch):
    profile = (ROOT / "profiles" / f"{profile_name}.json").read_text()
    identity = json.loads(profile)["identity"]
    # Compiled toolchain metadata is separate from the logical IR target.
    ir["metadata"]["toolchain"]["target_sm_compiled"] = "sm_89a"
    text = json.dumps(ir)
    record = api.predict_kernel_ir(text, profile, case_id="case", config_id="gemm", draws=0)
    raw = _core.predict(text, profile, draws=0)
    assert record["ir_target"] == {"vendor": "nvidia", "arch": "sm_89"}
    assert record["profile"] == {k: identity[k] for k in ("vendor", "arch", "sku")}
    assert record["profile_sha256"] == hashlib.sha256(profile.encode()).hexdigest()
    assert record.get("target_diagnostic") == ("ir_profile_target_mismatch" if mismatch else None)
    assert record["status"] == raw["status"] == "ok"
    assert record["nominal_latency_ns"] == raw["time_ns"]
    assert record["diagnostics"]["flags"] == raw["flags"]
    assert "draws" not in record


def test_vendor_mismatch_reported_for_unsupported_ir(ir):
    ir["metadata"]["target_vendor"] = "other"
    ir["resources"]["static_smem_bytes"] = 131 * 1024
    record = api.predict_kernel_ir(ir, PROFILE, case_id="case", config_id="gemm", draws=0)
    assert record["status"] == "unsupported"
    assert "TooMuchSharedMemory" in record["reason"]
    assert record["target_diagnostic"] == "ir_profile_target_mismatch"


@pytest.mark.parametrize("bad", ["{not json", "{}", '{"metadata": {}}'])
def test_malformed_ir_raises_the_core_error(bad):
    with pytest.raises(ValueError):
        api.predict_kernel_ir(bad, PROFILE, case_id="case", config_id="gemm", draws=0)


def test_record_without_target_metadata_skips_the_target(ir):
    core = SimpleNamespace(predict=Mock(return_value={"status": "unsupported", "reason": "x"}))
    del ir["metadata"]["target_vendor"]
    record = api.predict_kernel_ir(
        ir, PROFILE, case_id="case", config_id="gemm", draws=0, core_module=core
    )
    assert record["status"] == "unsupported"
    assert "ir_target" not in record


@pytest.mark.parametrize("by_name", [True, False])
def test_cli_hashes_exact_profile_file_bytes(ir, tmp_path, monkeypatch, capsys, by_name):
    profile_path = tmp_path / "crlf-test.json"
    content = PROFILE.read_text().replace("\n", "\r\n").encode()
    profile_path.write_bytes(content)
    monkeypatch.setattr(profiles, "_profile_search_dirs", lambda: [tmp_path])
    ir_dir = tmp_path / "irs"
    ir_dir.mkdir()
    (ir_dir / "cfg.json").write_text(json.dumps(ir))
    profile_arg = profile_path.stem if by_name else str(profile_path)
    assert (
        main(
            [
                "predict",
                "--ir-dir",
                str(ir_dir),
                "--case",
                "case",
                "--profile",
                profile_arg,
                "--draws",
                "0",
            ]
        )
        == 0
    )
    (record,) = json.loads(capsys.readouterr().out)
    assert record["profile_sha256"] == hashlib.sha256(content).hexdigest()


def test_directory_single_batch_and_single_only_core_match(ir, tmp_path):
    core = SimpleNamespace(
        predict=Mock(wraps=_core.predict), predict_batch=Mock(wraps=_core.predict_batch)
    )
    args = {"case_id": "case", "profile": PROFILE, "draws": 2, "seed": 4, "l2_state": "warm"}
    assert api.predict_ir_dir(tmp_path, core_module=core, **args) == []
    core.predict.assert_not_called()
    core.predict_batch.assert_not_called()

    (tmp_path / "b.json").write_text(json.dumps(ir))
    one = api.predict_ir_dir(tmp_path, core_module=core, **args)
    core.predict.assert_called_once()
    core.predict_batch.assert_not_called()
    ir["resources"]["static_smem_bytes"] = 131 * 1024
    (tmp_path / ".json").write_text(json.dumps(ir))
    batch = api.predict_ir_dir(tmp_path, core_module=core, **args)
    core.predict.assert_called_once()
    core.predict_batch.assert_called_once()
    assert [(r["config_id"], r["status"]) for r in batch] == [("", "unsupported"), ("b", "ok")]
    assert batch[1:] == one
    single_only = SimpleNamespace(predict=_core.predict)
    assert batch == api.predict_ir_dir(tmp_path, core_module=single_only, **args)

    (tmp_path / "b.json").write_text("{")
    with pytest.raises(ValueError, match="variant 1"):
        api.predict_ir_dir(tmp_path, **args)


def test_compile_errors_keep_their_places_outside_the_batch(ir, monkeypatch):
    def extract(fn, *, config, **kwargs):
        if config["BM"] == 128:
            raise ValueError("assembler failure")
        return ir

    configs = [
        {"config_id": name, "BM": bm} for name, bm in [("first", 32), ("failed", 128), ("last", 64)]
    ]
    monkeypatch.setattr(api, "extract_gemm_kernel_ir", extract)
    core = SimpleNamespace(
        predict=Mock(wraps=_core.predict), predict_batch=Mock(wraps=_core.predict_batch)
    )
    records = api.predict_gemm_configs(
        SimpleNamespace(arg_names=[]),
        case_id="case",
        shape=(1, 1, 1),
        configs=configs,
        profile=PROFILE,
        draws=0,
        core_module=core,
    )
    core.predict.assert_not_called()
    core.predict_batch.assert_called_once()
    assert len(core.predict_batch.call_args.args[0]) == 2
    assert [r["config_id"] for r in records] == [c["config_id"] for c in configs]
    assert [r["status"] for r in records] == ["ok", "unsupported", "ok"]
    assert records[1]["reason"] == "ValueError: assembler failure"
    assert records[0]["profile_sha256"] == records[1]["profile_sha256"]
    assert "ir_target" not in records[1]
