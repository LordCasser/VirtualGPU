"""Synthetic tests for the two mix-study timing streams and shared caps."""

import pytest

from microbench.mix_issue_qualification import STREAMS, assess_process, next_process, qualify


def inventory(n=10):
    return {(f"p{i}", size) for i in range(n) for size in (256, 512)}


def run(points):
    return [
        {"point": point, "body": size, STREAMS[0]: [2e6] * 15, STREAMS[1]: [1.0] * 15}
        for point, size in sorted(points)
    ]


@pytest.mark.parametrize("stream", STREAMS)
@pytest.mark.parametrize(
    ("shape", "flagged", "rule"),
    [([1.0] * 8 + [1.3] * 7, 2, "rule1"), ([1.0] * 14 + [2.0], 4, "rule2")],
)
def test_each_stream_can_void_a_process(stream, shape, flagged, rule):
    points = inventory()
    raw = run(points)
    for row in raw[:flagged]:
        row[stream] = shape
    status = assess_process(raw, points, integrated=False, host_status="failed")
    assert status["status"] == "void"
    assert status["reasons"] == [f"{stream}:{rule}"]
    assert len(status["rules"][stream][rule]["flagged"]) == flagged
    raw[flagged - 1][stream] = [1.0] * 15
    assert assess_process(raw, points, integrated=False, host_status="failed")["status"] == "valid"


def test_host_and_both_streams_share_replacements():
    points = inventory()
    raw = run(points)
    assert assess_process(raw, points, integrated=False, host_status="failed")["status"] == "valid"
    assert assess_process(raw, points, integrated=True, host_status="failed")["reasons"] == [
        "host_check"
    ]
    for stream in STREAMS:
        for row in raw[:2]:
            row[stream] = [1.0] * 8 + [1.3] * 7
    status = assess_process(raw, points, integrated=True, host_status="failed")
    assert status["status"] == "void"
    assert len(status["reasons"]) == 3
    assert next_process([status["status"], "void", "valid"]) == "collect"
    assert next_process(["void", "valid", "void", "valid", "valid", "valid", "valid"]) == "qualify"
    assert next_process(["void", "void", "void"]) == "not decided"
    with pytest.raises(ValueError, match="after qualification or stop"):
        next_process(["void"] * 3 + ["valid"])


@pytest.mark.parametrize("stream", STREAMS)
def test_rule_three_does_not_pool_stream_allowances(stream):
    points = inventory()
    raws = [run(points) for _ in range(5)]
    for row in raws[0][:2]:
        row[stream] = [value * 1.11 for value in row[stream]]
    result = qualify(raws, points)
    assert result["status"] == "not decided"
    assert result["reason"] == "rule 3"
    assert len(result["rule3"][stream]["flagged"]) == 2
    assert "process_medians" not in result


def test_body_size_uses_process_medians_and_one_flag_is_enough():
    points = inventory()
    raws = [run(points) for _ in range(5)]
    for raw, ratio in zip(raws, (1.0, 1.0, 1.02, 1.02, 1.02), strict=True):
        raw[0][STREAMS[1]] = [ratio] * 15
    result = qualify(raws, points)
    assert result["status"] == "not decided"
    assert result["reason"] == "body size"
    assert result["body_size"]["p0"] == {
        "short": 1.02,
        "long": 1.0,
        "change": pytest.approx(0.02),
        "passed": False,
    }
    assert "process_medians" not in result
    raws[2][0][STREAMS[1]] = [1.0] * 15
    assert qualify(raws, points)["status"] == "qualified"


@pytest.mark.parametrize("ratio", [0.99, 1.01])
def test_body_size_includes_both_boundaries(ratio):
    points = inventory()
    raws = [run(points) for _ in range(5)]
    for raw in raws:
        raw[0][STREAMS[1]] = [ratio] * 15
    assert qualify(raws, points)["status"] == "qualified"


def test_rule_three_separate_in_budget_flags_do_not_pool():
    points = inventory()
    raws = [run(points) for _ in range(5)]
    raws[0][0][STREAMS[0]] = [2.3e6] * 15
    raws[0][1][STREAMS[1]] = [1.2] * 15
    result = qualify(raws, points)
    assert result["status"] == "qualified"
    assert all(len(check["flagged"]) == check["allowed"] == 1 for check in result["rule3"].values())


def test_qualification_rejects_unregistered_or_non_finite_lists():
    points = inventory()
    raw = run(points)
    raw[0][STREAMS[1]][0] = float("inf")
    with pytest.raises(ValueError, match="non-finite"):
        assess_process(raw, points, integrated=False, host_status="passed")
    raw = run(points)
    with pytest.raises(ValueError, match="registered inventory"):
        assess_process(raw[1:], points, integrated=False, host_status="passed")
