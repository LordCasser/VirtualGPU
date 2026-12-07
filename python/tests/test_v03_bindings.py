"""Exercise v0.3 scoring bindings with synthetic artifacts only."""

import json
from pathlib import Path
from subprocess import CalledProcessError

import pytest

from validation import v03_plan, v03_score
from validation.holdout import sha256

APPROVAL_COMMIT = "1" * 40
OTHER_COMMIT = "6" * 40
SCORE_COMMIT = "2" * 40
TAG_COMMIT = "3" * 40
FREEZE_SHA = "4" * 64


@pytest.mark.parametrize("second_tag", ("missing", "active", "retired-object", "lightweight"))
def test_scoring_resolves_only_the_second_attempt_tag(tmp_path, monkeypatch, second_tag):
    from subprocess import check_output

    def git(*args):
        return check_output(
            [
                "git",
                "-c",
                "user.name=Fixture",
                "-c",
                "user.email=fixture@example.invalid",
                "-c",
                "commit.gpgsign=false",
                "-c",
                "tag.gpgSign=false",
                *args,
            ],
            cwd=tmp_path,
        )

    git("init", "--quiet", "--template=", "-b", "main")
    git("remote", "add", "origin", tmp_path.as_uri())
    git("commit", "--quiet", "--allow-empty", "-m", "First attempt")
    git("tag", "-a", "v0.3-final", "-m", "Prior evidence")
    first = git("rev-parse", "refs/tags/v0.3-final").strip()
    git("commit", "--quiet", "--allow-empty", "-m", "Second attempt")
    monkeypatch.setattr(v03_score, "git", git)
    if second_tag == "active":
        git("tag", "-a", "v0.3-final-2", "-m", "Active stage tag")
        assert v03_score.published_tag_revision() == git("rev-parse", "HEAD").decode().strip()
    elif second_tag == "missing":
        with pytest.raises(CalledProcessError) as caught:
            v03_score.published_tag_revision()
        assert caught.value.cmd[-3:] == ["rev-parse", "--verify", "refs/tags/v0.3-final-2"]
    else:
        target = first.decode() if second_tag == "retired-object" else "HEAD"
        reason = (
            "exactly one active tag name"
            if second_tag == "retired-object"
            else "must name an annotated tag"
        )
        git("update-ref", "refs/tags/v0.3-final-2", target)
        with pytest.raises(ValueError, match=reason):
            v03_score.published_tag_revision()
    assert git("rev-parse", "refs/tags/v0.3-final").strip() == first


@pytest.mark.parametrize("change", (None, "path", "profile", "bytes"))
def test_prediction_profile_bindings(monkeypatch, change):
    artifacts = {
        "gb10": ("profiles/prediction-a.json", b'{"device": "fixture-a"}'),
        "rtx4070": ("validation/prediction-b.json", b'{"device": "fixture-b"}'),
    }
    registered = {device: (path, sha256(data)) for device, (path, data) in artifacts.items()}
    tree = {path: data for path, data in artifacts.values()}
    profiles = {
        device: {"path": path, "sha256": digest} for device, (path, digest) in registered.items()
    }

    def git(*args):
        command, obj = args
        assert command == "show" and obj.startswith(f"{TAG_COMMIT}:")
        return tree[obj.split(":", 1)[1]]

    monkeypatch.setattr(v03_score, "git", git)
    monkeypatch.setattr(v03_score, "PREDICTION_PROFILES", registered)
    if change == "path":
        profiles["gb10"]["path"] = "profiles/gb10.json"
    if change == "profile":
        profiles["gb10"]["sha256"] = profiles["rtx4070"]["sha256"]
    if change == "bytes":
        tree[registered["gb10"][0]] = b'{"device": "different"}'
    if change is None:
        v03_score.verify_prediction_profiles(TAG_COMMIT, profiles)
    else:
        with pytest.raises(ValueError, match="prediction profile"):
            v03_score.verify_prediction_profiles(TAG_COMMIT, profiles)


@pytest.mark.parametrize(
    ("change", "error"),
    (
        ("missing-score", "independently reviewed score code commit"),
        ("wrong-approval-sha", "exact freeze bindings"),
        ("edited-approval", "introduced once"),
        ("approval-after-tag", "must be an ancestor"),
        ("wrong-score", "must be an ancestor"),
        ("dirty-tag", "clean checkout"),
        ("wrong-head", "clean tagged checkout"),
        ("same-tag-freeze", "separate commit"),
        ("shallow", "complete Git history"),
        ("self-approved", "independently reviewed score code commit"),
        ("unregistered-control", "exactly the registered controls"),
        ("premature-fit", "precedes the fit output"),
    ),
)
def test_score_code_gate_before_profile_or_report_access(monkeypatch, tmp_path, change, error):
    commit = "5" * 40 if change == "wrong-score" else SCORE_COMMIT
    if change == "self-approved":
        commit = APPROVAL_COMMIT
    freeze = {
        "revision": TAG_COMMIT,
        "release_sha256": "release-digest",
        "score_approval_sha256": "incorrect" if change == "wrong-approval-sha" else FREEZE_SHA,
        "timestamp_utc": "2026-11-29T01:00:00+00:00",
    }
    if change != "missing-score":
        freeze["score_code_commit"] = commit
    opening = {
        "freeze_sha256": FREEZE_SHA,
        "timestamp_utc": "2026-11-29T02:00:00+00:00",
    }
    tag_ref = f"refs/tags/{v03_score.TAG}"
    approval = {
        key: freeze[key] for key in ("score_code_commit", "release_sha256") if key in freeze
    }
    approval["control_ids"] = (
        ["f-dep", "ldmatrix"] if change == "unregistered-control" else ["ldmatrix"]
    )
    if change == "premature-fit":
        approval["fits"] = {"path": "fit.json", "sha256": FREEZE_SHA}
    records = {
        v03_score.FREEZE: freeze,
        v03_score.OPEN: opening,
        v03_score.SCORE_APPROVAL: approval,
    }
    ancestry = {
        (v03_score.PLAN, v03_score.FREEZE),
        (v03_score.PLAN, TAG_COMMIT),
        (v03_score.PLAN, APPROVAL_COMMIT),
        (TAG_COMMIT, v03_score.OPEN),
        (SCORE_COMMIT, SCORE_COMMIT),
        (v03_score.FREEZE, v03_score.OPEN),
        (TAG_COMMIT, v03_score.FREEZE),
        (SCORE_COMMIT, APPROVAL_COMMIT),
        (SCORE_COMMIT, OTHER_COMMIT),
        (SCORE_COMMIT, TAG_COMMIT),
    }

    if change != "approval-after-tag":
        ancestry.add((APPROVAL_COMMIT, TAG_COMMIT))

    def require_ancestor(a, b):
        if (a, b) not in ancestry:
            raise ValueError(f"{a} must be an ancestor of {b}")

    def git(*args):
        if args == ("show", f"{TAG_COMMIT}:{v03_score.SCORE_APPROVAL}"):
            return b"approval fixture"
        if args[0] == "show" and args[1].startswith("main:"):
            return json.dumps(records[args[1].removeprefix("main:")]).encode()
        replies = {
            ("rev-parse", "--is-shallow-repository"): "true" if change == "shallow" else "false",
            (
                "diff",
                "--name-status",
                "--find-renames",
                f"{APPROVAL_COMMIT}^1",
                APPROVAL_COMMIT,
            ): f"A\t{v03_score.SCORE_APPROVAL}\n",
            ("rev-parse", "--verify", tag_ref): f"{TAG_COMMIT}\n",
            ("ls-remote", "--exit-code", "origin", tag_ref): f"{TAG_COMMIT}\t{tag_ref}\n",
            ("--no-replace-objects", "cat-file", "-t", TAG_COMMIT): "tag\n",
            ("--no-replace-objects", "cat-file", "tag", TAG_COMMIT): (
                f"object {TAG_COMMIT}\ntype commit\ntag v0.3-final-2\n\nFixture\n"
            ),
            ("--no-replace-objects", "rev-parse", f"{TAG_COMMIT}^{{commit}}"): f"{TAG_COMMIT}\n",
            ("log", "--first-parent", "--format=%H", "main", "--", v03_score.SCORE_APPROVAL): (
                f"{OTHER_COMMIT}\n{APPROVAL_COMMIT}\n"
                if change == "edited-approval"
                else f"{APPROVAL_COMMIT}\n"
            ),
            ("rev-parse", "HEAD"): f"{OTHER_COMMIT if change == 'wrong-head' else TAG_COMMIT}\n",
            ("status", "--porcelain", "--untracked-files=normal"): (
                " M validation/v03_score.py\n" if change == "dirty-tag" else ""
            ),
        }
        if args[:3] == ("diff", "--name-only", SCORE_COMMIT):
            assert args[3] in (OTHER_COMMIT, TAG_COMMIT)
            assert args[4:] == ("--", *v03_plan.SCORE_CODE)
            return b""
        assert args in replies, f"Unexpected access {args}"
        return replies[args].encode()

    monkeypatch.setattr(
        v03_score, "read_published", lambda _main, path, _status: (records[path], FREEZE_SHA)
    )
    monkeypatch.setattr(
        v03_score,
        "introduction",
        lambda _main, path: (
            TAG_COMMIT if path == v03_score.FREEZE and change == "same-tag-freeze" else path
        ),
    )
    monkeypatch.setattr(v03_score, "sha256", lambda raw: FREEZE_SHA)
    monkeypatch.setattr(v03_score, "verify_seal_order", lambda *_: None)
    for module in (v03_plan, v03_score):
        monkeypatch.setattr(module, "require_ancestor", require_ancestor)
        monkeypatch.setattr(module, "git", git)
    monkeypatch.setattr(
        v03_score,
        "verify_prediction_profiles",
        lambda *args: pytest.fail("read a profile before the code gate"),
    )
    with pytest.raises(ValueError, match=error):
        v03_score.verified_freeze("main", {"code_commit": SCORE_COMMIT}, "release-digest", tmp_path)


@pytest.mark.parametrize("mutation", ("edit-revert", "rename", "delete-recreate", "retired-path"))
def test_published_approval_history(monkeypatch, tmp_path, mutation):
    import json
    from subprocess import check_output

    def git(*args):
        return check_output(
            ["git", "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", *args],
            cwd=tmp_path,
        )

    def revision():
        return git("rev-parse", "HEAD").decode().strip()

    git("init", "--quiet", "-b", "main")
    plan = tmp_path / v03_score.PLAN
    plan.parent.mkdir()
    plan.write_text("{}")
    git("add", "--", v03_score.PLAN)
    git("commit", "--quiet", "-m", "Release fixture")
    release = {"code_commit": revision()}
    if mutation == "retired-path":
        source = tmp_path / "validation/v03_score.py"
        source.write_bytes(Path(v03_score.__file__).read_bytes())
        git("add", "--", "validation/v03_score.py")
    git("commit", "--quiet", "--allow-empty", "-m", "Reviewed scoring tree")
    score_commit = revision()
    freeze = {
        "score_code_commit": score_commit,
        "profiles": {"gb10": {"path": "fixture.json", "sha256": FREEZE_SHA}},
    }
    approval = {
        **freeze,
        "control_ids": ["ldmatrix"],
        "status": "score_approved",
        "release_sha256": FREEZE_SHA,
        "timestamp_utc": "2026-11-29T01:00:00+00:00",
    }
    raw = json.dumps(approval).encode()
    freeze["score_approval_sha256"] = sha256(raw)
    path = tmp_path / v03_score.SCORE_APPROVAL
    monkeypatch.setattr(v03_plan, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(v03_score, "git", git)

    if mutation == "retired-path":
        retired = "validation/v03-score-approval.json"
        (tmp_path / retired).write_bytes(raw)
        git("add", "--", retired)
        git("commit", "--quiet", "-m", "Retain first-attempt approval")
        git("commit", "--quiet", "--allow-empty", "-m", "Replacement tagged tree")
        tagged = revision()
        assert git("show", f"{tagged}:{retired}") == raw
        with pytest.raises(CalledProcessError) as caught:
            v03_score.verify_score_approval("main", freeze, release, FREEZE_SHA, tagged)
        assert caught.value.cmd[-2:] == [
            "show",
            "main:validation/v03-score-approval-attempt-2.json",
        ]
        return

    def commit_bytes(data, message):
        path.write_bytes(data)
        git("add", "--", v03_score.SCORE_APPROVAL)
        git("commit", "--quiet", "-m", message, "--", v03_score.SCORE_APPROVAL)

    commit_bytes(raw, "Introduce approval")
    git("commit", "--quiet", "--allow-empty", "-m", "Tagged tree fixture without a tag")
    tagged = revision()
    assert (
        v03_score.verify_score_approval("main", freeze, release, FREEZE_SHA, tagged) == score_commit
    )
    if mutation == "edit-revert":
        commit_bytes(raw + b"\n", "Edit approval")
        commit_bytes(raw, "Restore original bytes")
    elif mutation == "rename":
        other = "validation/other-approval.json"
        git("mv", v03_score.SCORE_APPROVAL, other)
        git("commit", "--quiet", "-m", "Rename approval")
        git("mv", other, v03_score.SCORE_APPROVAL)
        git("commit", "--quiet", "-m", "Restore approval path")
    else:
        git("rm", "--quiet", "--", v03_score.SCORE_APPROVAL)
        git("commit", "--quiet", "-m", "Remove approval")
        commit_bytes(raw, "Recreate approval")
    with pytest.raises(ValueError, match="introduced once"):
        v03_score.verify_score_approval("main", freeze, release, FREEZE_SHA, tagged)


def test_capture_code_guard_is_only_called_at_the_capture_entry_point():
    import ast

    calls = []
    for path in sorted((v03_plan.REPO_ROOT / "validation").glob("v03*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Call):
                continue
            if isinstance(node.func, ast.Name):
                name = node.func.id
            elif isinstance(node.func, ast.Attribute):
                name = node.func.attr
            else:
                continue
            if name != "require_reviewed_code":
                continue
            capture = next(keyword.value for keyword in node.keywords if keyword.arg == "capture")
            assert isinstance(capture, ast.Constant) and type(capture.value) is bool
            calls.append((path.name, capture.value))
    assert calls == [
        ("v03_capture.py", True),
        ("v03_near_l2_diagnostic.py", False),
        ("v03_predict.py", False),
        ("v03_score.py", False),
    ]


CURRENT_RECORDS = {
    # The published manifest release shows the current key order and timestamp form.
    v03_score.FREEZE: b'{\n  "status": "predictions_frozen",\n'
    b'  "timestamp_utc": "2026-12-02T07:53:59.793831+00:00",\n'
    b'  "revision": "'
    + TAG_COMMIT.encode()
    + b'",\n  "seals": {"gb10-gemm": {"path": "s.json"}}\n}\n',
    v03_score.OPEN: b'{\n  "status": "opening_approved",\n'
    b'  "timestamp_utc": "2026-12-03T08:45:53.599627+00:00",\n'
    b'  "freeze_sha256": "' + FREEZE_SHA.encode() + b'"\n}\n',
    v03_score.SCORE_APPROVAL: b'{\n  "status": "score_approved",\n'
    b'  "timestamp_utc": "2026-12-01T22:26:57.460390+00:00",\n'
    b'  "control_ids": ["ldmatrix"]\n}\n',
}


@pytest.mark.parametrize("path", sorted(CURRENT_RECORDS))
@pytest.mark.parametrize(
    "addition",
    (
        None,
        b'  "status": "duplicate",\n',
        b'  "extra": {"nested": [1, NaN]},\n',
        b'  "extra": [{"nested": -Infinity}],\n',
        b'  "extra": {"nested": 1e999},\n',
        b'  "extra": "\xed\xa0\x80",\n',
        b"byte-order-mark",
        b"utf-16",
        b"changed-after-digest",
    ),
)
def test_published_scoring_records_are_parsed_strictly(monkeypatch, path, addition):
    raw = CURRENT_RECORDS[path]
    served = raw if addition is None else raw.replace(b"{\n", b"{\n" + addition, 1)
    if addition == b"byte-order-mark":
        served = b"\xef\xbb\xbf" + raw
    if addition == b"utf-16":
        served = raw.decode().encode("utf-16")
    digest = sha256(raw if addition == b"changed-after-digest" else served)
    reads = []

    def git(*args):
        reads.append(args)
        return served + (b" " if addition == b"changed-after-digest" else b"")

    monkeypatch.setattr(v03_score, "git", git)
    if addition is None:
        v03_score.require_strict_record("main", path, digest)
        assert json.loads(raw)["status"] == json.loads(served)["status"]
    else:
        with pytest.raises(ValueError):
            v03_score.require_strict_record("main", path, digest)
    assert reads == [("show", f"main:{path}")]


def test_strict_parsing_keeps_the_order_of_the_opening_gate(monkeypatch, tmp_path):
    """A missing opening record still stops before any other access, as it did before."""
    accessed = []

    def read(_main, path, _status):
        accessed.append(path)
        if path == v03_score.OPEN:
            raise ValueError("missing opening record")
        return {}, FREEZE_SHA

    monkeypatch.setattr(v03_score, "read_published", read)
    monkeypatch.setattr(v03_score, "git", lambda *args: pytest.fail("read before the opening gate"))
    with pytest.raises(ValueError, match="missing opening record"):
        v03_score.verified_freeze("main", {}, "release", tmp_path)
    assert accessed == [v03_score.FREEZE, v03_score.OPEN]
