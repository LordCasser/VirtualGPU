"""Exercise source hash and import closure rules without importing fixture modules."""

import ast
from dataclasses import replace

import pytest

from validation.holdout import sha256
from validation.v03_dependencies import DynamicSite, import_closure


def write_sources(root, sources):
    for path, source in sources.items():
        file = root / path
        file.parent.mkdir(exist_ok=True, parents=True)
        file.write_text(source, encoding="utf-8")
    return tuple(sources)


def test_lazy_relative_imports_and_package_initializers(tmp_path):
    sources = {
        "validation/start.py": "def later():\n    from virtualgpu.frontend import one\n",
        "python/virtualgpu/__init__.py": "from . import api\n",
        "python/virtualgpu/api.py": "",
        "python/virtualgpu/frontend/__init__.py": "",
        "python/virtualgpu/frontend/one.py": "from .. import other\nfrom . import inner\n",
        "python/virtualgpu/other.py": "",
        "python/virtualgpu/frontend/inner.py": "",
        "validation/unrelated.py": "eval('outside closure')\n",
    }
    tracked = write_sources(tmp_path, sources)
    assert import_closure(tmp_path, ("validation.start",), tracked, {}) == (
        sources.keys() - {"validation/unrelated.py"}
    )


@pytest.mark.parametrize(
    "source",
    (
        "import importlib as loader\nloader.import_module('unapproved')\n",
        "from importlib import import_module as load\nload('unapproved')\n",
        "eval('unapproved')\n",
        "exec('unapproved')\n",
        "import runpy\nrunpy.run_path('unapproved.py')\n",
        "from subprocess import run\nrun(['python3', '-m', 'unapproved'])\n",
    ),
)
def test_unmapped_dynamic_loading_and_python_process_execution_fail(tmp_path, source):
    tracked = write_sources(tmp_path, {"entry.py": source})
    with pytest.raises(ValueError, match="Unreviewed dynamic call"):
        import_closure(tmp_path, ("entry",), tracked, {})


def test_dynamic_mapping_cannot_move_to_changed_source(tmp_path):
    path = "entry.py"
    raw = "import importlib\ndef select(name):\n    importlib.import_module(name)\n"
    tracked = write_sources(tmp_path, {path: raw, "fixture_target.py": ""})
    expression = ast.dump(ast.parse("importlib.import_module(name)").body[0].value)
    site = DynamicSite(path, sha256(raw.encode()), ("select",), (3, 4), expression)
    approved = {site: ("fixture_target",)}
    assert import_closure(tmp_path, ("entry",), tracked, approved) == set(tracked)
    (tmp_path / path).write_text(raw + "# source changed\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unreviewed dynamic call"):
        import_closure(tmp_path, ("entry",), tracked, approved)


def test_both_approved_workload_modules_and_scoring_closures_are_bound(v03_final_dependency_checks):
    from validation import v03_plan, v03_predict, v03_score
    from validation.v03_dependencies import APPROVED_SITES

    root = v03_final_dependency_checks
    tracked = v03_plan.git("ls-files", "-z", "--", "*.py").decode().rstrip("\0").split("\0")
    score = import_closure(root, ("validation.v03_score",), tracked, APPROVED_SITES)
    prediction = import_closure(
        root,
        v03_predict.PREDICTION_ROOTS,
        tracked,
        APPROVED_SITES,
    )
    assert {"validation/runner.py", "validation/attention.py"} <= score
    assert {"validation/runner.py", "validation/attention.py"} <= prediction
    assert "validation/v03_capture.py" not in score
    assert "validation/phase2_aot.py" not in score | prediction
    assert score | prediction <= set(v03_plan.SCORE_CODE)
    assert "validation/v03_near_l2_diagnostic.py" in v03_plan.SCORE_CODE
    v03_score.verify_scoring_dependencies()
    v03_predict.verify_prediction_dependencies()


def test_registered_compiler_sites_are_invalidated_by_source_change(tmp_path, v03_final_checkout):
    from validation.v03_dependencies import APPROVED_SITES

    compiler = "python/virtualgpu/frontend/compiler.py"
    source = (v03_final_checkout / compiler).read_text(encoding="utf-8")
    tracked = write_sources(
        tmp_path,
        {
            compiler: source,
            "validation/runner.py": "",
            "validation/attention.py": "",
        },
    )
    roots = ("virtualgpu.frontend.compiler",)
    assert import_closure(tmp_path, roots, tracked, APPROVED_SITES) == set(tracked)
    (tmp_path / compiler).write_text(source + "# different source\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unreviewed dynamic call"):
        import_closure(tmp_path, roots, tracked, APPROVED_SITES)


@pytest.mark.parametrize(
    "call",
    (
        'subprocess.Popen(["git"], executable="/other/program")',
        'subprocess.run(["git", "status"], executable=program)',
        'subprocess.check_output(["git", "status"], shell=True)',
        'subprocess.check_output(["git", "status"], shell=False)',
        'subprocess.run(["git", "status"], **options)',
        'subprocess.Popen(["git", "status"], cwd=root, **{"executable": "/other/program"})',
        'subprocess.Popen(["/usr/bin/git", "status"])',
        'subprocess.Popen(["/usr/bin/git", "status"], env=environment)',
        'subprocess.Popen(("/other/git", "status"))',
        "subprocess.Popen(arguments)",
        'subprocess.Popen([program, "status"])',
        'subprocess.Popen(["git " , "status"])',
        'subprocess.Popen(args=["git", "status"])',
    ),
)
def test_only_a_plain_literal_git_command_is_exempt_from_registration(tmp_path, call):
    source = f"import subprocess\ndef launch(program, root, options, arguments, environment):\n    {call}\n"
    tracked = write_sources(tmp_path, {"entry.py": source})
    with pytest.raises(ValueError, match="Unreviewed dynamic call"):
        import_closure(tmp_path, ("entry",), tracked, {})


@pytest.mark.parametrize(
    "call",
    (
        'subprocess.check_output(["git", "status"])',
        'subprocess.check_output(["git", *arguments], cwd=root)',
        'subprocess.run(("git", "merge-base", "--is-ancestor", a, b), cwd=root)',
        'subprocess.check_output(["git", *arguments], cwd=root, text=True)',
    ),
)
def test_plain_literal_git_commands_stay_exempt(tmp_path, call):
    source = f"import subprocess\ndef launch(arguments, root, a, b):\n    {call}\n"
    tracked = write_sources(tmp_path, {"entry.py": source})
    assert import_closure(tmp_path, ("entry",), tracked, {}) == {"entry.py"}


def test_registered_absolute_git_call_is_bound_to_its_exact_arguments(tmp_path):
    path = "entry.py"
    call = 'subprocess.Popen(["/usr/bin/git", "--no-pager", "status"], env=environment)'
    raw = f"import subprocess\ndef launch(environment):\n    {call}\n"
    tracked = write_sources(tmp_path, {path: raw})
    expression = ast.dump(ast.parse(call, mode="eval").body, include_attributes=False)
    site = DynamicSite(path, sha256(raw.encode()), ("launch",), (3, 4), expression)
    assert import_closure(tmp_path, ("entry",), tracked, {site: ()}) == {path}
    for changed in (
        call.replace('"status"', '"fetch"'),
        call.replace("env=environment", "env=environment, shell=True"),
        call.replace("/usr/bin/git", "/usr/local/bin/git"),
        call.replace(", env=environment", ""),
    ):
        other = raw.replace(call, changed)
        (tmp_path / path).write_text(other, encoding="utf-8")
        for pinned in (site, replace(site, source_sha256=sha256(other.encode()))):
            with pytest.raises(ValueError, match="Unreviewed dynamic call"):
                import_closure(tmp_path, ("entry",), tracked, {pinned: ()})
    moved = raw.replace("def launch(environment):", "def other(environment):")
    (tmp_path / path).write_text(moved, encoding="utf-8")
    with pytest.raises(ValueError, match="Unreviewed dynamic call"):
        import_closure(
            tmp_path, ("entry",), tracked, {replace(site, source_sha256=sha256(moved.encode())): ()}
        )


def test_strict_git_launches_are_registered_one_by_one_and_bound_to_their_source(
    tmp_path, v03_final_checkout
):
    from validation.v03_dependencies import APPROVED_SITES

    path = "validation/v03_approvals.py"
    registered = sorted((site.owner, site.position) for site in APPROVED_SITES if site.path == path)
    assert [owner for owner, _ in registered] == [("_StrictGit", "_run"), ("_StrictGit", "object")]
    source = (v03_final_checkout / path).read_text(encoding="utf-8")
    assert source.count("subprocess.Popen(") == 2 and "executable=" not in source
    helpers = {"validation/v03_artifacts.py": ""}
    roots = ("validation.v03_approvals",)
    tracked = write_sources(tmp_path, {path: source, **helpers})
    assert import_closure(tmp_path, roots, tracked, APPROVED_SITES) == set(tracked)
    for changed in (
        source.replace('"cat-file",\n', '"fetch",\n', 1),
        source.replace(
            '"--no-pager",\n', '"--no-pager",\n                "--exec-path=/other",\n', 1
        ),
        source.replace("env=self._environment,", "env=None,", 1),
        source.replace('"/usr/bin/git",', '"/usr/local/bin/git",', 1),
        source + "\n\ndef other():\n    subprocess.Popen(['/usr/bin/git', 'fetch'])\n",
        source + "# comment only\n",
    ):
        assert changed != source
        (tmp_path / path).write_text(changed, encoding="utf-8")
        with pytest.raises(ValueError, match="Unreviewed dynamic call"):
            import_closure(tmp_path, roots, tracked, APPROVED_SITES)


@pytest.mark.parametrize(
    "call",
    (
        'subprocess.Popen(["git", "status"], -1, "/other/program")',
        'subprocess.run(["git", "status"], *extra)',
        'subprocess.check_output(["git", "status"], env={"PATH": "/other"})',
        'subprocess.run(["git", "status"], env=environment)',
        'subprocess.run(["git", "status"], executable="/other/program")',
        'subprocess.run(["git", "status"], shell=False)',
        'subprocess.run(["git", "status"], **options)',
        'subprocess.run(["git", "status"], stdin=stream)',
        'subprocess.run(["git", "status"], preexec_fn=hook)',
        'subprocess.run(["git", "status"], cwd=root, timeout=5)',
        "subprocess.run([])",
        "subprocess.run(())",
        'subprocess.run(*[["git", "status"]])',
        'subprocess.run(args=["git", "status"])',
        'os.system(["git", "status"])',
        'os.system("git status")',
    ),
)
def test_literal_git_exemption_is_an_allowlist(tmp_path, call):
    source = (
        "import os\nimport subprocess\n"
        f"def launch(extra, environment, options, stream, hook, root):\n    {call}\n"
    )
    tracked = write_sources(tmp_path, {"entry.py": source})
    with pytest.raises(ValueError, match="Unreviewed dynamic call"):
        import_closure(tmp_path, ("entry",), tracked, {})


@pytest.mark.parametrize(
    "call",
    (
        'subprocess.check_output(["git", *arguments], cwd=root)',
        'subprocess.run(["git", "status"], cwd=root, capture_output=True, text=True, check=False)',
        'subprocess.check_call(("git", "status"))',
        'subprocess.call(["git"])',
    ),
)
def test_literal_git_exemption_allows_only_the_four_plain_keywords(tmp_path, call):
    source = f"import subprocess\ndef launch(arguments, root):\n    {call}\n"
    tracked = write_sources(tmp_path, {"entry.py": source})
    assert import_closure(tmp_path, ("entry",), tracked, {}) == {"entry.py"}


LAUNCHERS = (
    *(f"os.exec{suffix}" for suffix in ("l", "le", "lp", "lpe", "v", "ve", "vp", "vpe")),
    *(f"os.spawn{suffix}" for suffix in ("l", "le", "lp", "lpe", "v", "ve", "vp", "vpe")),
    "os.posix_spawn",
    "os.posix_spawnp",
    "os.popen",
    "subprocess.getoutput",
    "subprocess.getstatusoutput",
    "asyncio.create_subprocess_exec",
    "asyncio.create_subprocess_shell",
    "asyncio.subprocess.create_subprocess_exec",
    "asyncio.subprocess.create_subprocess_shell",
    "pty.spawn",
    *(f"posix.{name}" for name in ("execv", "execve", "posix_spawn", "posix_spawnp", "system")),
    "_posixsubprocess.fork_exec",
    "importlib.__import__",
)


@pytest.mark.parametrize("target", LAUNCHERS)
@pytest.mark.parametrize("form", ("direct", "module-alias", "name-import"))
def test_direct_launch_and_import_functions_always_need_registration(tmp_path, target, form):
    module, _, name = target.rpartition(".")
    if form == "direct":
        source = f'import {module}\n{target}(["git", "status"])\n'
    elif form == "module-alias":
        source = f'import {module} as renamed\nrenamed.{name}(["git", "status"])\n'
    else:
        source = f'from {module} import {name} as renamed\nrenamed(["git", "status"])\n'
    tracked = write_sources(tmp_path, {"entry.py": source})
    with pytest.raises(ValueError, match="Unreviewed dynamic call"):
        import_closure(tmp_path, ("entry",), tracked, {})


def test_listed_launch_functions_exist_under_these_names():
    import importlib

    for target in LAUNCHERS:
        module, _, name = target.rpartition(".")
        assert callable(getattr(importlib.import_module(module), name)), target


def flagged(tmp_path, source, sources=None):
    tracked = write_sources(tmp_path, {"entry.py": source, **(sources or {})})
    try:
        import_closure(tmp_path, ("entry",), tracked, {})
    except ValueError as error:
        assert "Unreviewed dynamic call in entry.py" in str(error)
        return True
    return False


TWO_FUNCTIONS = """
def first():
    {first}
    return {call}

def second():
    {second}
    return {use}
"""
SAME_NAME = {
    "module-alias": ("import os as shared", "shared.posix_spawn(program, argv, env)"),
    "legacy-subprocess-alias": ("import subprocess as shared", "shared.run([program])"),
    "dynamic-import-alias": ("import importlib as shared", "shared.import_module(name)"),
    "name-import": ("from subprocess import run as shared", "shared([program])"),
    "name-import-same-name": ("from os import system", "system(command)"),
    "asyncio-name-import": (
        "from asyncio.subprocess import create_subprocess_exec as shared",
        "shared(program)",
    ),
    "plain-import": ("import subprocess", "subprocess.run([program])"),
    "plain-dotted-import": (
        "import asyncio.subprocess",
        "asyncio.subprocess.create_subprocess_shell(command)",
    ),
    "literal-git-through-an-ambiguous-name": (
        "import subprocess as shared",
        'shared.run(["git", "status"], check=True)',
    ),
    "literal-git-through-an-ambiguous-function": (
        "from subprocess import check_output as shared",
        'shared(["git", "status"])',
    ),
}
OTHER = {
    "module-alias": "import pathlib as {name}",
    "name-import": "from pathlib import Path as {name}",
    "relative-import": "from . import helper as {name}",
    "relative-name-import": "from .helper import value as {name}",
}


@pytest.mark.parametrize("order", ("launcher-first", "launcher-last"))
@pytest.mark.parametrize("other", OTHER)
@pytest.mark.parametrize("case", SAME_NAME)
def test_a_name_imported_twice_is_judged_against_every_target(tmp_path, case, other, order):
    binding, call = SAME_NAME[case]
    name = binding.split()[-1].partition(".")[0]
    harmless = OTHER[other].format(name=name)
    pair = (binding, call, harmless, name)
    if order == "launcher-last":
        pair = (harmless, name, binding, call)
    source = TWO_FUNCTIONS.format(first=pair[0], call=pair[1], second=pair[2], use=pair[3])
    package = {"pkg/__init__.py": "", "pkg/helper.py": "value = 1\n", "pkg/entry.py": source}
    tracked = write_sources(tmp_path, package)
    place = "8 .second." if order == "launcher-last" else "4 .first."
    with pytest.raises(ValueError, match=f"Unreviewed dynamic call in pkg/entry.py:{place}"):
        import_closure(tmp_path, ("pkg.entry",), tracked, {})


def test_plain_import_is_not_hidden_by_an_alias_of_the_same_name(tmp_path):
    hidden = "import subprocess\n\ndef other():\n    import pathlib as subprocess\n\n"
    assert flagged(tmp_path, hidden + "subprocess.run([program])\n")
    assert flagged(tmp_path, hidden + 'subprocess.run(["git", "status"])\n')
    assert flagged(tmp_path, "import os.path\nimport pathlib as os\nos.system(command)\n")


@pytest.mark.parametrize(
    "source",
    (
        'import subprocess\nsubprocess.run(["git", "status"], check=True)\n',
        'import subprocess as child\nchild.check_output(("git", "status"), cwd=folder)\n',
        'from subprocess import run as child\nchild(["git", *arguments], text=True)\n',
        # Two imports of the same launcher module, or of two subprocess launchers, stay exempt.
        "import subprocess as child\n\ndef other():\n    import subprocess as child\n\n"
        'child.run(["git", "status"])\n',
        "from subprocess import run as child\n\ndef other():\n"
        '    from subprocess import check_call as child\n\nchild(["git", "status"])\n',
        # A harmless name bound twice needs nothing.
        "import pathlib as shared\n\ndef other():\n    import json as shared\n\nshared.Path('.')\n",
        "from . import helper as shared\nshared.run(['program'])\n",
    ),
)
def test_single_and_unambiguous_imports_keep_their_result(tmp_path, source):
    package = {"pkg/__init__.py": "", "pkg/helper.py": "", "pkg/entry.py": source}
    tracked = write_sources(tmp_path, package)
    assert "pkg/entry.py" in import_closure(tmp_path, ("pkg.entry",), tracked, {})


def test_bindings_outside_import_statements_remain_a_stated_limit(tmp_path):
    """Not found by design. The scan follows import statements, not Python scopes or objects."""
    for source in (
        "import subprocess\nroutine = subprocess.run\nroutine([program])\n",
        "import subprocess\ngetattr(subprocess, 'run')([program])\n",
        "from subprocess import *\nrun([program])\n",
        "loop.subprocess_exec(factory, program)\n",
        "loop.subprocess_shell(factory, command)\n",
        "loader.exec_module(module)\n",
        "import os\nos.fork()\nos.forkpty()\n",
    ):
        assert not flagged(tmp_path, source)


BUILTINS = ("exec", "eval", "__import__")
SHADOWS = {
    "relative-name": "from .helper import {name}",
    "relative-alias": "from . import helper as {name}",
    "absolute-name": "from pkg.helper import {name}",
    "absolute-alias": "import pathlib as {name}",
    "module-level": None,
}


@pytest.mark.parametrize("order", ("call-first", "import-first"))
@pytest.mark.parametrize("shadow", SHADOWS)
@pytest.mark.parametrize("name", BUILTINS)
def test_bare_builtin_execution_is_never_hidden_by_an_import_of_its_name(
    tmp_path, name, shadow, order
):
    binding = (SHADOWS[shadow] or "from .helper import {name}").format(name=name)
    call = f"def first(source):\n    return {name}(source)\n"
    other = f"def second():\n    {binding}\n    return {name}\n"
    if shadow == "module-level":
        other = binding + "\n"
    source = call + "\n\n" + other if order == "call-first" else other + "\n\n" + call
    helper = "exec = eval = __import__ = len\n"
    package = {"pkg/__init__.py": "", "pkg/helper.py": helper, "pkg/entry.py": source}
    tracked = write_sources(tmp_path, package)
    with pytest.raises(ValueError, match=r"Unreviewed dynamic call in pkg/entry.py:\d+ \(first\)"):
        import_closure(tmp_path, ("pkg.entry",), tracked, {})


def test_attribute_calls_keep_the_module_rule_and_other_names_stay_unmarked(tmp_path):
    assert flagged(tmp_path, "import builtins\nbuiltins.exec(source)\n")
    assert flagged(tmp_path, "import builtins as base\nbase.__import__(name)\n")
    assert not flagged(tmp_path, "import pathlib as loader\nloader.exec(source)\n")
    assert not flagged(tmp_path, "from pathlib import Path as compile\ncompile(source)\n")
    # Stated limit: a name bound by assignment is not followed.
    assert not flagged(tmp_path, "run = exec\nrun(source)\n")
