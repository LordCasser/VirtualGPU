"""Find the tracked Python import closure without importing project modules."""

import ast
from dataclasses import dataclass
from importlib.util import resolve_name
from pathlib import PurePosixPath

from validation.holdout import sha256


@dataclass(frozen=True)
class DynamicSite:
    path: str
    source_sha256: str
    owner: tuple[str, ...]
    position: tuple[int, int]
    expression: str


_COMPILER_PATH = "python/virtualgpu/frontend/compiler.py"
_COMPILER_SHA256 = "aedb1b1bd4eb98edcc39c3a20ef0687f0af1baca0b5ae537e7c30c82ddb3d76e"
_WORKLOAD_MODULES = ("validation.runner", "validation.attention")


def _compiler_site(owner, line, col, expression):
    call = ast.parse(expression, mode="eval").body
    return DynamicSite(
        _COMPILER_PATH,
        _COMPILER_SHA256,
        (owner,),
        (line, col),
        ast.dump(call, include_attributes=False),
    )


_APPROVALS_PATH = "validation/v03_approvals.py"
_APPROVALS_SHA256 = "a0d4f47e527bb888747aae1c6bd708d041016fe21dcbd49f3581d0f3728f45dd"
_STRICT_GIT = (
    '["/usr/bin/git", "--no-pager", "-C", self._checkout, "-c", "core.commitGraph=false", '
)


def _strict_git_site(owner, line, col, arguments, stdin):
    """One exact launch of the pinned Git program by the strict history reader."""
    call = ast.parse(
        f"subprocess.Popen({_STRICT_GIT}{arguments}], env=self._environment, "
        f"stdin=subprocess.{stdin}, stdout=subprocess.PIPE, stderr=subprocess.PIPE, "
        "start_new_session=True)",
        mode="eval",
    ).body
    return DynamicSite(
        _APPROVALS_PATH,
        _APPROVALS_SHA256,
        ("_StrictGit", owner),
        (line, col),
        ast.dump(call, include_attributes=False),
    )


# These pins describe reachable code, including batch functions excluded
# from v0.3 execution. They do not restrict the general compiler at runtime.
APPROVED_SITES = {
    DynamicSite(
        "validation/v03_ptxas.py",
        "97781b56d0caa02fb5e9d1ae1431632754a5bfa9e2bc76a68d9725e65d6ef5bd",
        ("PtxasPin", "probe_version"),
        (45, 20),
        ast.dump(
            ast.parse(
                'subprocess.run([os.fspath(self.path), "--version"], '
                "stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)",
                mode="eval",
            ).body,
            include_attributes=False,
        ),
    ): (),
    _compiler_site(
        "_can_import_kernel", 604, 14, "importlib.import_module(mod_name)"
    ): _WORKLOAD_MODULES,
    _compiler_site("_aot_worker", 645, 14, "importlib.import_module(mod_name)"): _WORKLOAD_MODULES,
    _compiler_site(
        "get_ptxas_version",
        244,
        10,
        'subprocess.check_output([ptxas_path, "--version"], text=True, stderr=subprocess.STDOUT)',
    ): (),
    _compiler_site(
        "run_ptxas_verbose",
        359,
        15,
        'subprocess.run([ptxas_path, *flags, ptx_file, "-o", cubin_file], '
        "capture_output=True, text=True, check=False)",
    ): (),
    _strict_git_site("_run", 855, 26, "*arguments", "DEVNULL"): (),
    _strict_git_site("object", 946, 34, '"cat-file", "--batch"', "PIPE"): (),
}


def module_index(paths):
    modules = {}
    for path in paths:
        if not path.endswith(".py"):
            continue
        name = path.removeprefix("python/")
        name = name.removesuffix("/__init__.py") if name.endswith("/__init__.py") else name[:-3]
        name = name.replace("/", ".")
        if name in modules:
            raise ValueError(f"Ambiguous tracked module: {name}")
        modules[name] = path
    return modules


def _imported_modules(node, package):
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    if isinstance(node, ast.ImportFrom):
        base = node.module or ""
        if node.level:
            base = resolve_name("." * node.level + base, package)
        return [base, *(f"{base}.{alias.name}" for alias in node.names)]
    return []


def _bindings(tree):
    """Every target that an import anywhere in the file can give to each bound name.

    Scopes are not analyzed. Two functions that import different modules under one
    name give that name both targets, and a call through it is judged against both.
    A relative import keeps its dots: it names a project module, never a launcher,
    and still counts as another possible target.
    """
    targets = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                # Without an alias, "import a.b" binds the name a to the module a.
                bound = alias.asname or alias.name.partition(".")[0]
                targets.setdefault(bound, set()).add(alias.name if alias.asname else bound)
        if isinstance(node, ast.ImportFrom):
            module = "." * node.level + (node.module or "")
            for alias in node.names:
                targets.setdefault(alias.asname or alias.name, set()).add(f"{module}.{alias.name}")
    return targets


_DYNAMIC = frozenset(
    {
        "exec",
        "eval",
        "__import__",
        "builtins.exec",
        "builtins.eval",
        "builtins.__import__",
        "importlib.import_module",
        "importlib.__import__",
        "importlib.util.spec_from_file_location",
        "runpy.run_module",
        "runpy.run_path",
    }
)


class _Calls(ast.NodeVisitor):
    def __init__(self, path, source, tree):
        self.path = path
        self.digest = sha256(source)
        self.owners = []
        self.sites = []
        self.aliases = _bindings(tree)

    def visit_FunctionDef(self, node):
        self.owners.append(node.name)
        self.generic_visit(node)
        self.owners.pop()

    visit_AsyncFunctionDef = visit_FunctionDef
    visit_ClassDef = visit_FunctionDef

    def visit_Call(self, node):
        head, dot, tail = ast.unparse(node.func).partition(".")
        # Judge the call against every module or function that its first name may be.
        targets = {origin + dot + tail for origin in self.aliases.get(head, {head})}
        if not dot and head in _DYNAMIC:
            # A bare exec, eval or __import__ may always be the builtin, whatever
            # else the file imports under that name.
            targets.add(head)
        marked = targets & (_DYNAMIC | _SUBPROCESS_LAUNCHERS | _OTHER_LAUNCHERS)
        # Exempt only when every possible target is a subprocess launcher.
        exempt = targets <= _SUBPROCESS_LAUNCHERS and _literal_git(node)
        if marked and not exempt:
            self.sites.append(
                DynamicSite(
                    self.path,
                    self.digest,
                    tuple(self.owners),
                    (node.lineno, node.col_offset),
                    ast.dump(node, include_attributes=False),
                )
            )
        self.generic_visit(node)


_SUBPROCESS_LAUNCHERS = frozenset(
    {
        "subprocess.Popen",
        "subprocess.run",
        "subprocess.check_call",
        "subprocess.check_output",
        "subprocess.call",
    }
)
# These start a program too. None of them can use the literal git exemption.
_OTHER_LAUNCHERS = frozenset(
    {
        "os.system",
        "os.popen",
        "os.posix_spawn",
        "os.posix_spawnp",
        *(f"os.exec{suffix}" for suffix in ("l", "le", "lp", "lpe", "v", "ve", "vp", "vpe")),
        *(f"os.spawn{suffix}" for suffix in ("l", "le", "lp", "lpe", "v", "ve", "vp", "vpe")),
        "subprocess.getoutput",
        "subprocess.getstatusoutput",
        "asyncio.create_subprocess_exec",
        "asyncio.create_subprocess_shell",
        "asyncio.subprocess.create_subprocess_exec",
        "asyncio.subprocess.create_subprocess_shell",
        "pty.spawn",
        *(f"posix.{name}" for name in ("execv", "execve", "posix_spawn", "posix_spawnp", "system")),
        "_posixsubprocess.fork_exec",
    }
)
_PLAIN_GIT_KEYWORDS = frozenset({"cwd", "capture_output", "text", "check"})


def _literal_git(node):
    """Whether a subprocess call is a plain git command that needs no registration.

    Exactly one positional argument, a nonempty list or tuple literal whose first item
    is the constant "git", and only the keywords cwd, capture_output, text and check.
    Every other form is registered by exact position. This is an allowlist: a further
    positional argument, an expanded argument or any other keyword can replace the
    program, its environment or its shell.

    Limits. Only static, recognizable calls are inspected, by the names that import
    statements bind. This is not Python scope analysis. A call reached through
    getattr, an assigned name, a wildcard import, sys.modules or a wrapper is not
    guaranteed to be found. Methods of objects are not inspected, because an
    attribute name does not show the type of its object: an event loop's
    subprocess_exec and subprocess_shell and an import loader that runs code are
    examples. fork and forkpty start no new program file and are not listed.
    Multiprocessing and native loading are outside this scan. An exempt call only
    shows that the top-level program name is the literal git. Git arguments can still
    start other programs, for example through an alias. A passing scan is not a claim
    that no other launch exists.
    """
    return (
        len(node.args) == 1
        and isinstance(node.args[0], (ast.List, ast.Tuple))
        and bool(node.args[0].elts)
        and isinstance(node.args[0].elts[0], ast.Constant)
        and node.args[0].elts[0].value == "git"
        and all(keyword.arg in _PLAIN_GIT_KEYWORDS for keyword in node.keywords)
    )


def import_closure(root, root_modules, tracked, approved_sites):
    """Return source paths and reject dynamic sites outside reviewed source pins."""
    modules = module_index(tracked)
    pending = list(root_modules)
    visited = set()
    while pending:
        module = pending.pop()
        path = modules[module]
        if path in visited:
            continue
        visited.add(path)
        source = (root / PurePosixPath(path)).read_bytes()
        tree = ast.parse(source, filename=path)
        package = module if path.endswith("/__init__.py") else module.rpartition(".")[0]
        imports = {module}
        for node in ast.walk(tree):
            imports.update(_imported_modules(node, package))
        calls = _Calls(path, source, tree)
        calls.visit(tree)
        for site in calls.sites:
            if site not in approved_sites:
                raise ValueError(
                    f"Unreviewed dynamic call in {path}:{site.position[0]} ({'.'.join(site.owner)})"
                )
            imports.update(approved_sites[site])
        for name in imports:
            parts = name.split(".")
            for end in range(1, len(parts) + 1):
                parent = ".".join(parts[:end])
                if parent in modules and modules[parent] not in visited:
                    pending.append(parent)
    return visited
