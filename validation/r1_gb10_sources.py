"""Find the repository source closure of the GB10 R1 workflow."""

from __future__ import annotations

import ast
import importlib.util
import re
import sys
from hashlib import sha256
from pathlib import Path

PYTHON_ROOTS = (
    "validation/r1_gb10.py",
    "microbench/r1_gb10_capture.py",
    "microbench/build.py",
)
CUDA_ROOT = "microbench/src/vgpu_bench.cu"
BUILD_CONFIG = {"pyproject.toml"}
EXTERNAL = {"jsonschema", "torch", "triton", "numpy", "virtualgpu._core"}
EXTERNAL_HEADERS = {
    "algorithm",
    "chrono",
    "cmath",
    "cstdint",
    "cstdio",
    "cstdlib",
    "cstring",
    "ctime",
    "cuda_runtime.h",
    "fstream",
    "functional",
    "limits",
    "map",
    "memory",
    "numeric",
    "random",
    "string",
    "type_traits",
    "vector",
}
PATH_EDITS = {
    "microbench/long_capture.py": {"sys.path.insert(0, str(Path(__file__).resolve().parent))"},
    "microbench/collect_profile.py": {"sys.path.insert(0, str(REPO_ROOT / 'python'))"},
    # These Triton worker paths are outside the R1 workflow. Keep their
    # source bound and reject any new dynamic operation during closure discovery.
    "python/virtualgpu/frontend/compiler.py": {"sys.path.append(p)"},
}
NO_R1_IMPORTS = {
    (
        "python/virtualgpu/frontend/compiler.py",
        "_can_import_kernel",
        "importlib.import_module(mod_name)",
    ),
    ("python/virtualgpu/frontend/compiler.py", "_aot_worker", "importlib.import_module(mod_name)"),
}
TRITON_WORKERS = "python/virtualgpu/frontend/compiler.py"
TRITON_WORKERS_SHA256 = "aedb1b1bd4eb98edcc39c3a20ef0687f0af1baca0b5ae537e7c30c82ddb3d76e"


def _module_files(root, name):
    dotted = Path(*name.split("."))
    for base in (root, root / "python", root / "microbench"):
        module = base / dotted
        choices = (module / "__init__.py", module.with_suffix(".py"))
        files = {path for path in choices if path.is_file()}
        if files:
            files.update(
                path
                for parent in module.parents
                if parent != base and parent.is_relative_to(base)
                if (path := parent / "__init__.py").is_file()
            )
            return {path.relative_to(root).as_posix() for path in files}
    return set()


def _package(path):
    parts = Path(path).parts[:-1]
    return ".".join(parts[1:] if parts and parts[0] == "python" else parts)


def _syntax(root, path):
    raw = (root / path).read_bytes()
    tree = ast.parse(raw, filename=path)
    parents = {child: parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}
    if path == TRITON_WORKERS and sha256(raw).hexdigest() != TRITON_WORKERS_SHA256:
        raise ValueError(f"{path}: the reviewed non-R1 dynamic import mapping changed")
    scopes = {
        node: function.name
        for function in ast.walk(tree)
        if isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef))
        for node in ast.walk(function)
        if isinstance(node, ast.Call)
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in {"importlib", "sys", "builtins"} and alias.asname:
                    raise ValueError(f"{path}: unmapped import alias")
                yield alias.name, True
        elif isinstance(node, ast.ImportFrom):
            name = node.module or ""
            if node.level:
                name = importlib.util.resolve_name("." * node.level + name, _package(path))
            if name.startswith("importlib") and path != "validation/r1_gb10_sources.py":
                raise ValueError(f"{path}: unmapped importlib import")
            if name == "sys" and any(alias.name == "path" for alias in node.names):
                raise ValueError(f"{path}: unmapped sys.path import")
            if name:
                yield name, True
            for alias in node.names:
                if alias.name == "*":
                    raise ValueError(f"{path}: wildcard import has no source mapping")
                yield f"{name}.{alias.name}", False
        elif isinstance(node, ast.Name) and node.id in {"__import__", "exec", "eval"}:
            raise ValueError(f"{path}: unmapped dynamic execution")
        elif isinstance(node, ast.Call):
            name = ast.unparse(node.func)
            if name.startswith("sys.path.") and ast.unparse(node) not in PATH_EDITS.get(path, ()):
                raise ValueError(f"{path}: unmapped sys.path operation")
            if name.startswith("importlib.") and path != "validation/r1_gb10_sources.py":
                key = (path, scopes.get(node), ast.unparse(node))
                if key in NO_R1_IMPORTS:
                    continue
                if name == "importlib.import_module" and len(node.args) == 1 and not node.keywords:
                    arg = node.args[0]
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                        yield arg.value, True
                        continue
                raise ValueError(f"{path}: unmapped dynamic import")
        elif isinstance(node, ast.Attribute) and ast.unparse(node) == "sys.path":
            parent = parents[node]
            operation = parents.get(parent) if isinstance(parent, ast.Attribute) else parent
            allowed = set(PATH_EDITS.get(path, ()))
            if path == TRITON_WORKERS:
                allowed.update({"p not in sys.path", "tuple(sys.path)"})
            if not isinstance(node.ctx, ast.Load) or ast.unparse(operation) not in allowed:
                raise ValueError(f"{path}: unmapped sys.path reference")
        elif isinstance(node, ast.Attribute) and node.attr in {"__import__", "eval", "exec"}:
            raise ValueError(f"{path}: unmapped dynamic execution")


def python_sources(root):
    pending = list(PYTHON_ROOTS)
    found = set()
    while pending:
        path = pending.pop()
        if path in found:
            continue
        found.add(path)
        pending.extend(_module_files(root, _package(path)) - found if _package(path) else ())
        for module, required in _syntax(root, path):
            local = _module_files(root, module)
            pending.extend(local - found)
            if (
                required
                and not local
                and not (
                    module.split(".")[0] in sys.stdlib_module_names
                    or any(module == item or module.startswith(item + ".") for item in EXTERNAL)
                    or (root / Path(*module.split("."))).is_dir()
                )
            ):
                raise ValueError(f"{path}: unresolved module {module}")
    return found


def cuda_sources(root):
    pending = [CUDA_ROOT]
    found = set()
    while pending:
        path = pending.pop()
        if path in found:
            continue
        found.add(path)
        for line in (root / path).read_text().splitlines():
            match = re.match(r"^\s*#\s*include\s+(.*)$", line)
            if match is None:
                continue
            token = match[1]
            quoted = re.match(r'^"([^"]+)"', token)
            angle = re.match(r"^<([^>]+)>", token)
            if quoted is not None:
                target = (root / path).parent / quoted[1]
                pending.append(target.resolve(strict=True).relative_to(root).as_posix())
            elif angle is None:
                raise ValueError(f"{path}: unmapped include {token}")
            else:
                for base in ((root / path).parent, root / "microbench" / "src"):
                    target = base / angle[1]
                    if target.is_file():
                        pending.append(target.resolve().relative_to(root).as_posix())
                        break
                else:
                    if angle[1] not in EXTERNAL_HEADERS:
                        raise ValueError(f"{path}: unmapped external include {angle[1]}")
    return found


def source_paths(root):
    return python_sources(root) | cuda_sources(root) | BUILD_CONFIG
