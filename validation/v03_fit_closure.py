"""Derive the tagged fitting source closure without importing producer code."""

from hashlib import sha256
from pathlib import Path

from validation.v03_approvals import APPROVALS, CODE_ROOTS, FIT_EXPECTATION, read_checkout_file
from validation.v03_artifacts import read_canonical
from validation.v03_dependencies import APPROVED_SITES, import_closure


def tagged_fit_sources(checkout, history, revision):
    """Derive the producer closure without reading any stage authorization."""
    root = Path(checkout)
    candidates = set()
    for path in ("validation", "python/virtualgpu", "microbench"):
        for member in (root / path).rglob("*.py"):
            relative = member.relative_to(root).as_posix()
            entry = history.entry(revision, relative)
            if entry is not None:
                candidates.add(relative)
    roots = [path.removesuffix(".py").replace("/", ".") for path in CODE_ROOTS["fit_code_sha256"]]
    closure = import_closure(root, roots, candidates, APPROVED_SITES)
    fit = {path: sha256(history.blob(revision, path)).hexdigest() for path in sorted(closure)}
    if any(
        sha256(read_checkout_file(checkout, path)).hexdigest() != digest
        for path, digest in fit.items()
    ):
        raise ValueError("A producer source in the running checkout differs from the tag")
    wheel_sources = {
        path: sha256(history.blob(revision, path)).hexdigest()
        for path in candidates
        if path.startswith("python/virtualgpu/")
    }
    return {"fit": fit, "tagged_sources": fit | wheel_sources}


def tagged_fit_bindings(checkout, history, _tag_object, revision):
    """History callback for consumers of a published fit."""
    fit = tagged_fit_sources(checkout, history, revision)["fit"]
    matrix = read_canonical(history.blob(history.pin, APPROVALS["matrix"][0]))
    comparison = {
        path: sha256(history.blob(revision, path)).hexdigest()
        for path in matrix["comparison_code_sha256"]
    }
    raw = history.blob(revision, FIT_EXPECTATION)
    return {
        "fit": fit,
        "comparison": comparison,
        "environment_expectation": {"path": FIT_EXPECTATION, "sha256": sha256(raw).hexdigest()},
        "python": read_canonical(raw)["python"],
    }
