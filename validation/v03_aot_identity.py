"""Compare AOT identities using the registered v0.2 artifact diagnostic."""

from validation.score import check_artifact


def compare_artifacts(reference, recompiled):
    """Report the existing comparison facts for two identity-bearing AOT IR objects."""
    metadata = recompiled["metadata"]
    launch = recompiled["launch"]
    resource = recompiled["resources"]
    actual = {
        **metadata["toolchain"],
        "grid": launch["grid"],
        "registers_per_thread": resource["registers_per_thread"],
        "shared_bytes": resource["static_smem_bytes"] + launch["dynamic_smem_bytes"],
        "disable_ptxas_opt": False,
        "ptx_options": metadata["config"].get("ptx_options") or None,
    }
    return check_artifact(actual, reference)
