"""Measure exact linear response rank on the public ALARM cavity panels."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np


_BIF_GIT_BLOB = "9de2e610c615acbc389d50744317669ce5ce95b4"
_PROBE = Path(__file__).with_name("revision_cavity_probe.mjs")


def _git_blob_sha1(data: bytes) -> str:
    header = f"blob {len(data)}\0".encode("ascii")
    return hashlib.sha1(header + data).hexdigest()


def _normalized_cpt_basis(child_states: int, parent_configs: int) -> np.ndarray:
    """Basis for tables whose child probabilities sum to one per parent."""
    cells = child_states * parent_configs
    columns = []
    for parent in range(parent_configs):
        for state in range(child_states - 1):
            vector = np.zeros(cells, dtype=np.float64)
            vector[state * parent_configs + parent] = 1.0
            vector[(child_states - 1) * parent_configs + parent] = -1.0
            columns.append(vector)
    common = np.zeros(cells, dtype=np.float64)
    common[(child_states - 1) * parent_configs:] = 1.0
    columns.append(common)
    return np.column_stack(columns)


def _audit_panel(panel: dict) -> dict:
    audit = panel["editResponseAudit"]
    child_states = audit["childStates"]
    parent_configs = audit["parentConfigs"]
    target_states = audit["targetStates"]
    factor_cells = panel["factorCells"]
    contexts = panel["contexts"]
    readouts = contexts * target_states
    cavity = np.asarray(audit["cavity"], dtype=np.float64).reshape(factor_cells, readouts)

    basis = _normalized_cpt_basis(child_states, parent_configs)
    orthonormal_basis, _ = np.linalg.qr(basis, mode="reduced")
    response = orthonormal_basis.T @ cavity
    left, singular_values, right = np.linalg.svd(response, full_matrices=False)
    tolerance = max(response.shape) * np.finfo(np.float64).eps * singular_values[0]
    rank = int(np.count_nonzero(singular_values > tolerance))
    response_hat = (left[:, :rank] * singular_values[:rank]) @ right[:rank]
    response_max_error = float(np.max(np.abs(response - response_hat)))
    response_relative_frobenius_error = float(
        np.linalg.norm(response - response_hat) / np.linalg.norm(response)
    )

    max_edit_error = 0.0
    max_conditional_tv = 0.0
    for weights in audit["factorVariants"]:
        weights = np.asarray(weights, dtype=np.float64)
        coefficients = orthonormal_basis.T @ weights
        exact = (weights @ cavity).reshape(contexts, target_states)
        reconstructed = (coefficients @ response_hat).reshape(contexts, target_states)
        max_edit_error = max(max_edit_error, float(np.max(np.abs(exact - reconstructed))))
        for exact_row, reconstructed_row in zip(exact, reconstructed, strict=True):
            exact_mass = float(exact_row.sum())
            reconstructed_mass = float(reconstructed_row.sum())
            if exact_mass <= 0 or reconstructed_mass <= 0:
                raise ValueError("rank reconstruction lost positive conditional mass")
            exact_distribution = exact_row / exact_mass
            reconstructed_distribution = reconstructed_row / reconstructed_mass
            tv = 0.5 * float(np.abs(exact_distribution - reconstructed_distribution).sum())
            max_conditional_tv = max(max_conditional_tv, tv)

    response_cells = int(np.prod(response.shape))
    factorized_cells = rank * sum(response.shape)
    next_singular = float(singular_values[rank]) if rank < len(singular_values) else 0.0
    return {
        "name": panel["name"],
        "factor_cells": factor_cells,
        "cavity_shape": [factor_cells, readouts],
        "cavity_rank_float64_default_tolerance": int(np.linalg.matrix_rank(cavity)),
        "normalized_cpt_edit_span": int(basis.shape[1]),
        "response_shape": list(response.shape),
        "response_rank_float64_default_tolerance": rank,
        "rank_tolerance": float(tolerance),
        "last_kept_singular_ratio": float(singular_values[rank - 1] / singular_values[0]),
        "first_discarded_singular_ratio": next_singular / float(singular_values[0]),
        "response_cells": response_cells,
        "rank_factor_cells": factorized_cells,
        "rank_factor_ratio": factorized_cells / response_cells,
        "response_matrix_max_abs_reconstruction_error": response_max_error,
        "response_matrix_relative_frobenius_error": response_relative_frobenius_error,
        "max_unnormalized_error_on_four_reported_edits": max_edit_error,
        "max_conditional_tv_on_four_reported_edits": max_conditional_tv,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bif", type=Path, help="Gold_Alarm.bif with the pinned Git blob SHA")
    parser.add_argument("--node", default="node", help="Node.js executable")
    parser.add_argument("--output", type=Path, help="write JSON to this path instead of stdout")
    args = parser.parse_args()

    bif_bytes = args.bif.read_bytes()
    blob_sha = _git_blob_sha1(bif_bytes)
    if blob_sha != _BIF_GIT_BLOB:
        raise SystemExit(f"unexpected Gold_Alarm.bif blob: {blob_sha}")
    run = subprocess.run(
        [args.node, str(_PROBE), "--include-cavities", str(args.bif)],
        check=True, capture_output=True, text=True,
    )
    raw = json.loads(run.stdout)
    panels = [_audit_panel(panel) for panel in raw["panels"]]
    result = {
        "input_git_blob_sha1": blob_sha,
        "method": (
            "For each panel, restrict the unnormalized cavity response to the linear span of all "
            "child CPT tables normalized per parent; use float64 SVD with NumPy's default matrix-rank tolerance."
        ),
        "num_panels": len(panels),
        "total_dense_cavity_cells": sum(p["cavity_shape"][0] * p["cavity_shape"][1] for p in panels),
        "total_normalized_response_cells": sum(p["response_cells"] for p in panels),
        "total_rank_factor_cells": sum(p["rank_factor_cells"] for p in panels),
        "panels": panels,
        "scope_limit": (
            "Supplied ALARM factor/target/context scopes and four supplied CPT variants only; "
            "scalar counts omit bases, metadata, runtime, and source semantics."
        ),
    }
    encoded = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.write_text(encoded, encoding="utf-8")
    else:
        print(encoded, end="")


if __name__ == "__main__":
    main()
