"""Fixtures for the POD-SA arm gate: an in-memory config document."""

from __future__ import annotations

import pytest


@pytest.fixture
def gate_document() -> dict[str, object]:
    """A parsed gate config with one POD-SA arm per snapshot source."""
    return {
        "run": {
            "output": "data/gate.jsonl",
            "threads": 1,
            "rtol": 1e-8,
            "maxiter": 50,
            "setup_repeats": 1,
            "solve_repeats": 1,
            "rhs_seed": 1,
            "coarsest_max_rows": 20,
            "max_levels": 4,
            "sizes_kdofs": [1],
            "construction_seeds": [0, 1],
            "held_out_seeds": [100],
            "fit_seed": 0,
            "n_pre": 2,
            "n_post": 2,
        },
        "family": {
            "kind": "rotated_anisotropy",
            "theta": 0.08,
            "eps": 1e-3,
            "angle_deg": [20.0, 40.0],
        },
        "pod_cg": {"rank": 4, "steps": 3, "snapshots_per_member": 6},
        "asa": {
            "omega": 4 / 3,
            "candidate_iters": 5,
            "num_candidates": [2],
            "trial_sweeps": [1],
            "seed": 0,
        },
        "pod_sa": [
            {
                "name": "damped",
                "hierarchy": "frozen",
                "source": "damped_subspace",
                "width": 6,
                "sweeps": 4,
                "qr_every": 2,
                "ritz_per_member": 2,
                "eta": 0.3,
            },
            {
                "name": "plain",
                "hierarchy": "per_matrix",
                "source": "plain_cg_errors",
                "steps": 3,
                "snapshots_per_member": 6,
                "ritz_per_member": 2,
                "eta": 0.3,
            },
            {
                "name": "pcg",
                "hierarchy": "per_matrix",
                "source": "preconditioned_cg_errors",
                "steps": 3,
                "snapshots_per_member": 6,
                "ritz_per_member": 2,
                "eta": 0.3,
            },
        ],
    }
