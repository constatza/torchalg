"""The audit parses its TOML at the boundary and emits one complete JSON record per cell."""

from __future__ import annotations

import json
from functools import partial
from pathlib import Path

import pytest
import scipy.linalg
from benchmarks.studies.baseline_audit.run import (
    Arm,
    AuditConfig,
    ConfigError,
    PlaneStrainDiscs,
    build_members,
    load_config,
    main,
    measure_torch,
    parse_config,
    pyamg_builder,
    torch_asa,
)

pytest.importorskip("pyamg")

SAME_SPAN_RAD = 1e-8
"""Largest principal angle between candidate spans that differ only by rounding."""
ASA_CANDIDATES = 4
TRIAL_SWEEPS = (1, 2)

ARM_FIELDS = {
    "kind", "family", "size_kdofs", "arm", "num_candidates", "trial_sweeps", "member", "n", "nnz", "status",
    "levels", "n_levels", "coarsening_stop", "operator_complexity", "grid_complexity", "iterations", "setup_ms",
    "solve_ms", "ms_per_iteration", "true_relres", "peak_rss_mb", "error", "exit_code", "exception",
}  # fmt: skip


def test_audit_emits_one_record_per_cell(toy_config_path: Path, toy_output_path: Path) -> None:
    assert main([str(toy_config_path)]) == 0

    records = [
        json.loads(line) for line in toy_output_path.read_text(encoding="utf-8").splitlines()
    ]
    arms = [r for r in records if r["kind"] == "arm"]

    assert [(r["family"], r["arm"]) for r in arms] == [
        ("rotated_anisotropy", "sa"),
        ("rotated_anisotropy", "asa"),
        ("rotated_anisotropy", "pyamg_sa"),
        ("plane_strain_discs", "sa_rbm"),
    ]
    for record in arms:
        assert set(record) == ARM_FIELDS
        assert record["status"] == "converged"
        assert record["true_relres"] < 1e-7
        assert record["levels"][0] == record["n"]
    assert {r["stage"] for r in records if r["kind"] == "profile"} >= {
        "setup_total",
        "unattributed",
    }
    assert records[-1] == {"kind": "footer", "failed_cells": 0, "exit_code": 0}


def test_rigid_body_arm_needs_a_family_with_rigid_body_modes(toy_config_path: Path) -> None:
    raw = toy_config_path.read_text(encoding="utf-8").replace(
        'arms = ["sa", "asa", "pyamg_sa"]', 'arms = ["sa_rbm"]'
    )
    toy_config_path.write_text(raw, encoding="utf-8")

    with pytest.raises(ConfigError):
        load_config(toy_config_path)


def test_unknown_family_kind_is_rejected() -> None:
    raw = {
        "run": {}, "asa": {}, "pyamg": {},
        "families": [{"kind": "mystery", "theta": 0.1}],
    }  # fmt: skip

    with pytest.raises(ConfigError):
        parse_config(raw, Path("."))


@pytest.mark.usefixtures("sorted_pyamg_aggregation")
@pytest.mark.parametrize("trial_sweeps", TRIAL_SWEEPS)
def test_adaptive_arms_develop_the_same_candidates(
    three_level_config: AuditConfig, trial_sweeps: int
) -> None:
    """Equal settings and one random stream: both adaptive setups span the same candidates."""
    config = three_level_config
    family = next(f for f in config.families if isinstance(f, PlaneStrainDiscs))
    member = build_members(family, config.run.sizes_kdofs[0], config.run.member_seeds)[0]

    ours = torch_asa(config, ASA_CANDIDATES, trial_sweeps).setup(member.matrix)
    reference = pyamg_builder(Arm.PYAMG_ASA, family, member, config, ASA_CANDIDATES, trial_sweeps)()

    angles = scipy.linalg.subspace_angles(ours.result.candidates.numpy(), reference.levels[0].B)
    assert angles.max() < SAME_SPAN_RAD
    assert [level.A.shape[0] for level in reference.levels] == [
        int(matrix.shape[0]) for matrix in ours.result.matrices
    ]
    assert reference.levels[0].presmoother.keywords["iterations"] == config.run.n_pre
    assert reference.levels[0].postsmoother.keywords["iterations"] == config.run.n_post


def test_two_trial_sweeps_develop_other_candidates_at_no_more_iterations(
    three_level_config: AuditConfig,
) -> None:
    """V(2,2) trial cycles leave another error than V(1,1), so the candidates differ."""
    config = three_level_config
    family = next(f for f in config.families if isinstance(f, PlaneStrainDiscs))
    member = build_members(family, config.run.sizes_kdofs[0], config.run.member_seeds)[0]

    spans = [
        torch_asa(config, ASA_CANDIDATES, sweeps).setup(member.matrix).result.candidates.numpy()
        for sweeps in TRIAL_SWEEPS
    ]
    one_sweep, two_sweeps = (
        measure_torch(partial(torch_asa, config, ASA_CANDIDATES, sweeps), member, config)
        for sweeps in TRIAL_SWEEPS
    )

    assert scipy.linalg.subspace_angles(*spans).max() > SAME_SPAN_RAD
    assert two_sweeps.converged
    assert two_sweeps.iterations <= one_sweep.iterations
