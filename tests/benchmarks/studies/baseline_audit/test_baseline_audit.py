"""The audit parses its TOML at the boundary and emits one complete JSON record per cell."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from benchmarks.studies.baseline_audit.run import ConfigError, load_config, main, parse_config

pytest.importorskip("pyamg")

ARM_FIELDS = {
    "kind", "family", "size_kdofs", "arm", "num_candidates", "member", "n", "nnz", "status",
    "levels", "n_levels", "operator_complexity", "grid_complexity", "iterations", "setup_ms",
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
