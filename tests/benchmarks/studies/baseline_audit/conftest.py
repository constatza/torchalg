"""Fixtures for ``benchmarks.studies.baseline_audit.run``: a toy config written under ``tmp_path``."""

from __future__ import annotations

import dataclasses
import tomllib
from pathlib import Path

import pytest
from benchmarks.studies.baseline_audit.run import AuditConfig, parse_config

OUTPUT_NAME = "audit.jsonl"
THREE_LEVEL_MAX_ROWS = 80
"""Coarsest rows at which the toy members get two aggregation levels with four candidates."""
TOY_CONFIG = f"""
[run]
output = "{OUTPUT_NAME}"
threads = 1
rtol = 1e-8
maxiter = 500
setup_repeats = 1
solve_repeats = 1
rhs_seed = 424242
coarsest_max_rows = 200
sizes_kdofs = [1]
member_seeds = [100]
n_pre = 2
n_post = 2

[asa]
theta = 0.08
omega = 1.3333333333333333
candidate_iters = 5
num_candidates = [2]
trial_sweeps = [1]

[pyamg]
sa_smoother = "jacobi"
asa_smoother = "gauss_seidel"
jacobi_omega = 0.6666666666666666

[[families]]
kind = "rotated_anisotropy"
theta = 0.08
eps = 1e-3
angle_deg = [20.0, 40.0]
arms = ["sa", "asa", "pyamg_sa"]

[[families]]
kind = "plane_strain_discs"
theta = 0.08
discs = 3
modulus_log10 = [2.0, 3.0]
poisson_ratio = 0.3
layout_seed = 7
radius_frac = 0.05
arms = ["sa_rbm"]

[profile]
enabled = true
family = "rotated_anisotropy"
size_kdofs = 1
num_candidates = 2
trial_sweeps = 1
member_seed = 100
repeats = 1
"""


@pytest.fixture
def toy_config_path(tmp_path: Path) -> Path:
    path = tmp_path / "audit.toml"
    path.write_text(TOY_CONFIG, encoding="utf-8")
    return path


@pytest.fixture
def toy_output_path(tmp_path: Path) -> Path:
    return tmp_path / OUTPUT_NAME


@pytest.fixture
def three_level_config() -> AuditConfig:
    """The toy config with a coarsest size small enough for three-level hierarchies."""
    config = parse_config(tomllib.loads(TOY_CONFIG), Path("."))
    return dataclasses.replace(
        config, run=dataclasses.replace(config.run, coarsest_max_rows=THREE_LEVEL_MAX_ROWS)
    )
