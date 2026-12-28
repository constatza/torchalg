"""Tests for the POD-SA arm gate: its config boundary."""

from __future__ import annotations

from pathlib import Path

import pytest
from benchmarks.studies.baseline_audit.run import ConfigError
from benchmarks.studies.pod_vs_sa.arm_gate import Hierarchy, parse_config

from torchalg.preconditioners.implementations.pod import (
    DampedSubspace,
    PlainCGErrors,
    PreconditionedCGErrors,
)


def test_each_pod_sa_table_becomes_its_typed_source(gate_document: dict[str, object]) -> None:
    config = parse_config(gate_document, Path("study"))
    assert [arm.source for arm in config.pod_sa] == [
        DampedSubspace(width=6, sweeps=4, qr_every=2),
        PlainCGErrors(steps=3, snapshots_per_member=6),
        PreconditionedCGErrors(steps=3, snapshots_per_member=6),
    ]
    assert [arm.hierarchy for arm in config.pod_sa] == [
        Hierarchy.FROZEN,
        Hierarchy.PER_MATRIX,
        Hierarchy.PER_MATRIX,
    ]
    assert config.run.output == Path("study/data/gate.jsonl")


@pytest.mark.parametrize(("key", "value"), [("source", "jacobi_probes"), ("hierarchy", "reused")])
def test_an_unknown_source_or_hierarchy_is_refused(
    gate_document: dict[str, object], key: str, value: str
) -> None:
    arms = gate_document["pod_sa"]
    assert isinstance(arms, list)
    arms[0][key] = value
    with pytest.raises(ConfigError):
        parse_config(gate_document, Path("study"))
