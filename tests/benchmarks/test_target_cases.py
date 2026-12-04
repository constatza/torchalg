"""The target-n CSR cases pin the sizes the scaling studies run at."""

from __future__ import annotations

from benchmarks.cases import target_csr_cases

TARGET_IDS = ("lap2d-n50176", "lap2d-n99856", "box3d-n64000", "box3d-n85184")


def test_target_case_ids() -> None:
    assert tuple(case.id for case in target_csr_cases()) == TARGET_IDS
