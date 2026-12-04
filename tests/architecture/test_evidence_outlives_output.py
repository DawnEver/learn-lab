"""Tracked provenance must not depend on a machine's transient output."""

from __future__ import annotations

from pathlib import Path

from dev_lab.dev.famtests.evidencerefs import (
    assert_no_tracked_value_cites_output_evidence,
    assert_the_evidence_scan_still_convicts,
)

_ROOT = Path(__file__).resolve().parents[2]
_FLOOR = 148  # Measured tracked Python, TOML, JSON and YAML files at adoption.
_HEADROOM = 12


def test_tracked_evidence_has_a_durable_home() -> None:
    assert_no_tracked_value_cites_output_evidence(root=_ROOT, floor=_FLOOR, headroom=_HEADROOM)


def test_scan_refuses_reading_transient_evidence_but_allows_writing_output(tmp_path: Path) -> None:
    assert_the_evidence_scan_still_convicts(tmp_path)
