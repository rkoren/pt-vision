"""Published-cutoff flags: one verdict per comparison, judged with the measurement
error, never for a time the filming checks reject, and readable from runs saved before."""

from __future__ import annotations

import pytest

from ptvision.clinical.metrics.base import Metric, NormComparison
from ptvision.clinical.norms import NormRow, NormTable, compare, compare_cutoff, judge, load_norms
from ptvision.quality.checks import QualityCheck, QualityReport, timing_trusted
from ptvision.trials.models import Subject


def _time(value: float | None, error: float = 0.07) -> Metric:
    return Metric(
        name="sts_total_time",
        label="5xSTS",
        value=value,
        units="s",
        error=error,
        error_kind="resolution",
        tier=1,
        method_version="0.1.0",
    )


def _cutoffs(norm_id: str, bands: list[tuple[int, int, float]], label: str) -> NormTable:
    """A made-up cutoff table: these tests check the mechanism, not any published value."""
    return NormTable(
        norm_id=norm_id,
        metric="sts_total_time",
        population="test",
        direction="higher_is_worse",
        citation=f"Test {norm_id} 2000.",
        note="",
        rows=tuple(NormRow(lo, hi, "all", "cutoff", v, "s", None) for lo, hi, v in bands),
        label=label,
    )


@pytest.fixture
def tables() -> dict[str, NormTable]:
    t = dict(load_norms())
    t["old"] = _cutoffs("old", [(65, 120, 15.0)], "fall-risk cutoff")
    t["young"] = _cutoffs("young", [(20, 59, 9.0), (60, 120, 99.0)], "upper reference limit")
    return t


def test_judge_counts_only_beyond_the_error() -> None:
    assert judge(15.2, 15.0, 0.07, "higher_is_worse") == "worse"
    assert judge(15.05, 15.0, 0.07, "higher_is_worse") == "within_error"
    assert judge(14.95, 15.0, 0.07, "higher_is_worse") == "within_error"
    assert judge(14.0, 15.0, 0.07, "higher_is_worse") == "not_worse"
    assert judge(4.0, 5.0, None, "lower_is_worse") == "worse"
    assert judge(5.0, 5.0, None, "lower_is_worse") == "within_error"


def test_cutoff_verdicts(tables: dict[str, NormTable]) -> None:
    old = Subject(age_years=72)
    slow = compare_cutoff(_time(16.0), ["old"], old, tables)
    assert slow is not None and slow.flagged and slow.verdict == "worse"
    assert slow.statistic == "cutoff" and slow.reference_value == 15.0
    assert slow.label == "fall-risk cutoff" and (slow.age_lo, slow.age_hi) == (65, 120)
    assert "slower than the fall-risk cutoff of 15 s" in slow.statement
    near = compare_cutoff(_time(15.03), ["old"], old, tables)
    assert near is not None and near.verdict == "within_error" and not near.flagged
    fast = compare_cutoff(_time(11.0), ["old"], old, tables)
    assert fast is not None and fast.verdict == "not_worse" and not fast.flagged


def test_cutoff_not_compared_and_why(tables: dict[str, NormTable]) -> None:
    no_age = compare_cutoff(_time(16.0), ["old"], Subject(), tables)
    assert no_age is not None and no_age.verdict == "not_compared" and not no_age.applicable
    assert "age not entered" in no_age.statement
    young = compare_cutoff(_time(16.0), ["old"], Subject(age_years=30), tables)
    assert young is not None and young.verdict == "not_compared"
    assert "No cutoff for age 30" in young.statement and "65–120" in young.statement
    untrusted = compare_cutoff(_time(16.0), ["old"], Subject(age_years=72), tables, trusted=False)
    assert untrusted is not None and untrusted.verdict == "not_compared"
    assert "filming checks" in untrusted.statement
    missing = compare_cutoff(_time(None), ["old"], Subject(age_years=72), tables)
    assert missing is not None and missing.verdict == "not_compared"
    assert compare_cutoff(_time(16.0), [], Subject(age_years=72), tables) is None


def test_first_table_covering_the_age_wins(tables: dict[str, NormTable]) -> None:
    order = ["young", "old"]
    y = compare_cutoff(_time(10.0), order, Subject(age_years=30), tables)
    assert y is not None and y.norm_id == "young" and y.verdict == "worse"
    o = compare_cutoff(_time(16.0), ["old", "young"], Subject(age_years=72), tables)
    assert o is not None and o.norm_id == "old" and o.flagged


def test_mean_comparison_respects_the_timing_gate() -> None:
    c = compare(_time(13.1), "sts_5x_bohannon2006", Subject(age_years=72), trusted=False)
    assert c.verdict == "not_compared" and not c.applicable
    assert c.reference_value is None and "filming checks" in c.statement


def test_timing_gate_follows_the_timing_checks() -> None:
    def q(name: str, status: str) -> QualityReport:
        return QualityReport(
            status=status,  # type: ignore[arg-type]
            checks=[QualityCheck(name=name, status=status, value=None, threshold=None, message="")],  # type: ignore[arg-type]
        )

    assert timing_trusted(None)
    assert not timing_trusted(q("test_truncated", "fail"))
    assert not timing_trusted(q("repetition_count", "fail"))
    assert timing_trusted(q("camera_view", "fail"))  # angles, not timing


def test_runs_saved_before_verdicts_still_load() -> None:
    old = {
        "metric": "sts_total_time",
        "norm_id": "sts_5x_bohannon2006",
        "population": "p",
        "statistic": "mean",
        "reference_value": 12.6,
        "units": "s",
        "direction": "higher_is_worse",
        "statement": "s",
        "citation": "c",
        "applicable": True,
    }
    n = NormComparison.model_validate(old)
    assert n.verdict is None and n.age_used is None and not n.flagged
