"""Reference lookup to determine normal vs flagged"""

from __future__ import annotations

import csv
import tomllib
from dataclasses import dataclass
from importlib import resources
from typing import Literal

from ptvision.clinical.metrics.base import Metric, NormComparison, Verdict
from ptvision.trials.models import Subject


@dataclass(frozen=True)
class NormRow:
    age_lo: int
    age_hi: int
    sex: str
    statistic: str
    value: float
    units: str
    n: int | None


@dataclass(frozen=True)
class NormTable:
    norm_id: str
    metric: str
    population: str
    direction: str
    citation: str
    note: str
    rows: tuple[NormRow, ...]
    label: str = ""

    def coverage(self, statistic: str = "mean") -> tuple[int, int] | None:
        rows = [r for r in self.rows if r.statistic == statistic]
        if not rows:
            return None
        return min(r.age_lo for r in rows), max(r.age_hi for r in rows)

    def lookup(self, age: int, sex: str | None, statistic: str = "mean") -> NormRow | None:
        sex = sex or "all"
        candidates = [
            r for r in self.rows if r.age_lo <= age <= r.age_hi and r.statistic == statistic
        ]
        exact = [r for r in candidates if r.sex == sex]
        if exact:
            return exact[0]
        general = [r for r in candidates if r.sex == "all"]
        return general[0] if general else None


def load_norms() -> dict[str, NormTable]:
    pkg = resources.files("ptvision.clinical.norm_tables")
    index = tomllib.loads(pkg.joinpath("index.toml").read_text(encoding="utf-8"))
    tables: dict[str, NormTable] = {}
    for norm_id, meta in index["norms"].items():
        text = pkg.joinpath(meta["file"]).read_text(encoding="utf-8")
        rows = []
        for r in csv.DictReader(text.splitlines()):
            rows.append(
                NormRow(
                    age_lo=int(r["age_lo"]),
                    age_hi=int(r["age_hi"]),
                    sex=r["sex"] or "all",
                    statistic=r["statistic"],
                    value=float(r["value"]),
                    units=r["units"],
                    n=int(r["n"]) if r.get("n") else None,
                )
            )
        tables[norm_id] = NormTable(
            norm_id=norm_id,
            metric=meta["metric"],
            population=meta["population"],
            direction=meta["direction"],
            citation=meta["citation"],
            note=meta.get("note", ""),
            rows=tuple(rows),
            label=meta.get("label", ""),
        )
    return tables


def judge(
    value: float,
    reference: float,
    error: float | None,
    direction: Literal["higher_is_worse", "lower_is_worse"],
) -> Verdict:
    """Worse only when beyond the reference by more than the measurement error"""
    margin = abs(error) if error is not None else 0.0
    beyond = value - reference if direction == "higher_is_worse" else reference - value
    if beyond > margin:
        return "worse"
    if beyond >= -margin:
        return "within_error"
    return "not_worse"


def _direction(table: NormTable) -> Literal["higher_is_worse", "lower_is_worse"]:
    return "lower_is_worse" if table.direction == "lower_is_worse" else "higher_is_worse"


def _relation(verdict: Verdict, metric: Metric) -> str:
    timed = metric.units == "s"
    if verdict == "worse":
        return "slower than" if timed else "beyond"
    if verdict == "within_error":
        return "within measurement error of"
    return "faster than" if timed else "within"


def _ages(row: NormRow) -> str:
    sex = "" if row.sex == "all" else f", {row.sex}"
    return f"ages {row.age_lo}–{row.age_hi}{sex}"


def compare(
    metric: Metric,
    norm_id: str,
    subject: Subject,
    tables: dict[str, NormTable] | None = None,
    *,
    trusted: bool = True,
) -> NormComparison:
    """The measurement against the reference mean for the subject's age band"""
    tables = tables or load_norms()
    table = tables[norm_id]

    def nc(statement: str, *, row: NormRow | None, verdict: Verdict) -> NormComparison:
        return NormComparison(
            metric=metric.name,
            norm_id=norm_id,
            population=table.population,
            statistic="mean",
            reference_value=row.value if row else None,
            units=metric.units,
            direction=_direction(table),
            statement=statement,
            citation=table.citation,
            applicable=verdict != "not_compared",
            verdict=verdict,
            label=table.label or "reference mean",
            age_used=subject.age_years,
            sex_used=subject.sex,
            age_lo=row.age_lo if row else None,
            age_hi=row.age_hi if row else None,
        )

    if metric.value is None:
        return nc("Metric not available; no comparison made.", row=None, verdict="not_compared")
    if not trusted:
        return nc(
            "Not compared: the filming checks reject this timing.", row=None, verdict="not_compared"
        )
    if subject.age_years is None:
        return nc("No reference band: subject age not recorded.", row=None, verdict="not_compared")
    row = table.lookup(subject.age_years, subject.sex)
    if row is None:
        lo, hi = table.coverage() or (0, 0)
        return nc(
            f"No reference band for age {subject.age_years} in this table (covers {lo}–{hi} y).",
            row=None,
            verdict="not_compared",
        )
    verdict = judge(float(metric.value), row.value, metric.error, _direction(table))
    err = ""
    if metric.error is not None:
        err = f" (measurement resolution ±{metric.error:.2f} {metric.units})"
    statement = (
        f"{metric.formatted()} is {_relation(verdict, metric)} the reference mean of "
        f"{row.value:g} {row.units} for {_ages(row)}{err}. {table.note}"
    ).strip()
    return nc(statement, row=row, verdict=verdict)


def compare_cutoff(
    metric: Metric,
    cutoff_ids: list[str],
    subject: Subject,
    tables: dict[str, NormTable] | None = None,
    *,
    trusted: bool = True,
) -> NormComparison | None:
    """The measurement against a cutoff for the subject's age"""
    if not cutoff_ids:
        return None
    tables = tables or load_norms()
    found: tuple[NormTable, NormRow] | None = None
    if subject.age_years is not None:
        for cid in cutoff_ids:
            row = tables[cid].lookup(subject.age_years, subject.sex, statistic="cutoff")
            if row is not None:
                found = (tables[cid], row)
                break
    table, row = found if found else (tables[cutoff_ids[0]], None)
    label = table.label or "reference cutoff"

    def nc(statement: str, verdict: Verdict) -> NormComparison:
        return NormComparison(
            metric=metric.name,
            norm_id=table.norm_id,
            population=table.population,
            statistic="cutoff",
            reference_value=row.value if row else None,
            units=metric.units,
            direction=_direction(table),
            statement=statement,
            citation=table.citation,
            applicable=verdict != "not_compared",
            verdict=verdict,
            label=label,
            age_used=subject.age_years,
            sex_used=subject.sex,
            age_lo=row.age_lo if row else None,
            age_hi=row.age_hi if row else None,
        )

    if metric.value is None:
        return nc("Metric not available; not compared with a cutoff.", "not_compared")
    if not trusted:
        return nc(
            "Not compared with a cutoff: the filming checks reject this timing.", "not_compared"
        )
    if subject.age_years is None:
        return nc("Not compared with a cutoff: age not entered.", "not_compared")
    if row is None:
        spans = [c for c in (tables[cid].coverage("cutoff") for cid in cutoff_ids) if c]
        covered = ", ".join(f"{lo}–{hi}" for lo, hi in spans)
        return nc(
            f"No cutoff for age {subject.age_years} (cutoffs cover ages {covered}).",
            "not_compared",
        )
    verdict = judge(float(metric.value), row.value, metric.error, _direction(table))
    unit = f" {row.units}" if row.units else ""
    statement = (
        f"{metric.formatted()} is {_relation(verdict, metric)} the {label} of "
        f"{row.value:g}{unit} for {_ages(row)}. {table.note}"
    ).strip()
    return nc(statement, verdict)
