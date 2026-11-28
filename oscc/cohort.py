"""Create a documented case-level split from an explicitly curated ledger."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

CASE_COLS = ["patient_id", "oral_cavity", "time_days", "event", "age", "stage", "grade"]
SLIDE_COLS = ["patient_id", "slide_id", "path", "diagnostic", "usable"]


def require(df, columns):
    missing = set(columns) - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")


def flags(series):
    mapped = (
        series.astype(str)
        .str.strip()
        .str.lower()
        .map(
            {
                "1": True,
                "0": False,
                "true": True,
                "false": False,
                "yes": True,
                "no": False,
                "1.0": True,
                "0.0": False,
            }
        )
    )
    if mapped.isna().any():
        raise ValueError(f"Unresolved flags in {series.name}; curate before proceeding")
    return mapped


def construct(cases, slides, seed=42, fixed=None):
    require(cases, CASE_COLS)
    require(slides, SLIDE_COLS)
    cases, slides = cases.copy(), slides.copy()
    for frame, fields in [
        (cases, ["patient_id"]),
        (slides, ["patient_id", "slide_id"]),
    ]:
        for field in fields:
            if frame[field].isna().any():
                raise ValueError(f"Missing {field}")
            frame[field] = frame[field].astype(str)
            if (
                not frame[field].str.fullmatch(r"[A-Za-z0-9_.-]+").all()
                or frame[field].isin([".", ".."]).any()
            ):
                raise ValueError(f"Unsafe {field}")
    if cases.patient_id.duplicated().any() or slides.slide_id.duplicated().any():
        raise ValueError(
            "Duplicate patient in case table or duplicate slide identifier"
        )
    counts = {"all_cases": len(cases)}
    cases = cases[flags(cases.oral_cavity)].copy()
    counts["oral_cases"] = len(cases)
    cases["time_days"] = pd.to_numeric(cases.time_days, errors="coerce")
    cases["event"] = pd.to_numeric(cases.event, errors="coerce")
    eligible = (
        cases.time_days.gt(0) & np.isfinite(cases.time_days) & cases.event.isin([0, 1])
    )
    counts["missing_or_invalid_survival"] = int((~eligible).sum())
    cases = cases[eligible].copy()
    cases["event"] = cases.event.astype(int)
    slides = slides[slides.patient_id.isin(cases.patient_id)].copy()
    slides = slides[flags(slides.diagnostic) & flags(slides.usable)].copy()
    if slides.path.isna().any() or slides.path.duplicated().any():
        raise ValueError("Missing or duplicate usable slide path")
    counts["no_usable_dx"] = int((~cases.patient_id.isin(slides.patient_id)).sum())
    cases = (
        cases[cases.patient_id.isin(slides.patient_id)].sort_values("patient_id").copy()
    )
    if fixed is not None:
        require(fixed, ["patient_id", "split"])
        if fixed.patient_id.duplicated().any() or set(fixed.patient_id) != set(
            cases.patient_id
        ):
            raise ValueError("Provided split must cover eligible patients exactly once")
        if set(fixed.split) != {"development", "test"}:
            raise ValueError("Split labels must be development/test")
        cases = cases.merge(
            fixed[["patient_id", "split"]], on="patient_id", validate="one_to_one"
        )
    else:
        # Round to nearest integer: 227 -> 45 test. Split is not the historical split.
        dev, test = train_test_split(
            cases.patient_id,
            test_size=round(len(cases) * 0.2),
            random_state=seed,
            stratify=cases.event,
        )
        cases["split"] = np.where(cases.patient_id.isin(test), "test", "development")
    counts["eligible"] = len(cases)
    counts["deaths"] = int(cases.event.sum())
    for split, group in cases.groupby("split"):
        if group.event.nunique() < 2:
            raise ValueError(f"{split} needs events and censored patients")
        counts[split] = {"patients": len(group), "deaths": int(group.event.sum())}
    slides = slides[slides.patient_id.isin(cases.patient_id)].merge(
        cases[["patient_id", "split"]], on="patient_id", validate="many_to_one"
    )
    return cases, slides, counts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases", required=True)
    p.add_argument("--slides", required=True)
    p.add_argument("--fixed-split")
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--check-paper-counts", action="store_true")
    a = p.parse_args()
    cases, slides, counts = construct(
        pd.read_csv(a.cases),
        pd.read_csv(a.slides),
        a.seed,
        pd.read_csv(a.fixed_split) if a.fixed_split else None,
    )
    if a.check_paper_counts:
        expected = {
            "all_cases": 528,
            "oral_cases": 251,
            "missing_or_invalid_survival": 2,
            "no_usable_dx": 22,
            "eligible": 227,
            "deaths": 101,
            "development": {"patients": 182, "deaths": 81},
            "test": {"patients": 45, "deaths": 20},
        }
        if counts != expected:
            raise ValueError(f"Counts differ from manuscript: {counts}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cases.to_csv(out / "patients.csv", index=False)
    slides.to_csv(out / "slides.csv", index=False)
    (out / "cohort_counts.json").write_text(json.dumps(counts, indent=2))
    cases[["patient_id", "split"]].to_csv(out / "split.csv", index=False)
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
