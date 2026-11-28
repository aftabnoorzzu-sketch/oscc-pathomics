"""Auditable survival analysis: C-index, KM, Cox, calibration and nomogram data."""

import argparse
import json
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.exceptions import ConvergenceError
from lifelines.statistics import logrank_test
from lifelines.utils import concordance_index
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

TIME = "time_days"
EVENT = "event"


def cindex(df, risk):
    return float(concordance_index(df[TIME], -np.asarray(risk), df[EVENT]))


def cindex_ci(df, risk, n=1000, seed=42):
    risk = np.asarray(risk)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n):
        idx = rng.integers(0, len(df), len(df))
        try:
            values.append(cindex(df.iloc[idx], risk[idx]))
        except ZeroDivisionError:
            pass
    return {
        "c_index": cindex(df, risk),
        "ci_low": float(np.quantile(values, 0.025)) if values else None,
        "ci_high": float(np.quantile(values, 0.975)) if values else None,
        "valid_bootstraps": len(values),
    }


def prepare_covariates(dev, test):
    # Complete cases for clinical analyses only, same subset for each model comparison.
    fields = ["age", "stage", "grade", "risk", TIME, EVENT]
    dev = dev.dropna(subset=fields).copy()
    test = test.dropna(subset=fields).copy()
    if dev.empty or test.empty:
        raise ValueError("No complete clinical cases")
    dev["age"] = pd.to_numeric(dev.age, errors="raise")
    test["age"] = pd.to_numeric(test.age, errors="raise")
    # Explicit reference categories determined from development only.
    cov = ["age"]
    metadata = {"categorical": {}, "continuous": {}}
    for c in ("stage", "grade"):
        cats = sorted(dev[c].astype(str).unique())
        if not set(test[c].astype(str)).issubset(cats):
            raise ValueError(f"Unseen test {c} level")
        metadata["categorical"][c] = cats
        for cat in cats[1:]:
            name = f"{c}={cat}"
            cov.append(name)
            for d in (dev, test):
                d[name] = (d[c].astype(str) == cat).astype(int)
    for c in ("age", "risk"):
        mean = float(dev[c].mean())
        std = float(dev[c].std(ddof=0))
        if std <= 1e-12:
            raise ValueError(f"No development variance in {c}")
        # Keep risk in native units for interpretable HR; standardize age.
        if c == "age":
            for d in (dev, test):
                d[c] = (d[c] - mean) / std
        metadata["continuous"][c] = {
            "mean": mean,
            "std": std,
            "standardized": c == "age",
        }
    return dev, test, cov, metadata


def fit_cox(df, covs, penalizer=0.01):
    model = CoxPHFitter(penalizer=penalizer)
    model.fit(df[[TIME, EVENT, *covs]], duration_col=TIME, event_col=EVENT)
    return model


def km_at(df, t):
    if df.empty or df[TIME].max() < t:
        return np.nan
    return float(KaplanMeierFitter().fit(df[TIME], df[EVENT]).predict(t))


def calibration_rows(df, prob, t, bounds):
    prob = np.asarray(prob, dtype=float)
    group = np.clip(np.searchsorted(bounds, prob, side="right") - 1, 0, len(bounds) - 2)
    rows = []
    for i in range(len(bounds) - 1):
        idx = group == i
        part = df.iloc[np.flatnonzero(idx)]
        rows.append(
            {
                "group": i,
                "n": len(part),
                "at_risk": int((part[TIME] >= t).sum()),
                "predicted": float(prob[idx].mean()) if idx.any() else np.nan,
                "observed": km_at(part, t),
            }
        )
    return pd.DataFrame(rows)


def predict_survival(model, df, cov, t):
    return model.predict_survival_function(df[cov], times=[t]).to_numpy()[0]


def calibration(model, dev, test, cov, out, n=1000, groups=3, seed=42, penalizer=0.01):
    """Bootstrap optimism correction of grouped calibration residuals.
    Refits the combined Cox model (not the upstream neural network).
    Unsupported horizons/groups are left missing, not extrapolated."""
    rng = np.random.default_rng(seed)
    rows = []
    for years in (3, 5):
        t = 365.25 * years
        if t > dev[TIME].max():
            continue
        pdv = predict_survival(model, dev, cov, t)
        pt = predict_survival(model, test, cov, t)
        bounds = np.unique(
            np.r_[0, np.quantile(pdv, np.linspace(0, 1, groups + 1)[1:-1]), 1.000001]
        )
        d = calibration_rows(dev, pdv, t, bounds)
        te = calibration_rows(test, pt, t, bounds)
        optimism = []
        for _ in range(n):
            boot = dev.iloc[rng.integers(0, len(dev), len(dev))].reset_index(drop=True)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    m = fit_cox(boot, cov, penalizer)
                b = calibration_rows(boot, predict_survival(m, boot, cov, t), t, bounds)
                o = calibration_rows(dev, predict_survival(m, dev, cov, t), t, bounds)
                optimism.append(
                    (b.observed - b.predicted - o.observed + o.predicted).to_numpy()
                )
            except (
                ValueError,
                ArithmeticError,
                RuntimeError,
                np.linalg.LinAlgError,
                ConvergenceError,
            ):
                continue
        for i, r in d.iterrows():
            vals = np.asarray(optimism)[:, i] if optimism else np.array([])
            vals = vals[np.isfinite(vals)]
            corrected = (
                r.observed - float(vals.mean())
                if len(vals) and np.isfinite(r.observed)
                else np.nan
            )
            rows.append(
                {
                    **r.to_dict(),
                    "years": years,
                    "cohort": "development",
                    "bootstrap_corrected": corrected,
                    "valid_bootstraps": len(vals),
                }
            )
        for _, r in te.iterrows():
            rows.append(
                {
                    **r.to_dict(),
                    "years": years,
                    "cohort": "test",
                    "bootstrap_corrected": np.nan,
                    "valid_bootstraps": 0,
                }
            )
    table = pd.DataFrame(rows)
    table.to_csv(out / "calibration.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.7), sharex=True, sharey=True)
    for ax, cohort in zip(axes, ("development", "test")):
        ax.plot([0, 1], [0, 1], "--", color="gray", label="Ideal")
        for years in (3, 5):
            if table.empty:
                continue
            g = table[(table.years == years) & (table.cohort == cohort)]
            col = "bootstrap_corrected" if cohort == "development" else "observed"
            g = g.dropna(subset=["predicted", col])
            if len(g):
                ax.plot(g.predicted, g[col], "o-", label=f"{years}-year")
        ax.set(
            xlim=(0, 1),
            ylim=(0, 1),
            xlabel="Predicted survival",
            ylabel="Observed survival",
            title=f"{cohort.title()} calibration",
        )
        ax.legend()
    fig.tight_layout()
    fig.savefig(out / "calibration.png", dpi=300)
    plt.close(fig)


def nomogram(model, dev, cov, meta, out):
    """Points conversion and survival mapping from fitted Cox coefficients."""
    # Scale the largest development-range linear contribution to 100 points.
    beta = model.params_
    ranges = {c: (float(dev[c].min()), float(dev[c].max())) for c in cov}
    minima = {c: min(beta[c] * v for v in ranges[c]) for c in cov}
    spans = {c: abs(beta[c]) * (ranges[c][1] - ranges[c][0]) for c in cov}
    unit = max(spans.values()) / 100
    if unit <= 0:
        raise ValueError("Cannot construct points with zero coefficients")
    rows = []
    for c in cov:
        for value in (
            np.unique(np.linspace(*ranges[c], 5)) if c in ("age", "risk") else [0, 1]
        ):
            label = (
                value * meta["continuous"]["age"]["std"]
                + meta["continuous"]["age"]["mean"]
                if c == "age"
                else value
            )
            rows.append(
                {
                    "variable": c,
                    "model_value": value,
                    "display_value": label,
                    "points": float((beta[c] * value - minima[c]) / unit),
                }
            )
    pd.DataFrame(rows).to_csv(out / "nomogram_points.csv", index=False)
    # lifelines baseline hazard is centered at the training covariate mean.
    center = float(sum(beta[c] * dev[c].mean() for c in cov))
    totals = np.linspace(0, sum(spans.values()) / unit, 101)
    result = {"total_points": totals}
    for y in (3, 5):
        if 365.25 * y > dev[TIME].max():
            continue
        s0 = float(
            np.interp(
                365.25 * y,
                model.baseline_survival_.index,
                model.baseline_survival_.iloc[:, 0],
            )
        )
        result[f"survival_{y}y"] = s0 ** np.exp(
            totals * unit + sum(minima.values()) - center
        )
    pd.DataFrame(result).to_csv(out / "nomogram_survival.csv", index=False)
    fig, axes = plt.subplots(
        len(cov) + 1, 1, figsize=(10, max(5, 1.15 * (len(cov) + 1)))
    )
    pts = pd.DataFrame(rows)
    for ax, c in zip(axes, cov):
        g = pts[pts.variable == c]
        ax.plot(g.points, np.zeros(len(g)), "o-")
        for r in g.itertuples():
            ax.annotate(
                f"{r.display_value:.2g}",
                (r.points, 0),
                xytext=(0, 6),
                textcoords="offset points",
                ha="center",
            )
        ax.set_xlim(-5, 105)
        ax.set_yticks([])
        ax.set_ylabel(c, rotation=0, labelpad=50)
    ax = axes[-1]
    for y in (3, 5):
        key = f"survival_{y}y"
        if key in result:
            ax.plot(totals, result[key], label=f"{y}-year")
    ax.set(xlabel="Total points", ylabel="Survival")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "nomogram.png", dpi=300)
    plt.close(fig)


def km_plot(df, threshold, out, name):
    groups = df.risk >= threshold
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for flag, label in [(False, "Low risk"), (True, "High risk")]:
        d = df[groups == flag]
        if not d.empty:
            KaplanMeierFitter().fit(
                d[TIME] / 30.4375, d[EVENT], label=f"{label} (n={len(d)})"
            ).plot_survival_function(ax=ax)
    ax.set(
        xlabel="Months", ylabel="Overall survival", ylim=(0, 1.03), title=name.title()
    )
    fig.tight_layout()
    fig.savefig(out / f"km_{name}.png", dpi=300)
    plt.close(fig)
    if groups.nunique() != 2:
        return {"status": "one risk group"}
    hi = df[groups]
    lo = df[~groups]
    lr = logrank_test(
        hi[TIME], lo[TIME], event_observed_A=hi[EVENT], event_observed_B=lo[EVENT]
    )
    report = {
        "logrank_p": float(lr.p_value),
        "high_n": len(hi),
        "low_n": len(lo),
        "high_deaths": int(hi[EVENT].sum()),
        "low_deaths": int(lo[EVENT].sum()),
    }
    try:
        fit = fit_cox(df.assign(high=groups.astype(int)), ["high"], 0)
        row = fit.summary.loc["high"]
        report.update(
            hr=float(row["exp(coef)"]),
            ci_low=float(row["exp(coef) lower 95%"]),
            ci_high=float(row["exp(coef) upper 95%"]),
        )
    except Exception as exc:
        report["hr_error"] = str(exc)
    pd.DataFrame(
        [
            {
                "months": m,
                "low_at_risk": int((lo[TIME] >= m * 30.4375).sum()),
                "high_at_risk": int((hi[TIME] >= m * 30.4375).sum()),
            }
            for m in (0, 12, 24, 36, 48, 60)
        ]
    ).to_csv(out / f"at_risk_{name}.csv", index=False)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--patients", required=True)
    p.add_argument("--risk", required=True)
    p.add_argument("--threshold", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--groups", type=int, default=3)
    p.add_argument("--penalizer", type=float, default=0.01)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cases = pd.read_csv(a.patients)
    risks = pd.read_csv(a.risk)
    if risks.patient_id.duplicated().any() or set(cases.patient_id) != set(
        risks.patient_id
    ):
        raise ValueError("Risk table must contain one row per eligible patient")
    df = cases.merge(
        risks[["patient_id", "risk"]], on="patient_id", validate="one_to_one"
    )
    threshold = json.loads(Path(a.threshold).read_text())["value"]
    dev = df[df.split == "development"].copy()
    test = df[df.split == "test"].copy()
    if not np.isclose(threshold, dev.risk.median()):
        raise ValueError("Threshold differs from development median")
    results = {
        "threshold": threshold,
        "pathomics_all_test": cindex_ci(test, test.risk, a.bootstrap, a.seed),
        "development_km": km_plot(dev, threshold, out, "development"),
        "test_km": km_plot(test, threshold, out, "test"),
    }
    d, t, cov, meta = prepare_covariates(dev, test)
    results["clinical_complete_cases"] = {
        "development_n": len(d),
        "development_events": int(d[EVENT].sum()),
        "test_n": len(t),
        "test_events": int(t[EVENT].sum()),
    }
    for name, fields in [
        ("clinical", cov),
        ("pathomics", ["risk"]),
        ("combined", cov + ["risk"]),
    ]:
        model = fit_cox(d, fields, a.penalizer)
        model.summary.to_csv(out / f"cox_{name}.csv")
        results[name] = cindex_ci(
            t, model.predict_log_partial_hazard(t[fields]), a.bootstrap, a.seed
        )
        if name == "combined":
            calibration(
                model, d, t, fields, out, a.bootstrap, a.groups, a.seed, a.penalizer
            )
            nomogram(model, d, fields, meta, out)
    (out / "covariate_encoding.json").write_text(json.dumps(meta, indent=2))

    def finite(obj):
        if isinstance(obj, dict):
            return {k: finite(v) for k, v in obj.items()}
        if isinstance(obj, (float, np.floating)) and not np.isfinite(obj):
            return None
        return obj

    results = finite(results)
    (out / "metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
