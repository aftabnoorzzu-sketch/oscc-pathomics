"""Compare locked test C-indices for the three independently trained variants."""

import argparse
import pandas as pd
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from oscc.survival import cindex_ci


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("full", "tumor-only", "density", "out"):
        p.add_argument("--" + k, required=True)
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    reference = None
    for name, path in [
        ("Full", a.full),
        ("Tumor-only", a.tumor_only),
        ("Density", a.density),
    ]:
        d = pd.read_csv(path)
        t = d[d.split == "test"].sort_values("patient_id")
        ids = t[["patient_id", "time_days", "event"]].reset_index(drop=True)
        if reference is None:
            reference = ids
        elif not ids.equals(reference):
            raise ValueError("Comparisons require identical held-out patients")
        rows.append({"model": name, **cindex_ci(t, t.risk, a.bootstrap, a.seed)})
    d = pd.DataFrame(rows)
    d.to_csv(out / "comparison.csv", index=False)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(d.model, d.c_index, color=["#22577a", "#80a4b8", "#57988f"])
    for i, r in d.iterrows():
        if pd.notna(r.ci_low):
            ax.vlines(i, r.ci_low, r.ci_high, color="black")
    ax.set(
        ylim=(0, 1.02), ylabel="Concordance index", title="Internal test (descriptive)"
    )
    fig.tight_layout()
    fig.savefig(out / "comparison.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
