"""Exploratory development-only spatial signature analysis."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
import networkx as nx
from lifelines import CoxPHFitter
from oscc.graph import PAIR_INDEX


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--patients", required=True)
    p.add_argument("--tiles", required=True)
    p.add_argument("--graphs", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--sample-nodes", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    cases = pd.read_csv(a.patients)
    tiles = pd.read_csv(a.tiles)
    rows = []
    for (pid, sid), g in tiles[tiles.split == "development"].groupby(
        ["patient_id", "slide_id"]
    ):
        with np.load(Path(a.graphs) / f"{sid}.npz") as d:
            area = d["tissue_area_um2"]
            dens = d["density"]
            col = d["colocal"]
            coords = d["node"][:, 6:]
            n = len(coords)
            edge = d["edge_index"]
            cat = d["category"]
        total = area.sum()
        row = {"patient_id": pid, "area": total}
        row["macrophage_tumor_interaction"] = float(
            (col[:, PAIR_INDEX[(0, 2)]] * area).sum() / total
        )
        row["lymphocyte_tumor_interaction"] = float(
            (col[:, PAIR_INDEX[(0, 1)]] * area).sum() / total
        )
        row["other_density"] = float((dens[:, 3] * area).sum() / total)
        # Sampling controls cost; metrics are descriptive and implementation choices.
        adjacency = csr_matrix(
            (np.ones(edge.shape[1]), (edge[0], edge[1])), shape=(n, n)
        )
        graph = nx.from_scipy_sparse_array(adjacency)
        sample = rng.choice(n, min(a.sample_nodes, n), replace=False) if n else []
        row["clustering"] = (
            float(np.mean(list(nx.clustering(graph, nodes=sample).values())))
            if n
            else np.nan
        )
        if n:
            dist = shortest_path(
                adjacency, directed=False, unweighted=True, indices=sample
            )
            mask = np.isfinite(dist) & (dist > 0)
            row["mean_shortest_path"] = (
                float(dist[mask].mean()) if mask.any() else np.nan
            )
        else:
            row["mean_shortest_path"] = np.nan
        # Nearest tumor to lymphocyte, in physical micrometres.
        from scipy.spatial import cKDTree

        row["lymphocyte_proximity"] = (
            float(cKDTree(coords[cat == 0]).query(coords[cat == 1])[0].mean())
            if (cat == 0).any() and (cat == 1).any()
            else np.nan
        )
        rows.append(row)
    slide = pd.DataFrame(rows)
    slide.to_csv(out / "slide_spatial_features.csv", index=False)
    features = [c for c in slide.columns if c not in ("patient_id", "area")]
    patient = []
    for pid, g in slide.groupby("patient_id"):
        row = {"patient_id": pid}
        for c in features:
            valid = g[c].notna()
            row[c] = (
                float(np.average(g.loc[valid, c], weights=g.loc[valid, "area"]))
                if valid.any()
                else np.nan
            )
        patient.append(row)
    patient = pd.DataFrame(patient).merge(
        cases[["patient_id", "time_days", "event"]],
        on="patient_id",
        validate="one_to_one",
    )
    patient.to_csv(out / "patient_spatial_features.csv", index=False)
    results = []
    for c in ("macrophage_tumor_interaction", "lymphocyte_proximity", "other_density"):
        dat = patient[[c, "time_days", "event"]].dropna().copy()
        std = dat[c].std(ddof=0)
        if len(dat) < 5 or not np.isfinite(std) or std <= 0 or dat.event.sum() == 0:
            continue
        dat[c] = (dat[c] - dat[c].mean()) / std
        model = CoxPHFitter().fit(dat, duration_col="time_days", event_col="event")
        r = model.summary.loc[c]
        results.append(
            dict(
                feature=c,
                n=len(dat),
                hr_per_sd=r["exp(coef)"],
                ci_low=r["exp(coef) lower 95%"],
                ci_high=r["exp(coef) upper 95%"],
                p=r["p"],
                bonferroni_p=min(1, 3 * r["p"]),
            )
        )
    pd.DataFrame(results).to_csv(out / "spatial_cox.csv", index=False)


if __name__ == "__main__":
    main()
