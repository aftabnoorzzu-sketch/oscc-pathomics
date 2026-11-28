"""Construct one radius graph per slide, keeping cross-tile edges."""

import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from oscc.nuclei import CATEGORIES
from oscc.config import Config

PAIR_TYPES = [(i, j) for i in range(4) for j in range(i, 4)]
PAIR_INDEX = {p: i for i, p in enumerate(PAIR_TYPES)}


def build(tiles, cells, cfg):
    tiles = tiles.reset_index(drop=True)
    cells = cells.reset_index(drop=True)
    if tiles.tile_id.duplicated().any() or cells.cell_id.duplicated().any():
        raise ValueError("Duplicate tile/cell identifiers")
    if not set(cells.tile_id).issubset(set(tiles.tile_id)):
        raise ValueError("Cell references unknown tile")
    if not cells.category.isin(CATEGORIES).all():
        raise ValueError("Only four morphological categories are allowed")
    idx = tiles.set_index("tile_id").index.get_indexer(cells.tile_id)
    category = cells.category.map(dict(zip(CATEGORIES, range(4)))).to_numpy(dtype=int)
    coords = cells[["x_um", "y_um"]].to_numpy(dtype=np.float64)
    morph = cells[["area_um2", "eccentricity"]].to_numpy(dtype=np.float64)
    if (
        not np.isfinite(coords).all()
        or not np.isfinite(morph).all()
        or (morph[:, 0] <= 0).any()
        or ((morph[:, 1] < 0) | (morph[:, 1] > 1)).any()
    ):
        raise ValueError("Invalid cell geometry")
    if {"x_um", "y_um"}.issubset(tiles.columns) and len(coords):
        origin = tiles[["x_um", "y_um"]].to_numpy(dtype=float)[idx]
        extent = (
            tiles[["mpp_x", "mpp_y"]].to_numpy(dtype=float)
            * tiles.size_px.to_numpy()[:, None]
        )[idx]
        if ((coords < origin - 1e-3) | (coords >= origin + extent + 1e-3)).any():
            raise ValueError("Nucleus centroid outside its tile's physical bounds")
    node = np.column_stack((np.eye(4)[category], morph, coords)).astype(np.float32)
    pairs = (
        cKDTree(coords).query_pairs(cfg.edge_radius_um, output_type="ndarray")
        if len(coords)
        else np.empty((0, 2), dtype=int)
    )
    dist = np.linalg.norm(coords[pairs[:, 0]] - coords[pairs[:, 1]], axis=1)
    keep = dist < cfg.edge_radius_um
    pairs, dist = pairs[keep], dist[keep]
    w = 1 / np.maximum(dist, cfg.edge_epsilon_um)
    if len(pairs):
        edge = np.concatenate([pairs, pairs[:, ::-1]], axis=0).T
        weight = np.tile(w, 2)
    else:
        edge = np.empty((2, 0), np.int64)
        weight = np.empty(0, np.float32)
    dense = np.zeros((len(tiles), 4), np.float32)
    np.add.at(dense, (idx, category), 1)
    tissue_area = (
        tiles.tissue_fraction.to_numpy()
        * tiles.size_px.to_numpy() ** 2
        * tiles.mpp_x.to_numpy()
        * tiles.mpp_y.to_numpy()
    )
    if not np.isfinite(tissue_area).all() or (tissue_area <= 0).any():
        raise ValueError("Invalid tile area")
    density = dense / (tissue_area[:, None] / 1e6)  # cells/mm²
    colocal = np.zeros((len(tiles), 10), np.float32)
    if len(pairs):
        lookup = np.zeros((4, 4), dtype=int)
        for (i, j), k in PAIR_INDEX.items():
            lookup[i, j] = lookup[j, i] = k
        pi = lookup[category[pairs[:, 0]], category[pairs[:, 1]]]
        # Half contribution to each endpoint's tile; total edge weight conserved.
        np.add.at(colocal, (idx[pairs[:, 0]], pi), w / 2)
        np.add.at(colocal, (idx[pairs[:, 1]], pi), w / 2)
    colocal = colocal / (tissue_area[:, None] / 1e6)
    return {
        "node": node,
        "category": category.astype(np.int64),
        "tile_index": idx.astype(np.int64),
        "edge_index": edge.astype(np.int64),
        "edge_weight": weight.astype(np.float32),
        "density": density.astype(np.float32),
        "colocal": colocal.astype(np.float32),
        "tile_id": tiles.tile_id.astype(str).to_numpy(dtype="U"),
        "tissue_area_um2": tissue_area.astype(np.float32),
    }


def fit_scalers(records):
    # Statistics pooled over development nodes and tiles only; no test leakage.
    stats = {}
    for name in ["node", "density", "colocal"]:
        count = 0
        total = None
        squares = None
        for path in records:
            with np.load(path) as d:
                a = d[name].astype(np.float64)
            if name == "node":
                a = a[:, 4:]
            if not len(a):
                continue
            count += len(a)
            total = a.sum(0) if total is None else total + a.sum(0)
            squares = (a * a).sum(0) if squares is None else squares + (a * a).sum(0)
        if not count:
            raise ValueError(f"No development data for {name}")
        mean = total / count
        std = np.sqrt(np.maximum(squares / count - mean**2, 1e-8))
        stats[name] = {"mean": mean.tolist(), "std": std.tolist()}
    return stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tiles", required=True)
    p.add_argument("--cells", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--config", default="configs/default.json")
    p.add_argument(
        "--scalers", help="Reuse locked development scaling during robustness inference"
    )
    a = p.parse_args()
    cfg = Config.load(a.config)
    tiles = pd.read_csv(a.tiles)
    cells = pd.read_csv(a.cells)
    if not set(cells.slide_id).issubset(set(tiles.slide_id)):
        raise ValueError("Unknown slide in cells")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = []
    for sid, t in tiles.groupby("slide_id", sort=True):
        c = cells[cells.slide_id == sid]
        if (
            t.patient_id.nunique() != 1
            or t.split.nunique() != 1
            or not set(c.patient_id).issubset(set(t.patient_id))
        ):
            raise ValueError("Slide crossed patient/split boundary")
        path = out / f"{sid}.npz"
        np.savez_compressed(path, **build(t, c, cfg))
        if t.split.iloc[0] == "development":
            dev.append(path)
    if a.scalers:
        stats = json.loads(Path(a.scalers).read_text())
    else:
        stats = fit_scalers(dev)
    (out / "scalers.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
