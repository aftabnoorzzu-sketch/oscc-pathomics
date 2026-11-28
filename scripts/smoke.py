"""Generate synthetic inputs solely for a pipeline smoke test; not study data/results."""

import argparse
from dataclasses import replace
from pathlib import Path
import json
import subprocess
import sys
import numpy as np
import pandas as pd
from PIL import Image
from oscc.config import Config


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="work/synthetic_smoke")
    a = p.parse_args()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(3)
    cfg = replace(
        Config(),
        tile_size=64,
        pretrained=False,
        patch_dim=16,
        graph_hidden=8,
        graph_dim=8,
        mil_hidden=8,
        attention_hidden=4,
        fusion_grid=2,
        epochs=2,
        tile_batch_size=2,
        bootstrap_replicates=4,
    )
    cfg.save(out / "config.json")
    cases = []
    slides = []
    tiles = []
    cells = []
    for i in range(30):
        pid = f"SYNTHETIC-P{i:02d}"
        sid = f"SYNTHETIC-S{i:02d}"
        split = "development" if i < 24 else "test"
        cases.append(
            dict(
                patient_id=pid,
                oral_cavity=1,
                time_days=float(rng.integers(100, 2700)),
                event=i % 2,
                age=int(rng.integers(40, 80)),
                stage=["I", "II", "III"][i % 3],
                grade=["G1", "G2"][i % 2],
                split=split,
            )
        )
        slides.append(
            dict(
                patient_id=pid,
                slide_id=sid,
                path="synthetic-no-wsi",
                diagnostic=1,
                usable=1,
                split=split,
            )
        )
        for j in range(2):
            tid = f"{sid}-T{j}"
            path = out / f"{tid}.png"
            rgb = rng.integers(80, 240, (64, 64, 3), dtype=np.uint8)
            Image.fromarray(rgb).save(path)
            tiles.append(
                dict(
                    patient_id=pid,
                    slide_id=sid,
                    split=split,
                    tile_id=tid,
                    path=str(path),
                    x_um=j * 32,
                    y_um=0,
                    mpp_x=0.5,
                    mpp_y=0.5,
                    size_px=64,
                    tissue_fraction=0.8,
                )
            )
            for k, cat in enumerate(
                ["neoplastic", "lymphocyte", "macrophage", "other"]
            ):
                cells.append(
                    dict(
                        patient_id=pid,
                        slide_id=sid,
                        tile_id=tid,
                        cell_id=f"{tid}-{k}",
                        category=cat,
                        x_um=j * 32 + float(rng.uniform(1, 30)),
                        y_um=float(rng.uniform(1, 30)),
                        area_um2=float(rng.uniform(8, 20)),
                        eccentricity=float(rng.uniform(0.1, 0.9)),
                    )
                )
    for name, rows in [
        ("patients", cases),
        ("slides", slides),
        ("tiles", tiles),
        ("cells", cells),
    ]:
        pd.DataFrame(rows).to_csv(out / f"{name}.csv", index=False)
    from oscc.tiling import fit_normalization

    (out / "normalization.json").write_text(
        json.dumps(fit_normalization(pd.DataFrame(tiles)))
    )

    def run(module, *args):
        subprocess.run([sys.executable, "-m", module, *map(str, args)], check=True)

    run(
        "oscc.graph",
        "--tiles",
        out / "tiles.csv",
        "--cells",
        out / "cells.csv",
        "--out",
        out / "graphs",
        "--config",
        out / "config.json",
    )
    run(
        "oscc.features",
        "--tiles",
        out / "tiles.csv",
        "--normalization",
        out / "normalization.json",
        "--out",
        out / "features",
        "--config",
        out / "config.json",
    )
    for variant in ("full", "density", "tumor_only"):
        run(
            "oscc.train",
            "--patients",
            out / "patients.csv",
            "--tiles",
            out / "tiles.csv",
            "--graphs",
            out / "graphs",
            "--features",
            out / "features",
            "--out",
            out / variant,
            "--variant",
            variant,
            "--config",
            out / "config.json",
            "--export-test",
        )
    run(
        "oscc.compare",
        "--full",
        out / "full/risk_scores.csv",
        "--density",
        out / "density/risk_scores.csv",
        "--tumor-only",
        out / "tumor_only/risk_scores.csv",
        "--out",
        out / "comparison",
        "--bootstrap",
        4,
    )
    run(
        "oscc.survival",
        "--patients",
        out / "patients.csv",
        "--risk",
        out / "full/risk_scores.csv",
        "--threshold",
        out / "full/locked_threshold.json",
        "--out",
        out / "survival",
        "--bootstrap",
        4,
    )
    print(
        "Synthetic end-to-end smoke test completed. All artifacts are artificial and must not be reported as study results."
    )


if __name__ == "__main__":
    main()
