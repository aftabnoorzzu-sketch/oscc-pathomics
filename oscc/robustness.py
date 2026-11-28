"""Locked-model sensitivity to graph perturbations and deterministic tile subsampling."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from oscc.config import Config, seed_all
from oscc.dataset import PatientBags
from oscc.model import PathomicsModel
from oscc.survival import cindex


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("patients", "tiles", "graphs", "checkpoint", "out"):
        p.add_argument("--" + k, required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--features")
    g.add_argument("--normalization")
    p.add_argument("--fraction", type=float, default=0.75)
    p.add_argument("--device", default="cpu")
    p.add_argument("--split", choices=["development", "test"], default="development")
    a = p.parse_args()
    if not 0 < a.fraction <= 1:
        raise ValueError("fraction in (0,1]")
    ck = torch.load(a.checkpoint, map_location=a.device, weights_only=True)
    cfg = Config(**ck["config"])
    seed_all(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    if ck["variant"] != "full":
        raise ValueError("Sensitivity command supports full model")
    if ck["online"] != (a.features is None):
        raise ValueError("Checkpoint mode mismatch")
    data = PatientBags(
        a.patients, a.tiles, a.graphs, a.features, a.normalization, a.device, "full"
    )
    model = PathomicsModel(cfg, online=ck["online"], initialize_pretrained=False).to(
        a.device
    )
    model.load_state_dict(ck["state"])
    model.eval()
    threshold = json.loads(
        (Path(a.checkpoint).parent / "locked_threshold.json").read_text()
    )["value"]
    rows = []
    with torch.no_grad():
        for r in data.split(a.split).itertuples():
            slides, _ = data.bag(r.patient_id)
            embeddings = torch.cat([model.slide_embeddings(s) for s in slides])
            ids = rng.choice(
                len(embeddings),
                max(1, round(len(embeddings) * a.fraction)),
                replace=False,
            )
            risk, _ = model.mil(embeddings[torch.as_tensor(ids, device=a.device)])
            rows.append(
                dict(
                    patient_id=r.patient_id,
                    time_days=r.time_days,
                    event=r.event,
                    risk=float(risk.cpu()),
                )
            )
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    d = pd.DataFrame(rows)
    d["risk_group"] = np.where(d.risk >= threshold, "high", "low")
    d.to_csv(out / "sensitivity_risk.csv", index=False)
    (out / "sensitivity_metrics.json").write_text(
        json.dumps(
            {
                "c_index": cindex(d, d.risk),
                "fraction": a.fraction,
                "split": a.split,
                "threshold": threshold,
                "graph_directory": str(a.graphs),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
