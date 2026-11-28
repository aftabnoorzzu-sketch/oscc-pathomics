"""Train full-cohort Cox loss on development patients; export locked risk scores."""

import argparse
import json
import hashlib
import platform
from dataclasses import asdict
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from oscc.config import Config, seed_all
from oscc.dataset import PatientBags
from oscc.model import PathomicsModel, VARIANTS, cox_breslow


def infer(model, data, table, attention=False):
    model.eval()
    rows = []
    weights = []
    with torch.no_grad():
        for r in table.itertuples():
            slides, ids = data.bag(r.patient_id)
            risk, a = model(slides)
            rows.append(
                dict(
                    patient_id=r.patient_id,
                    split=r.split,
                    time_days=r.time_days,
                    event=r.event,
                    risk=float(risk.cpu()),
                )
            )
            if attention:
                weights.extend(
                    {"patient_id": r.patient_id, "tile_id": k, "attention": float(v)}
                    for k, v in zip(ids, a.cpu().numpy())
                )
    return pd.DataFrame(rows), pd.DataFrame(weights)


def exact_step(model, data, table, optimizer, device):
    """Two passes compute the exact full-risk-set gradient without retaining
    all patients' activations at once. No dropout or running BN updates."""
    model.train()
    with torch.no_grad():
        raw = torch.stack([model(data.bag(p)[0])[0] for p in table.patient_id])
    risks = raw.detach().clone().requires_grad_(True)
    times = torch.as_tensor(
        table.time_days.to_numpy(), dtype=torch.float64, device=device
    )
    events = torch.as_tensor(table.event.to_numpy(), dtype=torch.float32, device=device)
    loss = cox_breslow(risks, times, events)
    coeff = torch.autograd.grad(loss, risks)[0]
    optimizer.zero_grad(set_to_none=True)
    for i, p in enumerate(table.patient_id):
        risk, _ = model(data.bag(p)[0])
        if not torch.allclose(risk.detach(), raw[i], atol=1e-5, rtol=1e-4):
            raise RuntimeError(
                "Two-pass risk changed; disable nondeterministic/stochastic training layers"
            )
        (risk * coeff[i]).backward()
    optimizer.step()
    return loss.item()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--patients", required=True)
    p.add_argument("--tiles", required=True)
    p.add_argument("--graphs", required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--features")
    g.add_argument("--normalization")
    p.add_argument("--config", default="configs/default.json")
    p.add_argument("--variant", choices=VARIANTS, default="full")
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", required=True)
    p.add_argument(
        "--export-test",
        action="store_true",
        help="Use only after model/config are finalized",
    )
    p.add_argument(
        "--checkpoint", help="Inference-only loading of a trained checkpoint"
    )
    a = p.parse_args()
    cfg = Config.load(a.config)
    seed_all(cfg.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dat = PatientBags(
        a.patients, a.tiles, a.graphs, a.features, a.normalization, a.device, a.variant
    )
    paths = {
        "patients": a.patients,
        "tiles": a.tiles,
        "scalers": Path(a.graphs) / "scalers.json",
    }
    if a.features:
        paths["feature_config"] = Path(a.features) / "feature_config.json"
        feature_config = json.loads(paths["feature_config"].read_text())
        if feature_config != {
            "fusion_grid": cfg.fusion_grid,
            "pretrained": cfg.pretrained,
        }:
            raise ValueError("Feature cache config differs from model config")
    else:
        paths["normalization"] = a.normalization
    fingerprints = {
        k: hashlib.sha256(Path(v).read_bytes()).hexdigest() for k, v in paths.items()
    }
    dev = dat.split("development")
    online = a.features is None
    model = PathomicsModel(
        cfg, a.variant, online, initialize_pretrained=not bool(a.checkpoint)
    ).to(a.device)
    if a.checkpoint:
        chk = torch.load(a.checkpoint, map_location=a.device, weights_only=True)
        if (
            chk["config"] != asdict(cfg)
            or chk["variant"] != a.variant
            or chk["online"] != online
        ):
            raise ValueError("Checkpoint config/model/data mode mismatch")
        if chk.get("fingerprints") != fingerprints:
            raise ValueError("Input manifest/scalers changed since training")
        model.load_state_dict(chk["state"])
    else:
        optimizer = torch.optim.Adam(
            model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
        )
        history = []
        for epoch in range(cfg.epochs):
            loss = exact_step(model, dat, dev, optimizer, a.device)
            history.append({"epoch": epoch + 1, "cox_loss": loss})
            print(history[-1], flush=True)
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)
        torch.save(
            {
                "state": model.state_dict(),
                "config": asdict(cfg),
                "variant": a.variant,
                "online": online,
                "fingerprints": fingerprints,
            },
            out / "model.pt",
        )
        import torchvision

        (out / "run_metadata.json").write_text(
            json.dumps(
                {
                    "input_manifest_sha256": fingerprints,
                    "python": platform.python_version(),
                    "torch": str(torch.__version__),
                    "torchvision": str(torchvision.__version__),
                    "numpy": np.__version__,
                    "pandas": pd.__version__,
                    "device": a.device,
                },
                indent=2,
            )
        )
    dev_risk, dev_attn = infer(model, dat, dev, True)
    threshold = float(dev_risk.risk.median())
    if a.checkpoint:
        locked = Path(a.checkpoint).parent / "locked_threshold.json"
        if not locked.exists():
            raise ValueError("Checkpoint missing its locked development threshold")
        old = json.loads(locked.read_text())["value"]
        if not np.isclose(old, threshold, rtol=1e-4, atol=1e-5):
            raise ValueError(
                "Development data/model no longer matches locked threshold"
            )
        threshold = old
    else:
        (out / "locked_threshold.json").write_text(
            json.dumps(
                {
                    "value": threshold,
                    "source": "development median",
                    "tie_rule": ">= high",
                },
                indent=2,
            )
        )
        cfg.save(out / "config.json")
    risk_frames = [dev_risk]
    attn_frames = [dev_attn]
    if a.export_test:
        test_risk, test_attn = infer(model, dat, dat.split("test"), True)
        risk_frames.append(test_risk)
        attn_frames.append(test_attn)
    risks = pd.concat(risk_frames, ignore_index=True)
    risks["risk_group"] = np.where(risks.risk >= threshold, "high", "low")
    risks.to_csv(out / "risk_scores.csv", index=False)
    pd.concat(attn_frames, ignore_index=True).to_csv(out / "attention.csv", index=False)


if __name__ == "__main__":
    main()
