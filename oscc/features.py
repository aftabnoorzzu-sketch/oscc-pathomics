"""Cache ImageNet ResNet-50 feature maps for efficient frozen-backbone mode."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import torch
from oscc.config import Config, seed_all
from oscc.model import ResNetStages
from oscc.tiling import normalize_rgb


def tensor_image(path, ref):
    rgb = normalize_rgb(np.asarray(Image.open(path).convert("RGB")), ref)
    rgb = (
        rgb.astype(np.float32) / 255 - np.asarray(ref["rgb_mean"], np.float32)
    ) / np.asarray(ref["rgb_std"], np.float32)
    return torch.from_numpy(rgb).permute(2, 0, 1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tiles", required=True)
    p.add_argument("--normalization", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--config", default="configs/default.json")
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    cfg = Config.load(a.config)
    seed_all(cfg.seed)
    ref = json.loads(Path(a.normalization).read_text())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model = ResNetStages(cfg.fusion_grid, cfg.pretrained).to(a.device).eval()
    with torch.inference_mode():
        for sid, t in pd.read_csv(a.tiles).groupby("slide_id", sort=True):
            arr = [[], [], []]
            for start in range(0, len(t), cfg.tile_batch_size):
                images = torch.stack(
                    [
                        tensor_image(p, ref)
                        for p in t.path.iloc[start : start + cfg.tile_batch_size]
                    ]
                ).to(a.device)
                for buf, x in zip(arr, model(images)):
                    buf.append(x.cpu().numpy().astype(np.float16))
            np.savez_compressed(
                out / f"{sid}.npz",
                tile_id=t.tile_id.astype(str).to_numpy(dtype="U"),
                **{f"stage{i}": np.concatenate(v) for i, v in enumerate(arr)},
            )
    (out / "feature_config.json").write_text(
        json.dumps(
            {"fusion_grid": cfg.fusion_grid, "pretrained": cfg.pretrained}, indent=2
        )
    )


if __name__ == "__main__":
    main()
