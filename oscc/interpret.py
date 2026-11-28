"""Risk-targeted Grad-CAM for an online-backbone checkpoint and one selected tile."""

import argparse
from pathlib import Path
import torch
import numpy as np
from PIL import Image
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from oscc.config import Config
from oscc.dataset import PatientBags
from oscc.model import PathomicsModel


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "patients",
        "tiles",
        "graphs",
        "normalization",
        "checkpoint",
        "tile-id",
        "out",
    ):
        p.add_argument("--" + k, required=True)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    ck = torch.load(a.checkpoint, map_location=a.device, weights_only=True)
    if not ck["online"] or ck["variant"] == "density":
        raise ValueError("Grad-CAM requires online-backbone checkpoint")
    cfg = Config(**ck["config"])
    data = PatientBags(
        a.patients,
        a.tiles,
        a.graphs,
        normalization=a.normalization,
        device=a.device,
        variant=ck["variant"],
    )
    tile = data.tiles[data.tiles.tile_id == a.tile_id]
    if len(tile) != 1:
        raise ValueError("Unknown tile")
    patient = tile.iloc[0].patient_id
    slides, ids = data.bag(patient)
    if a.tile_id not in ids:
        raise ValueError("Tile not included in patient risk")
    model = PathomicsModel(
        cfg, ck["variant"], online=True, initialize_pretrained=False
    ).to(a.device)
    model.load_state_dict(ck["state"])
    model.eval()
    activations = []

    def hook(module, inputs, output):
        output.retain_grad()
        activations.append(output)

    handle = model.encoder.net.layer4.register_forward_hook(hook)
    try:
        score, attention = model(slides)
        score.backward()
    finally:
        handle.remove()
    # Encoder evaluates all tiles in slide order before variant-specific filtering.
    all_ids = []
    for _, g in data.groups[patient].groupby("slide_id", sort=True):
        all_ids.extend(g.tile_id.tolist())
    index = all_ids.index(a.tile_id)
    offset = 0
    for act in activations:
        if offset <= index < offset + len(act):
            i = index - offset
            cam = (act.grad[i].mean((-2, -1), keepdim=True) * act[i]).sum(0).relu()
            cam = cam.detach().cpu().numpy()
            break
        offset += len(act)
    else:
        raise RuntimeError("Tile activation unavailable")
    cam = (cam - cam.min()) / max(float(cam.max() - cam.min()), 1e-8)
    base = Image.open(tile.iloc[0].path).convert("RGB")
    mask = (
        np.asarray(
            Image.fromarray((cam * 255).astype(np.uint8)).resize(
                base.size, Image.Resampling.BILINEAR
            )
        )
        / 255
    )
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(base)
    ax.imshow(mask, cmap="jet", alpha=0.45, vmin=0, vmax=1)
    ax.set_title(
        f"Risk-targeted Grad-CAM | attention={float(attention[ids.index(a.tile_id)]):.3g}"
    )
    ax.axis("off")
    fig.tight_layout()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
