"""HoVer-Net+ adapter, classification-head fine-tuning and morphological export.

Uses TIAToolbox's published architecture; no original study checkpoint is bundled.
An explicitly supplied integer label map is mandatory.
"""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from skimage.measure import regionprops
from oscc.config import Config, seed_all
from oscc.tiling import normalize_rgb

CATEGORIES = ("neoplastic", "lymphocyte", "macrophage", "other")
CELL_COLUMNS = [
    "patient_id",
    "slide_id",
    "tile_id",
    "cell_id",
    "category",
    "x_um",
    "y_um",
    "area_um2",
    "eccentricity",
]


def load_model(weights, num_types, num_layers, device, source_num_types=None):
    import torch
    from tiatoolbox.models.architecture.hovernetplus import HoVerNetPlus

    model = HoVerNetPlus(num_types=num_types, num_layers=num_layers)
    state = torch.load(weights, map_location="cpu", weights_only=True)
    if "state_dict" in state:
        state = state["state_dict"]
    state = {k.removeprefix("module."): v for k, v in state.items()}
    if source_num_types is not None and source_num_types != num_types:
        original = HoVerNetPlus(num_types=source_num_types, num_layers=num_layers)
        original.load_state_dict(state, strict=True)
        target = model.state_dict()
        unmatched = [
            k for k, v in state.items() if k not in target or target[k].shape != v.shape
        ]
        if any(not k.startswith("decoder.tp.") for k in unmatched):
            raise ValueError(f"Non-classification weight mismatch: {unmatched}")
        target.update(
            {
                k: v
                for k, v in state.items()
                if k in target and target[k].shape == v.shape
            }
        )
        model.load_state_dict(target, strict=True)
    else:
        model.load_state_dict(state, strict=True)
    return model.to(device)


def infer_maps(model, rgb, device):
    """Cover full tile using published 256-input/164-output valid-field windows."""
    import torch

    h, w = rgb.shape[:2]
    core, patch = 164, 256
    halo = (patch - core) // 2
    pad_h = (-h) % core
    pad_w = (-w) % core
    padded = np.pad(
        rgb, ((halo, halo + pad_h), (halo, halo + pad_w), (0, 0)), mode="reflect"
    )
    outputs = None
    for y in range(0, h + pad_h, core):
        for x in range(0, w + pad_w, core):
            patch_rgb = padded[y : y + patch, x : x + patch]
            maps = model.infer_batch(
                model, torch.from_numpy(patch_rgb.copy())[None], device=device
            )
            maps = [v[0] for v in maps]
            if any(m.shape[:2] != (core, core) for m in maps):
                raise ValueError(
                    "Upstream output differs from expected 164x164; check version"
                )
            if outputs is None:
                outputs = [
                    np.zeros((h + pad_h, w + pad_w, *m.shape[2:]), dtype=m.dtype)
                    for m in maps
                ]
            for acc, m in zip(outputs, maps):
                acc[y : y + core, x : x + core] = m
    return [m[:h, :w] for m in outputs]


def cells_from_instances(row, inst_map, inst_dict, mapping, minimum=30):
    """Measured centroids/areas derived from instance masks, in slide micrometres."""
    rows = []
    for p in regionprops(inst_map.astype(np.int32)):
        if p.area < minimum:
            continue
        info = inst_dict.get(p.label)
        if info is None:
            continue
        label = str(info["type"])
        if label not in mapping:
            raise ValueError(
                f"Unmapped HoVer-Net+ cell type {label}; supply checkpoint-specific map"
            )
        cat = mapping[label]
        if cat == "skip":
            continue
        if cat not in CATEGORIES:
            raise ValueError(f"Invalid morphology category: {cat}")
        y, x = p.centroid
        # Eccentricity measured in the tile plane; mpp approximately isotropic after resize.
        rows.append(
            dict(
                patient_id=row.patient_id,
                slide_id=row.slide_id,
                tile_id=row.tile_id,
                cell_id=f"{row.tile_id}:{p.label}",
                category=cat,
                x_um=row.x_um + x * row.mpp_x,
                y_um=row.y_um + y * row.mpp_y,
                area_um2=p.area * row.mpp_x * row.mpp_y,
                eccentricity=p.eccentricity,
            )
        )
    return rows


def segment(args):
    cfg = Config.load(args.config)
    seed_all(cfg.seed)
    mapping = json.loads(Path(args.label_map).read_text())
    ref = json.loads(Path(args.normalization).read_text())
    tiles = pd.read_csv(args.tiles)
    model = load_model(args.weights, args.num_types, args.num_layers, args.device)
    rows = []
    for r in tiles.itertuples():
        rgb = normalize_rgb(np.asarray(Image.open(r.path).convert("RGB")), ref)
        maps = infer_maps(model, rgb, args.device)
        # TIAToolbox 2.1.3's postproc return schema differs from its docstring.
        # Use its nuclear watershed and instance-info routines directly.
        instances = model._proc_np_hv(maps[0], maps[1], scale_factor=0.5)
        info = model.get_instance_info(
            instances, np.around(maps[2]).astype(np.uint8), (0, 0)
        )
        rows.extend(
            cells_from_instances(
                r, instances, info, mapping, cfg.minimum_nucleus_pixels
            )
        )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=CELL_COLUMNS).to_csv(args.out, index=False)


def finetune(args):
    """Fine-tune the upstream type branch; labels are pixel-aligned morphology, not IHC."""
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset

    cfg = Config.load(args.config)
    seed_all(cfg.seed)
    annotations = pd.read_csv(args.annotations)
    patients = pd.read_csv(args.patients)
    dev = set(patients.loc[patients.split == "development", "patient_id"])
    if annotations.empty or not set(annotations.patient_id).issubset(dev):
        raise ValueError("Fine-tuning annotations must be development patients only")
    ref = json.loads(Path(args.normalization).read_text())

    class AnnotationDataset(Dataset):
        def __len__(self):
            return len(annotations)

        def __getitem__(self, i):
            row = annotations.iloc[i]
            rgb = normalize_rgb(np.asarray(Image.open(row.image).convert("RGB")), ref)
            label = np.load(row.type_mask).astype(np.int64)
            if rgb.shape != (256, 256, 3) or label.shape != (256, 256):
                raise ValueError(
                    "Expected 256x256 RGB image and 256x256 integer type map"
                )
            if not ((label == -100) | ((label >= 0) & (label < args.num_types))).all():
                raise ValueError("Labels must be 0..num_types-1 or -100 ignore")
            return torch.from_numpy(rgb.copy()).permute(
                2, 0, 1
            ).float(), torch.from_numpy(label)

    model = load_model(
        args.weights,
        args.num_types,
        args.num_layers,
        args.device,
        args.source_num_types,
    )
    for param in model.parameters():
        param.requires_grad_(False)
    for param in model.decoder["tp"].parameters():
        param.requires_grad_(True)
    model.eval()
    model.decoder["tp"].train()
    optim = torch.optim.Adam(model.decoder["tp"].parameters(), lr=1e-4)
    loader = DataLoader(AnnotationDataset(), batch_size=args.batch_size, shuffle=True)
    history = []
    for epoch in range(50):
        losses = []
        for im, labels in loader:
            logits = model(im.to(args.device))["tp"]
            h, w = logits.shape[-2:]
            y = (labels.shape[-2] - h) // 2
            x = (labels.shape[-1] - w) // 2
            target = labels[:, y : y + h, x : x + w].to(args.device)
            if (target != -100).sum() == 0:
                continue
            loss = F.cross_entropy(logits, target, ignore_index=-100)
            optim.zero_grad()
            loss.backward()
            optim.step()
            losses.append(loss.item())
        if not losses:
            raise ValueError("No supervised annotation pixels")
        history.append({"epoch": epoch + 1, "loss": float(np.mean(losses))})
        print(history[-1])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.out)
    pd.DataFrame(history).to_csv(str(args.out) + ".history.csv", index=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    for name, func in [("segment", segment), ("finetune", finetune)]:
        q = sub.add_parser(name)
        q.set_defaults(func=func)
        q.add_argument("--weights", required=True)
        q.add_argument("--num-types", required=True, type=int)
        q.add_argument("--num-layers", required=True, type=int)
        q.add_argument("--device", default="cpu")
        q.add_argument("--normalization", required=True)
        q.add_argument("--config", default="configs/default.json")
        q.add_argument("--out", required=True)
        if name == "segment":
            q.add_argument("--tiles", required=True)
            q.add_argument("--label-map", required=True)
        else:
            q.add_argument("--annotations", required=True)
            q.add_argument("--patients", required=True)
            q.add_argument("--batch-size", type=int, default=2)
            q.add_argument(
                "--source-num-types",
                type=int,
                help="Expand pretrained type head to annotated classes",
            )
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
