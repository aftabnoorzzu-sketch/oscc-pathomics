"""OpenSlide tiling at physical 20x equivalent resolution; fit stains on development only."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from skimage.color import rgb2lab, lab2rgb
from skimage.filters import threshold_otsu
from scipy import ndimage as ndi
from oscc.config import Config


def tissue_mask(rgb, threshold=None):
    # Optical density distinguishes tissue from bright glass. Otsu + morph cleanup.
    od = -np.log((rgb.astype(np.float32) + 1) / 256).mean(axis=-1)
    if threshold is None:
        if np.ptp(od) < 1e-6:
            return od > 0.12
        threshold = max(0.12, float(threshold_otsu(od)))
    mask = od > threshold
    mask = ndi.binary_opening(mask, iterations=1)
    mask = ndi.binary_closing(mask, iterations=1)
    return ndi.binary_fill_holes(mask)


def read_rgb(slide, xy, level, size):
    region = slide.read_region(xy, level, size).convert("RGBA")
    white = Image.new("RGBA", region.size, (255, 255, 255, 255))
    return Image.alpha_composite(white, region).convert("RGB")


def tile_slide(path, patient, slide_id, split, out, cfg):
    import openslide

    slide = openslide.OpenSlide(str(path))
    try:
        mx = float(slide.properties[openslide.PROPERTY_NAME_MPP_X])
        my = float(slide.properties[openslide.PROPERTY_NAME_MPP_Y])
        if min(mx, my) <= 0 or not np.isfinite([mx, my]).all():
            raise ValueError("Invalid slide physical pixel resolution")
        level = slide.get_best_level_for_downsample(cfg.target_mpp / max(mx, my))
        d = float(slide.level_downsamples[level])
        # Physical square tile, at actual recorded anisotropic resolution.
        sx = max(1, round(cfg.tile_size * cfg.target_mpp / mx))
        sy = max(1, round(cfg.tile_size * cfg.target_mpp / my))
        rx, ry = max(1, round(sx / d)), max(1, round(sy / d))
        w, h = slide.dimensions
        thumb = np.asarray(slide.get_thumbnail((2048, 2048)).convert("RGB"))
        thumb_od = -np.log((thumb.astype(np.float32) + 1) / 256).mean(axis=-1)
        threshold = (
            max(0.12, float(threshold_otsu(thumb_od)))
            if np.ptp(thumb_od) > 1e-6
            else 0.12
        )
        rows = []
        folder = out / "tiles" / str(slide_id)
        folder.mkdir(parents=True, exist_ok=True)
        for y in range(0, h - sy + 1, sy):
            for x in range(0, w - sx + 1, sx):
                img = read_rgb(slide, (x, y), level, (rx, ry)).resize(
                    (cfg.tile_size, cfg.tile_size), Image.Resampling.BILINEAR
                )
                frac = tissue_mask(np.asarray(img), threshold).mean()
                if frac < cfg.minimum_tissue:
                    continue
                tile_id = f"{slide_id}_{x}_{y}"
                dest = folder / f"{tile_id}.png"
                img.save(dest)
                rows.append(
                    {
                        "patient_id": patient,
                        "slide_id": slide_id,
                        "split": split,
                        "tile_id": tile_id,
                        "path": str(dest.resolve()),
                        "x_um": x * mx,
                        "y_um": y * my,
                        "mpp_x": sx * mx / cfg.tile_size,
                        "mpp_y": sy * my / cfg.tile_size,
                        "size_px": cfg.tile_size,
                        "tissue_fraction": float(frac),
                    }
                )
        if not rows:
            raise ValueError(f"No qualifying tiles for {slide_id}")
        return rows
    finally:
        slide.close()


def fit_normalization(tiles, seed=42, maximum=512):
    dev = tiles[tiles.split == "development"]
    if dev.empty:
        raise ValueError("No development tiles")
    sample = dev.sample(n=min(maximum, len(dev)), random_state=seed)
    labs = []
    for row in sample.itertuples():
        im = np.asarray(Image.open(row.path).convert("RGB"))
        labs.append(rgb2lab(im / 255.0)[tissue_mask(im)][::8])
    pix = np.concatenate(labs)
    target = {
        "lab_mean": pix.mean(0).tolist(),
        "lab_std": np.maximum(pix.std(0), 1e-6).tolist(),
    }
    rgbs = [
        normalize_rgb(np.asarray(Image.open(r.path).convert("RGB")), target)[
            ::4, ::4
        ].reshape(-1, 3)
        / 255
        for r in sample.itertuples()
    ]
    pix = np.concatenate(rgbs)
    target.update(
        rgb_mean=pix.mean(0).tolist(), rgb_std=np.maximum(pix.std(0), 1e-6).tolist()
    )
    return target


def normalize_rgb(rgb, ref):
    lab = rgb2lab(rgb / 255.0)
    mask = tissue_mask(rgb)
    if not mask.any():
        return rgb.copy()
    pixels = lab[mask]
    lab[mask] = (pixels - pixels.mean(0)) / np.maximum(
        pixels.std(0), 1e-6
    ) * np.asarray(ref["lab_std"]) + ref["lab_mean"]
    result = np.clip(lab2rgb(lab), 0, 1) * 255
    result[~mask] = rgb[~mask]
    return result.round().astype(np.uint8)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--slides", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--config", default="configs/default.json")
    p.add_argument(
        "--reject-tiles",
        help="Optional CSV containing visually rejected tile_id values",
    )
    args = p.parse_args()
    cfg = Config.load(args.config)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    slides = pd.read_csv(args.slides)
    rows = []
    for r in slides.itertuples():
        rows += tile_slide(r.path, r.patient_id, r.slide_id, r.split, out, cfg)
    tiles = pd.DataFrame(rows)
    if args.reject_tiles:
        rejected = set(pd.read_csv(args.reject_tiles).tile_id)
        if not rejected.issubset(set(tiles.tile_id)):
            raise ValueError("Unknown rejected tile IDs")
        tiles = tiles[~tiles.tile_id.isin(rejected)]
    if set(tiles.slide_id) != set(slides.slide_id):
        raise ValueError("QC removed every tile from a slide; revisit cohort ledger")
    tiles.to_csv(out / "tiles.csv", index=False)
    (out / "normalization.json").write_text(
        json.dumps(fit_normalization(tiles, cfg.seed), indent=2)
    )


if __name__ == "__main__":
    main()
