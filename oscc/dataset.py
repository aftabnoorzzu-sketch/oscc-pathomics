"""Patient-level bags, no mixing between development and test."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from oscc.features import tensor_image


class PatientBags:
    def __init__(
        self,
        patients,
        tiles,
        graphs,
        features=None,
        normalization=None,
        device="cpu",
        variant="full",
    ):
        self.patients = pd.read_csv(patients)
        self.tiles = pd.read_csv(tiles)
        self.graphs = Path(graphs)
        self.features = Path(features) if features else None
        self.ref = (
            json.loads(Path(normalization).read_text()) if normalization else None
        )
        self.device = device
        self.variant = variant
        self.scalers = json.loads((self.graphs / "scalers.json").read_text())
        if (
            self.patients.patient_id.duplicated().any()
            or self.tiles.tile_id.duplicated().any()
        ):
            raise ValueError("Duplicate patient or tile")
        if set(self.tiles.patient_id) != set(self.patients.patient_id):
            raise ValueError("Each eligible patient needs at least one tile")
        mapping = self.patients.set_index("patient_id").split
        if not (self.tiles.patient_id.map(mapping) == self.tiles.split).all():
            raise ValueError("Patient split leakage")
        if self.tiles.groupby("slide_id").patient_id.nunique().max() != 1:
            raise ValueError("Slide has multiple patients")
        if not self.features and self.ref is None:
            raise ValueError(
                "Provide features for cached mode or normalization for online mode"
            )
        self.groups = {k: v for k, v in self.tiles.groupby("patient_id")}

    def split(self, split):
        return (
            self.patients[self.patients.split == split]
            .sort_values("patient_id")
            .reset_index(drop=True)
        )

    def scale(self, a, n):
        s = self.scalers[n]
        return (a - np.asarray(s["mean"], np.float32)) / np.asarray(
            s["std"], np.float32
        )

    def bag(self, patient):
        slides = []
        identifiers = []
        for sid, t in self.groups[patient].groupby("slide_id", sort=True):
            with np.load(self.graphs / f"{sid}.npz", allow_pickle=False) as d:
                slide = {
                    k: d[k]
                    for k in (
                        "node",
                        "edge_index",
                        "edge_weight",
                        "tile_index",
                        "density",
                        "colocal",
                        "tissue_area_um2",
                    )
                }
                if list(d["tile_id"]) != list(t.tile_id):
                    raise ValueError(f"Graph/tile order mismatch: {sid}")
            tumor = slide["density"][:, 0] > 0
            slide["node"][:, 4:] = self.scale(slide["node"][:, 4:], "node")
            for k in ("density", "colocal"):
                slide[k] = self.scale(slide[k], k)
            slide = {
                k: torch.as_tensor(v, device=self.device) for k, v in slide.items()
            }
            slide["tumor_tiles"] = torch.as_tensor(tumor, device=self.device)
            if self.variant == "density":
                pass
            elif self.features:
                with np.load(self.features / f"{sid}.npz", allow_pickle=False) as d:
                    if list(d["tile_id"]) != list(t.tile_id):
                        raise ValueError("Feature/tile order mismatch")
                    slide["stages"] = tuple(
                        torch.as_tensor(
                            d[f"stage{i}"].astype(np.float32), device=self.device
                        )
                        for i in range(3)
                    )
            else:
                slide["images"] = torch.stack(
                    [tensor_image(p, self.ref) for p in t.path]
                ).to(self.device)
            slides.append(slide)
            identifiers.extend(
                t.tile_id[tumor].tolist()
                if self.variant == "tumor_only"
                else t.tile_id.tolist()
            )
        if not identifiers:
            raise ValueError(f"No eligible tiles for {patient} ({self.variant})")
        return slides, identifiers
