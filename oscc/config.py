"""Configuration and deterministic setup."""

import json
from dataclasses import dataclass, asdict
from pathlib import Path
import random
import numpy as np


@dataclass(frozen=True)
class Config:
    seed: int = 42
    tile_size: int = 256
    target_mpp: float = 0.5
    minimum_tissue: float = 0.6
    minimum_nucleus_pixels: int = 30
    edge_radius_um: float = 100.0
    edge_epsilon_um: float = 0.001
    fusion_grid: int = 4
    patch_dim: int = 1024
    graph_hidden: int = 64
    graph_dim: int = 128
    mil_hidden: int = 256
    attention_hidden: int = 128
    epochs: int = 50
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    tile_batch_size: int = 16
    bootstrap_replicates: int = 1000
    calibration_groups: int = 3
    cox_penalizer: float = 0.01
    pretrained: bool = True

    def __post_init__(self):
        if (
            self.tile_size < 32
            or self.target_mpp <= 0
            or not 0 < self.minimum_tissue <= 1
        ):
            raise ValueError("Invalid tiling configuration")
        if min(self.edge_radius_um, self.edge_epsilon_um, self.learning_rate) <= 0:
            raise ValueError("Invalid edge/optimizer settings")
        if (
            min(
                self.fusion_grid,
                self.patch_dim,
                self.graph_hidden,
                self.graph_dim,
                self.mil_hidden,
                self.attention_hidden,
                self.epochs,
                self.tile_batch_size,
                self.bootstrap_replicates,
                self.calibration_groups,
                self.minimum_nucleus_pixels,
            )
            <= 0
        ):
            raise ValueError("Invalid model dimensions/settings")

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text()))

    def save(self, path):
        Path(path).write_text(json.dumps(asdict(self), indent=2) + "\n")


def seed_all(seed):
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
