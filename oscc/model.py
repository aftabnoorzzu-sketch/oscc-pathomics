"""Three ResNet stages, spatial graph readout, gated attention MIL and Cox risk."""

import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import resnet50, ResNet50_Weights

VARIANTS = ("full", "tumor_only", "density")


class ResNetStages(nn.Module):
    def __init__(self, grid=4, pretrained=True):
        super().__init__()
        self.net = resnet50(
            weights=ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        )
        self.grid = grid
        self.net.fc = nn.Identity()

    def forward(self, x, return_maps=False):
        n = self.net
        x = n.maxpool(n.relu(n.bn1(n.conv1(x))))
        x = n.layer1(x)
        a = n.layer2(x)
        b = n.layer3(a)
        c = n.layer4(b)
        if return_maps:
            return a, b, c
        return tuple(
            F.adaptive_avg_pool2d(t, (self.grid, self.grid)) for t in (a, b, c)
        )


class MultiScaleFusion(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.project = nn.ModuleList(nn.Conv2d(c, dim, 1) for c in (512, 1024, 2048))
        self.attn = nn.ModuleList(nn.Conv2d(dim, 1, 1) for _ in range(3))

    def forward(self, stages):
        projected = [F.relu(layer(x)) for layer, x in zip(self.project, stages)]
        weights = torch.softmax(
            torch.stack([a(x) for a, x in zip(self.attn, projected)], dim=1), dim=1
        )
        fused = (torch.stack(projected, dim=1) * weights).sum(dim=1)
        return fused.mean(dim=(2, 3))


class GraphReadout(nn.Module):
    def __init__(self, hidden, dim):
        super().__init__()
        self.first = nn.Linear(8, hidden)
        self.second = nn.Linear(hidden, dim)
        self.dim = dim

    def forward(self, node, edge, weight, tile_index, n_tiles):
        if node.shape[0] == 0:
            return node.new_zeros((n_tiles, self.dim))
        n = node.shape[0]
        self_idx = torch.arange(n, device=node.device)
        row = torch.cat([edge[0], self_idx])
        col = torch.cat([edge[1], self_idx])
        val = torch.cat([weight, node.new_ones(n)])
        degree = node.new_zeros(n).index_add_(0, row, val)
        adj = torch.sparse_coo_tensor(
            torch.stack([row, col]), val / degree[row], (n, n)
        ).coalesce()
        h = F.relu(self.first(torch.sparse.mm(adj, node)))
        h = F.relu(self.second(torch.sparse.mm(adj, h)))
        result = h.new_zeros((n_tiles, self.dim)).index_add_(0, tile_index, h)
        counts = h.new_zeros(n_tiles).index_add_(0, tile_index, h.new_ones(n))
        return result / counts.clamp_min(1)[:, None]


class AttentionMIL(nn.Module):
    def __init__(self, dim, hidden, attention):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU())
        self.v = nn.Linear(hidden, attention)
        self.u = nn.Linear(hidden, attention)
        self.a = nn.Linear(attention, 1)
        self.risk = nn.Linear(hidden, 1, bias=False)

    def forward(self, tiles):
        if len(tiles) == 0:
            raise ValueError("Empty patient bag")
        h = self.project(tiles)
        a = torch.softmax(
            self.a(torch.tanh(self.v(h)) * torch.sigmoid(self.u(h))).squeeze(-1), dim=0
        )
        return self.risk((h * a[:, None]).sum(0)).reshape(()), a


class PathomicsModel(nn.Module):
    def __init__(self, cfg, variant="full", online=False, initialize_pretrained=True):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"Unknown variant: {variant}")
        self.variant = variant
        self.online = online
        self.cfg = cfg
        self.encoder = (
            ResNetStages(cfg.fusion_grid, cfg.pretrained and initialize_pretrained)
            if online and variant != "density"
            else None
        )
        self.fusion = MultiScaleFusion(cfg.patch_dim) if variant != "density" else None
        self.gnn = (
            GraphReadout(cfg.graph_hidden, cfg.graph_dim) if variant == "full" else None
        )
        dims = (
            4
            if variant == "density"
            else cfg.patch_dim
            + ({"full": cfg.graph_dim + 14, "tumor_only": 0}[variant])
        )
        self.mil = AttentionMIL(dims, cfg.mil_hidden, cfg.attention_hidden)

    def train(self, mode=True):
        super().train(mode)
        # Freeze running BN statistics to allow exact deterministic two-pass Cox gradients.
        if self.encoder:
            for m in self.encoder.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
        return self

    def slide_embeddings(self, slide):
        if self.online:
            from torch.utils.checkpoint import checkpoint

            pieces = []
            for x in slide["images"].split(self.cfg.tile_batch_size):
                stages = (
                    checkpoint(self.encoder, x, use_reentrant=False)
                    if self.training and torch.is_grad_enabled()
                    else self.encoder(x)
                )
                pieces.append(self.fusion(stages))
            patch = torch.cat(pieces, 0)
        else:
            patch = torch.cat(
                [
                    self.fusion(
                        tuple(
                            x[i : i + self.cfg.tile_batch_size] for x in slide["stages"]
                        )
                    )
                    for i in range(0, len(slide["stages"][0]), self.cfg.tile_batch_size)
                ],
                0,
            )
        if self.variant == "full":
            g = self.gnn(
                slide["node"],
                slide["edge_index"],
                slide["edge_weight"],
                slide["tile_index"],
                len(patch),
            )
            patch = torch.cat([patch, g, slide["density"], slide["colocal"]], dim=1)
        elif self.variant == "tumor_only":
            # Keep tiles containing at least one neoplastic-appearing cell; no graph/density inputs.
            keep = slide["tumor_tiles"]
            patch = patch[keep]
        return patch

    def forward(self, slides):
        if self.variant == "density":
            d = torch.cat([s["density"] for s in slides])
            area = torch.cat([s["tissue_area_um2"] for s in slides])
            a = area / area.sum()
            risk, _ = self.mil((d * a[:, None]).sum(0, keepdim=True))
            return risk, a
        tiles = torch.cat([self.slide_embeddings(s) for s in slides], dim=0)
        return self.mil(tiles)


def cox_breslow(risk, times, event):
    """Negative full-cohort Cox partial log likelihood, Breslow tied events."""
    if risk.ndim != 1 or len(risk) != len(times) or len(risk) != len(event):
        raise ValueError("Risk/time/event mismatch")
    if (
        not torch.isfinite(risk).all()
        or not torch.isfinite(times).all()
        or (times <= 0).any()
    ):
        raise ValueError("Invalid risks/survival times")
    if not ((event == 0) | (event == 1)).all() or not event.sum():
        raise ValueError("Invalid event vector")
    total = risk.new_zeros(())
    for t in torch.unique(times[event.bool()]):
        deaths = (times == t) & event.bool()
        total = (
            total
            + risk[deaths].sum()
            - deaths.sum() * torch.logsumexp(risk[times >= t], dim=0)
        )
    return -total / event.sum()
