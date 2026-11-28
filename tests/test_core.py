import unittest
from dataclasses import replace
import numpy as np
import pandas as pd
import torch
from oscc.config import Config
from oscc.cohort import construct
from oscc.graph import build
from oscc.model import PathomicsModel, ResNetStages, cox_breslow
from oscc.nuclei import infer_maps
from oscc.survival import cindex
from oscc.tiling import tissue_mask


class TestCore(unittest.TestCase):
    def test_cohort(self):
        cases = pd.DataFrame(
            dict(
                patient_id=[f"P{i}" for i in range(20)],
                oral_cavity=1,
                time_days=np.arange(1, 21),
                event=[0, 1] * 10,
                age=55,
                stage="II",
                grade="G2",
            )
        )
        slides = pd.DataFrame(
            dict(
                patient_id=cases.patient_id,
                slide_id=[f"S{i}" for i in range(20)],
                path=[f"/not/used/{i}.svs" for i in range(20)],
                diagnostic=1,
                usable=1,
            )
        )
        out, sl, count = construct(cases, slides)
        self.assertEqual(count["test"]["patients"], 4)
        self.assertEqual(count["test"]["deaths"], 2)
        self.assertEqual(out.patient_id.nunique(), 20)
        self.assertTrue(
            (sl.patient_id.map(out.set_index("patient_id").split) == sl.split).all()
        )

    def test_graph_cross_tile(self):
        t = pd.DataFrame(
            dict(
                tile_id=["A", "B"],
                tissue_fraction=[1.0, 1.0],
                size_px=[256, 256],
                mpp_x=[0.5, 0.5],
                mpp_y=[0.5, 0.5],
            )
        )
        c = pd.DataFrame(
            dict(
                tile_id=["A", "B", "B"],
                cell_id=["1", "2", "3"],
                category=["neoplastic", "lymphocyte", "other"],
                x_um=[127.0, 129.0, 400.0],
                y_um=[2.0, 2.0, 2.0],
                area_um2=[10, 11, 12],
                eccentricity=[0.5, 0.6, 0.7],
            )
        )
        g = build(t, c, Config())
        self.assertEqual(set(map(tuple, g["edge_index"].T)), {(0, 1), (1, 0)})
        np.testing.assert_allclose(g["edge_weight"], [0.5, 0.5])
        self.assertEqual(g["node"].shape, (3, 8))

    def test_cox(self):
        r = torch.tensor([0.0, 0.0, 0.0], requires_grad=True)
        loss = cox_breslow(
            r, torch.tensor([1.0, 1.0, 2.0]), torch.tensor([1.0, 1.0, 0.0])
        )
        self.assertAlmostEqual(loss.item(), np.log(3), places=5)
        loss.backward()
        self.assertTrue(torch.isfinite(r.grad).all())

    def test_model(self):
        cfg = replace(
            Config(),
            patch_dim=16,
            graph_hidden=8,
            graph_dim=8,
            mil_hidden=8,
            attention_hidden=4,
            tile_batch_size=2,
        )
        s = dict(
            stages=(
                torch.randn(2, 512, 2, 2),
                torch.randn(2, 1024, 2, 2),
                torch.randn(2, 2048, 2, 2),
            ),
            node=torch.rand(2, 8),
            edge_index=torch.tensor([[0, 1], [1, 0]]),
            edge_weight=torch.ones(2),
            tile_index=torch.tensor([0, 1]),
            density=torch.rand(2, 4),
            colocal=torch.rand(2, 10),
            tumor_tiles=torch.tensor([True, False]),
            tissue_area_um2=torch.ones(2),
        )
        for variant in ("full", "density", "tumor_only"):
            model = PathomicsModel(cfg, variant)
            r, a = model([s])
            self.assertEqual(r.ndim, 0)
            self.assertAlmostEqual(a.sum().item(), 1, places=6)
            r.backward()
            self.assertTrue(any(p.grad is not None for p in model.parameters()))
        encoder = ResNetStages(grid=2, pretrained=False).eval()
        with torch.no_grad():
            features = encoder(torch.rand(1, 3, 64, 64))
        self.assertEqual([x.shape[1] for x in features], [512, 1024, 2048])
        s["images"] = torch.rand(2, 3, 64, 64)
        online = PathomicsModel(
            replace(cfg, pretrained=False, fusion_grid=2), online=True
        )
        online.train()
        risk, att = online([s])
        risk.backward()
        self.assertIsNotNone(online.encoder.net.conv1.weight.grad)

    def test_masks(self):
        self.assertFalse(tissue_mask(np.full((32, 32, 3), 255, dtype=np.uint8)).any())
        self.assertTrue(tissue_mask(np.full((32, 32, 3), 100, dtype=np.uint8)).all())

    def test_infer_windows(self):
        class Mock:
            def infer_batch(self, model, batch, device):
                self.shape = tuple(batch.shape)
                return tuple(np.ones((1, 164, 164, n)) for n in [1, 2, 1, 1])

        m = Mock()
        out = infer_maps(m, np.ones((256, 256, 3), dtype=np.uint8), "cpu")
        self.assertEqual(m.shape, (1, 256, 256, 3))
        self.assertEqual(out[1].shape, (256, 256, 2))
        self.assertTrue(np.all(out[0] == 1))

    def test_cindex_direction(self):
        d = pd.DataFrame({"time_days": [1, 2, 3], "event": [1, 1, 1]})
        self.assertEqual(cindex(d, [3, 2, 1]), 1)


if __name__ == "__main__":
    unittest.main()
