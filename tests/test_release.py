"""Small CPU tests for a checkout. Run from the root with unittest discover."""

import json
from pathlib import Path
from unittest import TestCase, skipUnless

import numpy as np
import torch

from datasets.burgers import initial
from datasets.burgers_long import solve_burgers_periodic
from datasets.kolmogorov import initial_states, solve_kol_batch
from frvl.demo import load_models


class ReleaseTest(TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_burgers(self):
        u = initial(np.arange(1024) / 512 - 1, np.random.default_rng(2022))
        field = solve_burgers_periodic(u, 0.001, 0.01, 0.0001, 3, 1 / 512)
        np.testing.assert_allclose(field.mean(0), u.mean(), atol=1.0e-6)

    def test_unforced_vorticity(self):
        w = initial_states(2, 16, 42)
        f = solve_kol_batch(w, np.zeros((16, 16), dtype=np.float32), 1e-4, 0.005, 3, 0.001, "cpu")
        self.assertTrue(np.isfinite(f).all())
        np.testing.assert_allclose(f[..., 0], w)

    def test_coordinate_model(self):
        from frvl.coordinates.FAEutils_slice_1d import FunctionAutoencoder1DSlice

        cfg = json.loads(Path("frvl/coordinates/burgers1d.json").read_text())
        model = FunctionAutoencoder1DSlice(cfg).eval()
        with torch.no_grad():
            z, _ = model.encode(torch.randn(1, 1, 512, 16))
            pred = model.decode(z, torch.rand(1, 12, 2))
        self.assertEqual(pred.shape, (1, 12, 1))
        self.assertTrue(torch.isfinite(pred).all())

    @skipUnless(Path("weights/burgers-conditional.pt").exists(), "download Burgers weights first")
    def test_strict_burgers_load(self):
        _, prior, flow = load_models(Path("weights"), "cpu")
        z = torch.randn(1, 64, 128)
        t = torch.tensor([0.5])
        control = flow.controlnet(z, z, t)
        for v in (prior(z, t), flow.backbone(z, t, control_features=control)):
            self.assertEqual(z.shape, v.shape)
            self.assertTrue(torch.isfinite(v).all())
