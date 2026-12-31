"""Analytical and gradient checks for the periodic vorticity correction."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from unittest import TestCase

import numpy as np
import torch

from frvl.flow import ConditionalFlowMatching
from frvl.kolmogorov import balance, physical_loss, reconstruct, table_mask


class FourierTest(TestCase):
    def test_sampling(self):
        for protocol, count in (("random", 2024), ("boundary", 24800)):
            mask = table_mask(protocol)
            self.assertTrue(mask[..., :17].all())
            self.assertEqual(mask[..., 17:].sum(), count)

    def test_balance_and_gradient(self):
        dt = .502
        f = torch.zeros(64, 64, dtype=torch.float64)
        x = torch.arange(32, dtype=torch.float64) * 2 * np.pi / 32
        sine = torch.sin(x[None, :] + x[:, None])
        pair = torch.stack((sine, sine))
        mu = 1.e-4 * (2*np.pi)**2 * 2
        self.assertAlmostEqual(balance(pair, f).item(), mu**2 / 2, places=9)
        f[::2, ::2] = mu * sine
        self.assertLess(balance(pair, f).item(), 1.e-12)
        f.zero_()
        pair[1] *= (1 - .5*dt*mu) / (1 + .5*dt*mu)
        self.assertLess(balance(pair, f).item(), 1.e-12)
        generator = torch.Generator().manual_seed(6)
        y = torch.randn(3, 32, 32, generator=generator, dtype=torch.float64, requires_grad=True)
        d = torch.randn(y.shape, generator=generator, dtype=torch.float64)
        grad, = torch.autograd.grad(balance(y, f), y)
        h = 1.e-5
        fd = (balance(y+h*d, f) - balance(y-h*d, f)) / (2*h)
        torch.testing.assert_close(fd, (grad*d).sum(), rtol=1.e-6, atol=1.e-9)

    def test_interface(self):
        def decoder(z, coords, _):
            return {"u": (z + 15 * coords[..., 2]).unsqueeze(-1)}

        # A spatially constant ramp takes one-unit steps inside the current
        # window and a two-unit step from previous frame 15 to current frame 8.
        old = torch.tensor(0., requires_grad=True)
        new = torch.tensor(9., requires_grad=True)
        f = torch.zeros(64, 64)
        loss = physical_loss(new, old, decoder, f, 1.)
        self.assertAlmostEqual(loss.item(), 2.5, places=5)
        loss.backward()
        self.assertIsNone(old.grad)
        self.assertAlmostEqual(new.grad.item(), 2., places=5)


    def test_sampler(self):
        # Cheap differentiable stand-in for the decoder. Exercise all seven
        # continuation windows without any download or archived test data.
        class LinearField:
            def encoder(self, x, **kwargs):
                return x.new_zeros((1, 256, 128)), None

            def decode(self, z, coords):
                amplitude = z[:, :1, :1]
                return amplitude * (1 + coords[..., -1:])

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            net = ConditionalFlowMatching(
                is_controlnet=True, backbone_type="dit_token",
                backbone_config=dict(input_dim=128, embed_dim=8, depth=1, num_heads=1))
            obs = np.where(table_mask("random"), 0., np.nan).astype(np.float32)
            force = np.zeros((64, 64), dtype=np.float32)
            with redirect_stderr(StringIO()), redirect_stdout(StringIO()):
                result = reconstruct(LinearField(), net.eval().requires_grad_(False),
                                     obs, force, steps=2, iterations=1)
            self.assertEqual(result.shape, obs.shape)
            self.assertTrue(np.isfinite(result).all())
