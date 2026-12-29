from unittest import TestCase
import numpy as np
from frvl.diagnostics import shells, wake


class SpectrumTest(TestCase):
    def test_phase_reversal(self):
        # Unit-amplitude transverse velocity with two periods across the box.
        x = np.arange(64) / 64
        omega = 4 * np.pi * np.cos(4 * np.pi * x)[:, None, None] * np.ones((1, 64, 2))
        k, e, p, err = shells(omega, -omega)
        np.testing.assert_allclose(p, e)
        self.assertAlmostEqual(e[k == 2].item(), 0.25)
        self.assertAlmostEqual(err[k == 2].item(), 2.0)

    def test_even_and_odd(self):
        for n in (149, 150):
            y = 2 + np.sin(2 * np.pi * 14 * np.arange(n) / n)
            f, p, peak, st = wake(y, 0.1, 0.16, 0.67)
            self.assertAlmostEqual(peak, 14 / (0.1 * n))
            self.assertAlmostEqual(st, peak * 0.16 / 0.67)
            w = np.hanning(n)
            self.assertAlmostEqual(
                p.sum() * f[1], np.sum((w * (y - y.mean())) ** 2) / np.sum(w * w)
            )
        with self.assertRaises(ValueError):
            wake(np.ones(150), 0.1, 0.16, 0.67)
