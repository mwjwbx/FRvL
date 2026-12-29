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

    def test_regional_spectrum_averages_power(self):
        from frvl.diagnostics import wake_region

        x = np.arange(16)
        y = np.sin(2 * np.pi * 3 * x / 16)
        # Opposite phases would cancel if averaged before computing spectra.
        w = (-1.0) ** np.arange(128)[:, None, None] * np.ones((1, 128, 1)) * y
        f, p, n = wake_region(w, 0.1)
        q, r, _, _ = wake(y, 0.1, 0.16, 0.67)
        self.assertEqual(n, 2501)
        np.testing.assert_allclose(f, q)
        np.testing.assert_allclose(p, r)
