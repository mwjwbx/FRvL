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


class ReconstructionTest(TestCase):
    def test_mean_before_absolute_value(self):
        from frvl.diagnostics import mean_vorticity_error

        ref = np.zeros((1, 2, 3))
        pred = np.array([[[1, -1, 1], [-1, -3, 1]]])
        by_frame, score = mean_vorticity_error(ref, pred)
        np.testing.assert_array_equal(by_frame, [0, 2, 1])
        self.assertEqual(score, 1)
        with self.assertRaises(ValueError):
            mean_vorticity_error(ref, pred[..., :1])

    def test_aligned_interval_and_fluid_mask(self):
        from frvl.diagnostics import post_history_error

        ref = np.array([[9, 3, 4, 1], [2, 0, 0, 1]])
        pred = np.array([[0, 6, 4, 9], [2, 100, 90, 1]])
        score = post_history_error(ref, pred, history=1, frames=2, valid=[True, False])
        self.assertAlmostEqual(score, 3 / 5)
        for args in (dict(history=1, frames=4), dict(history=-1, frames=1),
                     dict(history=1, frames=2, valid=[False, True])):
            with self.assertRaises(ValueError):
                post_history_error(ref, pred, **args)

    def test_percentage_of_medians(self):
        from frvl.diagnostics import noise_response

        medians, delta = noise_response([[2, 1, 9], [1, 8, 1], [9, 2, 3]])
        np.testing.assert_array_equal(medians, [2, 1, 3])
        np.testing.assert_allclose(delta, [0, -50, 50])
        for errors in ([[0], [1]], [[1], [np.nan]], [[1], [-1]]):
            with self.assertRaises(ValueError):
                noise_response(errors)

    def test_wake_correction(self):
        from frvl.diagnostics import refine_wake_piv

        x = np.random.default_rng(11).normal(size=(5, 4, 50))
        sampled = np.arange(50) % 4 == 0
        y = refine_wake_piv(x, sampled)
        np.testing.assert_array_equal(x[..., sampled], y[..., sampled])
        # Differentiate the penalty directly for the unconstrained frames.
        second = y[..., 10:] - 2 * y[..., 5:-5] + y[..., :-10]
        residual = y - x
        residual[..., 10:] += 20 * second
        residual[..., 5:-5] -= 40 * second
        residual[..., :-10] += 20 * second
        np.testing.assert_allclose(residual[..., ~sampled], 0, atol=1e-11)
        np.testing.assert_array_equal(refine_wake_piv(x, sampled, weight=0), x)
        with self.assertRaises(ValueError):
            refine_wake_piv(x, sampled, lag=25)
