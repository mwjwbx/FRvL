"""Blind forecast boundaries and scoring."""

from unittest import TestCase

import numpy as np

from frvl.extrapolate import META, observation, relative


class ForecastTest(TestCase):
    def test_future_is_completely_hidden(self):
        history = np.arange(1024 * 16, dtype=np.float32).reshape(1024, 16)
        obs = observation(history, 50).numpy()[0]
        self.assertEqual(obs.shape, (1024, 66))
        self.assertTrue(np.isnan(obs[:, 16:]).all())
        self.assertTrue(np.isfinite(obs[:, :16]).all())
        expected = (history - META["norm"]["mean"]) / META["norm"]["std"]
        np.testing.assert_array_equal(obs[:, :16], expected)

    def test_reject_future_as_input(self):
        with self.assertRaises(ValueError):
            observation(np.ones((1024, 66)), 50)

    def test_space_time_norm(self):
        target = np.array([[3.0, 4.0]])
        self.assertAlmostEqual(relative(np.array([[3.0, 5.0]]), target), 0.2)
