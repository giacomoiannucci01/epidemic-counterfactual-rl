"""Covariance, common fluctuations, PF ancestry and forecast timing."""
from copy import deepcopy
import unittest

import numpy as np

from epidemic_rl.engine import Engine, START
from epidemic_rl.transmission import TransmissionProcess


class TransmissionTests(unittest.TestCase):
    def test_daily_innovation_covariance_and_zero_log_drift(self):
        process = TransmissionProcess(.10, .08)
        expected = np.full((3, 3), .01-.0064/3)
        np.fill_diagonal(expected, .01+2*.0064/3)
        np.testing.assert_allclose(process.covariance, expected, atol=1e-17, rtol=0)
        eps = process.innovations(200000, np.random.default_rng(19))
        np.testing.assert_allclose(eps.mean(axis=0), 0, atol=.0008, rtol=0)
        np.testing.assert_allclose(np.cov(eps, rowvar=False), expected, atol=.00015, rtol=0)
        # Removing the common shock leaves only a zero-sum age contrast.
        centered = eps-eps.mean(axis=1, keepdims=True)
        np.testing.assert_allclose(centered.sum(axis=1), 0, atol=3e-16, rtol=0)
        np.testing.assert_allclose(np.var(eps.mean(axis=1)), .01, atol=.00015, rtol=0)

    def test_both_country_prediction_paths_use_same_law_and_belgium_draws_are_unchanged(self):
        for country in ('england', 'belgium'):
            with self.subTest(country=country):
                engine = Engine(country); cloud = engine.initial_belief(16, 2026)
                r1, r2 = np.random.default_rng(31), np.random.default_rng(31)
                common = r1.normal(0, .1, (cloud.n, 1))
                ages = r1.normal(0, .08, (cloud.n, 3))
                ages -= ages.mean(axis=1, keepdims=True)
                expected = cloud.logq + (common + ages)
                engine.predict(cloud, engine.government_action(START), START, r2)
                np.testing.assert_array_equal(cloud.logq, expected)
                self.assertTrue(np.all(np.exp(cloud.logq) > 0))
                self.assertEqual(engine.model(START).xi, 1.)

    def test_resampling_preserves_every_particle_component(self):
        cloud = Engine('england').initial_belief(8,4)
        cloud.logq[:] = np.arange(24).reshape(8,3)/100-3
        before = deepcopy(cloud)
        indices = np.array([5,5,0,1,1,2,7,7])
        cloud.resample(indices)
        for key,value in cloud.particle_arrays():
            if key!='logw':
                np.testing.assert_array_equal(value,getattr(before,key)[indices])
        np.testing.assert_allclose(np.exp(cloud.logw),1/8,atol=1e-16,rtol=0)

    def test_zero_weight_particles_are_valid_without_resetting_weights(self):
        engine = Engine('england'); cloud = engine.initial_belief(8, 19)
        cloud.logw[:] = -np.inf
        cloud.logw[:2] = np.log([.6, .4])
        engine.assert_valid(cloud)
        np.testing.assert_array_equal(cloud.weights[2:], np.zeros(6))
        np.testing.assert_allclose(cloud.weights[:2], [.6, .4], atol=1e-16, rtol=0)
        for invalid in (-np.inf, np.inf, np.nan):
            broken = cloud.copy(); broken.logw[:] = invalid
            with self.assertRaisesRegex(RuntimeError, 'Nonfinite particle state'):
                engine.assert_valid(broken)



if __name__ == '__main__':
    unittest.main()
