"""Numerical contracts for the shared three-setting counterfactual runner."""
from datetime import date
import unittest

import numpy as np
import pandas as pd

from epidemic_rl.engine import Engine, START, CONTROL_DAYS, study_calendar
from epidemic_rl.planning import RunConfig, Simulation, dual_update


class PaperProtocol(unittest.TestCase):
    def test_exact_published_mean_sd_feature_order_and_one_previous_action(self):
        for country in ('england', 'belgium', 'california'):
            with self.subTest(country=country):
                e = Engine(country)
                b = e.initial_belief(2, 73)
                b.logw[:] = np.log([.75, .25])
                b.logq[:] = np.log([[.02]*3, [.08]*3])
                history = [np.array([.2, .4, .7]), np.array([.7, 1., .4])]
                features = e.features(b, history, e.control_days/2, e.budget/4)
                names = e.feature_names()
                self.assertEqual(len(features), 41)
                for g, age in enumerate(e.ages):
                    self.assertEqual(names[12*g:12*g+6],
                        [f'{age}_{state}_mean' for state in ('S','E','I','H','U','q')])
                    self.assertEqual(names[12*g+6:12*g+12],
                        [f'{age}_{state}_std' for state in ('S','E','I','H','U','q')])
                    self.assertAlmostEqual(float(features[12*g+5]), .035/e.base.q, places=6)
                    self.assertAlmostEqual(float(features[12*g+11]), np.sqrt(.000675)/e.base.q, places=6)
                    for j, indices in enumerate(((0,), (1,2), (3,4), (5,), (6,))):
                        values = b.x[:, g, list(indices)].sum(axis=1)/e.population[g]
                        mean = .75*values[0]+.25*values[1]
                        sd = np.sqrt(.75*(values[0]-mean)**2+.25*(values[1]-mean)**2)
                        np.testing.assert_allclose(features[12*g+j], mean, rtol=2e-7)
                        np.testing.assert_allclose(features[12*g+6+j], sd, rtol=2e-7, atol=1e-10)
                np.testing.assert_array_equal(features[36:39], history[-1].astype('float32'))
                np.testing.assert_array_equal(features[39:], [.5, .75])

    def test_fixed_budgets_are_loaded_and_do_not_depend_on_action_calendar(self):
        expected = {'england':25.0645, 'belgium':61.713590902679336,
                    'california':44.34727716242544}
        for country, budget in expected.items():
            e = Engine(country)
            self.assertEqual(e.budget, budget)
            self.assertEqual(e.cost_scale, 1.)
            self.assertAlmostEqual(e.contact_loss(np.ones(3)), 0.)
            action = np.array([.2, .7, .4])
            c0 = e.home+e.nonhome
            lost = sum(e.population[g]*(c0[g,h]-e.contacts(action)[g,h])
                       for g in range(3) for h in range(3))
            denominator = sum(e.population[g]*c0[g,h] for g in range(3) for h in range(3))
            self.assertAlmostEqual(e.contact_loss(action), lost/denominator)

    def test_california_has_42_health_tail_days_and_no_tail_social_charge(self):
        e = Engine('california')
        calendar = study_calendar('california')
        self.assertEqual(calendar['control_days'], 98)
        self.assertEqual(calendar['tail_days'], 42)
        self.assertEqual(calendar['study_days'], 140)
        b = e.initial_belief(8, 41)
        t = e.sample_truth(b, np.random.default_rng(42))
        sim = Simulation(e, RunConfig.smoke('california'))
        _, _, _, _, rows, _ = sim.tail(t, b, np.random.default_rng(43),
                                       np.random.default_rng(44), collect=True)
        self.assertEqual([r['date'] for r in rows],
            pd.date_range('2021-01-18', '2021-02-28').strftime('%Y-%m-%d').tolist())
        self.assertTrue(all(r['social_cost'] == 0. for r in rows))

    def test_paired_daily_transmission_streams_survive_different_actions(self):
        for country in ('england', 'belgium', 'california'):
            e = Engine(country)
            b1 = e.initial_belief(8, 41); b2 = b1.copy()
            t1 = e.sample_truth(b1, np.random.default_rng(42)); t2 = t1.copy()
            rt1, rt2 = np.random.default_rng(43), np.random.default_rng(43)
            rp1, rp2 = np.random.default_rng(44), np.random.default_rng(44)
            for stamp in pd.date_range(START, periods=5):
                t1, b1, *_ = e.step_with_filter(t1,b1,np.ones(3),stamp.date(),rt1,rp1)
                t2, b2, *_ = e.step_with_filter(t2,b2,np.full(3,.2),stamp.date(),rt2,rp2)
                np.testing.assert_array_equal(t1.logq, t2.logq)
            self.assertFalse(np.array_equal(t1.x, t2.x))

    def test_research_iteration_counts_and_unbounded_nonnegative_dual_update(self):
        for country, iterations in [('england',10), ('belgium',10), ('california',25)]:
            self.assertEqual(RunConfig.research(country).outer_iterations, iterations)
        self.assertEqual(dual_update(5., 30., 30., .4, 1), (5., .4))
        self.assertEqual(dual_update(0., 0., 30., .4, 1), (0., .4))


if __name__ == '__main__':
    unittest.main()
