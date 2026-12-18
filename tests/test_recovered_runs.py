"""Recovered outputs, source identity and reward accounting."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from epidemic_rl.engine import Engine
from epidemic_rl.planning import Experiment, RunConfig, Simulation, health_reward
from epidemic_rl.saved import load_run, evaluate_policy


class RecoveredRuns(unittest.TestCase):
    def test_original_clinical_totals_and_iteration_mapping(self):
        cases = [('england',1,33864,150432),('england',10,72161,324538),
                 ('belgium',10,10204,58791),('california',25,37862,344275)]
        for country,iteration,deaths,icu in cases:
            with self.subTest(country=country,iteration=iteration):
                daily,manifest,_ = load_run(country,iteration)
                self.assertEqual(daily.deaths.sum(),deaths)
                self.assertEqual(daily.icu_occupancy.sum(),icu)
                self.assertFalse(manifest.get('actions_edited',False))
                self.assertFalse(manifest['clinical_trajectories_edited'])
        _,manifest,_ = load_run('belgium',10)
        self.assertEqual(manifest['source_iteration']+manifest['prior_iterations'],10)
        daily,_,_=load_run('belgium',10)
        self.assertTrue((daily.loc[daily.date.between('2020-12-21','2021-01-03'),'a_65_plus']==.7).all())
        self.assertAlmostEqual(daily.social_cost.sum(),61.520763228745956)

    def test_missing_iterations_are_not_relabelled(self):
        with self.assertRaises(FileNotFoundError):
            load_run('england',9)

    def test_reward_scale_is_separate_from_country_calendar(self):
        for country,scale in [('england',96.),('belgium',96.),('california',98.)]:
            engine = Engine(country)
            expected = -scale*(.5*2/100+.5*3/200+.8*5/engine.budget)
            actual = health_reward(2,3,5,.8,(100,200),engine.budget,.5,reward_scale=engine.reward_scale)
            self.assertAlmostEqual(actual,expected)

    def test_supplied_health_references_survive_separate_baseline_and_resume(self):
        config = RunConfig.smoke('england')
        config.deployment_particles = 8
        config.health_references = (72856.,468700.)
        def block(sim,truth,belief,*args,**kwargs):
            return truth,belief,1.,2.,0.,[],[]
        with tempfile.TemporaryDirectory() as output:
            experiment = Experiment('england',config,Path(output))
            with patch.object(Simulation,'block',block):
                summary = experiment.government_reference()
            self.assertEqual(experiment.references,config.health_references)
            self.assertEqual(summary['simulated_health_denominators'],(152.,304.))
            self.assertEqual(summary['health_denominator_source'],'supplied fixed references')
            experiment.references = None
            experiment.government_reference()
            self.assertEqual(experiment.references,config.health_references)

    def test_invalid_health_references_are_rejected(self):
        for values in [(0.,1.),(1.,np.inf),(1.,),(1.,np.nan)]:
            config = RunConfig()
            config.health_references = values
            with self.assertRaisesRegex(ValueError,'Health references'):
                config.validate()

    def test_policy_evaluation_uses_supplied_senior_action_and_government_tail(self):
        config = RunConfig.smoke('belgium')
        config.deployment_particles = 4
        config.eval_episodes = 1
        config.seed = 2026
        with tempfile.TemporaryDirectory() as output:
            summary = evaluate_policy('belgium',output,config,10)
            daily = pd.read_csv(Path(output)/'policy_daily.csv')
            action = daily.loc[daily.date.between('2020-12-21','2021-01-03'),'a_65_plus']
            self.assertEqual(len(action),14)
            self.assertTrue(action.eq(.7).all())
            self.assertAlmostEqual(summary['mean_social_cost'],61.520763228745956)
            tail = daily.loc[daily.date.ge('2021-01-16')]
            self.assertEqual(len(tail),56)
            self.assertTrue(tail.social_cost.eq(0.).all())


if __name__ == '__main__':
    unittest.main()
