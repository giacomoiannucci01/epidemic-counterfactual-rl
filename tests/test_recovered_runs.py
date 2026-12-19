"""Recovered outputs, source identity and reward accounting."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from epidemic_rl.engine import Engine, PAPER_HEALTH_REFERENCES
from epidemic_rl.planning import Experiment, RunConfig, Simulation, health_reward
from epidemic_rl.saved import load_run, load_policy, evaluate_policy


class RecoveredRuns(unittest.TestCase):
    def test_original_clinical_totals_and_iteration_mapping(self):
        cases = [('england',1,25471,150432),('england',10,53968,324538),
                 ('california',25,37862,344275)]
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
        self.assertEqual(daily.deaths.sum(),38691)
        self.assertEqual(daily.icu_occupancy.sum(),261436)
        self.assertAlmostEqual(daily.social_cost.sum(),61.83450368392643)
        self.assertTrue((daily.loc[daily.date.between('2020-12-21','2021-01-03'),'a_65_plus']==.7).all())
        self.assertEqual(manifest['analysis_kind'],'fixed_policy_replay')
        self.assertEqual(manifest['source_outcomes']['deaths_in_period'],10204)
        self.assertEqual(manifest['source_outcomes']['icu_patient_days'],58791)
        self.assertFalse(manifest['archived_closed_loop_meets_budget'])
        self.assertEqual(manifest['control_end'],'2021-01-17')
        self.assertEqual(manifest['archived_control_end'],'2021-01-15')
        self.assertNotEqual(daily.icu_occupancy.sum(),58791)

    def test_missing_iterations_are_not_relabelled(self):
        with self.assertRaises(FileNotFoundError):
            load_run('england',9)

    def test_reward_scale_is_separate_from_country_calendar(self):
        for country,scale in [('england',98.),('belgium',98.),('california',98.)]:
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
            engine = Engine('belgium')
            policy,_,_ = load_policy('belgium',10)
            expected = sum(engine.contact_loss(row) for row in policy.to_numpy())
            self.assertAlmostEqual(summary['mean_social_cost'],expected)
            self.assertFalse(summary['fixed_policy_within_budget'])
            tail = daily.loc[daily.date.ge('2021-01-18')]
            self.assertEqual(len(tail),54)
            self.assertTrue(tail.social_cost.eq(0.).all())

    def test_default_normalisers_are_fixed_even_when_simulated_baseline_differs(self):
        config = RunConfig.smoke('belgium')
        config.deployment_particles = 4
        def block(sim,truth,belief,*args,**kwargs):
            return truth,belief,1.,2.,0.,[],[]
        with tempfile.TemporaryDirectory() as output:
            experiment = Experiment('belgium',config,Path(output))
            with patch.object(Simulation,'block',block):
                result = experiment.government_reference()
            self.assertEqual(experiment.references,PAPER_HEALTH_REFERENCES['belgium'])
            self.assertNotEqual(experiment.references,result['simulated_health_denominators'])

    def test_reproduction_rejects_mismatched_policy_instead_of_overwriting_actions(self):
        original,manifest,_ = load_run('belgium',10)
        with tempfile.TemporaryDirectory() as output:
            folder = Path(output)
            original.to_csv(folder/'analysis_daily.csv',index=False)
            columns = ['a_0_44','a_45_64','a_65_plus']
            actions = original.loc[original.date.le(manifest['control_end']),['date']+columns].copy()
            actions.loc[0,'a_65_plus'] = .7
            actions.to_csv(folder/'policy_actions.csv',index=False)
            with patch('epidemic_rl.saved._saved_source',return_value=(manifest,folder)):
                with self.assertRaisesRegex(RuntimeError,'does not match the supplied policy'):
                    load_run('belgium',10)


if __name__ == '__main__':
    unittest.main()
