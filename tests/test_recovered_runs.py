"""Saved outputs and fixed health normalisation contracts."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from epidemic_rl.engine import Engine, PAPER_HEALTH_REFERENCES
from epidemic_rl.planning import Experiment, RunConfig, Simulation, health_reward


class RecoveredRuns(unittest.TestCase):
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
