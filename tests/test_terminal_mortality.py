"""Country settings and terminal mortality in training and paired evaluation."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from epidemic_rl.engine import Engine, START, PAPER_HEALTH_REFERENCES
from epidemic_rl.paths import ROOT
from epidemic_rl import planning
from epidemic_rl.planning import RunConfig, Simulation, health_reward, pending_deaths


class TerminalMortality(unittest.TestCase):
    def test_country_settings_and_resampling_boundary(self):
        reference=ROOT/'reference/completed_runs'
        england=json.loads((reference/'england/iter_10/configuration.json').read_text())
        belgium=json.loads((reference/'belgium/iter_10/configuration.json').read_text())
        self.assertEqual(RunConfig.research('england').epochs_per_iteration,
                         england['planning']['epochs_per_iteration'])
        self.assertEqual(PAPER_HEALTH_REFERENCES['belgium'],tuple(belgium['health_denominators']))
        for profile in (RunConfig.smoke,RunConfig.research):
            self.assertEqual(profile('california').lambda0,.93)
        for country in ('england','belgium','california'):
            engine=Engine(country)
            for profile in (RunConfig.smoke,RunConfig.research):
                self.assertEqual(profile(country).epochs_per_iteration,3)
            self.assertEqual(engine.ess_threshold_fraction,.5)
            initial=engine.initial_belief(4,2026)
            for largest_weight,expected_resampling in ((.78,True),(.6,False)):
                belief=initial.subset(np.zeros(4,dtype=int))
                belief.logw[:]=np.log([largest_weight]+[(1-largest_weight)/3]*3)
                y=engine.observed.loc[np.datetime64(START),engine.obs_columns].to_numpy(float)
                diagnostic=engine.assimilate(belief,y,START,np.random.default_rng(42),'planning')
                self.assertEqual(diagnostic['resampled'],expected_resampling)
                self.assertEqual(diagnostic['ess_fraction']<.5,expected_resampling)
        self.assertEqual(Engine('england').ess_threshold_fraction,england['filter']['ess_target_fraction'])

    def test_conditional_pending_mortality_counts_only_active_compartments(self):
        engine=Engine('california')
        x=np.zeros((1,3,8),dtype=np.int64)
        x[0,:,0]=10000; x[0,:,7]=3000
        x[0,:,1:5]=[100,200,300,400]
        x[0,:,5]=50; x[0,:,6]=20
        truth=SimpleNamespace(x=x)
        model=engine.model(engine.end)
        community,ward,icu=engine.params.mortality_at(engine.end)
        expected=0.
        for age in range(3):
            hospital=(1-model.p_icu[age])*ward[age]+model.p_icu[age]*icu[age]
            infection=(1-model.p_hospital[age])*community[age]+model.p_hospital[age]*hospital
            expected+=1000*infection+50*hospital+20*icu[age]
        original=x.copy()
        self.assertAlmostEqual(pending_deaths(engine,truth),expected)
        np.testing.assert_array_equal(x,original)
        for country in ('england','belgium'):
            self.assertEqual(pending_deaths(Engine(country),truth),0.)
        x[:,:,1:7]=0
        self.assertEqual(pending_deaths(engine,truth),0.)

    @staticmethod
    def block(sim,truth,belief,*args,**kwargs):
        return truth,belief,1.,2.,0.,[],[]

    @staticmethod
    def tail(sim,truth,belief,*args,**kwargs):
        return truth,belief,4.,8.,[],[]

    def test_terminal_cost_enters_training_and_mc_once(self):
        engine=Engine('california');config=RunConfig.smoke('california')
        config.planning_particles=4
        context=dict(engine=engine,config=config,belief=engine.initial_belief(4,41),
                     seed=42,decision=6,history=[],spent=0.,lam=.5,references=(100.,200.),rollouts=1)
        with patch.object(Simulation,'block',self.block), patch.object(Simulation,'tail',self.tail), \
                patch.object(planning,'pending_deaths',return_value=17.) as terminal:
            with patch.object(planning,'_TRAIN',context):
                training=planning._training_episode((0,0))
            self.assertEqual(terminal.call_count,1)
            with patch.object(planning,'_MC',context):
                mc=planning._mc_action((0,0))
            self.assertEqual(terminal.call_count,2)
        expected=health_reward(22.,10.,0.,.5,(100.,200.),engine.budget,.5,reward_scale=98.)
        self.assertAlmostEqual(training['rows'][0][2],expected)
        self.assertAlmostEqual(mc['row']['mean_mc_return'],expected)

    def test_paired_evaluation_keeps_daily_and_terminal_deaths_separate(self):
        engine=Engine('california');config=RunConfig.smoke('california')
        config.deployment_particles=4;config.model_assistance=False
        with tempfile.TemporaryDirectory() as output:
            context=dict(engine=engine,config=config,belief=engine.initial_belief(4,41),
                         iteration=1,policies=[None]*7,checkpoint=Path(output))
            with patch.object(planning,'_EVAL',context), \
                    patch.object(planning,'select_mc',return_value=(0,[])), \
                    patch.object(Simulation,'block',self.block), patch.object(Simulation,'tail',self.tail), \
                    patch.object(planning,'pending_deaths',side_effect=[17.,23.]):
                result=planning._evaluate_policy(0)
        self.assertEqual(result['deaths_in_period'],11.)
        self.assertEqual(result['pending_expected_deaths_after_period'],17.)
        self.assertEqual(result['deaths_plus_pending'],28.)
        self.assertEqual(result['paired_government']['deaths_in_period'],140.)
        self.assertEqual(result['paired_government']['deaths_plus_pending'],163.)
        self.assertEqual(result['paired_difference_rl_minus_government']['deaths_plus_pending'],-135.)


if __name__=='__main__':
    unittest.main()
