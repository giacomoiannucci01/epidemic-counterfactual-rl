"""Country-specific control periods and common government health tails."""
from datetime import date, timedelta
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from epidemic_rl.engine import (Engine, PAPER_BUDGETS, START, CONTROL_DAYS, CONTROL_END,
    DECISION_LENGTHS, TAIL_START, TAIL_DAYS, END, STUDY_DAYS, study_calendar, ROOT)
from epidemic_rl.planning import RunConfig, Simulation, Experiment


class ControlCalendar(unittest.TestCase):
    def test_runtime_and_saved_exports_have_the_original_calendars(self):
        for country,iteration,durations,tail_days in (
                ('england',10,[14]*6+[12],56),
                ('belgium',10,[14]*6+[12],56),
                ('california',25,[14]*7,42)):
            with self.subTest(country=country):
                calendar=study_calendar(country)
                source=ROOT/'reference/completed_runs'/country/f'iter_{iteration:02d}'/'manifest.json'
                saved=json.loads(source.read_text())
                for key in ('control_start','control_end','study_end'):
                    self.assertEqual(calendar[key],saved[key])
                self.assertEqual(calendar['decision_lengths'],durations)
                self.assertEqual(calendar['control_days'],sum(durations))
                self.assertEqual(calendar['tail_days'],tail_days)

    def test_effective_configuration_is_saved_before_training(self):
        for country in ('england','belgium','california'):
            config=RunConfig.smoke(country);config.deployment_particles=4
            with self.subTest(country=country),tempfile.TemporaryDirectory() as output:
                experiment=Experiment(country,config,Path(output))
                settings=json.loads((Path(output)/'experiment_configuration.json').read_text())
                self.assertEqual(settings['calendar'],study_calendar(country))
                self.assertEqual(settings['reward_scale'],experiment.engine.reward_scale)
                self.assertEqual(settings['config']['seed'],config.seed)
                self.assertEqual(settings['code_sha256'],experiment.code_digest)

    def test_96_day_control_and_56_day_tail_partition_study(self):
        self.assertEqual(DECISION_LENGTHS,(14,)*6+(12,))
        self.assertEqual(CONTROL_DAYS,96)
        self.assertEqual(CONTROL_END,date(2021,1,15))
        self.assertEqual(TAIL_START,date(2021,1,16))
        self.assertEqual(TAIL_DAYS,56)
        self.assertEqual(STUDY_DAYS,152)
        control=[]
        for decision,duration in enumerate(DECISION_LENGTHS):
            start=START+timedelta(days=sum(DECISION_LENGTHS[:decision]))
            control.extend(start+timedelta(days=j) for j in range(duration))
        tail=[timestamp.date() for timestamp in pd.date_range(TAIL_START,END)]
        self.assertEqual(control[-12:],[timestamp.date() for timestamp in pd.date_range('2021-01-04','2021-01-15')])
        self.assertEqual(control+tail,[timestamp.date() for timestamp in pd.date_range(START,END)])
        self.assertEqual(len(set(control+tail)),152)
        self.assertEqual(study_calendar()['decision_lengths'],[14]*6+[12])

    def test_country_time_feature_and_fixed_budget(self):
        for country in ('england','belgium','california'):
            with self.subTest(country=country):
                engine=Engine(country);belief=engine.initial_belief(8,2026)
                index=engine.feature_names().index('remaining_control_fraction')
                self.assertEqual(engine.features(belief,[],engine.control_days,0)[index],1.)
                np.testing.assert_allclose(engine.features(belief,[],14,0)[index],14/engine.control_days,rtol=1e-7)
                self.assertEqual(engine.features(belief,[],0,0)[index],0.)
                self.assertEqual(engine.budget,PAPER_BUDGETS[country])
                self.assertEqual(engine.cost_scale,1.)

    def test_last_decision_and_government_tail_follow_each_country_calendar(self):
        for country,control_days,tail_days,control_end,tail_start,study_end in (
                ('england',12,56,'2021-01-15','2021-01-16','2021-03-12'),
                ('belgium',12,56,'2021-01-15','2021-01-16','2021-03-12'),
                ('california',14,42,'2021-01-17','2021-01-18','2021-02-28')):
            with self.subTest(country=country):
                engine=Engine(country);config=RunConfig.smoke(country)
                belief=engine.initial_belief(8,2026)
                truth=engine.sample_truth(belief,np.random.default_rng(10))
                rng_t=np.random.default_rng(11);rng_p=np.random.default_rng(12)
                sim=Simulation(engine,config)
                action=np.array([.4,.7,.2])
                with patch.object(engine,'step_with_filter',wraps=engine.step_with_filter) as spy:
                    truth,belief,_,_,_,control,_=sim.block(truth,belief,action,date(2021,1,4),
                        engine.decision_lengths[-1],rng_t,rng_p,collect=True)
                    _,_,_,_,tail,_=sim.tail(truth,belief,rng_t,rng_p,collect=True)
                self.assertEqual(len(control),control_days);self.assertEqual(len(tail),tail_days)
                self.assertEqual(control[-1]['date'],control_end)
                self.assertEqual(tail[0]['date'],tail_start)
                self.assertEqual(tail[-1]['date'],study_end)
                self.assertTrue(all(row['social_cost']>0 for row in control))
                self.assertTrue(all(row['social_cost']==0 for row in tail))
                self.assertEqual(engine.counters['planning']['pf_updates'],control_days+tail_days)
                self.assertEqual([call.args[3] for call in spy.call_args_list],
                                 [t.date() for t in pd.date_range('2021-01-04',study_end)])
                for call in spy.call_args_list[:control_days]:
                    np.testing.assert_array_equal(call.args[2],action)
                for call in spy.call_args_list[control_days:]:
                    np.testing.assert_array_equal(call.args[2],engine.government_action(call.args[3]))


if __name__=='__main__':unittest.main()
