"""Belgian manuscript interventions and the associated saved simulation."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from epidemic_rl.engine import Engine,study_calendar
from epidemic_rl.paths import ROOT
from epidemic_rl.saved import load_run


class BelgiumPolicy(unittest.TestCase):
    def test_decisions_six_and_seven_and_contact_cost(self):
        directory=ROOT/'reference/completed_runs/belgium/iter_10'
        policy=pd.read_csv(directory/'manuscript_actions.csv')
        decisions=pd.read_csv(directory/'manuscript_decisions.csv')
        columns=['a_0_44','a_45_64','a_65_plus']
        self.assertEqual(policy.date.tolist(),pd.date_range('2020-10-12','2021-01-15').strftime('%Y-%m-%d').tolist())
        self.assertEqual(decisions.days.tolist(),[14]*6+[12])
        np.testing.assert_array_equal(decisions.loc[5,columns].to_numpy(float),[.2,.2,.7])
        np.testing.assert_array_equal(decisions.loc[6,columns].to_numpy(float),[1.,.4,1.])
        engine=Engine('belgium')
        cost=sum(engine.contact_loss(row) for row in policy[columns].to_numpy())
        self.assertAlmostEqual(cost,61.520763228745956,places=10)
        self.assertAlmostEqual(decisions.social_cost.sum(),cost,places=10)
        self.assertEqual(study_calendar('belgium')['tail_days'],56)

    def test_saved_trajectory_covers_the_confirmed_policy_and_government_tail(self):
        daily,manifest,directory=load_run('belgium')
        policy=pd.read_csv(directory/'manuscript_actions.csv')
        columns=['a_0_44','a_45_64','a_65_plus']
        np.testing.assert_array_equal(daily.loc[daily.date.le('2021-01-15'),columns],policy[columns])
        government=pd.read_csv(directory/'government_actions.csv')
        tail=government.loc[government.date.between('2021-01-16','2021-03-12')]
        np.testing.assert_array_equal(daily.loc[daily.date.gt('2021-01-15'),columns],tail[columns])
        self.assertTrue(daily.loc[daily.date.gt('2021-01-15'),'social_cost'].eq(0.).all())
        summary=json.loads((directory/'replay_results.json').read_text())
        self.assertTrue(summary['original_clinical_replay_verified'])
        self.assertEqual(summary['deaths_in_period'],daily.deaths.sum())
        self.assertEqual(summary['icu_patient_days'],daily.icu_occupancy.sum())
        self.assertFalse(manifest['clinical_trajectories_edited'])

    def test_mismatched_policy_and_clinical_trajectory_are_rejected(self):
        _,manifest,directory=load_run('belgium')
        with tempfile.TemporaryDirectory() as output:
            folder=Path(output)
            (folder/'manuscript_daily.csv').write_bytes((directory/'manuscript_daily.csv').read_bytes())
            policy=pd.read_csv(directory/'manuscript_actions.csv')
            policy.loc[70,'a_65_plus']=.2
            policy.to_csv(folder/'manuscript_actions.csv',index=False)
            with patch('epidemic_rl.saved._saved_source',return_value=(manifest,folder)):
                with self.assertRaisesRegex(RuntimeError,'does not match the intervention'):
                    load_run('belgium')
