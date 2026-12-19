"""Figures use the archived values, independently of training and simulation."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from epidemic_rl.engine import Engine
from epidemic_rl.paths import ROOT
from epidemic_rl.saved import load_run, reproduce


class FigureReproduction(unittest.TestCase):
    def test_original_clinical_series_and_iteration_mapping(self):
        for country,iteration,deaths,icu in [('england',10,53968,324538),
                ('belgium',10,10869,61506),('california',25,37862,344275)]:
            with self.subTest(country=country):
                daily,manifest,directory = load_run(country,iteration)
                self.assertEqual(daily.deaths.sum(),deaths)
                self.assertEqual(daily.icu_occupancy.sum(),icu)
                self.assertEqual(manifest['simulation_rerun'],country=='belgium')
                self.assertFalse(manifest['actions_edited'])
                if country=='belgium':
                    raw = pd.read_csv(directory/'manuscript_daily.csv')
                    for column in ('cases_0_39','cases_40_59','cases_60_plus','a_65_plus'):
                        np.testing.assert_array_equal(daily[column],raw[column])
                    self.assertEqual(manifest['source_iteration']+manifest['prior_iterations'],10)
                    original=pd.read_csv(directory/'rl_daily.csv')
                    self.assertEqual(original.deaths.sum(),10204)
                    self.assertEqual(original.icu.sum(),58791)

    def test_exact_five_figures_without_simulation_or_source_changes(self):
        before = {p:hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in (ROOT/'reference/completed_runs').rglob('*') if p.is_file()}
        expected = {
            'england':['england_iter10_actions_corrected','england_iter10_cases_RL_vs_real','england_iter10_mv_RL_vs_real'],
            'belgium':['cases_by_age'],'california':['california_iter25_actions']}
        with tempfile.TemporaryDirectory() as output, patch.object(Engine,'__init__',side_effect=AssertionError('Simulation invoked')):
            for country,names in expected.items():
                folder = Path(output)/country
                metadata = reproduce(country,folder)
                self.assertEqual(metadata['figures'],names)
                self.assertFalse(metadata['new_training_performed'])
                self.assertFalse(metadata['new_simulation_performed'])
                self.assertFalse(metadata['original_values_modified'])
                self.assertEqual({p.stem for p in folder.glob('*.png')},set(names))
                self.assertEqual({p.stem for p in folder.glob('*.pdf')},set(names))
            england = Path(output)/'england'
            table = pd.read_csv(england/'england_results.csv').set_index('quantity')
            self.assertTrue(table.matches_reported_precision.all())
            self.assertEqual(table.loc['deaths_in_period','rl_iteration_10'],53968)
            self.assertEqual(table.loc['icu_patient_days','rl_iteration_10'],324538)
            self.assertAlmostEqual(table.loc['social_cost_original_units','rl_iteration_10'],24.713910799268326)
            report = json.loads((england/'reproduction.json').read_text())
            self.assertEqual(report['source']['control_end'],'2021-01-15')
            self.assertIn('configuration.json',report['source']['original_configuration_files'])
            raw,_,directory = load_run('england')
            values = pd.read_csv(england/'cases_figure_data.csv')
            native = raw.loc[raw.date.le('2021-01-31')]
            for age in ('0_44','45_64','65_plus'):
                np.testing.assert_allclose(values['cases_'+age+'_rl'],native['cases_'+age],rtol=1e-14)
            government = pd.read_csv(directory/'government_daily.csv')
            interventions = pd.read_csv(england/'actions_figure_data.csv')
            self.assertEqual(len(interventions),96)
            for age in ('0_44','45_64','65_plus'):
                np.testing.assert_array_equal(interventions['a_'+age+'_historical'],government['a_'+age])
        after = {p:hashlib.sha256(p.read_bytes()).hexdigest() for p in before}
        self.assertEqual(before,after)

    def test_source_checksum_failure_prevents_reproduction(self):
        _,manifest,directory = load_run('england')
        modified = dict(manifest)
        modified['files_sha256'] = {'paper_daily.csv':'0'*64}
        original_read = Path.read_text
        def read(path,*args,**kwargs):
            return json.dumps(modified) if path==directory/'manifest.json' else original_read(path,*args,**kwargs)
        with patch.object(Path,'read_text',read):
            with self.assertRaisesRegex(RuntimeError,'checksum differs'):
                load_run('england')

    def test_unsupported_iterations_are_not_relabelled(self):
        for iteration in (1,9,11):
            with self.assertRaises(FileNotFoundError):
                load_run('england',iteration)

    def test_california_literal_parameters_match_the_calibrated_source(self):
        from epidemic_rl.parameters_california import PROFILE
        self.assertEqual(PROFILE,json.loads((ROOT/'data/california/model_parameters.json').read_text()))
