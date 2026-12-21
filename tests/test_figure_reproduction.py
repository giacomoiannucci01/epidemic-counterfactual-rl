"""Figures use the archived values, independently of training and simulation."""
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from epidemic_rl.engine import Engine
from epidemic_rl.paths import ROOT
from epidemic_rl.saved import load_run, reproduce


class FigureReproduction(unittest.TestCase):
    def test_unlisted_tail_from_an_earlier_extraction_is_ignored(self):
        expected,manifest,source=load_run('england',10)
        with tempfile.TemporaryDirectory() as output:
            reference=Path(output)/'reference/completed_runs'
            directory=reference/'england/iter_10'
            shutil.copytree(source,directory)
            shutil.copy2(ROOT/'reference/completed_runs/index.json',reference/'index.json')
            old_tail=ROOT/'reference/completed_runs/england/iter_01/rl_tail_daily.csv'
            shutil.copy2(old_tail,directory/'rl_tail_daily.csv')
            self.assertNotIn('rl_tail_daily.csv',manifest['files_sha256'])
            with patch('epidemic_rl.saved.ROOT',Path(output)):
                actual,_,_=load_run('england',10)
            pd.testing.assert_frame_equal(actual,expected)
            self.assertEqual(len(actual),152)
            self.assertEqual(actual.deaths.sum(),53968)

    def test_original_clinical_series_and_iteration_mapping(self):
        for country,iteration,deaths,icu in [('england',10,53968,324538),
                ('belgium',10,10869,61506),('california',25,37862,344275)]:
            with self.subTest(country=country):
                daily,manifest,directory = load_run(country,iteration)
                self.assertEqual(daily.deaths.sum(),deaths)
                self.assertEqual(daily.icu_occupancy.sum(),icu)
                self.assertEqual(manifest['simulation_rerun'],country=='belgium')
                self.assertFalse(manifest['actions_edited'])
                if country=='england':
                    self.assertEqual(manifest['reproduction_daily_file'],'rl_daily.csv')
                    self.assertEqual(manifest['source_outcomes']['deaths_in_period'],53968)
                    source=pd.read_csv(directory/'rl_daily.csv')
                    self.assertEqual(len(source),152)
                    self.assertEqual(source.new_deaths_total.sum(),53968)
                    pd.testing.assert_frame_equal(pd.read_csv(directory/'government_actions.csv'),
                                                  pd.read_csv(ROOT/'data/england/government_actions.csv'))
                    government=pd.read_csv(directory/'government_actions.csv')
                    columns=['a_0_44','a_45_64','a_65_plus']
                    tail=daily.loc[daily.date.gt(manifest['control_end']),['date']+columns]
                    expected=government.loc[government.date.gt(manifest['control_end']),['date']+columns]
                    np.testing.assert_array_equal(tail.to_numpy(),expected.to_numpy())
                    for obsolete in ('paper_daily.csv','rl_tail_daily.csv','rl_summary.json',
                                     'government_daily.csv','government_tail_daily.csv',
                                     'government_reference.json','government_summary.json'):
                        self.assertFalse((directory/obsolete).exists())
                if country=='belgium':
                    raw = pd.read_csv(directory/'manuscript_daily.csv')
                    for column in ('cases_0_39','cases_40_59','cases_60_plus','a_65_plus'):
                        np.testing.assert_array_equal(daily[column],raw[column])
                    self.assertEqual(manifest['source_iteration']+manifest['prior_iterations'],10)
                    for obsolete in ('rl_daily.csv','rl_decisions.csv','paper_cases.csv'):
                        self.assertFalse((directory/obsolete).exists())

    def test_exact_five_figures_without_simulation_or_source_changes(self):
        before = {p:hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in (ROOT/'reference/completed_runs').rglob('*') if p.is_file()}
        expected = {
            'england':['england_iter10_actions','england_iter10_cases_RL_vs_real','england_iter10_mv_RL_vs_real'],
            'belgium':['cases_by_age'],'california':['california_iter25_actions']}
        with tempfile.TemporaryDirectory() as output, patch.object(Engine,'__init__',side_effect=AssertionError('Simulation invoked')):
            for country,names in expected.items():
                folder = Path(output)/country
                folder.mkdir()
                (folder/'reproduction.json').write_text('{}\n')
                if country=='england':
                    for stem in ('england_iter10_actions_corrected','actions_saved_policy','actions_government_vs_rl'):
                        for extension in ('png','pdf'):
                            (folder/f'{stem}.{extension}').write_bytes(b'obsolete')
                self.assertEqual(reproduce(country,folder),folder)
                self.assertEqual({p.suffix for p in folder.iterdir()},{'.csv','.png','.pdf'})
                self.assertEqual({p.stem for p in folder.glob('*.png')},set(names))
                self.assertEqual({p.stem for p in folder.glob('*.pdf')},set(names))
            england = Path(output)/'england'
            table = pd.read_csv(england/'england_results.csv').set_index('quantity')
            self.assertTrue(table.matches_reported_precision.all())
            self.assertEqual(table.loc['deaths_in_period','rl_iteration_10'],53968)
            self.assertEqual(table.loc['icu_patient_days','rl_iteration_10'],324538)
            self.assertAlmostEqual(table.loc['social_cost_original_units','rl_iteration_10'],24.713910799268326)
            raw,manifest,directory = load_run('england')
            self.assertEqual(manifest['control_end'],'2021-01-15')
            self.assertIn('configuration.json',manifest['original_configuration_files'])
            values = pd.read_csv(england/'cases_figure_data.csv')
            native = raw.loc[raw.date.le('2021-01-31')]
            for age in ('0_44','45_64','65_plus'):
                np.testing.assert_allclose(values['cases_'+age+'_rl'],native['cases_'+age],rtol=1e-14)
            ventilation=pd.read_csv(england/'ventilation_figure_data.csv')
            np.testing.assert_array_equal(ventilation.mv_beds_all_ages_rl,native.mv_beds_all_ages)
            government = pd.read_csv(directory/'government_actions.csv').query("date <= '2021-01-15'")
            interventions = pd.read_csv(england/'actions_figure_data.csv')
            self.assertEqual(len(interventions),96)
            for age in ('0_44','45_64','65_plus'):
                np.testing.assert_array_equal(interventions['a_'+age+'_historical'],government['a_'+age])
            np.testing.assert_array_equal(interventions.iloc[0][['a_0_44_historical','a_45_64_historical','a_65_plus_historical']].to_numpy(float),[.878,.927,.868])
            np.testing.assert_array_equal(interventions.loc[interventions.date.eq('2021-01-05'),['a_0_44_historical','a_45_64_historical','a_65_plus_historical']].to_numpy(),[[.056,.785,.526]])
            np.testing.assert_array_equal(interventions.loc[interventions.date.eq('2021-01-06'),['a_0_44_historical','a_45_64_historical','a_65_plus_historical']].to_numpy(),[[.059,.786,.248]])
            belgium=pd.read_csv(Path(output)/'belgium/cases_figure_data.csv')
            original=pd.read_csv(ROOT/'reference/completed_runs/belgium/iter_10/manuscript_daily.csv')
            original=original.loc[original.date.le('2021-01-15')]
            self.assertEqual(len(belgium),96)
            for age in ('0_39','40_59','60_plus'):
                np.testing.assert_array_equal(belgium['cases_'+age+'_rl'],original['reported_cases_simulated_'+age])
            self.assertEqual(belgium.cases_0_39_rl.max(),15590.)
            california=pd.read_csv(Path(output)/'california/actions_figure_data.csv')
            raw,_,directory=load_run('california')
            raw=raw.loc[raw.date.le('2021-01-17')]
            government=pd.read_csv(directory/'government_actions.csv').query("date <= '2021-01-17'")
            self.assertEqual(len(california),98)
            for age in ('0_49','50_64','65_plus'):
                np.testing.assert_array_equal(california['a_'+age+'_rl'],raw['a_'+age])
                np.testing.assert_array_equal(california['a_'+age+'_historical'],government['a_'+age])
        after = {p:hashlib.sha256(p.read_bytes()).hexdigest() for p in before}
        self.assertEqual(before,after)

    def test_england_first_iteration_uses_the_same_government_calendar(self):
        with tempfile.TemporaryDirectory() as output, patch.object(Engine,'__init__',side_effect=AssertionError('Simulation invoked')):
            folder=Path(output)
            for stem in ('england_iter01_actions_corrected','actions_saved_policy','actions_government_vs_rl'):
                for extension in ('png','pdf'):
                    (folder/f'{stem}.{extension}').write_bytes(b'obsolete')
            (folder/'saved_analysis_manifest.json').write_text('{}\n')
            reproduce('england',folder,1)
            self.assertEqual({p.name for p in folder.iterdir()},
                             {'england_iter01_actions.png','england_iter01_actions.pdf','actions_figure_data.csv'})
            plotted=pd.read_csv(folder/'actions_figure_data.csv')
            self.assertEqual(len(plotted),96)
            daily,_,_=load_run('england',1)
            government=pd.read_csv(ROOT/'data/england/government_actions.csv').query("date <= '2021-01-15'")
            for age in ('0_44','45_64','65_plus'):
                np.testing.assert_array_equal(plotted['a_'+age+'_historical'],government['a_'+age])
                np.testing.assert_array_equal(plotted['a_'+age+'_rl'],daily.loc[daily.date.le('2021-01-15'),'a_'+age])
            np.testing.assert_array_equal(plotted.iloc[0][['a_0_44_historical','a_45_64_historical','a_65_plus_historical']].to_numpy(float),[.878,.927,.868])

    def test_source_checksum_failure_prevents_reproduction(self):
        _,manifest,directory = load_run('england')
        modified = dict(manifest)
        modified['files_sha256'] = {manifest['reproduction_daily_file']:'0'*64}
        original_read = Path.read_text
        def read(path,*args,**kwargs):
            return json.dumps(modified) if path==directory/'manifest.json' else original_read(path,*args,**kwargs)
        with patch.object(Path,'read_text',read):
            with self.assertRaisesRegex(RuntimeError,'checksum differs'):
                load_run('england')

    def test_unsupported_iterations_are_not_relabelled(self):
        for iteration in (0,9,11):
            with self.assertRaises(FileNotFoundError):
                load_run('england',iteration)

    def test_california_literal_parameters_match_the_calibrated_source(self):
        from epidemic_rl.parameters_california import PROFILE
        self.assertEqual(PROFILE,json.loads((ROOT/'data/california/model_parameters.json').read_text()))
