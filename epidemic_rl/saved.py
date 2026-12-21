"""Regenerate the five manuscript figures from verified saved outputs."""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

from .engine import COUNTRY_AGES
from .paths import ROOT
from .plotting import actions_figure, cases_figure, occupancy_figure


def _saved_source(country, iteration=None):
    reference = ROOT/'reference/completed_runs'
    settings = json.loads((reference/'index.json').read_text())[country]
    iteration = settings['default_iteration'] if iteration is None else iteration
    if iteration not in settings['available_iterations']:
        raise FileNotFoundError(f'No quick reproduction for {country} iteration {iteration}. '
                                'See reference/completed_runs/index.json.')
    directory = reference/country/f'iter_{iteration:02d}'
    manifest = json.loads((directory/'manifest.json').read_text())
    for name,expected in manifest['files_sha256'].items():
        if hashlib.sha256((directory/name).read_bytes()).hexdigest()!=expected:
            raise RuntimeError(f'Saved source checksum differs: {directory/name}')
    return manifest,directory


def load_run(country, iteration=None):
    manifest,directory = _saved_source(country,iteration)
    name = manifest.get('reproduction_daily_file','rl_daily.csv')
    daily = pd.read_csv(directory/name)
    if name=='rl_daily.csv' and 'rl_tail_daily.csv' in manifest['files_sha256']:
        daily = pd.concat([daily,pd.read_csv(directory/'rl_tail_daily.csv')],ignore_index=True)
    if country=='england':
        daily = daily.rename(columns={'new_deaths_total':'deaths','true_U_total':'icu_occupancy',
                                       'social_contact_loss_original_units':'social_cost'})
    elif country=='belgium':
        daily = daily.rename(columns={'icu':'icu_occupancy','daily_social_cost':'control_social_cost'})
        daily['social_cost'] = daily['control_social_cost']
    expected_dates = pd.date_range(manifest['control_start'],manifest['study_end']).strftime('%Y-%m-%d').tolist()
    if daily.date.tolist()!=expected_dates:
        raise RuntimeError(f'Saved {country} iteration {manifest["iteration"]} trajectory has missing or repeated '
                           f'calendar dates: expected {len(expected_dates)} daily rows from '
                           f'{expected_dates[0]} through {expected_dates[-1]}, found {len(daily)}')
    if manifest.get('reproduction_policy_file'):
        policy=pd.read_csv(directory/manifest['reproduction_policy_file'])
        columns=['a_'+age for age in COUNTRY_AGES[country]]
        control=daily.loc[daily.date.le(manifest['control_end'])]
        if policy.date.tolist()!=control.date.tolist() or not np.array_equal(
                policy[columns].to_numpy(),control[columns].to_numpy()):
            raise RuntimeError('Saved clinical trajectory does not match the intervention sequence')
    expected = manifest.get('reproduction_outcomes',manifest['source_outcomes'])
    totals = {'deaths_in_period':daily.deaths.sum(),
              'icu_patient_days':daily.icu_occupancy.sum(),
              'social_cost_original_units':daily.loc[daily.date.le(manifest['control_end']),'social_cost'].sum()}
    for key,value in totals.items():
        if not np.isclose(value,expected[key],rtol=0,atol=1e-8):
            raise RuntimeError(f'Saved {key} differs from its verified summary')
    return daily,manifest,directory


def _plot_data(rl,observed,columns,start,end):
    """Export the plotted columns without interpolation, scaling or alignment."""
    left = rl.loc[rl.date.between(start,end),['date']+columns]
    right = observed.loc[observed.date.between(start,end),['date']+columns]
    result = left.merge(right,on='date',suffixes=('_rl','_historical'),validate='one_to_one')
    if result.date.tolist()!=left.date.tolist():
        raise RuntimeError('Historical observations do not cover the plotted dates')
    if result.isna().any().any():
        raise RuntimeError('Missing values in figure inputs')
    return result


def _england_results(daily,manifest,directory,output):
    reference = json.loads((directory/'manuscript_reference.json').read_text())
    government = reference['government']
    observed = pd.read_csv(ROOT/'data/england/deaths_total.csv')
    observed_deaths = observed.loc[observed.date.between(manifest['control_start'],manifest['study_end']),'deaths_total'].sum()
    if observed_deaths!=government['deaths_in_period']:
        raise RuntimeError('Observed mortality differs from the manuscript reference')
    values = {'deaths_in_period':float(daily.deaths.sum()),
        'icu_patient_days':float(daily.icu_occupancy.sum()),
        'social_cost_original_units':float(daily.loc[daily.date.le(manifest['control_end']),'social_cost'].sum())}
    alpha = reference['alpha']
    values['normalised_health_burden'] = (alpha*values['deaths_in_period']/government['deaths_in_period']
        +(1-alpha)*values['icu_patient_days']/government['icu_patient_days'])
    values['reward_over_c'] = (-values['normalised_health_burden']
        -manifest['lambda']*values['social_cost_original_units']/government['social_cost_original_units'])
    gov = {**government,'normalised_health_burden':1.,'reward_over_c':-1.-manifest['lambda']}
    rows = []
    for key,value in values.items():
        digits = reference['reported_decimal_places'][key]
        target = reference['rl'][key]
        matches = round(value,digits)==round(target,digits)
        if not matches:
            raise RuntimeError(f'England {key} does not reproduce the manuscript precision')
        rows.append({'quantity':key,'government_reference':gov[key],'rl_iteration_10':value,
                     'paper_rl':target,'matches_reported_precision':matches})
    pd.DataFrame(rows).to_csv(output/'england_results.csv',index=False)


def reproduce(country,output,iteration=None):
    daily,manifest,directory = load_run(country,iteration)
    output = Path(output);output.mkdir(parents=True,exist_ok=True)
    iteration = manifest['iteration']
    figures = manifest['manuscript_figure_files']
    plot_end = manifest.get('plot_end',manifest['control_end'])
    if country=='belgium' or (country=='england' and len(figures)>1):
        observed = pd.read_csv(ROOT/'data'/country/'pf_observations.csv')
        ages = ('0_44','45_64','65_plus') if country=='england' else ('0_39','40_59','60_plus')
        name = figures[1] if country=='england' else figures[0]
        columns=manifest.get('cases_figure_columns')
        cases=(daily[['date',*columns.values()]].rename(columns={source:target for target,source in columns.items()})
               if columns else daily)
        title=(f'England · Daily confirmed cases · RL iteration {iteration}' if country=='england'
               else f'Cases | Iteration {iteration} | λ = {manifest["lambda"]:.3f}')
        cases_figure(country,cases,observed,output,plot_end=plot_end,name=name,title=title)
        _plot_data(cases,observed,['cases_'+age for age in ages],manifest['control_start'],plot_end).to_csv(output/'cases_figure_data.csv',index=False)
    if country in ('england','california'):
        name = manifest.get('government_actions_file','government_actions.csv')
        government = pd.read_csv(directory/name)
        decisions = pd.read_csv(directory/'decisions_and_policy_state.csv') if country=='california' else None
        title=(f'England · Government and RL interventions · iteration {iteration}' if country=='england'
               else f'California: Actions | λ = {manifest["lambda"]:.3f}')
        actions_figure(country,daily,government,output,control_end=manifest['control_end'],name=figures[0],
                       title=title,decisions=decisions)
        _plot_data(daily,government,['a_'+age for age in COUNTRY_AGES[country]],manifest['control_start'],manifest['control_end']).to_csv(output/'actions_figure_data.csv',index=False)
    if country=='england' and len(figures)>2:
        occupancy_figure(country,daily,observed,output,plot_end=plot_end,name=figures[2],
                         title=f'England · Mechanical-ventilation occupancy · RL iteration {iteration}')
        _plot_data(daily,observed,['mv_beds_all_ages'],manifest['control_start'],plot_end).to_csv(output/'ventilation_figure_data.csv',index=False)
        _england_results(daily,manifest,directory,output)
    if country=='england':
        for stem in (f'england_iter{iteration:02d}_actions_corrected','actions_saved_policy','actions_government_vs_rl'):
            for extension in ('png','pdf'):
                (output/f'{stem}.{extension}').unlink(missing_ok=True)
    for name in ('reproduction.json','saved_analysis_manifest.json'):
        (output/name).unlink(missing_ok=True)
    return output
