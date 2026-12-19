"""Reproduce recovered trajectories and actions without rerunning training."""
from pathlib import Path
import hashlib
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .engine import COUNTRY_AGES, Engine, START
from .paths import ROOT
from .plotting import counterfactual, deaths_figure, save, style, COLORS


def _saved_source(country, iteration=None):
    reference = ROOT / 'reference/completed_runs'
    index = json.loads((reference/'index.json').read_text())
    settings = index[country]
    iteration = settings['default_iteration'] if iteration is None else iteration
    if iteration not in settings['available_iterations']:
        raise FileNotFoundError(f'No verified {country} iteration {iteration} export is available. '
                                'See reference/completed_runs/index.json.')
    directory = reference/country/f'iter_{iteration:02d}'
    manifest = json.loads((directory/'manifest.json').read_text())
    for name, expected in manifest['files_sha256'].items():
        if hashlib.sha256((directory/name).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f'Saved source checksum differs: {directory/name}')
    return manifest,directory


def load_policy(country, iteration=None):
    """Load actions independently of the clinical trajectory they once generated."""
    manifest,directory = _saved_source(country,iteration)
    path = directory/('policy_actions.csv' if (directory/'policy_actions.csv').exists() else 'rl_daily.csv')
    columns = ['a_'+age for age in COUNTRY_AGES[country]]
    policy = pd.read_csv(path).set_index('date')[columns]
    engine = Engine(country)
    dates = pd.date_range(START,engine.control_end).strftime('%Y-%m-%d')
    source_end = manifest.get('archived_control_end',manifest['control_end'])
    policy = policy.loc[policy.index<=source_end].reindex(dates)
    # The seventh decision remains constant through the new control end.
    missing = policy.isna().any(axis=1)
    if missing.any():
        if missing.loc[:source_end].any():
            raise RuntimeError('Supplied policy has missing control-day actions')
        policy.loc[missing] = policy.loc[source_end].to_numpy()
    return policy,manifest,directory


def load_run(country, iteration=None):
    manifest,directory = _saved_source(country,iteration)
    analysis_file = manifest.get('analysis_daily_file')
    daily = pd.read_csv(directory/(analysis_file or 'rl_daily.csv'))
    if not analysis_file and (directory/'rl_tail_daily.csv').exists():
        daily = pd.concat([daily,pd.read_csv(directory/'rl_tail_daily.csv')],ignore_index=True)
    if not analysis_file and country == 'england':
        daily = daily.rename(columns={'new_deaths_total':'deaths','true_U_total':'icu_occupancy',
                                       'social_contact_loss_original_units':'social_cost'})
    elif not analysis_file and country == 'belgium':
        daily['icu_occupancy'] = daily['icu']
        daily['social_cost'] = daily['daily_social_cost'].fillna(0.)
        for age in ('0_39','40_59','60_plus'):
            daily['cases_'+age] = daily['cases_'+age].combine_first(daily['reported_cases_simulated_'+age])
    if (directory/'policy_actions.csv').exists():
        policy = pd.read_csv(directory/'policy_actions.csv').set_index('date')
        columns = ['a_'+age for age in COUNTRY_AGES[country]]
        control = daily.date.le(manifest['control_end'])
        if policy.index.tolist() != daily.loc[control,'date'].tolist():
            raise RuntimeError('Supplied policy does not cover every control day')
        if not np.array_equal(daily.loc[control,columns].to_numpy(),
                              policy.loc[daily.loc[control,'date'],columns].to_numpy()):
            raise RuntimeError('Saved clinical trajectory does not match the supplied policy; simulate it first')
    daily = daily.sort_values('date').reset_index(drop=True)
    expected_dates = pd.date_range(manifest['control_start'],manifest['study_end']).strftime('%Y-%m-%d').tolist()
    if daily.date.tolist() != expected_dates:
        raise RuntimeError('Saved trajectory has missing or repeated calendar dates')
    if daily[['deaths','icu_occupancy']].isna().any().any():
        raise RuntimeError('Saved clinical trajectory contains missing values')
    # Tail cost is descriptive in the source files and is excluded from the control budget.
    daily.loc[daily.date.gt(manifest['control_end']),'social_cost'] = 0.
    expected = manifest.get('analysis_outcomes',manifest['source_outcomes'])
    for column, key in [('deaths','deaths_in_period'),('icu_occupancy','icu_patient_days'),
                        ('social_cost','social_cost_original_units')]:
        target = expected[key]
        if not np.isclose(daily[column].sum(),target,rtol=0,atol=1e-8):
            raise RuntimeError(f'Saved {column} total differs from its source summary')
    return daily, manifest, directory


def reproduce(country, output, iteration=None):
    daily, manifest, directory = load_run(country,iteration)
    output = Path(output); output.mkdir(parents=True,exist_ok=True)
    observed = pd.read_csv(ROOT/'data'/country/'pf_observations.csv')
    kind = 'Fixed policy replay' if manifest.get('analysis_kind')=='fixed_policy_replay' else 'Saved simulation'
    label = f"Iteration {manifest['iteration']} | lambda {manifest['lambda']:.3f} | {kind}"
    counterfactual(country,daily,observed,output,run_label=label,
                   plot_end='2021-02-28' if country=='california' else '2021-01-31')
    deaths = pd.read_csv(ROOT/'data'/country/('deaths_total.csv' if country=='england' else 'deaths.csv'))
    deaths_figure(country,daily,deaths,output,run_label=label)
    if (directory/'government_daily.csv').exists():
        government = pd.read_csv(directory/'government_daily.csv')
    else:
        government = pd.read_csv(directory/'government_actions.csv')
    control_end = manifest['control_end']
    rl = daily.loc[daily.date.le(control_end)]
    government = government.loc[government.date.between(manifest['control_start'],control_end)]
    fig,axes = plt.subplots(3,1,figsize=(10.5,9),sharex=True)
    for age,color,ax in zip(COUNTRY_AGES[country],COLORS,axes):
        ax.step(pd.to_datetime(government.date),government['a_'+age],where='post',color=color,
                label='Government actions')
        ax.step(pd.to_datetime(rl.date),rl['a_'+age],where='post',color=color,ls='--',
                label='Simulated RL actions')
        ax.set_title(age,loc='left');ax.set_ylabel('Contact multiplier');style(ax);ax.set_ylim(0,1.05)
    axes[-1].set_xlabel('Date')
    handles,labels = axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=2,loc='upper center',frameon=False)
    fig.suptitle(label,y=.95);fig.tight_layout(rect=(0,0,1,.91))
    save(fig,output,'actions_saved_policy')
    cumulative = daily[['date','deaths','icu_occupancy','social_cost']].copy()
    for column in ('deaths','icu_occupancy','social_cost'):
        cumulative['cumulative_'+column] = cumulative[column].cumsum()
    cumulative.to_csv(output/'cumulative_outcomes.csv',index=False)
    daily.to_csv(output/'saved_daily_values.csv',index=False)
    metadata = {'country':country,'iteration':manifest['iteration'],
        'new_training_performed':False,'new_filter_updates_performed':False,
        'source':manifest,'uses_supplied_policy':(directory/'policy_actions.csv').exists(),
        'clinical_trajectories_edited':False,
        'period_deaths_model':float(daily.deaths.sum()),
        'period_icu_patient_days':float(daily.icu_occupancy.sum()),
        'control_social_cost':float(daily.social_cost.sum()),
        'control_end':manifest['control_end'],
        'result_kind':manifest.get('analysis_kind','archived_training_trajectory'),
        'matches_current_training_protocol':manifest.get('matches_current_training_protocol',False),
        'study_end':manifest['study_end']}
    (output/'saved_analysis_manifest.json').write_text(json.dumps(metadata,indent=2)+'\n')
    return metadata


def evaluate_policy(country, output, config, iteration=None):
    """Simulate the supplied policy with the shared epidemic model and filter."""
    from .planning import Simulation
    config.validate()
    policy,manifest,_ = load_policy(country,iteration)
    output = Path(output);output.mkdir(parents=True,exist_ok=True)
    engine = Engine(country)
    outcomes = []
    for rep in range(config.eval_episodes):
        rng_t,rng_p = [np.random.default_rng(s) for s in np.random.SeedSequence([config.seed,rep,981]).spawn(2)]
        belief = engine.initial_belief(config.deployment_particles,config.seed)
        truth = engine.sample_truth(belief,rng_t)
        sim = Simulation(engine,config,role='supplied_policy_evaluation')
        deaths = icu = spend = 0.
        rows,states = [],[]
        for stamp in pd.date_range(START,engine.end):
            action = (policy.loc[str(stamp.date())].to_numpy(float) if stamp.date()<=engine.control_end
                      else engine.government_action(stamp.date()))
            truth,belief,d,u,c,r,s = sim.block(truth,belief,action,stamp.date(),1,rng_t,rng_p,
                                             phase='evaluation',collect=rep==0)
            deaths += d;icu += u;spend += c;rows.extend(r);states.extend(s)
        outcomes.append({'replicate':rep,'deaths':deaths,'icu_patient_days':icu,'social_cost':spend})
        if rep==0:
            pd.DataFrame(rows).to_csv(output/'policy_daily.csv',index=False)
            pd.DataFrame(states).to_csv(output/'policy_belief_states.csv',index=False)
    summary = {'country':country,'iteration':manifest['iteration'],'seed':config.seed,
               'particles':config.deployment_particles,'evaluations':outcomes,
               'mean_deaths':float(np.mean([r['deaths'] for r in outcomes])),
               'mean_icu_patient_days':float(np.mean([r['icu_patient_days'] for r in outcomes])),
               'mean_social_cost':float(np.mean([r['social_cost'] for r in outcomes])),
               'budget':engine.budget,
               'fixed_policy_within_budget':bool(np.mean([r['social_cost'] for r in outcomes])<=engine.budget),
               'policy_type':'fixed intervention sequence; no adaptive action replanning',
               'policy_sha256':hashlib.sha256(policy.to_csv().encode()).hexdigest(),
               'death_definition':'Simulated deaths within study dates; no pending-death penalty',
               'calendar':{'control_start':str(START),'control_end':str(engine.control_end),'study_end':str(engine.end)},
               'source_control_end':manifest.get('archived_control_end',manifest['control_end']),
               'model_assistance':config.model_assistance,
               'new_training_performed':False,'new_parameter_estimation_performed':False}
    (output/'policy_evaluation.json').write_text(json.dumps(summary,indent=2)+'\n')
    return summary
