"""Check completed CLI runs, including real worker PIDs and dual evaluation."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd


def verify(folder):
    folder=Path(folder)
    summary=json.loads((folder/'run_summary.json').read_text())
    config=summary['config']
    calendar=summary['calendar']
    california=summary['country']=='california'
    end='2021-02-28' if california else '2021-03-12'
    tail_days=42 if california else 56
    study_days=140 if california else 152
    control_days=98 if california else 96
    last_duration=14 if california else 12
    control_end='2021-01-17' if california else '2021-01-15'
    tail_start='2021-01-18' if california else '2021-01-16'
    assert calendar=={'control_start':'2020-10-12','control_end':control_end,
                      'control_days':control_days,'decision_lengths':[14]*6+[last_duration],'tail_start':tail_start,
                      'tail_days':tail_days,'study_end':end,'study_days':study_days}
    settings=json.loads((folder/'experiment_configuration.json').read_text())
    assert settings['calendar']==calendar
    assert settings['config']==config
    assert settings['reward_scale']==summary['reward_scale']==float(control_days)
    assert summary['per_decision_fits']==7*config['outer_iterations']
    assert summary['state_feature_count']==41
    assert summary['feature_statistics']==['posterior_mean','posterior_standard_deviation']
    assert summary['action_history_lags']==1
    assert summary['model_assistance_changes_posterior_uncertainty'] is False
    process=summary['transmission_process']
    assert process['daily_log_drift']==[0.,0.,0.]
    assert process['common_daily_sd']==.1 and process['raw_age_daily_sd']==.08
    expected=np.full((3,3),.01-.0064/3)
    np.fill_diagonal(expected,.01+2*.0064/3)
    np.testing.assert_allclose(process['daily_log_innovation_covariance'],expected,rtol=1e-14)
    assert summary['dual_update_source']=='independent closed-loop policy evaluations'
    assert summary['pf_counters']['planning']['pf_updates']>0
    assert summary['pf_counters']['evaluation']['pf_updates']==config['eval_episodes']*study_days*config['outer_iterations']
    assert summary['planning_trace_rows_seen']==summary['pf_counters']['planning']['pf_updates']
    dual=pd.read_csv(folder/'dual_trace.csv')
    for row in dual.itertuples(index=False):
        iteration=folder/f'iter_{row.iteration:02d}'
        evals=json.loads((iteration/'independent_evaluations.json').read_text())
        assert len(evals)==config['eval_episodes']
        expected=np.mean([r['social_cost'] for r in evals])
        np.testing.assert_allclose(row.expected_policy_spend,expected,rtol=0,atol=1e-12)
        np.testing.assert_allclose(row.lambda_next,max(row.lambda_used+row.eta*(expected/row.budget-1),0),rtol=0,atol=1e-12)
        assert all(r['mc_workers_inside_evaluation']==1 for r in evals)
        daily=pd.read_csv(iteration/'rl_daily.csv')
        assert daily.date.tolist()==pd.date_range('2020-10-12',end).strftime('%Y-%m-%d').tolist()
        decisions=pd.read_csv(iteration/'decisions_and_policy_state.csv')
        assert len(decisions)==7
        assert decisions.duration_days.tolist()==[14]*6+[last_duration]
        assert decisions.date.tolist()==pd.date_range('2020-10-12',periods=7,freq='14D').strftime('%Y-%m-%d').tolist()
        assert decisions.end_date.iloc[-1]==control_end
        assert len(daily.loc[daily.date.le(control_end)])==control_days
        tail=daily.loc[daily.date.ge(tail_start)]
        assert len(tail)==tail_days and (tail.social_cost==0).all()
        for age in (('0_49','50_64','65_plus') if california else ('0_44','45_64','65_plus')):
            final=daily.loc[daily.date.between('2021-01-04',control_end),'a_'+age]
            np.testing.assert_array_equal(final.to_numpy(),np.repeat(decisions['a_'+age].iloc[-1],last_duration))
        budget=pd.read_csv(iteration/'budget_and_health_loss.csv')
        assert budget.date.max()==control_end
        assert len(budget.loc[budget.arm.eq('RL')])==control_days
        assert 'model_point_corrected' in decisions
        states=pd.read_csv(iteration/'belief_states.csv')
        assert '65_plus_U_policy_estimate' in states
        assert 'model_point_corrected' in states
        for result in evals:
            for metric in ('deaths_in_period','icu_patient_days','social_cost'):
                np.testing.assert_allclose(result['paired_difference_rl_minus_government'][metric],
                    result[metric]-result['paired_government'][metric],rtol=0,atol=1e-10)
        for decision in range(1,8):
            audit=json.loads((iteration/f'decision_{decision:02d}/timings.json').read_text())
            assert audit['training_episodes']==config['episodes_by_decision'][decision-1]
            assert audit['training_transitions']==audit['training_episodes']*(8-decision)
            for phase in ('training','fit','mc'):
                if config['profile']=='parallel-smoke':
                    assert len(set(audit[phase+'_pids']))>1,(phase,decision,audit)
        if config['profile']=='parallel-smoke':
            assert len({r['pid'] for r in evals})>1
    print(folder.name+': per-decision training, PF, independent dual evaluation and workers verified')
    return summary


if __name__=='__main__':
    for name in sys.argv[1:]:
        verify(name)
