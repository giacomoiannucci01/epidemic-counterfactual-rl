"""Figures from saved epidemic trajectories."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.lines import Line2D
from matplotlib.ticker import StrMethodFormatter
import numpy as np
import pandas as pd

COLORS = ("#0072B2", "#D55E00", "#009E73")
ENGLAND_COLORS = ("#0878BD", "#DF6B05", "#009F80")


def style(ax, country=None):
    ax.grid(axis="y", color="#EEEEEE" if country in ('england','california') else "#E4E8EB", linewidth=.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.set_ylim(bottom=0)
    ax.set_axisbelow(True)
    if country=='belgium':
        ax.spines[['left','bottom']].set_color('#C6CDD3')
        ax.tick_params(axis='both',length=3,color='#A4ACB4',labelcolor='#465661')


def save(fig, output, name, *, dpi=180):
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        fig.savefig(output/f"{name}.{extension}", dpi=dpi, facecolor="white")
    plt.close(fig)


def state_uncertainty(states, country, output, run_label=None):
    states = states.copy(); dates = pd.to_datetime(states.date)
    compartments = ("S", "E1", "E2", "I1", "I2", "H", "U", "R")
    from .engine import COUNTRY_AGES
    statistic = "mean" if f"{COUNTRY_AGES[country][0]}_S_mean" in states else "median"
    for age in COUNTRY_AGES[country]:
        fig, axes = plt.subplots(4, 2, figsize=(12, 10), sharex=True)
        for state, ax in zip(compartments, axes.ravel()):
            median = states[f"{age}_{state}_{statistic}"]
            sd = states[f"{age}_{state}_std"]
            ax.plot(dates, median, color=COLORS[0], lw=1.2)
            ax.fill_between(dates, np.maximum(0,median-sd), median+sd, color=COLORS[0], alpha=.2)
            ax.set_title(state); style(ax)
        fig.suptitle(f"{country.title()} | {age} | PF state {statistic} and ±1 standard deviation", fontsize=13)
        if run_label:
            fig.text(.5,.015,run_label,ha='center',fontsize=9)
        fig.tight_layout(rect=(0,0,1,.96))
        save(fig, output, f"state_uncertainty_{age}")


def cases_figure(country, rl, observed, output, *, plot_end="2021-01-31", case_label="RL counterfactual", run_label=None, name="cases_real_vs_rl_by_age", title=None):
    """Observed reporting ages are kept in their native bands."""
    rl = rl.copy(); observed = observed.copy()
    rl["date"] = pd.to_datetime(rl.date); observed["date"] = pd.to_datetime(observed.date)
    r = rl.loc[rl.date.le(pd.Timestamp(plot_end))]
    o = observed.loc[observed.date.between(r.date.min(),r.date.max())]
    ages = {"england": ("0_44","45_64","65_plus"),
            "belgium": ("0_39","40_59","60_plus"),
            "california": ("0_49","50_64","65_plus")}[country]
    colors=ENGLAND_COLORS if country=='england' else COLORS
    fig, axes = plt.subplots(3,1,figsize=(10.5,7.8 if country=='england' else 9),sharex=True)
    for age, color, ax in zip(ages,colors,axes):
        ax.plot(r.date,r["cases_"+age],color=color,lw=2.1,label=case_label)
        ax.scatter(o.date,o["cases_"+age],s=15,color=color,alpha=.65,
                   edgecolor='white' if country=='belgium' else 'none',linewidth=.35,zorder=4,
                   label="Real data" if country=='belgium' else "Real surveillance data")
        ax.set_title(age.replace('_plus','+').replace('_','–'),loc="left",color=color,
                     fontsize=11,fontweight='bold',pad=6)
        ax.set_ylabel("Cases / day");style(ax,country)
        ax.set_xlim(r.date.min(),r.date.max())
        ax.set_ylim(0,max(float(r['cases_'+age].max()),float(o['cases_'+age].max()))*(1.08 if country=='belgium' else 1.05))
        ax.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
    fig.suptitle(title or country.title()+" — Real cases versus RL counterfactual",fontsize=15 if country=='england' else 17,y=.985)
    if run_label:
        fig.text(.5,.905,run_label,ha='center',fontsize=9)
    handles,labels=axes[0].get_legend_handles_labels()
    if country=='belgium':
        handles=[Line2D([],[],color='#34495E',lw=2.1),
                 Line2D([],[],color='#5D6871',marker='o',ls='none',markersize=4)]
    fig.legend(handles,labels,loc="upper center",ncol=2,bbox_to_anchor=(.5,.945),frameon=False)
    axes[-1].set_xlabel("Date")
    fig.subplots_adjust(left=.105 if country=='belgium' else .085,right=.98,bottom=.075,
                        top=.865 if country=='belgium' else .84,hspace=.34)
    save(fig,output,name)


def occupancy_figure(country, rl, observed, output, *, plot_end="2021-01-31", run_label=None, name=None, title=None):
    rl=rl.copy();observed=observed.copy()
    rl['date']=pd.to_datetime(rl.date);observed['date']=pd.to_datetime(observed.date)
    r=rl.loc[rl.date.le(pd.Timestamp(plot_end))]
    o=observed.loc[observed.date.between(r.date.min(),r.date.max())]
    stock = "mv_beds_all_ages" if country=="england" else "icu_occupied_total"
    fig,ax=plt.subplots(figsize=(10.5,4.2))
    simulated_stock = r[stock] if country=='england' else r['icu_occupancy']
    ax.plot(r.date,simulated_stock,color='#374151',lw=2.1,label="RL counterfactual")
    ax.scatter(o.date,o[stock],color="#929BA6",s=16,label="Real surveillance data")
    ax.set_title(title or country.title()+(' — Mechanical ventilation beds' if country=='england' else ' — ICU occupancy'))
    ax.set_ylabel("Occupied MV beds" if country=='england' else "Patients / occupied beds")
    ax.set_xlabel("Date");style(ax,country);ax.legend(frameon=False,ncol=2,loc='upper left')
    ax.set_xlim(r.date.min(),r.date.max())
    ax.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
    if run_label:
        fig.suptitle(run_label,fontsize=9)
    fig.tight_layout();save(fig,output,name or ("ventilation_real_vs_rl" if country=='england' else "icu_real_vs_rl"))


def counterfactual(country, rl, observed, output, *, plot_end="2021-01-31", run_label=None):
    cases_figure(country,rl,observed,output,plot_end=plot_end,run_label=run_label)
    occupancy_figure(country,rl,observed,output,plot_end=plot_end,run_label=run_label)


def deaths_figure(country, rl, observed, output, *, display_aligned=False, name='deaths_real_vs_rl', run_label=None):
    r=rl.copy();o=observed.copy();r['date']=pd.to_datetime(r.date);o['date']=pd.to_datetime(o.date)
    r=r.loc[r.date.le('2021-02-28' if country=='california' else '2021-01-31')];o=o.loc[o.date.between(r.date.min(),r.date.max())]
    fig,ax=plt.subplots(figsize=(10.5,4.8))
    ax.plot(r.date,r.deaths,color=COLORS[0],lw=1.9,label='RL counterfactual'+(' (initial value aligned)' if display_aligned else ''))
    ax.scatter(o.date,o.deaths_total,color='#52616D',s=14,label='Real data')
    ax.set_title(country.title()+' — Daily deaths');ax.set_ylabel('Deaths / day');ax.set_xlabel('Date')
    if run_label:
        fig.suptitle(run_label,fontsize=9)
    style(ax);ax.legend(frameon=False);fig.tight_layout();save(fig,output,name)


def actions_figure(country, rl, government, output, *, control_end, run_label=None, name='actions_government_vs_rl', title=None, decisions=None):
    """Draw saved interventions through their recorded control end."""
    r=rl.loc[rl.date.le(control_end)].copy()
    g=government.loc[government.date.le(control_end)].copy()
    from .engine import COUNTRY_AGES
    ages=COUNTRY_AGES[country]
    colors=ENGLAND_COLORS if country=='england' else COLORS
    fig,axes=plt.subplots(3,1,figsize=(12.5,10) if country=='california' else (10.5,7.8),sharex=True)
    for age,color,ax in zip(ages,colors,axes):
        for frame,ls in [(g,'-'),(r,'--')]:
            dates=pd.to_datetime(frame.date)
            values=frame['a_'+age].to_numpy()
            if country=='california':
                dates=pd.DatetimeIndex([*dates,dates.iloc[-1]+pd.Timedelta(days=1)])
                values=np.append(values,values[-1])
            ax.step(dates,values,where='post',color='#374151' if country=='england' and ls=='--' else color,
                    ls=ls,lw=1.8 if country=='california' else 2.1,
                    label='RL counterfactual' if ls=='--' else 'Government actions' if country=='california' else 'Government interventions')
        ax.set_title(age.replace('_plus','+').replace('_','–'),loc='left',color=color,
                     fontsize=11,fontweight='bold')
        ax.set_ylabel('Multiplier' if country=='california' else 'Contact multiplier');style(ax,country);ax.set_ylim(0,1.08)
        ax.set_yticks(np.arange(0,1.01,.25 if country=='england' else .2))
        if decisions is not None:
            dates=pd.to_datetime(decisions.date)
            values=r.set_index('date').loc[decisions.date,'a_'+age].to_numpy()
            ax.scatter(dates,values,s=55,facecolors='white',edgecolors=color,linewidths=1.6,zorder=6,clip_on=False)
            for number,day,value in zip(range(1,8),dates,values):
                ax.axvline(day,color=color,ls=':',lw=.8,alpha=.27)
                ax.annotate(f'D{number}',(day,value),xytext=(6 if number==1 else 0,9),
                            textcoords='offset points',ha='left' if number==1 else 'center',
                            va='bottom',color=color,fontsize=9,fontweight='bold')
            ax.set_ylim(0,1.13)
        if country=='california':
            ax.set_xlim(pd.to_datetime(r.date.min()),pd.to_datetime(control_end)+pd.Timedelta(days=1))
    fig.suptitle(title or country.title()+' — Actions',y=.985,fontsize=15)
    if run_label:fig.text(.5,.945,run_label,ha='center',fontsize=9)
    handles,labels=axes[0].get_legend_handles_labels()
    if decisions is not None:
        handles=handles[:2]+[Line2D([],[],color=COLORS[0],marker='o',markerfacecolor='white',
                                  markeredgewidth=1.6,markersize=6,ls='none')]
        labels=labels[:2]+['RL decision points']
    if country=='california':
        axes[0].legend(handles,labels,ncol=len(handles),loc='upper right',fontsize=9.5,frameon=False)
        axes[-1].set_xticks(pd.to_datetime([r.date.min(),'2020-11-01','2020-12-01','2021-01-01',
                                          pd.to_datetime(control_end)+pd.Timedelta(days=1)]))
        axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
        axes[-1].set_xlabel('Date (2020–2021)')
        fig.tight_layout(rect=(0,0,1,.97))
    else:
        fig.legend(handles,labels,ncol=len(handles),loc='upper center',bbox_to_anchor=(.5,.9),frameon=False)
        axes[-1].set_xlabel('Date');fig.subplots_adjust(left=.085,right=.98,bottom=.075,top=.83,hspace=.3)
    save(fig,output,name,dpi=160 if country=='california' else 180)


def policy_figures(country, rl, government, output, summary, run_label=None):
    """Actions and budget evolution through this run's recorded control end."""
    from .engine import study_calendar
    control_end=summary.get('calendar',study_calendar(country))['control_end']
    actions_figure(country,rl,government,output,control_end=control_end,run_label=run_label)
    r=rl.loc[rl.date.le(control_end)].copy()
    g=government.loc[government.date.le(control_end)].copy()
    budget=float(summary['social_budget'])
    ref=summary['government_reference'];alpha=summary['config']['alpha']
    dr,ur=summary.get('health_denominators',
                      (max(ref['deaths_in_period'],1.),max(ref['icu_patient_days'],1.)))
    fig,axes=plt.subplots(2,1,figsize=(10.5,7),sharex=True)
    rows=[]
    for frame,ls,label in [(g,'-','Government'),(r,'--','RL')]:
        remaining=budget-frame.social_cost.cumsum()
        health=alpha*frame.deaths.cumsum()/dr+(1-alpha)*frame.icu_occupancy.cumsum()/ur
        axes[0].plot(pd.to_datetime(frame.date),remaining,color=COLORS[0],ls=ls,lw=1.8,label=label)
        axes[1].plot(pd.to_datetime(frame.date),health,color=COLORS[1],ls=ls,lw=1.8,label=label)
        rows.extend({'date':day,'arm':label,'remaining_social_budget':float(b),
                     'cumulative_normalized_health_loss':float(h)} for day,b,h in zip(frame.date,remaining,health))
    for ax in axes:style(ax);ax.legend(frameon=False)
    # Lagrangian spending may exceed the target; preserve a negative balance.
    lower=min(row['remaining_social_budget'] for row in rows)
    if lower<0:axes[0].set_ylim(bottom=lower*1.05)
    axes[0].set_ylabel('Remaining social budget');axes[1].set_ylabel('Cumulative health loss')
    axes[-1].set_xlabel('Date');fig.suptitle(country.title()+' — Budget and health loss')
    if run_label:fig.text(.5,.02,run_label,ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.04,1,.95));save(fig,output,'budget_and_health_loss')
    pd.DataFrame(rows).to_csv(Path(output)/'budget_and_health_loss.csv',index=False)


def run_figures(country, output):
    """Generate every iteration's figures from an existing completed run."""
    from .paths import ROOT
    output=Path(output)
    summary=json.loads((output/'run_summary.json').read_text())
    if summary['country']!=country:raise ValueError('Run country does not match --country')
    observed=pd.read_csv(ROOT/'data'/country/'pf_observations.csv')
    deaths=pd.read_csv(ROOT/'data'/country/('deaths_total.csv' if country=='england' else 'deaths.csv'))
    government=pd.read_csv(output/'government_daily.csv')
    dual=pd.read_csv(output/'dual_trace.csv')
    # Compatibility with completed runs made before this metadata field existed.
    summary.setdefault('social_budget',float(dual.budget.iloc[0]))
    for row in dual.itertuples(index=False):
        folder=output/f'iter_{row.iteration:02d}';rl=pd.read_csv(folder/'rl_daily.csv')
        label=f'Iteration {row.iteration} | lambda {row.lambda_used:.3f}'
        if summary['config']['profile']!='research':label+=' | Smoke test: reduced particles and training'
        counterfactual(country,rl,observed,folder,run_label=label,
                       plot_end='2021-02-28' if country=='california' else '2021-01-31')
        state_uncertainty(pd.read_csv(folder/'belief_states.csv'),country,folder,run_label=label)
        deaths_figure(country,rl,deaths,folder,run_label=label)
        policy_figures(country,rl,government,folder,summary,run_label=label)
        totals={'start_date':rl.date.min(),'end_date':rl.date.max(),
                'rl_deaths_in_period':int(rl.deaths.sum()),
                'rl_icu_patient_days':int(rl.icu_occupancy.sum()),
                'observed_deaths_in_period':int(deaths.loc[deaths.date.between(rl.date.min(),rl.date.max()),'deaths_total'].sum())}
        if 'calendar' in summary:totals['calendar']=summary['calendar']
        (folder/'period_totals.json').write_text(json.dumps(totals,indent=2))
    return totals
