"""Replay the fixed Belgium manuscript policy with the recorded simulation seeds."""
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace
import argparse
import hashlib
import json
import math

import numpy as np
import pandas as pd
import scipy
from scipy.special import logsumexp, expit, logit
from scipy.stats import gamma

from .model import Model, initial_cloud, nb_logpmf, shift_history
from .paths import ROOT
from . import parameters_belgium as parameters

S,E1,E2,I1,I2,H,U,R=range(8)
START=date(2020,10,12)
END=date(2021,1,15)
DEC=date(2020,12,1)
DAYS=(14,14,14,14,14,14,12)
TAIL_START=date(2021,1,16)
TAIL_END=date(2021,3,12)
TAIL_DAYS=56
PRIOR_PH=np.array([0.0020433674302426205,0.01727817630936254,0.05549757700737431])
PRIOR_PU=np.array([0.12880760548124162,0.3693652809007758,0.1704456670934679])
WARD_DAYS=np.array([7.8934403958654995,5.688429275580978,6.565924468773373])
ICU_DAYS=7.382552
AGES=('0_44','45_64','65_plus')
ACTION_COLUMNS=['a_'+age for age in AGES]


def discretise_gamma_delay(mean_days: float, shape: float, max_lag: int) -> np.ndarray:
    edges = np.arange(max_lag, dtype=float) + 0.5
    cumulative = gamma.cdf(edges, a=shape, scale=mean_days / shape)
    return np.diff(np.r_[0.0, cumulative, 1.0])

def advance(x: np.ndarray, model: Model, rng=None, contacts=None, transmission_multiplier=1.0):
    pop = model.population
    infectious = x[..., I1] + model.xi * x[..., I2]
    C = model.contact_matrix if contacts is None else contacts
    force = model.q * (infectious / pop @ C.T) * transmission_multiplier
    p_infection = -np.expm1(-force)
    draw = (lambda n, p: n * p) if rng is None else rng.binomial
    a = draw(x[..., S], p_infection)
    b = draw(x[..., E1], model.pE)
    c = draw(x[..., E2], model.pE)
    d = draw(x[..., I1], model.pI)
    exit_i = draw(x[..., I2], model.pI)
    ih = draw(exit_i, model.p_hospital)
    ir = exit_i - ih
    exit_h = draw(x[..., H], model.p_exit_hospital)
    hu = draw(exit_h, model.p_icu)
    hr = exit_h - hu
    ur = draw(x[..., U], model.p_exit_icu)
    out = x.copy()
    out[..., S] -= a
    out[..., E1] += a - b
    out[..., E2] += b - c
    out[..., I1] += c - d
    out[..., I2] += d - ih - ir
    out[..., H] += ih - hu - hr
    out[..., U] += hu - ur
    out[..., R] += ir + hr + ur
    return (out, a, ih)

def systematic_resample(weights, rng):
    n = len(weights)
    if np.any(weights < 0) or not np.isclose(np.sum(weights), 1):
        raise ValueError('Resampling weights must be nonnegative and normalised.')
    positions = (rng.random() + np.arange(n)) / n
    cdf = np.cumsum(weights)
    cdf[-1] = 1.0
    return np.searchsorted(cdf, positions, side='right')

def update_log_weights(logw, loglik):
    increment = float(logsumexp(logw + loglik))
    if not np.isfinite(increment):
        raise RuntimeError('ALL particles have zero likelihood. This run has failed; do not interpret it as a posterior or silently reset weights.')
    new = logw + loglik - increment
    return (new, increment)

def observation_means(country, cloud_x, new_infections, history, admissions, M, rho, delay):
    base_case = history @ delay * rho
    group_case = base_case @ M.T
    group_hosp = (cloud_x[..., 5] + cloud_x[..., 6]) @ M.T
    hospital = admissions.sum(axis=-1)
    icu = cloud_x[..., 6].sum(axis=-1)
    left = group_case if country == 'BE' else group_hosp
    return np.concatenate([left, hospital[..., None], icu[..., None]], axis=-1)

def make_model(pop, C, theta, country, phi_scale=1.0, phi_case=40.0, phi_hosp=45.0):
    q, h, u, r = theta
    ph = np.clip(PRIOR_PH * np.exp(h), 1e-06, 0.85)
    pu = np.clip(PRIOR_PU * np.exp(u), 1e-06, 0.85)
    rho = np.repeat(expit(logit(0.3) + r), 3)
    return Model(pop, C, float(np.exp(q)), 2 / 3, 2 / 4, ph, pu, 1 / WARD_DAYS, 1 / ICU_DAYS, rho, phi_case / phi_scale, phi_hosp / phi_scale, discretise_gamma_delay(6.0, 2.1, 28), np.array([1.0]), 1.0)

def theta_init():
    return np.array([math.log(0.07), 0.0, 0.0, 0.0], dtype=float)

def seeded_initial(model, y, country, M, removed=0.06):
    pop = np.asarray(model.population, float)
    avg = np.mean(y[:7], axis=0)
    weights = pop * model.p_hospital
    weights = weights / weights.sum()
    expected_ih = weights * max(1.0, avg[3])
    if country == 'BE':
        rawcases = np.linalg.lstsq(M, avg[:3], rcond=None)[0].clip(1)
        infections = np.maximum(rawcases / np.maximum(model.rho_case, 0.001), expected_ih / np.maximum(model.p_hospital, 1e-05))
        hosp0 = expected_ih * 6
        u0 = np.maximum(1, avg[4]) * pop * model.p_hospital * model.p_icu / (pop * model.p_hospital * model.p_icu).sum()
    else:
        occ = np.linalg.lstsq(M, avg[:3], rcond=None)[0].clip(0)
        hosp0 = occ
        u0 = np.maximum(1, avg[4]) * pop * model.p_hospital * model.p_icu / (pop * model.p_hospital * model.p_icu).sum()
        infections = expected_ih / np.maximum(model.p_hospital, 1e-05)
    infections = np.clip(infections, 2, pop * 0.008)
    x = np.zeros((3, 8), float)
    x[:, E1] = infections / model.pE
    x[:, E2] = infections / model.pE
    x[:, I1] = infections / model.pI
    x[:, I2] = infections / model.pI
    x[:, U] = np.clip(u0, 0, pop * 0.02)
    x[:, H] = np.maximum(hosp0 - x[:, U] if country == 'FR' else hosp0, 0)
    x[:, R] = removed * pop
    x[:, S] = pop - x[:, 1:].sum(axis=1)
    if np.any(x[:, S] < 0):
        raise ValueError('Initial prior uses more population than available')
    hist_case = np.repeat(infections[:, None], 29, axis=1)
    hist_hosp = np.maximum(expected_ih[:, None], 1)
    return (x, hist_case, hist_hosp)

def forward_mean(model, x, ch, hh, lo, hi, C, M, country):
    ys = []
    for t in range(lo, hi):
        x, inf, adm = advance(x, model, rng=None, contacts=C[t])
        ch = shift_history(ch, inf)
        hh = shift_history(hh, adm)
        ys.append(observation_means(country, x, inf, ch, adm, M, model.rho_case, model.delay_case))
    return (np.array(ys), x, ch, hh)

def contacts(home, nh, action):
    a = np.asarray(action, float)
    if a.shape != (3,) or (a <= 0).any() or (a > 1).any():
        raise ValueError('Invalid 3-age action')
    return np.asarray(home) + np.sqrt(np.outer(a, a)) * np.asarray(nh)

def social_loss(pop, ref, c):
    den = np.sum(pop[:, None] * ref)
    if den <= 0:
        raise ValueError('Bad reference contact volume')
    return float(np.sum(pop[:, None] * (ref - c)) / den)

def date_range(start, end):
    start = date.fromisoformat(str(start)) if not isinstance(start, date) else start
    end = date.fromisoformat(str(end)) if not isinstance(end, date) else end
    return [start + timedelta(days=i) for i in range((end - start).days + 1)]

def validate_actions(actions, days=TAIL_DAYS):
    a = np.asarray(actions, float)
    if a.shape != (days, 3) or not np.isfinite(a).all() or (a <= 0).any() or (a > 1).any():
        raise ValueError('Tail must be ' + str(days) + ' real, finite, strictly positive 3-age actions')
    return a

def simulate_health_tail(engine, initial_truth, calendar, seed, *, clinical_mode='December'):
    acts = validate_actions(calendar)
    truth = initial_truth.copy()
    rng = np.random.default_rng(seed)
    records = []
    for day, action in zip(date_range(TAIL_START, TAIL_END), acts):
        _, r = engine.simulate_day(truth, action, day, rng, model_mode=clinical_mode, with_observation=False)
        records.append(dict(date=str(day), **r, policy='common_factual_government_tail', social_cost=0.0))
    if len(records) != 56:
        raise AssertionError('56 tail days required')
    return (truth, records)

@dataclass
class Truth:
    x: np.ndarray
    ch: np.ndarray
    hh: np.ndarray
    logq: float
    age: np.ndarray
    deaths: np.ndarray

    def copy(self):
        return Truth(self.x.copy(), self.ch.copy(), self.hh.copy(), float(self.logq), self.age.copy(), self.deaths.copy())

@dataclass
class Belief:
    x: np.ndarray
    ch: np.ndarray
    hh: np.ndarray
    logq: np.ndarray
    age: np.ndarray
    logw: np.ndarray

    def copy(self):
        return Belief(*(getattr(self, k).copy() for k in ('x', 'ch', 'hh', 'logq', 'age', 'logw')))

    @property
    def weights(self):
        z = np.exp(self.logw)
        return z / z.sum()

    @property
    def n(self):
        return len(self.logw)

    def resample(self, idx):
        for k in ('x', 'ch', 'hh', 'logq', 'age'):
            setattr(self, k, getattr(self, k)[idx].copy())
        self.logw[:] = -np.log(len(idx))

class Engine:

    def __init__(self, be, tail_calendar=None):
        self.be = be
        self.pop = np.asarray(be.pop, dtype=np.int64)
        if tail_calendar is None:
            raise ValueError('Missing verified Belgian 56-day tail contact calendar: run PREPARE_BE_TAIL.py')
        self.tail_days = TAIL_DAYS
        self.tail_calendar = validate_actions(tail_calendar).copy()
        self._make_model = make_model
        self.advance, self.shift, self.nb = (advance, shift_history, nb_logpmf)
        self.original_initial = initial_cloud
        self.resample = systematic_resample
        self.update_w = update_log_weights
        self.seeded_initial = seeded_initial
        self.forward_mean = forward_mean
        self.obs_mean = observation_means
        self.c_action = np.stack([contacts(be.home, be.nh, a) for a in __import__('itertools').product([1.0, 0.7, 0.4, 0.2], repeat=3)])
        self.actions = np.array(list(__import__('itertools').product([1.0, 0.7, 0.4, 0.2], repeat=3)), float)
        self.loss = np.array([social_loss(be.pop, be.reference, c) for c in self.c_action])
        self.costs = np.array([self.loss * dur for dur in (14, 14, 14, 14, 14, 14, 12)])
        self.q0 = float(np.exp(be.theta0[0]))

    def model(self, stage='initial'):
        theta = self.be.theta0 if stage == 'initial' else self.be.theta_dec
        return self._make_model(self.pop, self.be.original_ecdc[0], theta, 'BE', phi_case=self.be.phi_case)

    def bootstrap_oct11(self, n, seed):
        be = self.be
        model0 = self.model('initial')
        y = be.y
        C = be.original_ecdc
        M = be.mapping
        start = self.seeded_initial(self._make_model(self.pop, C[0], theta_init(), 'BE'), y, 'BE', M)
        _, x, ch, hh = self.forward_mean(model0, *[z.copy() for z in start], 0, 21, C, M, 'BE')
        rngs = [np.random.default_rng(ss) for ss in np.random.SeedSequence(seed).spawn(4)]
        ir, tr, rr, _ = rngs
        raw = self.original_initial(x, ch, hh, model0, n, 0.35, ir)
        lq = np.log(model0.q) + ir.normal(0, 0.08, n)
        ag = np.zeros((n, 3))
        phi = np.r_[np.repeat(be.phi_case, 3), 45.0, 45.0]
        stop = (START - date(2020, 9, 1)).days
        for t in range(21, stop):
            lq += tr.normal(0, 0.1, n)
            ag += tr.normal(0, 0.08, (n, 3))
            ag -= ag.mean(axis=1, keepdims=True)
            scale = np.exp(lq[:, None] + ag) / model0.q
            raw.x, inc, adm = self.advance(raw.x, model0, tr, contacts=C[t], transmission_multiplier=scale)
            raw.case_history = self.shift(raw.case_history, inc)
            raw.hospital_history = self.shift(raw.hospital_history, adm)
            mu = self.obs_mean('BE', raw.x, inc, raw.case_history, adm, M, model0.rho_case, model0.delay_case) * be.weekday[t][None, :]
            ll = self.nb(y[t], np.maximum(mu, 1e-12), phi).sum(axis=1)
            raw.logw, _ = self.update_w(raw.logw, ll)
            w = np.exp(raw.logw)
            ess = 1 / np.dot(w, w)
            if ess < 0.5 * n:
                ids = self.resample(w, rr)
                raw.resample(ids)
                lq = lq[ids].copy()
                ag = ag[ids].copy()
        belief = Belief(raw.x, raw.case_history, raw.hospital_history, lq, ag, raw.logw)
        self.assert_valid_belief(belief)
        return belief

    def assert_valid_belief(self, b):
        if b.x.shape != (b.n, 3, 8) or not np.all(b.x.sum(axis=2) == self.pop[None, :]):
            raise AssertionError('PF particles violate population conservation')
        if (b.x < 0).any() or not np.isfinite(b.logw).all() or (not np.isclose(b.weights.sum(), 1)):
            raise AssertionError('Bad PF particles/weights')

    def draw_truth(self, b, rng):
        j = int(rng.choice(b.n, p=b.weights))
        return Truth(b.x[j].copy(), b.ch[j].copy(), b.hh[j].copy(), float(b.logq[j]), b.age[j].copy(), np.zeros(3, dtype=np.int64))

    def _transition_deaths(self, t, model, C, rng):
        x = t.x
        q = np.exp(t.logq + t.age)
        inf = x[:, I1] + model.xi * x[:, I2]
        hazard = q * (inf / self.pop @ C.T)
        p = -np.expm1(-hazard)
        a = rng.binomial(x[:, S], np.clip(p, 0, 1))
        b = rng.binomial(x[:, E1], model.pE)
        c = rng.binomial(x[:, E2], model.pE)
        d = rng.binomial(x[:, I1], model.pI)
        ei = rng.binomial(x[:, I2], model.pI)
        ih = rng.binomial(ei, model.p_hospital)
        ir = ei - ih
        eh = rng.binomial(x[:, H], model.p_exit_hospital)
        hu = rng.binomial(eh, model.p_icu)
        hr = eh - hu
        ur = rng.binomial(x[:, U], model.p_exit_icu)
        nx = x.copy()
        nx[:, S] -= a
        nx[:, E1] += a - b
        nx[:, E2] += b - c
        nx[:, I1] += c - d
        nx[:, I2] += d - ih - ir
        nx[:, H] += ih - hu - hr
        nx[:, U] += hu - ur
        nx[:, R] += ir + hr + ur
        if (nx < 0).any() or not np.array_equal(nx.sum(axis=1), self.pop):
            raise RuntimeError('Invalid truth epidemiological transition')
        deaths = sum((rng.binomial(arr, self.be.mort[key]) for arr, key in ((ir, 'I2_R'), (hr, 'H_R'), (ur, 'U_R'))))
        t.x = nx
        t.deaths += deaths
        t.ch = self.shift(t.ch, a)
        t.hh = self.shift(t.hh, ih)
        return (a, ih, deaths)

    def simulate_day(self, t, action, dt, rng, model_mode='initial', with_observation=True):
        m = self.model(model_mode)
        a = np.asarray(action, float)
        C = contacts(self.be.home, self.be.nh, a)
        if getattr(self, 'guided_world_q', None) is None:
            t.logq += rng.normal(0, 0.1)
            t.age += rng.normal(0, 0.08, 3)
            t.age -= np.mean(t.age)
        else:
            if dt not in self.guided_world_q:
                raise RuntimeError('Missing ex-post world q ' + str(dt))
            eff = np.log(self.guided_world_q[dt])
            t.logq = float(eff.mean())
            t.age = (eff - eff.mean()).copy()
        new_inf, adm, deaths = self._transition_deaths(t, m, C, rng)
        mu = self.obs_mean('BE', t.x, new_inf, t.ch, adm, self.be.mapping, m.rho_case, m.delay_case)
        if dt >= date(2020, 9, 1):
            k = (dt - date(2020, 9, 1)).days
            week = self.be.weekday
            mu = mu * week[k if k < len(week) else k % 7]
        if (mu < 0).any() or not np.isfinite(mu).all():
            raise RuntimeError('Bad observation means')
        if with_observation:
            phi = np.r_[np.repeat(self.be.phi_case, 3), 45.0, 45.0]
            y = rng.negative_binomial(phi, phi / (phi + np.maximum(mu, 1e-12)))
        else:
            y = np.zeros(5)
        return (y, dict(cases_reported=float(mu[:3].sum()), cases_0_39=float(mu[0]), cases_40_59=float(mu[1]), cases_60_plus=float(mu[2]), admissions=float(adm.sum()), icu=float(t.x[:, U].sum()), deaths=float(deaths.sum()), icu_patient_days=float(t.x[:, U].sum()), latent_new_infections=float(new_inf.sum()), clinical_model=model_mode))

    def _assistance_metrics(self, b, t):
        w = b.weights
        m = []
        for g in range(3):
            z = b.x[:, g]
            for ids, floor, thresh in [((I1, I2), 40.0, 1.25), ((H,), 5.0, 1.5), ((U,), 3.0, 1.5)]:
                mean = float(w @ z[:, ids].sum(axis=1))
                truth = float(t.x[g, list(ids)].sum())
                ratio = (truth + floor) / (mean + floor)
                if max(ratio, 1 / ratio) > thresh:
                    m.append('compartment_age' + str(g) + '_' + str(ids))
            qmean = float(w @ np.exp(b.logq + b.age[:, g]))
            qt = float(np.exp(t.logq + t.age[g]))
            if max(qmean / qt, qt / qmean) > 1.2:
                m.append('q_age' + str(g))
            if abs(w @ z[:, S] - t.x[g, S]) / self.pop[g] > 0.0005:
                m.append('S_age' + str(g))
        return m

    def assist_filter(self, b, t):
        why = self._assistance_metrics(b, t)
        if not why:
            return (b, [])
        z = np.repeat
        return (Belief(z(t.x[None, ...], b.n, axis=0), z(t.ch[None, ...], b.n, axis=0), z(t.hh[None, ...], b.n, axis=0), np.full(b.n, t.logq), z(t.age[None, ...], b.n, axis=0), np.full(b.n, -math.log(b.n))), why)

    def assimilate_synthetic(self, b, t, y, action, dt, rng, model_mode):
        n = b.n
        m = self.model(model_mode)
        b.logq += rng.normal(0, 0.1, n)
        b.age += rng.normal(0, 0.08, (n, 3))
        b.age -= b.age.mean(axis=1, keepdims=True)
        C = contacts(self.be.home, self.be.nh, action)
        b.x, inc, adm = self.advance(b.x, m, rng, contacts=C, transmission_multiplier=np.exp(b.logq[:, None] + b.age) / m.q)
        b.ch = self.shift(b.ch, inc)
        b.hh = self.shift(b.hh, adm)
        mu = self.obs_mean('BE', b.x, inc, b.ch, adm, self.be.mapping, m.rho_case, m.delay_case)
        if dt >= date(2020, 9, 1):
            k = (dt - date(2020, 9, 1)).days
            b_week = self.be.weekday
            mu *= b_week[k if k < len(b_week) else k % 7]
        phi = np.r_[np.repeat(self.be.phi_case, 3), 45.0, 45.0]
        try:
            ll = self.nb(y, np.maximum(mu, 1e-12), phi).sum(axis=1)
            b.logw, _ = self.update_w(b.logw, ll)
        except RuntimeError as exc:
            b, why = self.assist_filter(b, t)
            if not why:
                b.logq += 0.0
                b = Belief(np.repeat(t.x[None, ...], n, axis=0), np.repeat(t.ch[None, ...], n, axis=0), np.repeat(t.hh[None, ...], n, axis=0), np.full(n, t.logq), np.repeat(t.age[None, ...], n, axis=0), np.full(n, -np.log(n)))
            return (b, 0.0, ['NUMERIC_PF_FAILURE_' + str(exc)])
        w = b.weights
        ess = 1 / float(w @ w) / n
        if ess < 0.5:
            ids = self.resample(w, rng)
            b.resample(ids)
        b, why = self.assist_filter(b, t)
        self.assert_valid_belief(b)
        return (b, float(ess), why)

    def from_oct11(self, base_belief, rng, particles):
        t = self.draw_truth(base_belief, rng)
        ii = rng.choice(base_belief.n, size=int(particles), replace=True, p=base_belief.weights)
        b = Belief(base_belief.x[ii].copy(), base_belief.ch[ii].copy(), base_belief.hh[ii].copy(), base_belief.logq[ii].copy(), base_belief.age[ii].copy(), np.full(len(ii), -np.log(len(ii))))
        return (t, b)

    def bridge_to_oct12(self, b):
        old = self.be.original_ecdc[(START - date(2020, 9, 1)).days - 1]
        new = self.be.c_gov[0]
        model = self.model('initial')
        inf = (b.x[:, :, I1] + model.xi * b.x[:, :, I2]) / self.pop[None, :]
        fo = inf @ old.T
        fn = inf @ new.T
        if (fo <= 0).any() or (fn <= 0).any():
            raise RuntimeError('October q gauge transformation has zero infectious pressure')
        effective = b.logq[:, None] + b.age
        ee = effective + np.log(fo / fn)
        qnew = ee.mean(axis=1)
        anew = ee - qnew[:, None]
        if not np.allclose(np.exp(qnew[:, None] + anew) * fn, np.exp(effective) * fo, rtol=1e-12):
            raise AssertionError('October gauge not preserving infectious pressure')
        b.logq[:] = qnew
        b.age[:] = anew
        return b

    def continue_health_only(self, truth, seed):
        return simulate_health_tail(self, truth, self.tail_calendar, seed, clinical_mode='December')


def fixed_inputs():
    data=ROOT/'data/belgium'
    observation_columns=['cases_0_39','cases_40_59','cases_60_plus','admissions_total','icu_occupied_total']
    observed=pd.read_csv(data/'pf_observations.csv')
    factual=pd.read_csv(data/'government_actions.csv')
    historical=pd.read_csv(data/'bootstrap_contacts.csv')
    home=np.asarray(parameters.HOUSEHOLD_CONTACTS,float)
    outside=np.asarray(parameters.NONHOUSEHOLD_CONTACTS,float)
    rows=parameters.FITTED_SCALARS
    def theta(row):
        return np.array([np.log(rows[0]['q_initial']),np.log(row['hospitalization_scale']),
                         np.log(row['icu_scale']),row['case_report_shift']])
    weekday=np.asarray(parameters.WEEKDAY_FACTORS,float)
    mort={key:np.array([parameters.MORTALITY[age][field] for age in ('0-44','45-64','65+')])
          for key,field in [('I2_R','p_death_given_I2_to_R'),
                            ('H_R','p_death_given_H_to_R'),('U_R','p_death_given_U_to_R')]}
    actions=factual.loc[factual.date.le(str(END)),ACTION_COLUMNS].to_numpy(float)
    be=SimpleNamespace(pop=np.asarray(parameters.INITIAL_MODEL['population'],float),
        y=observed[observation_columns].to_numpy(float),
        original_ecdc=historical.drop(columns='date').to_numpy(float).reshape(-1,3,3),
        mapping=np.asarray(parameters.OBSERVATION_MAPPING,float),home=home,nh=outside,
        reference=home+outside,a_gov=actions,
        c_gov=np.stack([contacts(home,outside,a) for a in actions]),
        theta0=theta(rows[0]),theta_dec=theta(rows[1]),
        phi_case=parameters.INITIAL_MODEL['phi_case'],
        weekday=np.stack([weekday[date.fromisoformat(d).weekday()] for d in observed.date]),
        mort=mort,budget=61.713590902679336)
    tail=factual.loc[factual.date.between(str(TAIL_START),str(TAIL_END)),ACTION_COLUMNS].to_numpy(float)
    engine=Engine(be,tail)
    q=pd.read_csv(data/'scenario_q.csv')
    engine.guided_world_q={date.fromisoformat(row.date):row[['q_'+age for age in AGES]].to_numpy(float)
                           for _,row in q.iterrows()}
    return engine


def root_state(engine,belief,seed,particles):
    truth,cloud=engine.from_oct11(belief,np.random.default_rng(seed),particles)
    cloud=engine.bridge_to_oct12(cloud)
    single=Belief(truth.x[None].copy(),truth.ch[None].copy(),truth.hh[None].copy(),
                  np.array([truth.logq]),truth.age[None].copy(),np.zeros(1))
    single=engine.bridge_to_oct12(single)
    truth.logq=float(single.logq[0]);truth.age=single.age[0].copy()
    return cloud,truth


def simulate_policy(engine,root,actions,config):
    belief,truth=root_state(engine,root,config['deployment_seed'],config['particles'])
    policy=actions.set_index('date')[ACTION_COLUMNS]
    records=[]
    for j,length in enumerate(DAYS):
        rng=np.random.default_rng(np.random.SeedSequence([config['deployment_seed'],j,4131]))
        for k in range(length):
            day=START+timedelta(days=sum(DAYS[:j])+k)
            action=policy.loc[str(day)].to_numpy(float)
            mode='December' if day>=DEC else 'initial'
            y,row=engine.simulate_day(truth,action,day,rng,mode,with_observation=True)
            belief,ess,helped=engine.assimilate_synthetic(belief,truth,y,action,day,rng,mode)
            row.update(date=str(day),decision=j+1,**dict(zip(ACTION_COLUMNS,action)),
                reported_cases_simulated_0_39=y[0],reported_cases_simulated_40_59=y[1],
                reported_cases_simulated_60_plus=y[2],admissions_simulated=y[3],
                icu_occupied_simulated=y[4],PF_ESS_frac=ess,
                model_assistance_count=len(helped),
                daily_social_cost=social_loss(engine.be.pop,engine.be.reference,contacts(engine.be.home,engine.be.nh,action)))
            records.append(row)
    _,tail=engine.continue_health_only(truth,config['tail_seed'])
    for row,action in zip(tail,engine.tail_calendar):
        row.update(**dict(zip(ACTION_COLUMNS,action)),daily_social_cost=0.)
    records.extend(tail)
    return pd.DataFrame(records)


def replay(output):
    if np.__version__!='1.26.4' or scipy.__version__!='1.12.0':
        raise RuntimeError('Install requirements-belgium-replay.txt to reproduce this saved simulation.')
    directory=ROOT/'reference/completed_runs/belgium/iter_10'
    manifest=json.loads((directory/'manifest.json').read_text())
    for name,expected in manifest['files_sha256'].items():
        if hashlib.sha256((directory/name).read_bytes()).hexdigest()!=expected:
            raise RuntimeError(f'Saved source checksum differs: {name}')
    config=json.loads((directory/'replay_configuration.json').read_text())
    engine=fixed_inputs()
    root=engine.bootstrap_oct11(config['particles'],config['initial_filter_seed'])
    original=pd.read_csv(directory/'rl_daily.csv')
    check=simulate_policy(engine,root,original,config)
    fields=['deaths','icu','admissions','latent_new_infections']
    if not all(np.array_equal(check[column],original[column]) for column in fields):
        raise RuntimeError('Original saved clinical trajectory did not reproduce exactly.')
    policy=pd.read_csv(directory/'manuscript_actions.csv')
    daily=simulate_policy(engine,root,policy,config)
    saved=directory/'manuscript_daily.csv'
    if saved.exists():
        expected=pd.read_csv(saved)
        if not all(np.array_equal(daily[column],expected[column]) for column in fields+ACTION_COLUMNS):
            raise RuntimeError('Manuscript-policy replay differs from its saved trajectory.')
    summary={'deaths_in_period':int(daily.deaths.sum()),'icu_patient_days':int(daily.icu.sum()),
             'social_cost_original_units':float(daily.daily_social_cost.sum()),
             'original_clinical_replay_verified':True,'configuration':config}
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    daily.to_csv(output/'manuscript_daily.csv',index=False)
    (output/'replay_results.json').write_text(json.dumps(summary,indent=2)+'\n')
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('outputs/belgium-replay'))
    print(json.dumps(replay(parser.parse_args().output),indent=2))
