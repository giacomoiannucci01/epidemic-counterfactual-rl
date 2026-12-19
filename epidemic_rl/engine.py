"""The existing eight-compartment stochastic model and country observation laws.

Ordered, exclusive binomial exits follow the archived compartment model.
Particle filtering is used for both deployment and hypothetical planning paths.
No parameter estimation is performed in this module.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from datetime import date, timedelta
from importlib import import_module
from pathlib import Path
import copy
import math

import numpy as np
import pandas as pd
from scipy.special import expit, logit, logsumexp
from scipy.stats import norm

from legacy.england_fit.reproduce import Model, initial_cloud, nb_logpmf, shift_history
from .paths import ROOT
from .transmission import TransmissionProcess

AGES = ("0_44", "45_64", "65_plus")
COUNTRY_AGES = {"england": AGES, "belgium": AGES,
                "california": ("0_49", "50_64", "65_plus")}
POLICY_STATES = ("S", "E", "I", "H", "U", "q")
PAPER_BUDGETS = {"england": 25.0645, "belgium": 61.713590902679336,
                 "california": 44.34727716242544}
PAPER_HEALTH_REFERENCES = {"england": (72856., 468700.),
                           "belgium": (12324., 95037.),
                           "california": (41713., 377985.)}
COMPARTMENTS = ("S", "E1", "E2", "I1", "I2", "H", "U", "R")
S, E1, E2, I1, I2, H, U, R = range(8)
START, END = date(2020, 10, 12), date(2021, 3, 12)
DECISION_LENGTHS_BY_COUNTRY = {
    "england": (14, 14, 14, 14, 14, 14, 14),
    "belgium": (14, 14, 14, 14, 14, 14, 14),
    "california": (14, 14, 14, 14, 14, 14, 14),
}
REWARD_SCALES = {"england": 98., "belgium": 98., "california": 98.}
DECISION_LENGTHS = DECISION_LENGTHS_BY_COUNTRY["england"]
CONTROL_DAYS = sum(DECISION_LENGTHS)
CONTROL_END = START + timedelta(days=CONTROL_DAYS-1)
TAIL_START = CONTROL_END + timedelta(days=1)
TAIL_DAYS = (END-CONTROL_END).days
STUDY_DAYS = (END-START).days+1


def study_calendar(country="england"):
    end = date(2021, 2, 28) if country == "california" else END
    lengths = DECISION_LENGTHS_BY_COUNTRY[country]
    control_days = sum(lengths)
    control_end = START + timedelta(days=control_days-1)
    tail_start = control_end + timedelta(days=1)
    return {"control_start": START.isoformat(), "control_end": control_end.isoformat(),
            "control_days": control_days, "decision_lengths": list(lengths),
            "tail_start": tail_start.isoformat(), "tail_days": (end-control_end).days,
            "study_end": end.isoformat(), "study_days": (end-START).days+1}


def systematic_resample(weights, rng):
    """One uniform offset, equally spaced positions, normalized cumulative mass."""
    w = np.asarray(weights, float)
    if w.ndim != 1 or len(w) == 0 or np.any(w < 0) or not np.isfinite(w).all() or w.sum() <= 0:
        raise ValueError("Invalid resampling weights")
    w = w / w.sum()
    cdf = np.cumsum(w)
    cdf[-1] = 1.0
    positions = (rng.random() + np.arange(len(w))) / len(w)
    return np.searchsorted(cdf, positions, side="right")


def weighted_summary(values, weights):
    """Weighted posterior median and population SD; supports arbitrary columns."""
    values = np.asarray(values, float)
    weights = np.asarray(weights, float)
    weights = weights / weights.sum()
    mean = weights @ values
    std = np.sqrt(np.maximum(weights @ np.square(values - mean), 0.0))
    order = np.argsort(values, axis=0, kind="stable")
    ordered = np.take_along_axis(values, order, axis=0)
    mass = np.cumsum(weights[order], axis=0)
    idx = np.argmax(mass >= 0.5, axis=0)
    median = ordered[idx, np.arange(values.shape[1])]
    return median, std


def weighted_moments(values, weights):
    """Weighted posterior mean and population SD."""
    values, weights = np.asarray(values, float), np.asarray(weights, float)
    weights = weights / weights.sum()
    mean = weights @ values
    return mean, np.sqrt(np.maximum(weights @ np.square(values-mean), 0.))


@dataclass
class Cloud:
    x: np.ndarray
    ch: np.ndarray
    hh: np.ndarray
    logq: np.ndarray
    zrho: np.ndarray
    eH: np.ndarray
    u_prev: np.ndarray
    mv_prev: np.ndarray
    deaths: np.ndarray
    logw: np.ndarray
    # Model-assisted current policy estimate, separate from PF uncertainty.
    # It holds one current simulated state and never replaces the PF cloud.
    assisted_state: Cloud | None = None

    def particle_arrays(self):
        return [(f.name, getattr(self, f.name)) for f in fields(self) if f.name != "assisted_state"]

    def fingerprint_arrays(self):
        arrays = [value for _, value in self.particle_arrays()]
        arrays.append(np.array([self.assisted_state is not None], dtype=np.uint8))
        if self.assisted_state is not None:
            arrays.extend(value for _, value in self.assisted_state.particle_arrays())
        return arrays

    @property
    def n(self):
        return len(self.logw)

    @property
    def weights(self):
        z = self.logw - logsumexp(self.logw)
        w = np.exp(z)
        if not np.isfinite(w).all():
            raise RuntimeError("Nonfinite PF weights")
        return w / w.sum()

    def copy(self):
        result = Cloud(*(value.copy() for _, value in self.particle_arrays()))
        if self.assisted_state is not None:
            result.assisted_state = self.assisted_state.copy()
        return result

    def subset(self, indices):
        result = Cloud(*(value[indices].copy() for _, value in self.particle_arrays()))
        result.logw[:] = -math.log(result.n)
        if self.assisted_state is not None:
            result.assisted_state = self.assisted_state.copy()
        return result

    def resample(self, indices):
        for name, value in self.particle_arrays():
            setattr(self, name, value[indices].copy())
        self.logw[:] = -math.log(self.n)
        self.assisted_state = None


class Engine:
    def __getstate__(self):
        # Importable parameter modules are reconstructed in Windows spawn
        # workers; transmitting a module object itself is not pickleable.
        state = self.__dict__.copy()
        state.pop("params")
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.params = import_module(f"epidemic_rl.parameters_{self.country}")

    def __init__(self, country):
        if country not in COUNTRY_AGES:
            raise ValueError("Choose england, belgium or california")
        self.country = country
        self.ages = COUNTRY_AGES[country]
        self.decision_lengths = DECISION_LENGTHS_BY_COUNTRY[country]
        self.control_days = sum(self.decision_lengths)
        self.control_end = START + timedelta(days=self.control_days-1)
        self.tail_start = self.control_end + timedelta(days=1)
        self.reward_scale = REWARD_SCALES[country]
        self.end = date.fromisoformat(study_calendar(country)["study_end"])
        self.params = import_module(f"epidemic_rl.parameters_{country}")
        self.transmission_process = TransmissionProcess(**self.params.TRANSMISSION_PROCESS)
        self.base = Model.from_dict(copy.deepcopy(self.params.INITIAL_MODEL))
        self.population = self.base.population.astype(np.int64)
        self.data_dir = ROOT / "data" / country
        self.observed = pd.read_csv(self.data_dir / "pf_observations.csv", parse_dates=["date"]).set_index("date")
        self.gov = pd.read_csv(self.data_dir / "government_actions.csv", parse_dates=["date"]).set_index("date")
        scenario_path = self.data_dir / "scenario_q.csv"
        self.scenario_q = (pd.read_csv(scenario_path, parse_dates=["date"]).set_index("date")
                           if scenario_path.exists() else pd.DataFrame())
        if country == "england":
            self.home = np.asarray(self.params.HOUSEHOLD_SHARE) * self.base.contact_matrix
            self.nonhome = self.base.contact_matrix - self.home
            self.case_ages = AGES
            self.obs_columns = [f"cases_{a}" for a in AGES] + [f"hospital_additions_{a}" for a in AGES] + ["mv_beds_all_ages"]
            self.rho_sd = self.params.OBSERVATION_PARAMETERS["adaptive_process_selection"]["sigma_logit_rho_week"] / np.sqrt(7)
            self.mapping = np.eye(3)
            self.weekday = np.ones((7, 7))
            # These observation refinements are frozen below in the prepared
            # source file; no residual-fitting procedure is called at runtime.
            self.hscale = np.asarray(getattr(self.params, "HOSPITAL_SCALE", [1., 1., 1.]))
            self.phi_case = np.asarray(getattr(self.params, "CASE_DISPERSION", [self.base.phi_case] * 3))
            self.weekday[:, :6] = np.asarray(getattr(self.params, "OBSERVATION_WEEKDAY", np.ones((7, 6))))
            op = self.params.OBSERVATION_PARAMETERS
            ar = [op["hospital_log_ar1"][a] for a in AGES]
            self.h_intercept = np.array([a["intercept"] for a in ar])
            self.h_phi = np.array([a["phi"] for a in ar])
            self.h_sigma = np.array([a["innovation_sd_used"] for a in ar])
            self.case_scale = np.array([op["case_age_calibration_scale"][a] for a in AGES])
            self.pi_mv = op["mv_delta"]["pi_mv_calibration_only"]
            self.c_mv = op["mv_delta"]["sigma_sqrt_previous_level_coefficient"]
        elif country == "belgium":
            self.home = np.asarray(self.params.HOUSEHOLD_CONTACTS)
            self.nonhome = np.asarray(self.params.NONHOUSEHOLD_CONTACTS)
            self.case_ages = ("0_39", "40_59", "60_plus")
            self.obs_columns = [f"cases_{a}" for a in self.case_ages] + ["admissions_total", "icu_occupied_total"]
            self.mapping = np.asarray(self.params.OBSERVATION_MAPPING)
            self.weekday = np.asarray(self.params.WEEKDAY_FACTORS)
            self.rho_sd = 0.
            self.bootstrap_contacts = pd.read_csv(self.data_dir / "bootstrap_contacts.csv", parse_dates=["date"]).set_index("date")
        else:
            self.home = np.asarray(self.params.HOUSEHOLD_CONTACTS)
            self.nonhome = np.asarray(self.params.NONHOUSEHOLD_CONTACTS)
            self.case_ages = self.ages
            self.obs_columns = [f"cases_{a}" for a in self.ages] + [
                "admissions_reported_previous_day", "hospital_non_icu_total", "icu_occupied_total"]
            self.rho_sd = 0.
        mortality = self.params.MORTALITY
        self.mortality = (np.asarray(mortality, float) if country == "california" else
            np.array([[mortality[a][key] for a in ("0-44", "45-64", "65+")]
                for key in ("p_death_given_I2_to_R", "p_death_given_H_to_R", "p_death_given_U_to_R")]))
        self._models = {}
        self.counters = {phase: {"pf_updates": 0, "model_assistance_events": 0} for phase in ("planning", "deployment", "evaluation", "historical", "bootstrap")}
        initial = self.contact_loss(np.array([1., 1., 1.]))
        if abs(initial) > 1e-10:
            raise ValueError("All-one actions must cost zero")
        self.budget = PAPER_BUDGETS[country]
        self.cost_scale = 1.

    def model(self, dt):
        if dt in self._models:
            return self._models[dt]
        values = copy.deepcopy(self.params.INITIAL_MODEL)
        if self.country in ("belgium", "california") and dt >= date(2020, 12, 7):
            values = copy.deepcopy(self.params.DECEMBER_MODEL)
        if self.country == "england" and dt >= date(2020, 12, 7):
            p = self.params.LATE_CALIBRATION
            values["p_hospital"] = np.clip(np.array(values["p_hospital"]) * p["hospital_admission_multiplier_by_age"], 1e-9, .99)
            values["p_icu"] = np.clip(np.array(values["p_icu"]) * p["icu_branch_multiplier_by_age"], 1e-9, .99)
            values["p_exit_icu"] *= p["icu_exit_multiplier"]
        model = Model.from_dict(values)
        self._models[dt] = model
        return model

    def contacts(self, action, dt=None):
        if dt is not None and self.country == "belgium" and dt < START:
            row = self.bootstrap_contacts.loc[pd.Timestamp(dt)]
            return row.to_numpy(float).reshape(3, 3)
        a = np.asarray(action, float)
        if a.shape != (3,) or not np.isfinite(a).all() or np.any(a <= 0) or np.any(a > 1):
            raise ValueError("Three action multipliers in (0,1] required")
        scale = np.sqrt(a)
        return self.home + scale[:, None] * self.nonhome * scale[None, :]

    def government_action(self, dt):
        return self.gov.loc[pd.Timestamp(dt), [f"a_{a}" for a in self.ages]].to_numpy(float)

    def contact_loss(self, action):
        baseline = self.home + self.nonhome
        return float((self.population[:, None] * (baseline - self.contacts(action))).sum() /
                     (self.population[:, None] * baseline).sum())

    def initial_belief(self, n, seed):
        rng = np.random.default_rng(seed)
        if self.country == "california":
            with np.load(self.data_dir / "initial_cloud_oct11.npz") as archive:
                x, ch, logq = (archive[k].copy() for k in ("x", "ch", "logq"))
                previous = archive["previous_admissions"].copy()
                count = len(x)
                b = Cloud(x, ch, np.stack([previous, previous], axis=2), logq,
                    np.zeros(count), np.zeros((count, 3)), x[:, :, U].sum(axis=1).astype(float),
                    np.zeros(count), np.zeros((count, 3), dtype=np.int64), archive["logw"].copy())
            if n != count:
                b = b.subset(rng.choice(count, size=n, replace=True, p=b.weights))
            self.assert_valid(b)
            return b
        prior = self.params.INITIAL_PRIOR
        base = initial_cloud(np.asarray(prior["mean_x"]), np.asarray(prior["mean_case_history"]),
                             np.asarray(prior["mean_hospital_history"]), self.base, n,
                             .25 if self.country == "england" else .35, rng)
        q = np.full((n, 3), math.log(self.base.q))
        if self.country == "belgium":
            q += rng.normal(0, .08, size=(n, 1))
        b = Cloud(base.x, base.case_history, base.hospital_history, q,
                  np.zeros(n), np.zeros((n, 3)), base.x[:, :, U].sum(axis=1).astype(float),
                  np.full(n, float(self.observed.iloc[0]["mv_beds_all_ages"]) if self.country == "england" else 0.),
                  np.zeros((n, 3), dtype=np.int64), np.full(n, -math.log(n)))
        if self.country == "belgium":
            for timestamp in pd.date_range("2020-09-22", "2020-10-11"):
                dt = timestamp.date()
                self.predict(b, np.ones(3), dt, rng)
                self.assimilate(b, self.observed.loc[timestamp, self.obs_columns].to_numpy(float), dt, rng, "bootstrap")
            # Exact source q gauge change at the Oct11/Oct12 contact boundary.
            old = self.contacts(np.ones(3), date(2020, 10, 11))
            new = self.contacts(self.government_action(START))
            infectious = (b.x[:, :, I1] + self.base.xi*b.x[:, :, I2]) / self.population
            old_force, new_force = infectious @ old.T, infectious @ new.T
            b.logq += np.log(np.maximum(old_force, 1e-20) / np.maximum(new_force, 1e-20))
        self.assert_valid(b)
        return b

    def sample_truth(self, belief, rng):
        # Rollout roots always sample the complete joint posterior (D.2).
        truth = belief.subset(np.array([rng.choice(belief.n, p=belief.weights)]))
        truth.assisted_state = None
        return truth

    def infection_force(self, b, action, dt):
        """q_g,t * sum_h C_gh,t(a_t)*(I1_h+xi*I2_h)/N_h."""
        model = self.model(dt)
        infectious = (b.x[:, :, I1] + model.xi*b.x[:, :, I2])/self.population
        return np.exp(b.logq) * (infectious @ self.contacts(action, dt).T)

    def predict(self, b, action, dt, rng, *, scenario=False):
        # A point correction is valid only at its current time, not tomorrow.
        b.assisted_state = None
        model = self.model(dt)
        self.transmission_process.advance(b.logq, rng)
        if self.country == "england":
            b.zrho += rng.normal(0, self.rho_sd, size=b.n)
        if scenario and pd.Timestamp(dt) in self.scenario_q.index:
            b.logq[:] = np.log(self.scenario_q.loc[pd.Timestamp(dt)].to_numpy(float))
        # Gaussian log innovations are not clipped to fitting bounds.
        if not np.isfinite(b.logq).all():
            raise RuntimeError("Nonfinite transmission process")
        x = b.x
        force = self.infection_force(b, action, dt)
        a = rng.binomial(x[:, :, S], np.clip(-np.expm1(-force), 0, 1))
        eb = rng.binomial(x[:, :, E1], model.pE)
        ec = rng.binomial(x[:, :, E2], model.pE)
        idi = rng.binomial(x[:, :, I1], model.pI)
        exiti = rng.binomial(x[:, :, I2], model.pI)
        ih = rng.binomial(exiti, model.p_hospital); ir = exiti - ih
        exith = rng.binomial(x[:, :, H], model.p_exit_hospital)
        hu = rng.binomial(exith, model.p_icu); hr = exith - hu
        ur = rng.binomial(x[:, :, U], model.p_exit_icu)
        b.x = x.copy()
        b.x[:, :, S] -= a; b.x[:, :, E1] += a-eb; b.x[:, :, E2] += eb-ec
        b.x[:, :, I1] += ec-idi; b.x[:, :, I2] += idi-ih-ir
        b.x[:, :, H] += ih-hu-hr; b.x[:, :, U] += hu-ur; b.x[:, :, R] += ir+hr+ur
        mortality = self.params.mortality_at(dt) if self.country == "california" else self.mortality
        deaths = sum(rng.binomial(flow, p) for flow, p in zip((ir, hr, ur), mortality))
        b.deaths += deaths
        b.ch = shift_history(b.ch, a); b.hh = shift_history(b.hh, ih)
        self.assert_valid(b)
        return {"new_deaths": deaths, "new_infections": a, "admissions": ih,
                "icu": b.x[:, :, U].sum(axis=1), "deaths_total": deaths.sum(axis=1)}

    def observation_components(self, b, dt):
        model = self.model(dt)
        if self.country == "california":
            cases = (b.ch @ model.delay_case) * model.rho_case
            mu = np.column_stack([cases, b.hh[:, :, 1].sum(axis=1),
                                  b.x[:, :, H].sum(axis=1), b.x[:, :, U].sum(axis=1)])
            return np.maximum(mu * self.params.WEEKDAY_FACTORS[dt.weekday()], 1e-8)
        if self.country == "belgium":
            cases = ((b.ch @ model.delay_case) * model.rho_case) @ self.mapping.T
            mu = np.column_stack([cases, b.hh[:, :, 0].sum(axis=1), b.x[:, :, U].sum(axis=1)])
            return mu * self.weekday[dt.weekday()]
        rho = expit(logit(model.rho_case)[None, :] + b.zrho[:, None])
        cases = (b.ch @ model.delay_case) * rho * self.case_scale
        admissions = (b.hh @ model.delay_hospital) * self.hscale
        base = np.column_stack([cases, admissions]) * self.weekday[dt.weekday(), :6]
        hospital_logmean = np.log(base[:, 3:6]+.5) + self.h_intercept + self.h_phi*b.eH
        mv_mean = b.mv_prev + self.pi_mv*(b.x[:, :, U].sum(axis=1)-b.u_prev)
        return base, hospital_logmean, mv_mean

    def draw_observations(self, b, dt, rng):
        model = self.model(dt)
        if self.country == "california":
            mu = self.observation_components(b, dt)
            phi = np.broadcast_to(self.params.observation_phi(dt), mu.shape).copy()
            phi[rng.random(b.n) < .01, :3] *= .05
            return rng.negative_binomial(phi, phi/(phi+mu))
        if self.country == "belgium":
            mu = self.observation_components(b, dt)
            phi = np.array([model.phi_case]*3+[45., 45.])
            return rng.negative_binomial(phi, phi/(phi+np.maximum(mu, 1e-12)))
        base, hm, mv = self.observation_components(b, dt)
        op = self.params.OBSERVATION_PARAMETERS["robust_cases"]
        phi = np.broadcast_to(self.phi_case, (b.n, 3)).copy()
        outlier = rng.random(b.n) < op["common_day_outlier_probability"]
        phi[outlier] *= op["outlier_nb_size_factor"]
        cases = rng.negative_binomial(phi, phi/(phi+np.maximum(base[:, :3], 1e-12)))
        hosp = np.maximum(0, np.rint(np.exp(np.clip(rng.normal(hm, self.h_sigma), -30, 30))-.5))
        mv = np.maximum(0, np.rint(rng.normal(mv, self.c_mv*np.sqrt(np.maximum(b.mv_prev, 1)))))
        return np.column_stack([cases, hosp, mv]).astype(np.int64)

    def condition_observation_states(self, b, y, dt):
        if self.country == "england":
            base, _, _ = self.observation_components(b, dt)
            b.eH = np.log((y[3:6][None, :]+.5)/(base[:, 3:6]+.5))
            b.u_prev = b.x[:, :, U].sum(axis=1).astype(float)
            b.mv_prev[:] = float(y[6])

    def assimilate(self, b, y, dt, rng, phase="deployment"):
        """Weight the already propagated predictive particles, then resample."""
        b.assisted_state = None
        y = np.asarray(y, float)
        model = self.model(dt)
        if self.country == "california":
            mu = self.observation_components(b, dt)
            phi = self.params.observation_phi(dt)
            usual = nb_logpmf(y[:3], mu[:, :3], phi[:3]).sum(axis=1)
            outlier = nb_logpmf(y[:3], mu[:, :3], phi[:3]*.05).sum(axis=1)
            ll = np.logaddexp(np.log(.99)+usual, np.log(.01)+outlier)
            ll += nb_logpmf(y[3:], mu[:, 3:], phi[3:]).sum(axis=1)
        elif self.country == "belgium":
            mu = self.observation_components(b, dt)
            ll = nb_logpmf(y, np.maximum(mu, 1e-12), np.array([model.phi_case]*3+[45.,45.])).sum(axis=1)
        else:
            base, hm, mv = self.observation_components(b, dt)
            op = self.params.OBSERVATION_PARAMETERS["robust_cases"]
            eps, factor = op["common_day_outlier_probability"], op["outlier_nb_size_factor"]
            usual = nb_logpmf(y[:3], base[:, :3], self.phi_case).sum(axis=1)
            outlier = nb_logpmf(y[:3], base[:, :3], self.phi_case*factor).sum(axis=1)
            cases = np.logaddexp(np.log1p(-eps)+usual, np.log(eps)+outlier)
            lh = np.log(y[3:6]+.5)
            ll = cases + (norm.logpdf(lh, hm, self.h_sigma)-lh).sum(axis=1)
            ll += norm.logpdf(y[6], mv, self.c_mv*np.sqrt(np.maximum(b.mv_prev, 1)))
        unnormalized = b.logw + ll
        evidence = logsumexp(unnormalized)
        if not np.isfinite(evidence):
            raise RuntimeError("Particle weights collapsed")
        b.logw = unnormalized-evidence
        ess = 1/np.dot(b.weights, b.weights)
        self.condition_observation_states(b, y, dt)
        resampled = ess < .5*b.n
        if resampled:
            b.resample(systematic_resample(b.weights, rng))
        self.counters[phase]["pf_updates"] += 1
        self.assert_valid(b)
        return {"ess_fraction": ess/b.n, "resampled": bool(resampled), "logscore": float(evidence)}

    def assist_filter(self, b, truth, *, enabled=True, phase="deployment"):
        """Use current simulator state to assist a drifting PF policy estimate.

        This simulation-only support changes no particles, weights or SDs.
        A new propagation expires the point correction. Historical filtering
        calls assimilate directly and never has access to a simulated state.
        """
        b.assisted_state = None
        if not enabled:
            return b, []
        triggers = []
        med, _ = weighted_moments(self.state_matrix(b), b.weights)
        true = self.state_matrix(truth)[0]
        keys = self.state_names()
        for g, age in enumerate(self.ages):
            for key, floor, limit in (("E",80.,1.30),("I",40.,1.25),("H",5.,1.5),("U",3.,1.5)):
                j = g*12+keys.index(key)
                ratio = (true[j]+floor)/(med[j]+floor)
                if max(ratio, 1/ratio) > limit:
                    triggers.append(f"{age}_{key}")
            j = g*12+keys.index("q")
            ratio = true[j]/max(med[j], 1e-20)
            if max(ratio, 1/ratio) > 1.2:
                triggers.append(f"{age}_q")
            j = g*12+keys.index("S")
            if abs(true[j]-med[j])/self.population[g] > .0005:
                triggers.append(f"{age}_S")
        if triggers:
            self.correct_policy_point(b, truth)
            # Keep the existing diagnostic counter name for output compatibility.
            self.counters[phase]["model_assistance_events"] += 1
        return b, triggers

    @staticmethod
    def correct_policy_point(belief, truth):
        belief.assisted_state = truth.copy()
        belief.assisted_state.assisted_state = None

    def step_with_filter(self, truth, belief, action, dt, rng_truth, rng_pf,
                         *, phase="deployment", model_assistance=True, scenario=False):
        # Fixed daily seed consumption keeps paired transmission and reporting
        # streams aligned even when different actions change binomial draws.
        transition_seed, observation_seed = rng_truth.integers(0, 2**63-1, size=2)
        metrics = self.predict(truth, action, dt, np.random.default_rng(transition_seed), scenario=scenario)
        y = self.draw_observations(truth, dt, np.random.default_rng(observation_seed))[0]
        self.condition_observation_states(truth, y, dt)
        self.predict(belief, action, dt, rng_pf)
        try:
            diagnostic = self.assimilate(belief, y, dt, rng_pf, phase)
        except RuntimeError as error:
            if not model_assistance or "Particle weights collapsed" not in str(error):
                raise
            # Failed likelihood update: retain the predictive cloud and its
            # uncertainty, condition observation buffers, and correct only the
            # current policy point. No replicated-truth particle collapse.
            self.condition_observation_states(belief, y, dt)
            self.correct_policy_point(belief, truth)
            self.counters[phase]["model_assistance_events"] += 1
            self.counters[phase]["pf_updates"] += 1
            weights = belief.weights
            diagnostic = {"ess_fraction": float(1/np.dot(weights, weights)/belief.n),
                          "resampled": False, "logscore": None,
                          "observation_update_failed": True, "model_point_corrected": True}
            return truth, belief, y, metrics, diagnostic, ["numeric_filter_collapse"]
        belief, triggers = self.assist_filter(belief, truth, enabled=model_assistance, phase=phase)
        diagnostic["model_point_corrected"] = bool(triggers)
        return truth, belief, y, metrics, diagnostic, triggers

    @staticmethod
    def state_names():
        return (*COMPARTMENTS, "D", "q", "E", "I")

    def state_matrix(self, b):
        states = np.concatenate([b.x.astype(float), b.deaths[:, :, None], np.exp(b.logq)[:, :, None],
                                 (b.x[:, :, E1]+b.x[:, :, E2])[:, :, None],
                                 (b.x[:, :, I1]+b.x[:, :, I2])[:, :, None]], axis=2)
        return states.reshape(b.n, -1)

    def state_statistics(self, b):
        """Actual PF median and SD, unaffected by model assistance."""
        return weighted_summary(self.state_matrix(b), b.weights)

    def policy_statistics(self, b):
        mean, std = weighted_moments(self.state_matrix(b), b.weights)
        if b.assisted_state is not None:
            mean = self.state_matrix(b.assisted_state)[0].copy()
        return mean, std

    def state_row(self, b):
        med, std = self.state_statistics(b)
        mean, _ = weighted_moments(self.state_matrix(b), b.weights)
        row = {f"{age}_{state}_{stat}": float(values[g*12+j])
                for g, age in enumerate(self.ages) for j, state in enumerate(self.state_names())
                for stat, values in (("mean", mean), ("median", med), ("std", std))}
        center = self.policy_statistics(b)[0]
        row.update({f"{age}_{state}_policy_estimate": float(center[g*12+j])
                    for g, age in enumerate(self.ages) for j, state in enumerate(self.state_names())})
        row["model_point_corrected"] = b.assisted_state is not None
        return row

    def feature_names(self):
        return [f"{age}_{state}_{stat}" for age in self.ages for stat in ("mean", "std")
                for state in POLICY_STATES] + [f"previous_action_{age}" for age in self.ages] + [
                    "remaining_control_fraction", "remaining_budget_fraction"]

    def features(self, b, action_history, remaining_days, spent):
        mean, std = self.policy_statistics(b)
        indices = [self.state_names().index(state) for state in POLICY_STATES]
        mean = mean.reshape(3, 12)[:, indices]
        std = std.reshape(3, 12)[:, indices]
        scales = np.repeat(self.population.astype(float)[:, None], 6, axis=1)
        scales[:, -1] = self.base.q
        values = np.concatenate([mean/scales, std/scales], axis=1).ravel().tolist()
        history = list(action_history)
        values.extend(history[-1] if history else np.ones(3))
        values.extend([max(remaining_days, 0)/self.control_days, (self.budget-spent)/self.budget])
        result = np.asarray(values, np.float32)
        if len(result) != len(self.feature_names()) or not np.isfinite(result).all():
            raise RuntimeError("Invalid posterior mean/SD policy state")
        return result

    def assert_valid(self, b):
        if b.x.shape != (b.n, 3, 8) or np.any(b.x < 0):
            raise RuntimeError("Invalid compartment values")
        if not np.array_equal(b.x.sum(axis=2), np.broadcast_to(self.population, (b.n, 3))):
            raise RuntimeError("Population conservation failed")
        # Individual impossible particles legitimately have log-weight -inf.
        # A finite normalizing mass is required; zero mass is never reset here.
        invalid_weights = (np.isnan(b.logw).any() or np.isposinf(b.logw).any()
                           or not np.isfinite(b.logw).any())
        if not np.isfinite(b.logq).all() or invalid_weights:
            raise RuntimeError("Nonfinite particle state")
