"""California model inputs; numerical source metadata are bundled with the data."""
from datetime import date
import json

import numpy as np
from scipy.special import expit, logit

from .paths import ROOT

PROFILE = json.loads((ROOT / "data/california/model_parameters.json").read_text())
TRANSMISSION_PROCESS = {"common_daily_sd": .10, "age_daily_sd": .08}
HOUSEHOLD_CONTACTS = PROFILE["contacts"]["home"]
NONHOUSEHOLD_CONTACTS = sum(np.asarray(PROFILE["contacts"][key])
                            for key in ("school", "work", "community")).tolist()
WEEKDAY_FACTORS = np.asarray(PROFILE["initial"]["weekday"])
MORTALITY = expit(logit(np.asarray(PROFILE["mortality"])) +
    np.asarray(PROFILE["initial_mortality_branch_offsets"])[:, None]).tolist()
GOVERNMENT_BUDGET = 44.34727716242544


def _model(stage):
    original = PROFILE[stage]
    return {key: original[key] for key in ("population", "q", "pE", "pI", "xi",
        "p_hospital", "p_icu", "p_exit_hospital", "p_exit_icu", "rho_case", "delay_case")} | {
        "contact_matrix": (np.asarray(HOUSEHOLD_CONTACTS)+NONHOUSEHOLD_CONTACTS).tolist(),
        "phi_case": float(original["phi"][0]), "phi_hospital": 45., "delay_hospital": [1., 0.]}


INITIAL_MODEL = _model("initial")
DECEMBER_MODEL = _model("december")


def observation_phi(day):
    return np.asarray(PROFILE["december" if day >= date(2020, 12, 7) else "initial"]["phi"])


def mortality_at(day):
    stage = "december" if day >= date(2020, 12, 7) else "initial"
    return expit(logit(np.asarray(PROFILE["mortality"])) +
                 np.asarray(PROFILE[f"{stage}_mortality_branch_offsets"])[:, None])
