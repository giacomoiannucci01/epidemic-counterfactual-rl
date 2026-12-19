"""Original epidemic-model inputs, NB2 likelihood and initial particle cloud."""
from dataclasses import dataclass

import numpy as np
from scipy.special import gammaln, xlogy

S, E1, E2, I1, I2, H, U, R = range(8)


@dataclass(frozen=True)
class Model:
    population: np.ndarray
    contact_matrix: np.ndarray
    q: float
    pE: float
    pI: float
    p_hospital: np.ndarray  # eventual probability after infection
    p_icu: np.ndarray      # eventual probability after hospitalisation
    p_exit_hospital: np.ndarray
    p_exit_icu: float
    rho_case: np.ndarray
    phi_case: float
    phi_hospital: float
    delay_case: np.ndarray
    delay_hospital: np.ndarray
    xi: float = 1.0

    def __post_init__(self):
        for name in ('population', 'contact_matrix', 'p_hospital', 'p_icu',
                     'p_exit_hospital', 'rho_case', 'delay_case', 'delay_hospital'):
            a = np.array(getattr(self, name), copy=True)
            a.setflags(write=False)
            object.__setattr__(self, name, a)
        if self.population.shape != (3,) or self.contact_matrix.shape != (3, 3):
            raise ValueError('Exactly three age groups are required.')
        if np.any(self.population <= 0) or not np.isfinite(self.population).all():
            raise ValueError('Populations must be finite and positive.')
        if np.any(self.contact_matrix < 0) or not np.isfinite(self.contact_matrix).all():
            raise ValueError('Contacts must be finite and nonnegative.')
        if self.q <= 0 or not np.isfinite(self.q):
            raise ValueError('q must be a finite positive fixed constant.')
        for p in (self.pE, self.pI, self.p_hospital, self.p_icu,
                  self.p_exit_hospital, self.p_exit_icu, self.rho_case):
            if not np.isfinite(p).all() or np.any(np.asarray(p) <= 0) or np.any(np.asarray(p) > 1):
                raise ValueError('Transition/reporting probabilities must lie in (0,1].')
        if not np.isfinite([self.phi_case,self.phi_hospital]).all() or self.phi_case <= 0 or self.phi_hospital <= 0:
            raise ValueError('NB sizes must be positive.')
        for p in (self.delay_case, self.delay_hospital):
            if np.any(p < 0) or not np.isclose(p.sum(), 1):
                raise ValueError('Delay probabilities must sum to one.')

    @property
    def phi(self):
        return np.array([self.phi_case] * 3 + [self.phi_hospital] * 3)

    def to_dict(self):
        return {k: v.tolist() if isinstance(v, np.ndarray) else v
                for k, v in self.__dict__.items()}

    @classmethod
    def from_dict(cls, d):
        return cls(**d)


def shift_history(history: np.ndarray, new_value: np.ndarray) -> np.ndarray:
    out = np.empty_like(history)
    out[..., 1:] = history[..., :-1]
    out[..., 0] = new_value
    return out


def nb_logpmf(y, mu, phi):
    """NB2 with Var = mu + mu**2/phi. Zero means are handled exactly.

    A positive observation with mean zero has log likelihood -inf. Do not
    silently clip the mean or reset a failed particle filter to uniform weights.
    """
    y, mu, phi = np.broadcast_arrays(np.asarray(y), np.asarray(mu), np.asarray(phi))
    if np.any(mu < 0) or np.any(phi <= 0) or np.any(y < 0):
        raise ValueError('Negative mean/count or nonpositive NB size.')
    out = (gammaln(y + phi) - gammaln(phi) - gammaln(y + 1) +
           xlogy(phi, phi / (phi + mu)) + xlogy(y, mu / (phi + mu)))
    return out


@dataclass
class Cloud:
    x: np.ndarray
    case_history: np.ndarray
    hospital_history: np.ndarray
    logw: np.ndarray
    roots: np.ndarray

    def resample(self, indices):
        # EVERY part of each particle must follow the same ancestor index.
        self.x = self.x[indices].copy()
        self.case_history = self.case_history[indices].copy()
        self.hospital_history = self.hospital_history[indices].copy()
        self.roots = self.roots[indices].copy()
        self.logw = np.full(len(indices), -np.log(len(indices)))


def initial_cloud(mean_x, mean_ch, mean_hh, model: Model, n: int, log_sd: float, rng):
    """Explicit empirical-Bayes starting prior after the calibration window.

    Shared age multipliers keep active compartments and their prehistory on
    comparable scales. This is an assumed distribution, not a recovered
    posterior from the preceding deterministic calibration. R is scenario-fixed.
    """
    if n < 2 or log_sd < 0:
        raise ValueError('Need >=2 particles and nonnegative initial log SD.')
    scales = rng.lognormal(-0.5 * log_sd**2, log_sd, size=(n, 3))
    # Prior is truncated if active stock plus removed would exceed population.
    max_scale = (model.population - mean_x[:, R] - 1) / mean_x[:, 1:7].sum(axis=-1)
    if np.any(max_scale <= 0):
        raise ValueError('Invalid starting state.')
    bad = scales >= max_scale
    for _ in range(1000):
        if not bad.any():
            break
        scales[bad] = rng.lognormal(-.5*log_sd**2, log_sd, size=bad.sum())
        bad = scales >= max_scale
    if bad.any():
        raise RuntimeError('Cannot sample a population-conserving initial prior.')
    x = np.zeros((n, 3, 8), np.int64)
    x[:, :, 1:7] = np.rint(mean_x[None, :, 1:7] * scales[:, :, None]).astype(np.int64)
    x[:, :, R] = np.rint(mean_x[None, :, R]).astype(np.int64)
    x[:, :, 0] = model.population - x[:, :, 1:].sum(axis=-1)
    if np.any(x < 0):
        raise RuntimeError('Rounding caused an invalid initial particle.')
    ch = np.rint(mean_ch[None, :, :] * scales[:, :, None]).astype(np.int64)
    hh = np.rint(mean_hh[None, :, :] * scales[:, :, None]).astype(np.int64)
    return Cloud(x, ch, hh, np.full(n, -np.log(n)), np.arange(n))
