"""Temperature scaling of the neural posterior. A fusion weight beta on the neural log-probabilities is an
inverse temperature, so a single tuned beta rescales confidence for all selections at once."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp


def temperature_scale(log_neural: np.ndarray, temperature: float) -> np.ndarray:
    z = np.asarray(log_neural, dtype=float) / float(temperature)
    return np.exp(z - logsumexp(z, axis=1, keepdims=True))


def fit_temperature(log_neural: np.ndarray, target: np.ndarray) -> float:
    """The temperature that minimises the negative log-likelihood of the true symbol (search over log T in [-3, 3])."""
    log_neural = np.asarray(log_neural, dtype=float)
    rows = np.arange(len(target))

    def nll(log_t: float) -> float:
        z = log_neural / np.exp(log_t)
        return float(-(z[rows, target] - logsumexp(z, axis=1)).mean())

    return float(np.exp(minimize_scalar(nll, bounds=(-3.0, 3.0), method="bounded").x))
