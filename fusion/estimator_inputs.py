"""Additional inputs for the trial-level reliability estimator. Neither is computed from the target:
the entropy of the language-model prior at that position and the number of flashes of the selection."""
from __future__ import annotations

import numpy as np


def lm_entropy_bits(p_lm: np.ndarray) -> np.ndarray:
    """Shannon entropy in bits of each row of the prior posterior (probabilities clipped at 1e-12)."""
    p = np.clip(np.asarray(p_lm, dtype=float), 1e-12, 1.0)
    return -np.sum(p * np.log2(p), axis=1)


def log_flash_count(n_flashes: np.ndarray) -> np.ndarray:
    return np.log(np.asarray(n_flashes, dtype=float))


def extended_features(base: np.ndarray, prior_entropy: np.ndarray, log_flashes: np.ndarray,
                      use_prior_entropy: bool, use_flashes: bool) -> np.ndarray:
    """The three posterior-shape columns, then prior entropy and/or log flashes."""
    columns = [np.asarray(base, dtype=float)]
    if use_prior_entropy:
        columns.append(np.asarray(prior_entropy, dtype=float).reshape(-1, 1))
    if use_flashes:
        columns.append(np.asarray(log_flashes, dtype=float).reshape(-1, 1))
    return np.hstack(columns)
