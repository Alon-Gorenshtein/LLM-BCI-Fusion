"""Calibration of the neural posterior's top-1 probability within bins of posterior entropy."""
from __future__ import annotations

import numpy as np


def expected_calibration_error(conf: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> float:
    conf = np.asarray(conf, dtype=float)
    correct = np.asarray(correct, dtype=float)
    ids = np.clip(np.digitize(conf, np.linspace(0, 1, n_bins + 1)[1:-1]), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = ids == b
        if m.any():
            ece += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return float(ece)


def calibration_by_entropy_bin(entropy, conf_raw, conf_scaled, correct, participants, n_bins: int = 5,
                               n_boot: int = 2000, seed: int = 20260820) -> dict:
    """Equal-count entropy bins; per bin the mean confidence (raw and scaled), the observed accuracy and the gap
    (mean confidence minus accuracy), with 95% intervals from resampling participants."""
    entropy, conf_raw, conf_scaled = (np.asarray(x, dtype=float) for x in (entropy, conf_raw, conf_scaled))
    correct = np.asarray(correct, dtype=float)
    edges = np.quantile(entropy, np.linspace(0, 1, n_bins + 1))
    bin_of = np.clip(np.digitize(entropy, edges[1:-1]), 0, n_bins - 1)
    _, p_idx = np.unique(participants, return_inverse=True)
    n_p = int(p_idx.max()) + 1
    rng = np.random.default_rng(seed)

    def stats(w):
        rows = []
        for b in range(n_bins):
            m = (bin_of == b) * w
            total = m.sum()
            acc = (m * correct).sum() / total
            rows.append((acc, (m * conf_raw).sum() / total, (m * conf_scaled).sum() / total))
        return np.array(rows)

    point = stats(np.ones(len(correct)))
    boot = np.stack([stats(rng.multinomial(n_p, np.full(n_p, 1.0 / n_p))[p_idx].astype(float)) for _ in range(n_boot)])
    gap_raw_b = boot[:, :, 1] - boot[:, :, 0]
    gap_scaled_b = boot[:, :, 2] - boot[:, :, 0]
    bins = []
    for b in range(n_bins):
        members = bin_of == b
        bins.append({
            "bin": b + 1, "n": int(members.sum()),
            "entropy_range": [float(entropy[members].min()), float(entropy[members].max())],
            "mean_entropy": float(entropy[members].mean()),
            "accuracy": float(point[b, 0]),
            "accuracy_ci": [float(x) for x in np.percentile(boot[:, b, 0], [2.5, 97.5])],
            "mean_confidence_raw": float(point[b, 1]), "mean_confidence_scaled": float(point[b, 2]),
            "gap_raw": float(point[b, 1] - point[b, 0]), "gap_scaled": float(point[b, 2] - point[b, 0]),
            "gap_raw_ci": [float(x) for x in np.percentile(gap_raw_b[:, b], [2.5, 97.5])],
            "gap_scaled_ci": [float(x) for x in np.percentile(gap_scaled_b[:, b], [2.5, 97.5])],
        })
    return {"n_bins": n_bins, "n_boot": n_boot, "bins": bins,
            "ece_raw": expected_calibration_error(conf_raw, correct),
            "ece_scaled": expected_calibration_error(conf_scaled, correct)}
