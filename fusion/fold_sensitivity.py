"""Adaptive-minus-fixed contrast for every prior under one participant-to-fold assignment, with the
summaries the manuscript reports (counts by interval, pooled mean, simultaneous band, margins)."""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from fusion.clustering import bootstrap_means, percentile_ci, simultaneous_band
from fusion.data import AUTHORSHIP_ROOT
from fusion.fast_fair import fair_comparison, prior_inputs

MARGINS = (0.005, 0.010, 0.020)
SEED = 20260820


def non_null_priors() -> list[str]:
    frame = pd.read_parquet(AUTHORSHIP_ROOT / "output" / "intermediate" / "attribution.parquet",
                            columns=["prior_model"])
    return sorted(m for m in frame["prior_model"].unique() if m != "uniform")


def load_all_inputs(priors: list[str] | None = None) -> tuple[list[str], dict]:
    names = priors or non_null_priors()
    return names, {name: prior_inputs(name) for name in names}


def run_assignment(names: list[str], inputs: dict, fold_of_row: np.ndarray,
                   features_fn: Callable[[str, dict], np.ndarray] | None = None) -> dict:
    """Adaptive minus fixed net correct gain per selection (n x k) and the chosen weights per fold."""
    columns, choices, fixed, adaptive = [], {}, {}, {}
    for name in names:
        inp = inputs[name]
        features = inp["features"] if features_fn is None else features_fn(name, inp)
        result = fair_comparison(features, inp["log_neural"], inp["log_prior"], inp["target"],
                                 inp["neural_correct"], inp["participants"], fold_of_row)
        columns.append(result["adaptive_gain"] - result["fixed_gain"])
        fixed[name], adaptive[name] = result["fixed_gain"], result["adaptive_gain"]
        choices[name] = result["fold_choices"]
    return {"diff": np.column_stack(columns), "fold_choices": choices, "fixed": fixed, "adaptive": adaptive}


def summarize_assignment(diff: np.ndarray, names: list[str], participants: np.ndarray, contexts: np.ndarray,
                         n_boot: int = 2000, seed: int = SEED) -> dict:
    k = diff.shape[1]
    point = diff.mean(axis=0)
    identical = np.array([bool((diff[:, j] == 0).all()) for j in range(k)])
    boots = {s: bootstrap_means(diff, participants, contexts, scheme=s, n_boot=n_boot, seed=seed)
             for s in ("participant", "crossed")}
    ci = {s: percentile_ci(b) for s, b in boots.items()}
    lo_band, hi_band, multiplier = simultaneous_band(boots["crossed"], point)
    pooled = boots["crossed"].mean(axis=1)

    def counts(scheme: str) -> dict:
        lower, upper = ci[scheme]
        live = ~identical
        return {
            "favour_adaptive": int(((lower > 0) & live).sum()),
            "favour_fixed": int(((upper < 0) & live).sum()),
            "cross_zero": int(((lower <= 0) & (upper >= 0) & live).sum()),
        }

    crossed_counts, participant_counts = counts("crossed"), counts("participant")
    lower, upper = ci["crossed"]
    inside = {f"{m:.3f}": int((((lower > -m) & (upper < m)) & ~identical).sum()) for m in MARGINS}
    priors = {}
    for j, name in enumerate(names):
        priors[name] = {
            "diff": float(point[j]),
            "crossed": [float(ci["crossed"][0][j]), float(ci["crossed"][1][j])],
            "participant": [float(ci["participant"][0][j]), float(ci["participant"][1][j])],
            "n_adaptive_better": int((diff[:, j] > 0).sum()),
            "n_fixed_better": int((diff[:, j] < 0).sum()),
            "identical": bool(identical[j]),
        }
    return {
        "n_identical": int(identical.sum()),
        "n_favour_adaptive": crossed_counts["favour_adaptive"],
        "n_favour_fixed": crossed_counts["favour_fixed"],
        "n_cross_zero": crossed_counts["cross_zero"],
        "participant_counts": participant_counts,
        "inside_margin_among_non_identical": inside,
        "n_non_identical": int((~identical).sum()),
        "pooled_mean": float(point.mean()),
        "pooled_mean_ci_crossed": [float(x) for x in np.percentile(pooled, [2.5, 97.5])],
        "simultaneous_multiplier": float(multiplier),
        "simultaneous_excludes_zero": [n for i, n in enumerate(names) if lo_band[i] > 0 or hi_band[i] < 0],
        "priors": priors,
    }


def oof_auroc(features: np.ndarray, labels: np.ndarray, fold_of_row: np.ndarray) -> float:
    """Out-of-fold AUROC of the logistic reliability estimate of `labels` (neural argmax correct)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    from fusion.reliability import RANDOM_STATE

    oof = np.full(len(labels), np.nan)
    for k in np.unique(fold_of_row):
        test = fold_of_row == k
        model = LogisticRegression(random_state=RANDOM_STATE, max_iter=1000).fit(features[~test], labels[~test])
        oof[test] = model.predict_proba(features[test])[:, 1]
    return float(roc_auc_score(labels, oof))


def spread(values) -> dict:
    v = np.asarray(values, float)
    return {"min": float(v.min()), "median": float(np.median(v)), "max": float(v.max()), "mean": float(v.mean())}
