"""Vectorised version of the fair comparison of a tuned fixed weight with a tuned adaptive weight.

It reproduces `fusion.rescue.select_best_fixed_beta_arm_cv` and `tune_adaptive_anchor_cv` (nested
anchor selection, five inner participant-grouped folds) selection by selection, but takes the
participant-to-fold assignment as an argument and evaluates all anchors as matrix operations, so
the comparison can be repeated over many fold assignments and with other estimator inputs.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from fusion.arms import KEY_COLUMNS
from fusion.data import build_working_frame
from fusion.reliability import RANDOM_STATE
from fusion.rescue import ANCHOR_GRID, BETA_GRID

from authorship.attribution import PROBABILITY_FLOOR  # noqa: E402  (the floor fuse() applies)

CLIP = 1e-6


def groupkfold_assignment(participants: np.ndarray, n_splits: int = 5) -> np.ndarray:
    """Fold index per row from scikit-learn's GroupKFold, in the order its splits are produced."""
    participants = np.asarray(participants)
    folds = np.full(len(participants), -1, dtype=int)
    for k, (_, test) in enumerate(GroupKFold(n_splits=n_splits).split(
            np.zeros((len(participants), 1)), groups=participants)):
        folds[test] = k
    return folds


def random_fold_assignment(participants: np.ndarray, rng: np.random.Generator, n_splits: int = 5) -> np.ndarray:
    """Permute the unique participants and deal them into folds in turn; one call draws one assignment."""
    participants = np.asarray(participants)
    unique = np.unique(participants)
    fold_of = {p: k % n_splits for k, p in enumerate(rng.permutation(unique))}
    return np.array([fold_of[p] for p in participants])


def neural_features(p_neural: np.ndarray) -> np.ndarray:
    """Entropy (bits), top-1 probability and top-1 minus top-2 margin, columns in that order."""
    p = np.asarray(p_neural, dtype=float)
    clipped = np.clip(p, 1e-12, 1.0)
    entropy = -np.sum(clipped * np.log2(clipped), axis=1)
    ordered = np.sort(p, axis=1)[:, ::-1]
    return np.column_stack([entropy, p.max(axis=1), ordered[:, 0] - ordered[:, 1]])


def prior_inputs(prior_model: str) -> dict:
    """Arrays for one prior, rows sorted by the selection key."""
    frame = build_working_frame(prior_model)
    frame = frame.sort_values(list(KEY_COLUMNS)).reset_index(drop=True)
    p_neural = np.stack([np.asarray(p, dtype=float) for p in frame["p_neural"]])
    p_lm = np.stack([np.asarray(p, dtype=float) for p in frame["p_lm"]])
    return {
        "p_neural": p_neural,
        "p_lm": p_lm,
        "log_neural": np.log(np.maximum(p_neural, PROBABILITY_FLOOR)),
        "log_prior": np.log(np.maximum(p_lm, PROBABILITY_FLOOR)),
        "target": frame["target_code"].to_numpy().astype(int) - 1,
        "neural_correct": frame["neural_correct"].to_numpy().astype(bool),
        "participants": frame["participant_id"].to_numpy(),
        "contexts": frame["context_prefix"].to_numpy(),
        "n_flashes": frame["n_flashes"].to_numpy().astype(float),
        "n_flashes_total": (frame["n_flashes"] + frame["n_flashes_dropped"]).to_numpy().astype(float),
        "features": neural_features(p_neural),
    }


def _fused_correct(beta, log_neural, log_prior, target) -> np.ndarray:
    scores = np.asarray(beta, dtype=float).reshape(-1, 1) * log_neural + log_prior
    return scores.argmax(axis=1) == target


def _logistic(features: np.ndarray, labels: np.ndarray) -> LogisticRegression:
    return LogisticRegression(random_state=RANDOM_STATE, max_iter=1000).fit(features, labels)


def inner_out_of_fold(features: np.ndarray, labels: np.ndarray, groups: np.ndarray, inner_folds: int) -> np.ndarray:
    out = np.full(len(labels), np.nan)
    for tr, te in GroupKFold(n_splits=inner_folds).split(features, labels, groups):
        out[te] = _logistic(features[tr], labels[tr]).predict_proba(features[te])[:, 1]
    return out


def anchor_beta(g: np.ndarray, beta_min: float, beta_max: float) -> np.ndarray:
    return beta_min * (beta_max / beta_min) ** np.clip(g, CLIP, 1 - CLIP)


def fair_comparison(features, log_neural, log_prior, target, neural_correct, participants, fold_of_row,
                    inner_folds: int = 5, beta_grid=BETA_GRID, anchor_grid=ANCHOR_GRID) -> dict:
    """Per-selection net correct gain of the tuned fixed arm and of the tuned adaptive arm.

    Both arms are tuned on the training participants of each fold and applied to the held-out
    participants. The reliability estimate g is the logistic probability that the neural argmax is
    correct given `features`; the anchor is chosen on inner out-of-fold g of the training rows.
    """
    n = len(target)
    neural_correct = np.asarray(neural_correct, dtype=bool)
    fixed_gain = np.zeros(n)
    adaptive_gain = np.zeros(n)
    choices = []
    for k in np.unique(fold_of_row):
        test = fold_of_row == k
        train = ~test
        ln, lp, tg = log_neural[train], log_prior[train], target[train]
        rates = [float(_fused_correct(b, ln, lp, tg).mean()) for b in beta_grid]
        best_beta = beta_grid[int(np.argmax(rates))]
        fixed_gain[test] = (_fused_correct(best_beta, log_neural[test], log_prior[test], target[test]).astype(int)
                            - neural_correct[test].astype(int))

        labels = neural_correct[train].astype(int)
        model = _logistic(features[train], labels)
        g_test = model.predict_proba(features[test])[:, 1]
        g_train = inner_out_of_fold(features[train], labels, participants[train], inner_folds)
        anchor_rates = [float(_fused_correct(anchor_beta(g_train, *a), ln, lp, tg).mean()) for a in anchor_grid]
        best_index = int(np.argmax(anchor_rates))
        best_anchor = anchor_grid[best_index]
        # ties keep the first candidate in the search order, and the constant pairs come first
        tied_later_non_constant = best_anchor[0] == best_anchor[1] and any(
            anchor_rates[j] == anchor_rates[best_index] and anchor_grid[j][0] != anchor_grid[j][1]
            for j in range(best_index + 1, len(anchor_grid)))
        adaptive_gain[test] = (_fused_correct(anchor_beta(g_test, *best_anchor), log_neural[test], log_prior[test],
                                              target[test]).astype(int) - neural_correct[test].astype(int))
        choices.append({"fold": int(k), "fixed_beta": float(best_beta),
                        "anchor": [float(best_anchor[0]), float(best_anchor[1])],
                        "n_test_participants": int(len(np.unique(participants[test]))),
                        "constant_chosen_over_tied_non_constant": bool(tied_later_non_constant)})
    return {"fixed_gain": fixed_gain, "adaptive_gain": adaptive_gain, "fold_choices": choices}
