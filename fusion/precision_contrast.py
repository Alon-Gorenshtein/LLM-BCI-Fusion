"""Fair comparison of a tuned fixed weight with a tuned adaptive weight when the language-model prior of every
context is replaced by another version of the same prior (for example the same model scored in reduced precision)."""
from __future__ import annotations

import numpy as np

from fusion.clustering import bootstrap_means, percentile_ci
from fusion.fast_fair import fair_comparison, groupkfold_assignment
from fusion.rescue import BETA_GRID

from authorship.attribution import PROBABILITY_FLOOR  # noqa: E402


def contrast_with_prior_matrix(inp: dict, p_lm: np.ndarray, n_boot: int = 2000, seed: int = 20260820) -> dict:
    """`inp` is `fusion.fast_fair.prior_inputs(...)` of the stored prior; `p_lm` is (n_selections, 36)."""
    log_prior = np.log(np.maximum(np.asarray(p_lm, float), PROBABILITY_FLOOR))
    folds = groupkfold_assignment(inp["participants"], 5)
    stored = fair_comparison(inp["features"], inp["log_neural"], inp["log_prior"], inp["target"], inp["neural_correct"],
                             inp["participants"], folds)
    new = fair_comparison(inp["features"], inp["log_neural"], log_prior, inp["target"], inp["neural_correct"],
                          inp["participants"], folds)
    diff = new["adaptive_gain"] - new["fixed_gain"]
    crossed = percentile_ci(bootstrap_means(diff, inp["participants"], inp["contexts"], "crossed", n_boot, seed))
    participant = percentile_ci(bootstrap_means(diff, inp["participants"], inp["contexts"], "participant", n_boot, seed))
    by_beta = {}
    for beta in BETA_GRID:
        scores = beta * inp["log_neural"] + log_prior
        by_beta[str(beta)] = float(((scores.argmax(1) == inp["target"]).astype(int) - inp["neural_correct"].astype(int)).mean())
    return {
        "fixed_net_gain": float(new["fixed_gain"].mean()),
        "adaptive_net_gain": float(new["adaptive_gain"].mean()),
        "diff_adaptive_minus_fixed": float(diff.mean()),
        "ci_crossed": [float(crossed[0][0]), float(crossed[1][0])],
        "ci_participant": [float(participant[0][0]), float(participant[1][0])],
        "n_adaptive_better": int((diff > 0).sum()), "n_fixed_better": int((diff < 0).sum()),
        "identical_on_every_selection": bool((diff == 0).all()),
        "fixed_gain_by_beta": by_beta,
        "fold_choices": new["fold_choices"],
        "n_decisions_changed_fixed": int((new["fixed_gain"] != stored["fixed_gain"]).sum()),
        "n_decisions_changed_adaptive": int((new["adaptive_gain"] != stored["adaptive_gain"]).sum()),
        "top_symbol_changed_selections": int((np.asarray(p_lm).argmax(1) != inp["p_lm"].argmax(1)).sum()),
    }
