"""How often the search order decided the tuned adaptive arm's anchor.

The anchor grid lists the constant pairs (beta_min = beta_max) first, and a tie on training accuracy keeps the first
candidate. For the GroupKFold assignment and the 30 random assignments of participants to folds, the script counts the
prior-by-fold choices in which a constant pair was kept although a later non-constant pair had the same training accuracy.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from fusion.fast_fair import fair_comparison, groupkfold_assignment, random_fold_assignment
from fusion.fold_sensitivity import load_all_inputs

OUT = Path(__file__).resolve().parents[1] / "output" / "additional"


def count(names, inputs, folds) -> dict:
    n_choices = flagged = 0
    by_prior = {}
    for name in names:
        inp = inputs[name]
        r = fair_comparison(inp["features"], inp["log_neural"], inp["log_prior"], inp["target"], inp["neural_correct"],
                            inp["participants"], folds)
        k = sum(c["constant_chosen_over_tied_non_constant"] for c in r["fold_choices"])
        by_prior[name] = k
        flagged += k
        n_choices += len(r["fold_choices"])
    return {"fold_choices": n_choices, "constant_chosen_over_tied_non_constant": flagged,
            "priors_affected": sum(1 for v in by_prior.values() if v), "by_prior": by_prior}


def main() -> None:
    names, inputs = load_all_inputs()
    participants = inputs[names[0]]["participants"]
    rng = np.random.default_rng(20260821)
    result = {"groupkfold": count(names, inputs, groupkfold_assignment(participants, 5)), "random": []}
    for _ in range(30):
        result["random"].append(count(names, inputs, random_fold_assignment(participants, rng, 5)))
    flags = [r["constant_chosen_over_tied_non_constant"] for r in result["random"]]
    result["random_summary"] = {"min": int(min(flags)), "median": float(np.median(flags)), "max": int(max(flags))}
    (OUT / "anchor_tie_check.json").write_text(json.dumps(result, indent=1))
    print("GroupKFold:", result["groupkfold"]["constant_chosen_over_tied_non_constant"], "of", result["groupkfold"]["fold_choices"],
          "| random assignments:", result["random_summary"])


if __name__ == "__main__":
    main()
