"""Fair comparison of a tuned fixed weight with a tuned adaptive weight over many participant-to-fold
assignments.

The assignment used for every other analysis is scikit-learn's GroupKFold. Here the unique participants
are also dealt into five folds at random (30 assignments, seed 20260821, the draws used for the
reliability AUROC range), and the whole comparison is repeated for all 24 priors: fixed weight and anchor
chosen on the training participants of each fold, nested anchor selection, adaptive minus fixed net
correct gain per selection, crossed participant-and-context intervals.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from fusion.fast_fair import groupkfold_assignment, random_fold_assignment
from fusion.fold_sensitivity import load_all_inputs, run_assignment, summarize_assignment
from fusion.reliability import RANDOM_STATE

OUT = Path(__file__).resolve().parents[1] / "output" / "additional"
SEED_FOLDS = 20260821


def three_feature_auroc(features, labels, fold_of_row) -> float:
    oof = np.full(len(labels), np.nan)
    for k in np.unique(fold_of_row):
        test = fold_of_row == k
        model = LogisticRegression(random_state=RANDOM_STATE, max_iter=1000).fit(features[~test], labels[~test])
        oof[test] = model.predict_proba(features[test])[:, 1]
    return float(roc_auc_score(labels, oof))


def spread(values) -> dict:
    v = np.asarray(values, float)
    return {"min": float(v.min()), "median": float(np.median(v)), "max": float(v.max()), "mean": float(v.mean())}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-assignments", type=int, default=30)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--priors", default="all")
    parser.add_argument("--out", default=str(OUT / "fold_sensitivity.json"))
    args = parser.parse_args()

    names, inputs = load_all_inputs(None if args.priors == "all" else args.priors.split(","))
    first = inputs[names[0]]
    participants, contexts = first["participants"], first["contexts"]
    labels = first["neural_correct"].astype(int)
    rng = np.random.default_rng(SEED_FOLDS)
    assignments = {"groupkfold": groupkfold_assignment(participants, 5)}
    for i in range(args.n_assignments):
        assignments[f"random_{i + 1:02d}"] = random_fold_assignment(participants, rng, 5)

    per_assignment = {}
    for label, folds in assignments.items():
        start = time.time()
        run = run_assignment(names, inputs, folds)
        summary = summarize_assignment(run["diff"], names, participants, contexts, n_boot=args.n_boot)
        summary["auroc_three_feature"] = three_feature_auroc(first["features"], labels, folds)
        summary["constant_weight_in_every_fold"] = [
            n for n in names if all(c["anchor"][0] == c["anchor"][1] for c in run["fold_choices"][n])]
        per_assignment[label] = summary
        print(f"{label:11s} identical {summary['n_identical']:2d} adaptive {summary['n_favour_adaptive']} "
              f"fixed {summary['n_favour_fixed']} cross {summary['n_cross_zero']:2d} "
              f"pooled {summary['pooled_mean']:+.5f} AUROC {summary['auroc_three_feature']:.3f} "
              f"({time.time() - start:.0f}s)", flush=True)

    random_runs = [v for k, v in per_assignment.items() if k.startswith("random_")]
    across = {
        "n_assignments": len(random_runs),
        "n_identical": spread([r["n_identical"] for r in random_runs]),
        "n_favour_adaptive": spread([r["n_favour_adaptive"] for r in random_runs]),
        "n_favour_fixed": spread([r["n_favour_fixed"] for r in random_runs]),
        "n_cross_zero": spread([r["n_cross_zero"] for r in random_runs]),
        "n_participant_only_favour_adaptive": spread([r["participant_counts"]["favour_adaptive"] for r in random_runs]),
        "n_participant_only_favour_fixed": spread([r["participant_counts"]["favour_fixed"] for r in random_runs]),
        "pooled_mean": spread([r["pooled_mean"] for r in random_runs]),
        "pooled_mean_ci_lower": spread([r["pooled_mean_ci_crossed"][0] for r in random_runs]),
        "pooled_mean_ci_upper": spread([r["pooled_mean_ci_crossed"][1] for r in random_runs]),
        "auroc_three_feature": spread([r["auroc_three_feature"] for r in random_runs]),
        "n_simultaneous_band_excludes_zero": spread([len(r["simultaneous_excludes_zero"]) for r in random_runs]),
        "inside_margin_among_non_identical": {
            m: spread([r["inside_margin_among_non_identical"][m] for r in random_runs])
            for m in random_runs[0]["inside_margin_among_non_identical"]},
        "n_non_identical": spread([r["n_non_identical"] for r in random_runs]),
        "per_prior": {
            n: {
                "diff": spread([r["priors"][n]["diff"] for r in random_runs]),
                "share_assignments_identical": float(np.mean([r["priors"][n]["identical"] for r in random_runs])),
                "share_assignments_crossed_excludes_zero": float(np.mean(
                    [(r["priors"][n]["crossed"][0] > 0) or (r["priors"][n]["crossed"][1] < 0) for r in random_runs])),
                "max_abs_crossed_limit": float(max(max(abs(r["priors"][n]["crossed"][0]), abs(r["priors"][n]["crossed"][1]))
                                                  for r in random_runs)),
            } for n in names},
    }
    result = {"seed_folds": SEED_FOLDS, "n_boot": args.n_boot, "n_selections": int(len(participants)),
              "orientation": "adaptive minus fixed net correct gain; positive favours adaptive",
              "per_assignment": per_assignment, "across_random_assignments": across}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    lines = [f"Fold sensitivity over {across['n_assignments']} random participant-fold assignments (24 priors)"]
    for key in ("n_identical", "n_favour_adaptive", "n_favour_fixed", "n_cross_zero", "n_participant_only_favour_adaptive",
                "n_participant_only_favour_fixed", "pooled_mean", "pooled_mean_ci_lower", "pooled_mean_ci_upper",
                "auroc_three_feature", "n_simultaneous_band_excludes_zero", "n_non_identical"):
        s = across[key]
        lines.append(f"{key:40s} min {s['min']:.5f} median {s['median']:.5f} max {s['max']:.5f} mean {s['mean']:.5f}")
    for m, s in across["inside_margin_among_non_identical"].items():
        lines.append(f"inside +-{m} among non-identical        min {s['min']:.0f} median {s['median']:.0f} max {s['max']:.0f}")
    out.with_suffix(".txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
