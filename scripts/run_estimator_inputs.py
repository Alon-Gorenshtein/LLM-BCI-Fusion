"""Language-model prior entropy and flashes per selection as additional inputs of the reliability estimator.

Each variant is a logistic model of whether the neural argmax is correct, with the three posterior-shape
features plus (a) the entropy of the language-model prior at that position, (b) the log of the number of
flashes presented in the selection, or (c) both. Neither input uses the target. For each variant the
script reports the out-of-fold AUROC (GroupKFold assignment and 30 random participant-fold assignments)
and runs the fair comparison of a tuned fixed weight with a tuned adaptive weight for all 24 priors.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from fusion.estimator_inputs import extended_features, lm_entropy_bits, log_flash_count
from fusion.fast_fair import groupkfold_assignment, random_fold_assignment
from fusion.fold_sensitivity import load_all_inputs, oof_auroc, run_assignment, spread, summarize_assignment

OUT = Path(__file__).resolve().parents[1] / "output" / "additional"
SEED_FOLDS = 20260821
VARIANTS = {
    "posterior_shape_only": (False, False),
    "plus_prior_entropy": (True, False),
    "plus_flashes": (False, True),
    "plus_both": (True, True),
}


def features_for(flags):
    use_entropy, use_flashes = flags

    def build(name, inp):
        return extended_features(inp["features"], lm_entropy_bits(inp["p_lm"]), log_flash_count(inp["n_flashes_total"]),
                                 use_entropy, use_flashes)
    return build


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-assignments", type=int, default=30)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--out", default=str(OUT / "estimator_inputs.json"))
    args = parser.parse_args()

    names, inputs = load_all_inputs()
    first = inputs[names[0]]
    participants, contexts = first["participants"], first["contexts"]
    labels = first["neural_correct"].astype(int)
    rng = np.random.default_rng(SEED_FOLDS)
    assignments = {"groupkfold": groupkfold_assignment(participants, 5)}
    for i in range(args.n_assignments):
        assignments[f"random_{i + 1:02d}"] = random_fold_assignment(participants, rng, 5)

    result = {"n_selections": int(len(labels)), "n_boot": args.n_boot, "variants": {}}
    for variant, flags in VARIANTS.items():
        build = features_for(flags)
        start = time.time()
        auroc = {label: {n: oof_auroc(build(n, inputs[n]), labels, folds) for n in (names if flags[0] else names[:1])}
                 for label, folds in assignments.items()}
        entry = {
            "flags": {"prior_entropy": flags[0], "flashes": flags[1]},
            "auroc_groupkfold": auroc["groupkfold"],
            "auroc_random_mean_by_prior": {
                n: spread([auroc[k][n] for k in auroc if k.startswith("random_")]) for n in auroc["groupkfold"]},
        }
        per_assignment = {}
        for label, folds in assignments.items():
            run = run_assignment(names, inputs, folds, features_fn=build)
            per_assignment[label] = summarize_assignment(run["diff"], names, participants, contexts, n_boot=args.n_boot)
            print(f"{variant:22s} {label:11s} identical {per_assignment[label]['n_identical']:2d} "
                  f"adaptive {per_assignment[label]['n_favour_adaptive']} fixed {per_assignment[label]['n_favour_fixed']} "
                  f"pooled {per_assignment[label]['pooled_mean']:+.5f}", flush=True)
        random_runs = [v for k, v in per_assignment.items() if k.startswith("random_")]
        entry["fair_comparison_groupkfold"] = per_assignment["groupkfold"]
        entry["fair_comparison_random_assignments"] = {
            "n_identical": spread([r["n_identical"] for r in random_runs]),
            "n_favour_adaptive": spread([r["n_favour_adaptive"] for r in random_runs]),
            "n_favour_fixed": spread([r["n_favour_fixed"] for r in random_runs]),
            "pooled_mean": spread([r["pooled_mean"] for r in random_runs]),
            "pooled_mean_ci_lower": spread([r["pooled_mean_ci_crossed"][0] for r in random_runs]),
            "pooled_mean_ci_upper": spread([r["pooled_mean_ci_crossed"][1] for r in random_runs]),
        }
        entry["seconds"] = round(time.time() - start)
        result["variants"][variant] = entry
    out = Path(args.out)
    out.write_text(json.dumps(result, indent=1))
    lines = []
    for variant, e in result["variants"].items():
        g = e["fair_comparison_groupkfold"]
        a = e["auroc_groupkfold"]
        aur = f"{next(iter(a.values())):.4f}" if len(a) == 1 else f"{min(a.values()):.4f} to {max(a.values()):.4f}"
        lines.append(f"{variant}: AUROC (GroupKFold) {aur}; fair comparison: identical {g['n_identical']}, favour adaptive "
                     f"{g['n_favour_adaptive']}, favour fixed {g['n_favour_fixed']}, cross zero {g['n_cross_zero']}, "
                     f"pooled {g['pooled_mean']:+.5f} ({g['pooled_mean_ci_crossed'][0]:+.5f} to {g['pooled_mean_ci_crossed'][1]:+.5f})")
    out.with_suffix(".txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
