"""Reliability curve of the temperature-scaled neural posterior across bins of posterior entropy.

A fusion weight on the neural log-probabilities is an inverse temperature, so a tuned global weight removes
average over-confidence. A per-selection weight built from the shape of the posterior can help only if the
miscalibration that remains after a global temperature depends on that shape. The temperature is fitted
on the training participants of each of the five participant-grouped folds and applied to the held-out
participants; selections are split into five equal-count bins of the neural posterior's entropy.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from sklearn.linear_model import LogisticRegression

from fusion.calibration_bins import calibration_by_entropy_bin
from fusion.fast_fair import groupkfold_assignment, prior_inputs
from fusion.temperature import fit_temperature, temperature_scale

OUT = Path(__file__).resolve().parents[1] / "output" / "additional"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--out", default=str(OUT / "calibration_bins.json"))
    args = parser.parse_args()

    inp = prior_inputs("gpt2")          # the neural posterior is the same for every prior
    log_neural, target, participants = inp["log_neural"], inp["target"], inp["participants"]
    correct = inp["neural_correct"]
    entropy = inp["features"][:, 0]
    folds = groupkfold_assignment(participants, 5)

    scaled = np.zeros_like(log_neural)
    temperatures = []
    for k in np.unique(folds):
        test = folds == k
        t = fit_temperature(log_neural[~test], target[~test])
        temperatures.append(t)
        scaled[test] = temperature_scale(log_neural[test], t)
    conf_raw = inp["p_neural"].max(axis=1)
    conf_scaled = scaled.max(axis=1)
    assert (scaled.argmax(1) == inp["p_neural"].argmax(1)).all()      # scaling never changes the decoded symbol

    result = calibration_by_entropy_bin(entropy, conf_raw, conf_scaled, correct, participants, n_bins=5, n_boot=args.n_boot)
    result["temperature_by_fold"] = temperatures
    result["n_selections"] = int(len(correct))
    result["neural_accuracy"] = float(correct.mean())

    # Does entropy carry information about correctness beyond the scaled top-1 probability?
    logit = np.log(conf_scaled / (1 - conf_scaled + 1e-12) + 1e-12)
    z = (entropy - entropy.mean()) / entropy.std()
    X = np.column_stack([logit, z])

    def entropy_coefficient(rows):
        model = LogisticRegression(C=np.inf, max_iter=2000).fit(X[rows], correct[rows].astype(int))
        return float(model.coef_[0][1])

    rng = np.random.default_rng(20260820)
    uniq, p_idx = np.unique(participants, return_inverse=True)
    members = [np.flatnonzero(p_idx == i) for i in range(len(uniq))]
    boot = [entropy_coefficient(np.concatenate([members[i] for i in rng.integers(0, len(uniq), len(uniq))]))
            for _ in range(args.n_boot)]
    result["entropy_coefficient_given_scaled_confidence"] = {
        "point": entropy_coefficient(np.arange(len(correct))),
        "ci": [float(x) for x in np.percentile(boot, [2.5, 97.5])], "n_boot": args.n_boot,
        "note": "log-odds of a correct neural argmax per standard deviation of entropy, at a given scaled top-1 probability"}

    out = Path(args.out)
    out.write_text(json.dumps(result, indent=1))
    lines = [f"Temperature by fold: {[round(t, 3) for t in temperatures]}",
             f"ECE raw {result['ece_raw']:.4f}; scaled {result['ece_scaled']:.4f}"]
    for b in result["bins"]:
        lines.append(f"bin {b['bin']} n={b['n']} entropy {b['entropy_range'][0]:.4f}-{b['entropy_range'][1]:.4f}: acc {b['accuracy']:.3f}, "
                     f"conf raw {b['mean_confidence_raw']:.3f} scaled {b['mean_confidence_scaled']:.3f}; gap raw {b['gap_raw']:+.3f} "
                     f"({b['gap_raw_ci'][0]:+.3f} to {b['gap_raw_ci'][1]:+.3f}), scaled {b['gap_scaled']:+.3f} "
                     f"({b['gap_scaled_ci'][0]:+.3f} to {b['gap_scaled_ci'][1]:+.3f})")
    e = result["entropy_coefficient_given_scaled_confidence"]
    lines.append(f"entropy coefficient given scaled confidence: {e['point']:+.3f} ({e['ci'][0]:+.3f} to {e['ci'][1]:+.3f})")
    out.with_suffix(".txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
