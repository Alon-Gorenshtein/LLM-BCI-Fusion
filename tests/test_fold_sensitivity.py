"""Fold-sensitivity summaries of the fair comparison."""
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
STORED = ROOT / "output" / "revision" / "fair_ladder.json"

pytestmark = pytest.mark.skipif(not STORED.exists(), reason="stored fair-comparison summary missing")


def test_groupkfold_assignment_reproduces_stored_summary():
    from fusion.fast_fair import groupkfold_assignment
    from fusion.fold_sensitivity import load_all_inputs, run_assignment, summarize_assignment

    names, inputs = load_all_inputs()
    first = inputs[names[0]]
    folds = groupkfold_assignment(first["participants"], 5)
    diff = run_assignment(names, inputs, folds)["diff"]
    stored = json.loads(STORED.read_text())["priors"]
    for j, name in enumerate(names):
        assert abs(diff[:, j].mean() - stored[name]["nested"]["diff"]) < 1e-12, name
    summary = summarize_assignment(diff, names, first["participants"], first["contexts"], n_boot=200)
    assert summary["n_identical"] == 9
    assert len(summary["priors"]) == 24


def test_summary_counts_add_up_for_synthetic_differences():
    from fusion.fold_sensitivity import summarize_assignment

    rng = np.random.default_rng(1)
    n = 400
    participants = np.repeat(np.arange(20), 20)
    contexts = rng.integers(0, 60, size=n)
    diff = np.zeros((n, 3))
    diff[:, 1] = rng.choice([-1, 0, 1], size=n, p=[0.05, 0.9, 0.05])          # crosses zero
    diff[:, 2] = rng.choice([0, 1], size=n, p=[0.9, 0.1])                      # favours adaptive
    s = summarize_assignment(diff, ["a", "b", "c"], participants, contexts, n_boot=300)
    assert s["n_identical"] == 1
    assert s["n_favour_adaptive"] + s["n_favour_fixed"] + s["n_cross_zero"] == 2
    assert s["priors"]["c"]["crossed"][0] > 0


def test_oof_auroc_is_one_for_perfectly_separable_feature():
    from fusion.fold_sensitivity import oof_auroc

    x = np.concatenate([np.full(50, -3.0), np.full(50, 3.0)]).reshape(-1, 1)
    y = np.concatenate([np.zeros(50), np.ones(50)]).astype(int)
    folds = np.tile(np.arange(5), 20)
    assert oof_auroc(x, y, folds) == 1.0


def test_spread_reports_min_median_max_mean():
    from fusion.fold_sensitivity import spread

    s = spread([1, 2, 6])
    assert (s["min"], s["median"], s["max"], s["mean"]) == (1.0, 2.0, 6.0, 3.0)
