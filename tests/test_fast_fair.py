"""The vectorised fair comparison must reproduce the stored per-selection result exactly."""
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
STORED = ROOT / "output" / "revision" / "fair_ladder_arrays.npz"

pytestmark = pytest.mark.skipif(not STORED.exists(), reason="stored fair-comparison arrays missing")

PRIORS = ["gpt2", "ngram5_kn", "allenai/OLMo-2-1124-7B-Instruct", "Qwen/Qwen2.5-1.5B"]


@pytest.mark.parametrize("prior", PRIORS)
def test_reproduces_stored_fair_comparison(prior):
    from fusion.fast_fair import fair_comparison, groupkfold_assignment, prior_inputs

    stored = np.load(STORED, allow_pickle=True)
    key = prior.replace("/", "_")
    inp = prior_inputs(prior)
    folds = groupkfold_assignment(inp["participants"], 5)
    result = fair_comparison(
        features=inp["features"], log_neural=inp["log_neural"], log_prior=inp["log_prior"],
        target=inp["target"], neural_correct=inp["neural_correct"], participants=inp["participants"],
        fold_of_row=folds,
    )
    assert np.array_equal(inp["participants"], stored["participants"])
    assert np.array_equal(result["fixed_gain"], stored[f"{key}__fixed"])
    assert np.array_equal(result["adaptive_gain"], stored[f"{key}__adaptive_nested"])


def test_random_assignment_balanced_and_disjoint():
    from fusion.fast_fair import prior_inputs, random_fold_assignment

    participants = prior_inputs("gpt2")["participants"]
    folds = random_fold_assignment(participants, np.random.default_rng(20260821), 5)
    per_fold = {k: set(participants[folds == k]) for k in range(5)}
    sizes = sorted(len(v) for v in per_fold.values())
    assert sizes == [9, 9, 9, 10, 10]
    for a in range(5):
        for b in range(a + 1, 5):
            assert not per_fold[a] & per_fold[b]


def test_identical_arms_for_constant_prior_choice():
    from fusion.fast_fair import fair_comparison, groupkfold_assignment, prior_inputs

    inp = prior_inputs("ngram5_kn")
    result = fair_comparison(
        features=inp["features"], log_neural=inp["log_neural"], log_prior=inp["log_prior"],
        target=inp["target"], neural_correct=inp["neural_correct"], participants=inp["participants"],
        fold_of_row=groupkfold_assignment(inp["participants"], 5),
    )
    assert all(c["anchor"][0] == c["anchor"][1] for c in result["fold_choices"])
    assert np.array_equal(result["fixed_gain"], result["adaptive_gain"])


def test_inputs_carry_total_flashes_presented():
    from fusion.data import load_selections
    from fusion.fast_fair import prior_inputs

    inp = prior_inputs("gpt2")
    sel = load_selections()
    assert inp["n_flashes_total"].shape == (3373,)
    assert inp["n_flashes_total"].sum() == (sel["n_flashes"] + sel["n_flashes_dropped"]).sum()
    assert inp["n_flashes_total"].min() >= inp["n_flashes"].min()
