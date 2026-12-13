import numpy as np


def test_substituting_the_stored_prior_reproduces_the_stored_contrast():
    from fusion.fast_fair import prior_inputs
    from fusion.precision_contrast import contrast_with_prior_matrix

    inp = prior_inputs("gpt2")
    out = contrast_with_prior_matrix(inp, inp["p_lm"], n_boot=200)
    assert out["n_decisions_changed_fixed"] == 0 and out["n_decisions_changed_adaptive"] == 0
    assert abs(out["fixed_net_gain"] - 0.019270678920841982) < 1e-12
    assert abs(out["diff_adaptive_minus_fixed"]) < 1e-12


def test_a_perturbed_prior_changes_some_decisions_and_reports_intervals():
    from fusion.fast_fair import prior_inputs
    from fusion.precision_contrast import contrast_with_prior_matrix

    inp = prior_inputs("gpt2")
    rng = np.random.default_rng(0)
    noisy = inp["p_lm"] * np.exp(rng.normal(scale=0.5, size=inp["p_lm"].shape))
    noisy /= noisy.sum(1, keepdims=True)
    out = contrast_with_prior_matrix(inp, noisy, n_boot=200)
    assert out["n_decisions_changed_fixed"] > 0
    lo, hi = out["ci_crossed"]
    assert lo <= out["diff_adaptive_minus_fixed"] <= hi
    assert set(out["fixed_gain_by_beta"]) == {"0.25", "0.5", "1.0", "2.0", "4.0"}
