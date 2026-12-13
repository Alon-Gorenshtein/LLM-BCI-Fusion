import numpy as np

from fusion.fast_fair import fair_comparison, groupkfold_assignment, prior_inputs
from fusion.fold_sensitivity import non_null_priors


def test_constant_pair_chosen_over_a_tied_non_constant_pair_is_flagged_in_eight_of_120_choices():
    flagged = 0
    for name in non_null_priors():
        inp = prior_inputs(name)
        folds = groupkfold_assignment(inp["participants"], 5)
        result = fair_comparison(inp["features"], inp["log_neural"], inp["log_prior"], inp["target"],
                                 inp["neural_correct"], inp["participants"], folds)
        assert all("constant_chosen_over_tied_non_constant" in c for c in result["fold_choices"])
        flagged += sum(c["constant_chosen_over_tied_non_constant"] for c in result["fold_choices"])
    assert flagged == 8
