import numpy as np


def _tie_example():
    # Symbols 0 and 1 have exactly equal fused score at beta = 1 (0.5 * 0.2 = 0.25 * 0.4); symbol 0 is steeper.
    p_neural = np.full(36, 0.25 / 34)
    p_neural[0], p_neural[1] = 0.5, 0.25
    p_lm = np.full(36, 0.4 / 34)
    p_lm[0], p_lm[1] = 0.2, 0.4
    return p_neural, p_lm


def test_open_set_matches_exact_envelope_on_random_posteriors():
    from fusion.envelope import reachable_symbols
    from fusion.envelope_check import exact_sets

    rng = np.random.default_rng(7)
    for _ in range(300):
        pn, pl = rng.dirichlet(np.full(36, 0.3)), rng.dirichlet(np.full(36, 0.3))
        open_set, closed_set = exact_sets(pn, pl, 0.25, 4.0)
        assert open_set == reachable_symbols(pn, pl, 0.25, 4.0)
        assert set(open_set) <= set(closed_set)


def test_symbol_winning_only_at_a_tie_point_is_in_the_closed_set_not_the_open_set():
    from fusion.envelope_check import exact_sets

    pn, pl = _tie_example()
    open_set, closed_set = exact_sets(pn, pl, 1.0, 4.0)
    assert open_set == (0,)
    assert closed_set == (0, 1)
    open_wide, closed_wide = exact_sets(pn, pl, 0.25, 4.0)
    assert open_wide == (0, 1) and closed_wide == (0, 1)


def test_tie_tolerant_grid_set_includes_tied_symbols():
    from fusion.envelope_check import grid_sets

    pn, pl = _tie_example()
    argmax_set, tie_set = grid_sets(pn, pl, (0.25, 0.5, 1.0, 2.0, 4.0))
    assert set(tie_set) >= {0, 1} and set(argmax_set) <= set(tie_set)
