import inspect

import numpy as np


def test_entropy_of_uniform_prior_is_log2_36():
    from fusion.estimator_inputs import lm_entropy_bits

    h = lm_entropy_bits(np.full((2, 36), 1 / 36))
    assert np.allclose(h, np.log2(36))


def test_entropy_of_point_mass_is_zero():
    from fusion.estimator_inputs import lm_entropy_bits

    p = np.zeros((1, 36))
    p[0, 5] = 1.0
    assert lm_entropy_bits(p)[0] < 1e-6   # the 1e-12 clip (as in fusion.features) leaves about 1e-9 bits


def test_log_flash_count_is_natural_log():
    from fusion.estimator_inputs import log_flash_count

    assert np.allclose(log_flash_count(np.array([1.0, np.e])), [0.0, 1.0])


def test_feature_builders_take_no_target():
    from fusion import estimator_inputs

    for fn in (estimator_inputs.lm_entropy_bits, estimator_inputs.log_flash_count, estimator_inputs.extended_features):
        names = set(inspect.signature(fn).parameters)
        assert not names & {"target", "target_code", "correct", "neural_correct", "labels"}, fn.__name__


def test_extended_features_appends_columns_in_order():
    from fusion.estimator_inputs import extended_features

    base = np.arange(6.0).reshape(3, 2)
    out = extended_features(base, prior_entropy=np.array([7.0, 8.0, 9.0]), log_flashes=np.array([1.0, 2.0, 3.0]),
                            use_prior_entropy=True, use_flashes=True)
    assert out.shape == (3, 4)
    assert np.array_equal(out[:, 2], [7, 8, 9]) and np.array_equal(out[:, 3], [1, 2, 3])
    only = extended_features(base, prior_entropy=np.array([7.0, 8.0, 9.0]), log_flashes=np.array([1.0, 2.0, 3.0]),
                             use_prior_entropy=False, use_flashes=True)
    assert only.shape == (3, 3) and np.array_equal(only[:, 2], [1, 2, 3])
