import numpy as np


def _overconfident_rows(true_temperature=2.0, n=6000, seed=3):
    rng = np.random.default_rng(seed)
    z = rng.normal(scale=1.5, size=(n, 36))
    p = np.exp(z - z.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    target = np.array([rng.choice(36, p=row) for row in p])
    log_model = true_temperature * z          # the model reports a sharper posterior than the truth
    log_model = log_model - np.log(np.exp(log_model - log_model.max(1, keepdims=True)).sum(1, keepdims=True)) \
        - log_model.max(1, keepdims=True)
    return log_model, target


def test_fit_temperature_recovers_known_scale():
    from fusion.temperature import fit_temperature

    log_model, target = _overconfident_rows(2.0)
    assert abs(fit_temperature(log_model, target) - 2.0) < 0.1


def test_scaled_rows_sum_to_one_and_t_one_is_identity():
    from fusion.temperature import temperature_scale

    log_model, _ = _overconfident_rows(2.0, n=50)
    scaled = temperature_scale(log_model, 1.7)
    assert np.allclose(scaled.sum(1), 1.0)
    base = np.exp(log_model)
    base = base / base.sum(1, keepdims=True)
    assert np.allclose(temperature_scale(log_model, 1.0), base)


def test_larger_temperature_lowers_top1_probability():
    from fusion.temperature import temperature_scale

    log_model, _ = _overconfident_rows(2.0, n=50)
    assert (temperature_scale(log_model, 3.0).max(1) < temperature_scale(log_model, 1.0).max(1)).all()
