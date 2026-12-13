import numpy as np


def _data(overconfidence, n=4000, seed=5):
    rng = np.random.default_rng(seed)
    entropy = rng.uniform(0, 4, size=n)
    conf = np.clip(0.95 - 0.15 * entropy, 0.05, 0.95)
    truth = np.clip(conf - overconfidence * (entropy > 2), 0, 1)          # extra overconfidence only at high entropy
    correct = rng.uniform(size=n) < truth
    participants = rng.integers(0, 40, size=n)
    return entropy, conf, correct, participants


def test_calibrated_data_has_small_gaps_and_intervals_mostly_cover_zero():
    from fusion.calibration_bins import calibration_by_entropy_bin

    entropy, conf, correct, participants = _data(0.0)
    out = calibration_by_entropy_bin(entropy, conf, conf, correct, participants, n_bins=5, n_boot=300)
    assert len(out["bins"]) == 5
    assert all(abs(b["gap_scaled"]) < 0.05 for b in out["bins"])
    assert sum(b["gap_scaled_ci"][0] <= 0 <= b["gap_scaled_ci"][1] for b in out["bins"]) >= 4
    assert sum(b["n"] for b in out["bins"]) == len(entropy)


def test_overconfidence_at_high_entropy_shows_in_upper_bins_only():
    from fusion.calibration_bins import calibration_by_entropy_bin

    entropy, conf, correct, participants = _data(0.25)
    out = calibration_by_entropy_bin(entropy, conf, conf, correct, participants, n_bins=5, n_boot=300)
    gaps = [b["gap_scaled"] for b in out["bins"]]
    assert gaps[0] < 0.05 and gaps[-1] > 0.15
    assert out["bins"][-1]["gap_scaled_ci"][0] > 0


def test_expected_calibration_error_zero_for_perfect_confidence():
    from fusion.calibration_bins import expected_calibration_error

    conf = np.array([0.0, 1.0, 1.0, 0.0])
    correct = np.array([False, True, True, False])
    assert expected_calibration_error(conf, correct) == 0.0
