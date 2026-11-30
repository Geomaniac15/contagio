import numpy as np

from contagio.inference import HORIZON, coverage, observed_x, simulate


def test_start_shift_moves_every_date_by_the_shift():
    # same random numbers, so a run starting 7 days later is the same run, 7 days later, cut at the horizon
    base = simulate((1.6, 0, 1, 0), index=3)
    late = simulate((1.6, 7, 1, 0), index=3)
    assert len(base) == len(observed_x()) == 11
    expected = np.where(base + 7 > HORIZON, HORIZON + 1, base + 7)
    assert np.allclose(late, expected)


def test_delay_only_adds_days():
    base = simulate((1.6, 0, 1, 0), index=3)
    delayed = simulate((1.6, 0, 1, 5), index=3)
    reached = base <= HORIZON
    assert (delayed[reached] >= base[reached]).all() and (delayed > base).any()
    assert (delayed <= HORIZON + 1).all()


def test_coverage():
    rng = np.random.default_rng(0)
    true = rng.normal(size=(500, 1))
    data = true + rng.normal(size=(500, 1))  # each case observed with unit noise
    calibrated = data[:, None, :] + rng.normal(size=(500, 1000, 1))  # the exact posterior with a flat prior
    assert abs(coverage(true, calibrated)[0] - 0.9) < 0.05
    assert coverage(true, true[:, None, :] + 5 + rng.normal(size=(500, 1000, 1)))[0] < 0.1  # biased: misses
