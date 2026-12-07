import numpy as np

from contagio.inference import HORIZON, coverage, merge, observed_x, simulate, whole_cases


def test_start_shift_moves_every_date_by_the_shift():
    # same random numbers, so a run starting 7 days later is the same run, 7 days later, cut at the horizon
    base = simulate((1.6, 0, 1, 0), index=3)
    late = simulate((1.6, 7, 1, 0), index=3)
    assert len(base) == len(observed_x()) == 11
    expected = np.where(base + 7 > HORIZON, HORIZON + 1, base + 7)
    assert np.allclose(late, expected)


def test_fractional_start_shift_adds_the_fraction():
    base = simulate((1.6, 7, 1, 0), index=3)
    late = simulate((1.6, 7.4, 1, 0), index=3)  # same run (it starts on day 7), every date 0.4 later
    expected = np.where(base + 0.4 > HORIZON, HORIZON + 1, base + 0.4)
    assert np.allclose(late, expected)


def test_whole_cases_is_right_on_average():
    rng = np.random.default_rng(0)
    draws = [whole_cases(2.3, rng) for _ in range(10000)]
    assert set(draws) == {2, 3} and abs(np.mean(draws) - 2.3) < 0.02
    assert whole_cases(5.0, rng) == 5


def test_merge_joins_parts_in_order(tmp_path):
    out = str(tmp_path / 'sims.npz')
    for i in range(2):
        np.savez(out.replace('.npz', f'_part{i}.npz'), theta=np.full((2, 4), i), x=np.full((2, 11), i),
                 low=np.zeros(4), high=np.ones(4))
    merge(2, out)
    data = np.load(out)
    assert data['theta'][:, 0].tolist() == [0, 0, 1, 1] and data['x'].shape == (4, 11)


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


def test_windows_keeps_only_draws_with_the_start_inside(tmp_path):
    from contagio.inference import windows
    path = tmp_path / 'post.csv'
    draws = np.array([[1.5, 0, 0, 1], [1.6, 2, 0, 1], [2.0, 30, 1, 1], [2.1, 35, 1, 1]])
    np.savetxt(path, draws, delimiter=',', header='R0,start_shift,log10_initial,delay', comments='')
    (_, _, n_early, r0_early, *_), (_, _, n_late, r0_late, *_) = windows(path, [(-3, 3), (21, 42)])
    assert (n_early, n_late) == (2, 2) and r0_early == 1.55 and r0_late == 2.05
