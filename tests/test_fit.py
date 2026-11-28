import numpy as np
import pytest

from contagio.fit import log_likelihood, profile, profile_interval
from contagio.score import ensemble


def test_log_likelihood_prefers_observed_days_near_the_runs():
    countries = ['AAA', 'BBB']
    arrivals = np.array([[0, 30], [0, 32], [0, 31]], dtype=float)
    near = log_likelihood(arrivals, {'BBB': 31}, countries, days=90)
    far = log_likelihood(arrivals, {'BBB': 70}, countries, days=90)
    assert near > far
    # far from every run, only the floor is left: log(0.01 / 90)
    assert far == pytest.approx(np.log(0.01 / 90), abs=1e-6)


def test_profile_interval():
    r0s = np.arange(1.0, 2.01, 0.1)
    loglik = -10 * (r0s - 1.5) ** 2 * 10  # peak at 1.5, falls 1.92 by about +-0.14
    low, high = profile_interval(r0s, loglik)
    assert low == pytest.approx(1.4) and high == pytest.approx(1.6)


def test_ensemble_higher_R0_arrives_earlier():
    countries = ['AAA', 'BBB']
    populations = np.array([100_000, 100_000])
    travel = np.array([[0, 20], [20, 0]], dtype=float)
    slow = ensemble(countries, populations, travel, runs=20, days=60, initial=10, origin='AAA', R0=1.3)
    fast = ensemble(countries, populations, travel, runs=20, days=60, initial=10, origin='AAA', R0=2.5)
    assert np.median(fast[:, 1]) < np.median(slow[:, 1])


def test_ensemble_seeds_every_origin():
    countries = ['AAA', 'BBB', 'CCC']
    populations = np.array([10_000, 10_000, 10_000])
    arrivals = ensemble(countries, populations, np.zeros((3, 3)), runs=5, days=10, initial=20,
                        origins=['AAA', 'CCC'])
    assert (arrivals[:, 0] == 0).all() and (arrivals[:, 2] == 0).all() and (arrivals[:, 1] == 11).all()


def test_profile_takes_the_best_initial_at_each_R0():
    rows = [{'R0': 1.3, 'initial': 100, 'loglik': -40.5}, {'R0': 1.3, 'initial': 10, 'loglik': -58.8},
            {'R0': 1.5, 'initial': 10, 'loglik': -39.0}, {'R0': 1.5, 'initial': 100, 'loglik': -88.4},
            {'R0': 1.7, 'initial': 1, 'loglik': -40.4}, {'R0': 1.7, 'initial': 10, 'loglik': -79.0},
            {'R0': 1.9, 'initial': 1, 'loglik': -80.9}]
    r0s, loglik = profile(rows)
    assert r0s == [1.3, 1.5, 1.7, 1.9] and loglik == [-40.5, -39.0, -40.4, -80.9]
    assert profile_interval(r0s, loglik) == (1.3, 1.7)  # the trade-off from the first fit
