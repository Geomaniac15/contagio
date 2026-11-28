import numpy as np
import pytest

from contagio.metapop import stochastic_seir


def test_share_of_runs_dying_out_is_about_1_over_R0():
    # with exponential infectious periods, one case's outbreak dies out with probability 1 / R0
    runs, N = 1000, 10_000
    died = 0
    for run in range(runs):
        out = stochastic_seir(np.array([N]), 60, seeds=[0], seed=run)
        ever = N - out[-1, 0, 0]  # everyone who left S
        died += ever < 100  # a run that survives its first generations almost never stays this small
    assert died / runs == pytest.approx(1 / 1.75, abs=0.05)  # about 3 standard errors


def test_only_seed_countries_start_infected_and_people_are_conserved():
    populations = np.array([1000, 2000, 3000])
    out = stochastic_seir(populations, 30, seeds=[1], initial=5, seed=0)
    assert list(out[0, 2]) == [0, 5, 0]
    assert (out.sum(axis=1) == populations).all()


def test_a_run_that_dies_out_ends_with_no_one_exposed_or_infectious():
    for run in range(20):
        out = stochastic_seir(np.array([10_000]), 60, seeds=[0], seed=run)
        if len(out) < 61:  # stopped early
            assert out[-1, 1:3].sum() == 0


def test_load_network(tmp_path):
    from contagio.metapop import load_network
    path = tmp_path / 'network.csv'
    path.write_text('origin,destination,passengers_per_day,source\n'
                    'MEX,USA,100,BTS T-100\nUSA,MEX,100,BTS T-100\nMEX,ESP,7,Eurostat\n')
    countries, populations, travel = load_network(path, pop={'MEX': 110, 'USA': 300, 'ESP': 46})
    assert countries == ['ESP', 'MEX', 'USA']
    assert list(populations) == [46, 110, 300]
    assert travel[1, 2] == 100 and travel[1, 0] == 7 and travel[0, 1] == 0
