import numpy as np
import pytest

from contagio.metapop import stochastic_seir


def test_share_of_runs_dying_out_is_about_1_over_R0():
    # with exponential infectious periods, one case's outbreak dies out with probability 1 / R0
    runs, N = 1000, 10_000
    died = 0
    for run in range(runs):
        out, _ = stochastic_seir(np.array([N]), 60, seeds=[0], seed=run)
        ever = N - out[-1, 0, 0]  # everyone who left S
        died += ever < 100  # a run that survives its first generations almost never stays this small
    assert died / runs == pytest.approx(1 / 1.75, abs=0.05)  # about 3 standard errors


def test_only_seed_countries_start_infected_and_people_are_conserved():
    populations = np.array([1000, 2000, 3000])
    out, _ = stochastic_seir(populations, 30, seeds=[1], initial=5, seed=0)
    assert list(out[0, 2]) == [0, 5, 0]
    assert (out.sum(axis=1) == populations).all()


def test_a_run_that_dies_out_ends_with_no_one_exposed_or_infectious():
    for run in range(20):
        out, _ = stochastic_seir(np.array([10_000]), 60, seeds=[0], seed=run)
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


def test_no_travel_means_no_spread_between_countries():
    out, arrival = stochastic_seir(np.array([10_000, 10_000]), 60, seeds=[0], initial=20,
                                   travel=np.zeros((2, 2)), seed=0)
    assert out[:, 1:3, 1].sum() == 0 and np.isnan(arrival[1]) and arrival[0] == 0


def test_travel_carries_infection_abroad_and_records_arrival():
    populations = np.array([10_000, 10_000, 10_000])
    travel = np.array([[0, 500, 0], [500, 0, 0], [0, 0, 0]])  # 0 <-> 1 only; 2 is cut off
    _, arrival = stochastic_seir(populations, 60, seeds=[0], initial=20, travel=travel, seed=0)
    assert 0 < arrival[1] < 60 and np.isnan(arrival[2])


def test_exports_match_the_travel_rate():
    # with no infection or recovery, I in country 0 should leave at travel / population per day
    populations, travel = np.array([10_000, 10_000]), np.array([[0, 1000], [0, 0]])
    out, _ = stochastic_seir(populations, 1, seeds=[0], initial=1000, R0=0, infectious=1e9, travel=travel, seed=0)
    expected = 1000 * (1 - (1 - 1000 / 10_000 * 0.1) ** 10)  # 10 steps of 1% each
    assert out[-1, 2, 1] == pytest.approx(expected, rel=0.15)


def test_source_records_where_each_country_was_infected_from():
    # 0 -> 1 -> 2 in a chain: 2 can only be reached through 1
    populations = np.array([10_000, 10_000, 10_000])
    travel = np.array([[0, 500, 0], [500, 0, 500], [0, 500, 0]])
    source = np.full(3, -1)
    _, arrival = stochastic_seir(populations, 80, seeds=[0], initial=20, travel=travel, seed=0, source=source)
    assert np.isfinite(arrival).all()
    assert list(source) == [-1, 0, 1]


def test_symptomatic_travel_halves_exports():
    # as test_exports_match_the_travel_rate, with symptomatic people flying half as often
    populations, travel = np.array([10_000, 10_000]), np.array([[0, 1000], [0, 0]])
    full = half = 0
    for seed in range(20):
        full += stochastic_seir(populations, 1, seeds=[0], initial=1000, R0=0, infectious=1e9, travel=travel,
                                seed=seed)[0][-1, 2, 1]
        half += stochastic_seir(populations, 1, seeds=[0], initial=1000, R0=0, infectious=1e9, travel=travel,
                                seed=seed, symptomatic_travel=0.5)[0][-1, 2, 1]
    assert half / full == pytest.approx(0.5, abs=0.06)


def test_asymptomatic_keeps_R0_as_the_average():
    # final size depends only on R0, so splitting infections must not change it
    plain, _ = stochastic_seir(np.array([200_000]), 300, seeds=[0], initial=50, R0=1.75, seed=0)
    split, _ = stochastic_seir(np.array([200_000]), 300, seeds=[0], initial=50, R0=1.75, seed=0,
                               asymptomatic=0.33, asymptomatic_infectiousness=0.5)
    assert split[-1, 3, 0] / plain[-1, 3, 0] == pytest.approx(1, abs=0.03)


def test_intervention_sets_R_in_that_country_only():
    populations = np.array([1_000_000, 1_000_000])
    kwargs = dict(seeds=[0, 1], initial=200, R0=2.0, seed=0)
    free, _ = stochastic_seir(populations, 40, **kwargs)
    controlled, _ = stochastic_seir(populations, 40, interventions=[(0, 10, 40, 0.9)], **kwargs)
    assert controlled[-1, 2, 0] < free[-1, 2, 0] / 10  # R 0.9 from day 10: country 0's epidemic shrinks
    # country 1 untouched: not identical, since both countries draw from one random stream, but close
    assert controlled[-1, 2, 1] == pytest.approx(free[-1, 2, 1], rel=0.1)


def test_travel_cut_blocks_flights_to_and_from_a_country():
    # 0 -> 1 -> 2: cutting all flights at 1 from day 0 stops the chain at 0
    populations = np.array([100_000, 100_000, 100_000])
    travel = np.array([[0, 500, 0], [0, 0, 500], [0, 0, 0]])
    kwargs = dict(seeds=[0], initial=100, R0=1.75, travel=travel, seed=0)
    _, free = stochastic_seir(populations, 40, **kwargs)
    _, cut = stochastic_seir(populations, 40, travel_cuts=[(1, 0, 40, 1.0)], **kwargs)
    assert np.isfinite(free).all()
    assert np.isnan(cut[1]) and np.isnan(cut[2])


def test_fast_travel_moves_people_like_the_multinomial():
    # no infection or recovery to speak of, so after a day only travel has changed where the 2,000 cases are
    travel = np.array([[0, 3000, 1000, 0], [0, 0, 0, 0], [500, 0, 0, 500], [0, 0, 0, 0]], dtype=float)
    pops = np.array([10000, 10000, 10000, 10000])
    def where(fast):
        runs = [stochastic_seir(pops, 1, seeds=[0, 2], initial=1000, R0=1e-9, latent=1e9, infectious=1e9,
                                travel=travel, seed=s, fast_travel=fast)[0][-1, 2] for s in range(300)]
        return np.mean(runs, axis=0), np.std(runs, axis=0)
    (slow, spread), (fast, _) = where(False), where(True)
    assert fast.sum() == 2000 and fast[3] > 0
    assert np.all(np.abs(fast - slow) < 4 * spread / np.sqrt(300) + 1e-9)


def test_fast_travel_records_where_each_country_was_seeded_from():
    travel = np.array([[0, 5000, 0], [0, 0, 5000], [0, 0, 0]], dtype=float)
    source = np.full(3, -1)
    _, arrival = stochastic_seir(np.array([10**6] * 3), 30, seeds=[0], initial=50, R0=2, travel=travel, seed=1,
                                 source=source, fast_travel=True)
    assert arrival[0] == 0 and 0 < arrival[1] < arrival[2]
    assert source.tolist() == [-1, 0, 1]
