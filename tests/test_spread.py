import random

import numpy as np

import contagio
from contagio import simulate_spread
from contagio.compare import count_cells


def test_link_transmissibility_matches_theory():
    # one case with 2 neighbours: chance it recovers first is gamma / (gamma + 2 * beta / 4) = 0.4
    random.seed(0)
    alone = sum(np.sum(~np.isnan(simulate_spread(2, 200, jump_chance=0)[0])) == 1 for _ in range(2000))
    assert abs(alone / 2000 - 0.4) < 0.04


def test_outbreaks_start_in_distinct_cells():
    assert np.sum(simulate_spread(11, 0, outbreaks=5)[0] == 0) == 5


def test_spread_comes_from_an_infectious_neighbour(monkeypatch):
    random.seed(0)
    monkeypatch.setattr(contagio, 'beta', 2)  # high enough that there is plenty of spread to check
    grid, recovered = simulate_spread(11, 60, jump_chance=0)
    assert np.sum(grid > 0) > 20
    done = ~np.isnan(recovered)
    # a new case can only recover from the next step
    assert (recovered[done] > grid[done]).all()

    for row, col in np.argwhere(grid > 0):
        near = [(r, c) for r, c in ((row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1))
                if 0 <= r < 11 and 0 <= c < 11]
        # at least one neighbour was already infected and not yet recovered
        assert any(grid[n] < grid[row, col] and not recovered[n] < grid[row, col] for n in near)


def test_jumps_reach_beyond_neighbours():
    random.seed(0)
    grid, _ = simulate_spread(101, 30, outbreaks=5, jump_chance=1)
    starts = np.argwhere(grid == 0)
    # without jumps nothing can be more than 30 steps from a start after 30 days
    assert any(np.abs(starts - cell).sum(axis=1).min() > 30 for cell in np.argwhere(grid > 0))


def test_count_cells_adds_up():
    nan = np.nan
    grid = np.array([[0, 1], [2, nan]])
    recovered = np.array([[1, nan], [nan, nan]])
    counts = count_cells(grid, recovered, 2)
    assert [(r['susceptible'], r['infected'], r['recovered']) for r in counts] == [(2, 1, 1), (1, 2, 1)]
