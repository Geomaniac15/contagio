import random

import numpy as np

from contagio import simulate_spread
from contagio.compare import count_cells


def test_spread_at_most_doubles_and_moves_to_neighbours():
    grid, _ = simulate_spread(11, 8, jump_chance=0)
    counts = [np.sum(grid <= day) for day in range(9)]
    assert counts[0] == 1
    assert all(a <= b <= 2 * a for a, b in zip(counts, counts[1:]))

    for row, col in np.argwhere(grid > 0):
        near = grid[max(row - 1, 0):row + 2, col], grid[row, max(col - 1, 0):col + 2]
        assert any((n < grid[row, col]).any() for n in near)


def test_outbreaks_start_in_distinct_cells():
    assert np.sum(simulate_spread(11, 0, outbreaks=5)[0] == 0) == 5


def test_recovery_happens_after_infection_and_stops_spreading():
    grid, recovered = simulate_spread(11, 60, jump_chance=0)
    done = ~np.isnan(recovered)
    # a recovered cell was infected first (a new case can only recover from the next day)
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
