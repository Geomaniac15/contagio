import numpy as np

from contagio import simulate_spread


def test_spread_at_most_doubles_and_moves_to_neighbours():
    grid = simulate_spread(11, 8)
    counts = [np.sum(grid <= day) for day in range(9)]
    assert counts[:2] == [1, 2]
    assert all(a <= b <= 2 * a for a, b in zip(counts, counts[1:]))

    for row, col in np.argwhere(grid > 0):
        near = grid[max(row - 1, 0):row + 2, col], grid[row, max(col - 1, 0):col + 2]
        assert any((n < grid[row, col]).any() for n in near)


def test_outbreaks_start_in_distinct_cells():
    assert np.sum(simulate_spread(11, 0, outbreaks=5) == 0) == 5
