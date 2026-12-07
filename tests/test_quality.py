import numpy as np
import pytest

from contagio.metapop import load_network
from contagio.quality import NAMES, gravity, networks


def test_gravity_only_on_routes_and_favours_big_close_pairs():
    links = np.array([[0, 1, 1], [1, 0, 0], [1, 0, 0]])
    distance = np.array([[1, 1000, 2000], [1000, 1, 500], [2000, 500, 1]], dtype=float)
    g = gravity(links, [100, 10, 10], distance)
    assert g[1, 2] == 0 and g[0, 0] == 0  # no route
    assert g[0, 1] == pytest.approx(100 * 10 / 1000)
    assert g[0, 1] > g[0, 2]  # same sizes, closer
    assert np.allclose(g, g.T)


def test_networks_share_the_total_and_are_symmetric():
    countries, populations, passengers = load_network()
    nets = networks(countries, populations, passengers)
    assert list(nets) == NAMES
    for name, m in nets.items():
        assert m.sum() == pytest.approx(passengers.sum())
        if name != 'passengers':  # its one-sided pairs stay one-sided (network.symmetric)
            assert np.allclose(m, m.T)
        assert np.isfinite(m).all() and (m >= 0).all()
