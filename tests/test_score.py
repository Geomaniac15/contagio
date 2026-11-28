import math

import numpy as np
import pytest

from contagio.score import effective_distance, great_circle_km, score


def test_great_circle_london_to_new_york():
    # Heathrow (51.47, -0.4543) to JFK (40.6398, -73.7789): about 5,540 km
    assert great_circle_km(51.47, -0.4543, 40.6398, -73.7789) == pytest.approx(5540, rel=0.01)
    assert great_circle_km(10, 20, 10, 20) == 0


def test_effective_distance_takes_the_shortest_path():
    # 0 sends 90% to 1 and 10% to 2; 1 sends everything to 2; 3 is cut off
    travel = np.array([[0, 90, 10, 0],
                       [0, 0, 50, 0],
                       [0, 0, 0, 0],
                       [0, 0, 0, 0]], dtype=float)
    d = effective_distance(travel, 0)
    direct, via_1 = 1 - math.log(0.1), (1 - math.log(0.9)) + (1 - math.log(1.0))
    assert d[0] == 0
    assert d[1] == pytest.approx(1 - math.log(0.9))
    assert d[2] == pytest.approx(min(direct, via_1))  # via 1: 2.105 beats direct: 3.303
    assert np.isinf(d[3])


def test_score_uses_only_observed_countries_and_rank_order():
    countries = ['AAA', 'BBB', 'CCC', 'DDD']
    predicted = np.array([1.0, 2.0, 3.0, 99.0])  # DDD has no observed date, so it is ignored
    rho, _, n = score(predicted, {'AAA': 10, 'BBB': 20, 'CCC': 30, 'ZZZ': 5}, countries)
    assert n == 3 and rho == pytest.approx(1)
    rho, _, _ = score(predicted, {'AAA': 30, 'BBB': 20, 'CCC': 10}, countries)
    assert rho == pytest.approx(-1)
