import numpy as np
import pytest

from contagio.airports import by_country, patches


def test_cities_go_to_the_nearest_airport_and_empty_airports_join_a_patch():
    codes = ['AAA', 'BBB', 'CCC', 'DDD']
    country = {'AAA': 'XXX', 'BBB': 'XXX', 'CCC': 'XXX', 'DDD': 'YYY'}
    coords = {'AAA': (0, 0), 'BBB': (0, 0.05), 'CCC': (0, 10), 'DDD': (0, 0.01)}
    # AAA is nearest the first city (BBB, 5 km away, is not); DDD is in another country, so it cannot take XXX's cities
    places = [('XXX', 0, -0.1, 300), ('XXX', 0, 9.9, 100)]
    patch_of, info = patches(codes, country, coords, places)
    assert patch_of == {'AAA': 'AAA', 'BBB': 'AAA', 'CCC': 'CCC', 'DDD': 'DDD'}
    assert info['AAA'][3] == pytest.approx(0.75) and info['CCC'][3] == pytest.approx(0.25)
    assert info['DDD'][3] == 1  # no cities listed: the whole country


def test_country_arrival_is_its_first_airport_reached():
    arrival = np.array([[5.0, 3.0, np.nan], [np.nan, np.nan, 7.0]])  # runs x patches
    out = by_country(arrival, ['XXX', 'XXX', 'YYY'], ['YYY', 'XXX'])
    assert out[0].tolist()[1] == 3.0 and np.isnan(out[0, 0])
    assert out[1].tolist()[0] == 7.0 and np.isnan(out[1, 1])
