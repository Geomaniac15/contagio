from contagio.network import country_network, seats_per_route


def route(airline, src, dst, codeshare='', equipment='320'):
    return [airline, '1', src, '1', dst, '2', codeshare, '0', equipment]


def test_country_network():
    airports = {'MEX': 'MEX', 'CUN': 'MEX', 'CDG': 'FRA', 'LHR': 'GBR', 'XXX': None}
    routes = [route('AF', 'MEX', 'CDG', equipment='744'),
              route('AM', 'MEX', 'CDG', equipment='787'),
              route('AZ', 'MEX', 'CDG', codeshare='Y'),      # same flights as above, not counted again
              route('BA', 'CUN', 'LHR', codeshare='Y', equipment='777'),  # codeshare only: counted once
              route('AM', 'MEX', 'CUN'),                      # domestic
              route('AM', 'MEX', 'XXX')]                      # unknown country
    assert country_network(airports, routes) == {('MEX', 'FRA'): 2, ('MEX', 'GBR'): 1}
    seats = country_network(airports, routes, seats_per_route())
    assert seats == {('MEX', 'FRA'): 400 + 250, ('MEX', 'GBR'): 310}


def test_seats_average_listed_types_and_default_unknown():
    weight = seats_per_route()
    assert weight(route('AM', 'MEX', 'EZE', equipment='763 777')) == (230 + 310) / 2
    assert weight(route('XX', 'A', 'B', equipment='ZZZ')) == 150
    assert weight(route('XX', 'A', 'B', equipment='')) == 150
