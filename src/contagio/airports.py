"""Milestone 10: airports instead of countries as patches. python -m contagio.airports [build]

python -m contagio.airports build   # data/airport_populations.csv and data/network_airports.csv (seconds)
python -m contagio.airports         # R0 grid fit on the 11 fitting countries, then the held-out score (under an hour)
python -m contagio.airports --fine  # 400 runs per point near the best fit, to settle the R0 range (about an hour)

build: data/airport_populations.csv and data/network_airports.csv from OpenFlights, GeoNames and the passenger network.
Patches are airports with scheduled routes that are the nearest airport to at least one city. An airport no city is
nearest to (a second airport in the same city) joins the nearest patch in its country. Countries in the passenger
network with no routes (Monaco, Syria, Kosovo) are one patch named by their ISO3 code.
"""
import collections
import csv
import subprocess
import zipfile
from pathlib import Path

import numpy as np

from contagio.metapop import load_network
from contagio.fit import INITIALS, R0S, log_likelihood, profile, profile_interval
from contagio.network import airport_country, country_network, iso2_to_iso3, populations, seats_per_route
from contagio.score import bootstrap_difference, ensemble, great_circle_km, observed, score

CITIES = Path('data/raw/geonames/cities1000.zip')  # GeoNames, CC BY 4.0: every place of 1,000 people or more
CITIES_URL = 'https://download.geonames.org/export/dump/cities1000.zip'
LOAD = 0.68  # passengers per seat, as in milestone 2
PATCHES = 'data/airport_populations.csv'
NETWORK = 'data/network_airports.csv'


def cities():
    """[(ISO3, lat, lon, population)] for GeoNames places of 1,000 people or more."""
    if not CITIES.exists():
        CITIES.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(['curl', '-sSfL', '-o', str(CITIES), CITIES_URL], check=True)
    iso3 = iso2_to_iso3()
    with zipfile.ZipFile(CITIES) as z:
        rows = (line.decode('utf-8').split('\t') for line in z.open('cities1000.txt'))
        return [(iso3[r[8]], float(r[4]), float(r[5]), int(r[14])) for r in rows if r[8] in iso3 and int(r[14]) > 0]


def nearest(lat, lon, lats, lons):
    """Index of the nearest of (lats, lons) to each of (lat, lon)."""
    return np.argmin(great_circle_km(np.asarray(lat)[:, None], np.asarray(lon)[:, None], lats[None, :], lons[None, :]),
                     axis=1)


def patches(codes, country, coords, places):
    """{airport code: patch code} and {patch: (ISO3, lat, lon, share of its country's city population)}.
    codes: airports with routes; country: code -> ISO3; coords: code -> (lat, lon); places: from cities()."""
    by_country = collections.defaultdict(list)
    for code in codes:
        by_country[country[code]].append(code)
    city_lists = collections.defaultdict(list)
    for iso3, lat, lon, pop in places:
        city_lists[iso3].append((lat, lon, pop))

    patch_of, info = {}, {}
    for iso3, airports in by_country.items():
        lats, lons = (np.array([coords[a][k] for a in airports]) for k in (0, 1))
        people = np.zeros(len(airports))
        if city_lists[iso3]:
            lat, lon, pop = np.array(city_lists[iso3]).T
            np.add.at(people, nearest(lat, lon, lats, lons), pop)
        else:  # no cities listed: the whole country at its first airport
            people[0] = 1
        kept = np.flatnonzero(people > 0)
        joined = kept[nearest(lats, lons, lats[kept], lons[kept])]
        for a, j in zip(airports, joined):
            patch_of[a] = airports[j]
        for j in kept:
            info[airports[j]] = (iso3, lats[j], lons[j], people[j] / people.sum())
    return patch_of, info


def build():
    countries, _, passengers = load_network()
    pop = populations()
    country = {a: c for a, c in airport_country(iso2_to_iso3()).items() if c in countries}
    coords = {r[4]: (float(r[6]), float(r[7]))
              for r in csv.reader(open('data/raw/openflights/airports.dat', encoding='utf-8')) if r[4] != '\\N'}
    routes = list(csv.reader(open('data/raw/openflights/routes.dat', encoding='utf-8')))
    have = {a: a for a in country if a in coords}  # identity: country_network then works airport by airport
    seats = country_network(have, routes, seats_per_route())
    codes = sorted({a for pair in seats for a in pair})
    patch_of, info = patches(codes, country, coords, cities())
    for c in countries:  # no routes at all: one patch named by the country
        if c not in {i[0] for i in info.values()}:
            info[c] = (c, np.nan, np.nan, 1.0)

    # international flows scaled so every country pair matches the passenger network; domestic: seats times LOAD
    flows = collections.Counter()
    for (a, b), s in seats.items():
        flows[patch_of[a], patch_of[b]] += s
    flows = collections.Counter({pair: s for pair, s in flows.items() if pair[0] != pair[1]})
    pair_seats = collections.Counter()
    for (a, b), s in flows.items():
        pair_seats[info[a][0], info[b][0]] += s
    busiest = {}
    for (a, b), s in flows.items():
        for p in (a, b):
            busiest[info[p][0]] = max(busiest.get(info[p][0], (0, p)), (s, p))
    index = {c: i for i, c in enumerate(countries)}
    out = collections.Counter()
    for (a, b), s in flows.items():
        o, d = info[a][0], info[b][0]
        out[a, b] = s * LOAD if o == d else s * passengers[index[o], index[d]] / pair_seats[o, d]
    for o in countries:
        for d in countries:
            if passengers[index[o], index[d]] > 0 and (o, d) not in pair_seats:  # official route, none in OpenFlights
                out[busiest.get(o, (0, o))[1], busiest.get(d, (0, d))[1]] += passengers[index[o], index[d]]
    out = collections.Counter({pair: f for pair, f in out.items() if f > 0})

    with open(PATCHES, 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['patch', 'iso3', 'lat', 'lon', 'population'])
        for p, (iso3, lat, lon, share) in sorted(info.items()):
            writer.writerow([p, iso3, round(lat, 4), round(lon, 4), round(share * pop[iso3])])
    with open(NETWORK, 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['origin', 'destination', 'passengers_per_day'])
        writer.writerows((a, b, round(f, 2)) for (a, b), f in sorted(out.items()))
    domestic = sum(f for (a, b), f in out.items() if info[a][0] == info[b][0])
    print(f'{len(info)} patches from {len(codes)} airports with routes; {len(out)} links, '
          f'{domestic / sum(out.values()):.0%} of passengers domestic')
    print(f'saved {PATCHES} and {NETWORK}')


def load_airports():
    """(patches, iso3 of each, populations, travel) like metapop.load_network, one patch per airport."""
    rows = list(csv.DictReader(open(PATCHES)))
    names = [r['patch'] for r in rows]
    index = {p: i for i, p in enumerate(names)}
    travel = np.zeros((len(names), len(names)))
    for r in csv.DictReader(open(NETWORK)):
        travel[index[r['origin']], index[r['destination']]] = float(r['passengers_per_day'])
    return names, [r['iso3'] for r in rows], np.array([int(r['population']) for r in rows], dtype=np.int64), travel


def by_country(arrival, iso3, countries):
    """Arrival day per country, its first patch reached: arrival [..., patch] -> [..., country]."""
    groups = collections.defaultdict(list)
    for i, c in enumerate(iso3):
        groups[c].append(i)
    return np.stack([np.fmin.reduce(arrival[..., groups[c]], axis=-1) for c in countries], axis=-1)  # NaN: none reached


def country_arrivals(runs, days, initial, R0, network=None, **model):
    """Arrival day per country in each run that took off, [run, country], seeded at Mexico City airport."""
    countries = load_network()[0]
    names, iso3, pops, travel = network or load_airports()
    arrivals = ensemble(names, pops, travel, runs, days, initial, origin='MEX', R0=R0, fast_travel=True, **model)
    return countries, by_country(arrivals, iso3, countries)


def main(runs=100, held_out_runs=200, out='data/airport', r0s=R0S, initials=INITIALS):
    """Milestone 6's main fit (Mexico only, 11 countries, Balcan et al.'s dates) on the airport model, then the
    held-out score at the best fit and at the country model's fit, each paired against the country model."""
    import time

    network = load_airports()
    obs = observed(('fitting',), column='balcan_date')
    rows, start = [], time.time()
    grid_points = [(r, i) for r in r0s for i in initials]
    for k, (r0, initial) in enumerate(grid_points, 1):
        countries, arrivals = country_arrivals(runs, 90, initial, r0, network)
        rows.append({'R0': r0, 'initial': initial, 'runs_took_off': len(arrivals),
                     'loglik': round(log_likelihood(arrivals, obs, countries, 90), 2)})
        print(f'\r  {k}/{len(grid_points)} grid points, {time.time() - start:.0f}s', end='', flush=True)
    print()
    best = max(rows, key=lambda r: r['loglik'])
    low, high = profile_interval(*profile(rows))
    print(f'airport model, Mexico only, 11 countries: best R0 {best["R0"]} (approx 95%: {low} to {high}), '
          f'initial {best["initial"]} at Mexico City, log-likelihood {best["loglik"]}; country model: R0 1.5 '
          f'(1.4 to 1.6), 5 cases, -38.3')
    print('best log-likelihood at each R0: ' + ', '.join(f'{r} {l:.1f}' for r, l in zip(*profile(rows))))

    # held-out, paired against the country model's fit (R0 1.5, 5 cases, 200 runs) from milestone 9
    country = {r['iso3']: float(r['model_passengers']) for r in csv.DictReader(open('data/quality.csv'))}
    held = observed()
    medians = {}
    for label, r0, initial in (('best fit', best['R0'], best['initial']), ('R0 1.5, 5 cases', 1.5, 5)):
        countries, arrivals = country_arrivals(held_out_runs, 150, initial, r0, network)
        medians[label] = np.median(arrivals, axis=0)
        rho, _, n = score(medians[label], held, countries)
        index = {c: i for i, c in enumerate(countries)}
        common = [c for c in held if c in country]
        diff, d_low, d_high, _ = bootstrap_difference(medians[label][[index[c] for c in common]],
                                                      np.array([country[c] for c in common]), held, common)
        print(f'held-out, airport model at {label}: rho {rho:.2f} ({n} countries, {len(arrivals)} runs took off); '
              f'minus country model {diff:+.2f} ({d_low:+.2f} to {d_high:+.2f})', flush=True)

    with open(f'{out}_grid.csv', 'w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    with open(f'{out}_scores.csv', 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['iso3', 'observed_day', 'country_model'] + [f'airport_{k.replace(" ", "_").replace(",", "")}'
                                                                     for k in medians])
        for c, day in sorted(held.items(), key=lambda item: item[1]):
            writer.writerow([c, day, country.get(c, '')] + [m[countries.index(c)] for m in medians.values()])
    print(f'saved {out}_grid.csv and {out}_scores.csv')


if __name__ == '__main__':
    import sys
    if sys.argv[1:] == ['build']:
        build()
    elif '--fine' in sys.argv:
        main(runs=400, out='data/airport_fine', r0s=(1.2, 1.3, 1.4, 1.5, 1.6, 1.7), initials=(1, 2, 5, 10))
    else:
        main()
