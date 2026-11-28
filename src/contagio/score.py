"""Milestone 5: score the unfitted model and three baselines on arrival order: python -m contagio.score

Observed order is each country's first appearance in WHO's daily H1N1 updates (data/ground_truth.csv),
one date type for every country. Only held-out countries are scored (docs/PLAN.md, Evaluation).
The model's arrival day is the first day anyone in the country is exposed or infectious; a constant
detection delay would shift every country equally, so it does not change rank correlation.
Writes data/scores.csv. 
"""
import csv
import datetime

import numpy as np
from scipy.sparse.csgraph import dijkstra
from scipy.stats import spearmanr

from contagio.metapop import load_network, stochastic_seir
from contagio.network import airport_country, iso2_to_iso3

START = datetime.date(2009, 2, 18)  # Balcan et al.'s start date, day 0
MEXICO_CITY = (19.4363, -99.072098)  # airport MEX in OpenFlights airports.dat


def observed(sets=('held_out',), column='who_first_report'):
    """{ISO3: days from START to the observed date} for countries in `sets` that have a date."""
    return {r['iso3']: (datetime.date.fromisoformat(r[column]) - START).days
            for r in csv.DictReader(open('data/ground_truth.csv'))
            if r['set'] in sets and r[column]}


def ensemble(countries, populations, travel, runs=200, days=150, initial=10, origin='MEX'):
    """Arrival day of each country in each run that did not die out: array [run, country].
    A country a run never reaches gets days + 1, so it ranks last in that run."""
    arrivals = []
    for run in range(runs):
        history, arrival = stochastic_seir(populations, days, seeds=[countries.index(origin)], initial=initial,
                                           travel=travel, seed=run)
        if len(history) == days + 1:  # stopping early means it died out everywhere
            arrivals.append(np.where(np.isnan(arrival), days + 1, arrival))
    return np.array(arrivals)


def great_circle_km(lat1, lon1, lat2, lon2):
    """Haversine distance on a sphere of radius 6371 km; arguments in degrees."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(a))


def gateways():
    """{ISO3: (lat, lon) of the country's airport with the most routes}, a stand-in for its main way in."""
    airports = airport_country(iso2_to_iso3())
    coords = {r[4]: (float(r[6]), float(r[7]))
              for r in csv.reader(open('data/raw/openflights/airports.dat', encoding='utf-8')) if r[4] != '\\N'}
    routes = {}
    for r in csv.reader(open('data/raw/openflights/routes.dat', encoding='utf-8')):
        for code in (r[2], r[4]):
            routes[code] = routes.get(code, 0) + 1
    best = {}
    for code, n in routes.items():
        country = airports.get(code)
        if country and code in coords and n > best.get(country, ('', 0))[1]:
            best[country] = (code, n)
    return {country: coords[code] for country, (code, _) in best.items()}


def effective_distance(travel, origin):
    """Brockmann and Helbing (2013): each link m -> n has length 1 - ln P(n | m), where P(n | m) is the
    share of m's outgoing passengers going to n; a country's effective distance is the shortest path
    from the origin. Unreachable countries get inf."""
    out = travel.sum(axis=1, keepdims=True)
    share = np.divide(travel, out, out=np.zeros_like(travel, dtype=float), where=out > 0)
    # zero entries mean no link for dijkstra, and every real link has length >= 1, so none is lost
    length = np.where(share > 0, 1 - np.log(np.where(share > 0, share, 1)), 0)
    return dijkstra(length, indices=origin)


def score(predicted, obs, countries):
    """Spearman rho between predicted arrival (earlier = smaller) and observed days, on countries in obs."""
    index = {c: i for i, c in enumerate(countries)}
    common = [c for c in obs if c in index]
    rho, p = spearmanr([predicted[index[c]] for c in common], [obs[c] for c in common])
    return rho, p, len(common)


def bootstrap_difference(a, b, obs, countries, n=1000, seed=0):
    """Is prediction a's rho really above b's, or luck in which countries were scored?
    Resamples the scored countries with replacement n times, scoring a and b on the same resample.
    Returns (rho_a - rho_b, 2.5th and 97.5th percentiles of the resampled differences,
    share of resamples where a scores higher)."""
    index = {c: i for i, c in enumerate(countries)}
    common = [c for c in obs if c in index]
    a = np.array([a[index[c]] for c in common])
    b = np.array([b[index[c]] for c in common])
    o = np.array([obs[c] for c in common])
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n):
        pick = rng.integers(len(common), size=len(common))
        diffs.append(spearmanr(a[pick], o[pick])[0] - spearmanr(b[pick], o[pick])[0])
    low, high = np.percentile(diffs, [2.5, 97.5])
    return spearmanr(a, o)[0] - spearmanr(b, o)[0], low, high, np.mean(np.array(diffs) > 0)


def main(runs=200, days=150, initial=10):
    countries, populations, travel = load_network()
    mex = countries.index('MEX')
    obs = observed()
    print(f'{len(obs)} held-out countries with a WHO first-report date')

    gate = gateways()
    distance = np.array([great_circle_km(*MEXICO_CITY, *gate[c]) if c in gate else np.inf for c in countries])

    predictions = {
        'distance from Mexico City': distance,
        'passengers from Mexico': -travel[mex],  # more passengers -> earlier; no direct flights tie last
        'effective distance': effective_distance(travel, mex),
    }

    arrivals = ensemble(countries, populations, travel, runs, days, initial)
    print(f'model: {len(arrivals)} of {runs} runs took off')
    predictions['model (median of runs)'] = np.median(arrivals, axis=0)

    # spread: the score of each run on its own
    index = {c: i for i, c in enumerate(countries)}
    per_run = [score(a, obs, countries)[0] for a in arrivals]
    low, high = np.percentile(per_run, [5, 95])

    rows = []
    print(f'\n{"prediction":28}{"rho":>7}{"p":>10}{"n":>5}')
    for name, predicted in predictions.items():
        rho, p, n = score(predicted, obs, countries)
        spread = f'  (single runs: 5-95% {low:.2f} to {high:.2f})' if name.startswith('model') else ''
        print(f'{name:28}{rho:>7.2f}{p:>10.1e}{n:>5}{spread}')
        rows.append({'prediction': name, 'rho': round(rho, 3), 'p': f'{p:.2e}', 'n': n,
                     'run_rho_5': round(low, 3) if spread else '', 'run_rho_95': round(high, 3) if spread else '',
                     'model_minus': '', 'model_minus_2_5': '', 'model_minus_97_5': ''})
    model = predictions['model (median of runs)']
    print(f'\nmodel minus each baseline, with a 95% interval from resampling the {n} countries 1,000 times:')
    for name, predicted in predictions.items():
        if name.startswith('model'):
            continue
        diff, d_low, d_high, share = bootstrap_difference(model, predicted, obs, countries)
        print(f'  vs {name:26}{diff:+.2f}  ({d_low:+.2f} to {d_high:+.2f}), model higher in {share:.0%} of resamples')
        next(r for r in rows if r['prediction'] == name).update(
            model_minus=round(diff, 3), model_minus_2_5=round(d_low, 3), model_minus_97_5=round(d_high, 3))

    missing = [c for c in obs if c not in index]
    if missing:
        print('held-out countries not in the network, left out:', missing)

    with open('data/scores.csv', 'w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print('saved data/scores.csv')


if __name__ == '__main__':
    main()
