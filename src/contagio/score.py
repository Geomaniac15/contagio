"""Milestone 5: score the unfitted model and three baselines on arrival order: python -m contagio.score

Observed order is each country's first appearance in WHO's daily H1N1 updates (data/ground_truth.csv),
one date type for every country. Only held-out countries are scored (docs/PLAN.md, Evaluation).
The model's arrival day is the first day anyone in the country is exposed or infectious; a constant
detection delay would shift every country equally, so it does not change rank correlation.
Writes data/scores.csv. 
"""
import csv
import datetime
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import dijkstra
from scipy.stats import spearmanr

from contagio.metapop import load_network, stochastic_seir
from contagio.network import airport_country, iso2_to_iso3

START = datetime.date(2009, 2, 18)  # Balcan et al.'s start date, day 0
MEXICO_CITY = (19.4363, -99.072098)  # airport MEX in OpenFlights airports.dat


def observed(sets=('held_out',), column='who_first_report', start=START):
    """{ISO3: days from `start` (day 0 of the runs) to the observed date} for countries in `sets` that have a date."""
    return {r['iso3']: (datetime.date.fromisoformat(r[column]) - start).days
            for r in csv.DictReader(open('data/ground_truth.csv'))
            if r['set'] in sets and r[column]}


def ensemble(countries, populations, travel, runs=200, days=150, initial=10, origin='MEX', origins=None, **model):
    """Arrival day of each country in each run that did not die out: array [run, country].
    A country a run never reaches gets days + 1, so it ranks last in that run.
    origins: several starting countries, `initial` cases in each (default just `origin`).
    model: passed on to stochastic_seir, e.g. R0. Run r always uses random seed r, so ensembles
    with different parameters share random numbers and compare with less noise."""
    seeds = [countries.index(c) for c in (origins or [origin])]
    for key in ('interventions', 'travel_cuts'):  # given by ISO3 code, the model wants country indices
        if key in model:
            model = {**model, key: [(countries.index(c), *rest) for c, *rest in model[key]]}
    arrivals = []
    for run in range(runs):
        history, arrival = stochastic_seir(populations, days, seeds=seeds, initial=initial,
                                           travel=travel, seed=run, **model)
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

    # per-country predictions, for plotting without rerunning the ensemble
    run_low, run_high = np.percentile(arrivals, [5, 95], axis=0)
    with open('data/arrival_predictions.csv', 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['iso3', 'observed_day', 'model_median_day', 'model_day_5', 'model_day_95',
                         'distance_km', 'passengers_per_day_from_mexico', 'effective_distance'])
        for c, day in sorted(obs.items(), key=lambda item: item[1]):
            i = index[c]
            writer.writerow([c, day, predictions['model (median of runs)'][i], run_low[i], run_high[i],
                             round(distance[i]), round(travel[mex, i]), round(predictions['effective distance'][i], 3)])
    print('saved data/arrival_predictions.csv')

    with open('data/scores.csv', 'w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print('saved data/scores.csv')


def plot():
    """figures/scores.png from data/scores.csv and data/arrival_predictions.csv (no simulation)."""
    import matplotlib.pyplot as plt
    from scipy.stats import rankdata

    scores = list(csv.DictReader(open('data/scores.csv')))
    pred = list(csv.DictReader(open('data/arrival_predictions.csv')))
    col = lambda name: np.array([float(r[name]) for r in pred])
    obs, model, low, high, eff = (col('observed_day'), col('model_median_day'), col('model_day_5'),
                                  col('model_day_95'), col('effective_distance'))
    n = len(pred)
    ink, muted, accent = '#333333', '#9a9a9a', '#c4342d'

    fig, (bars, scatter, ranks) = plt.subplots(1, 3, figsize=(16, 5.2), width_ratios=[1, 1.2, 1.2],
                                               constrained_layout=True)
    fig.suptitle(f'Arrival order of H1N1 in {n} held-out countries: unfitted model against three baselines '
                 '(observed: first appearance in WHO daily updates, 2009)')

    # 1. rho for each prediction; the model gets the spread of single runs, baselines get the paired bootstrap
    names = [r['prediction'] for r in scores]
    rhos = [float(r['rho']) for r in scores]
    y = np.arange(len(names))[::-1]
    for yi, r, rho in zip(y, scores, rhos):
        is_model = r['prediction'].startswith('model')
        bars.plot([0, rho], [yi, yi], color=accent if is_model else muted, linewidth=3, solid_capstyle='round')
        bars.plot(rho, yi, 'o', color=accent if is_model else muted, markersize=9)
        label = f'{rho:.2f}'
        if is_model:
            bars.plot([float(r['run_rho_5']), float(r['run_rho_95'])], [yi - 0.25] * 2, color=accent, linewidth=1)
            bars.text(float(r['run_rho_5']), yi - 0.32, 'range of single runs', fontsize=7, color=ink, va='top')
            note = 'median of 199 runs'
        else:
            note = (f'model {float(r["model_minus"]):+.2f} better '
                    f'(95%: {float(r["model_minus_2_5"]):+.2f} to {float(r["model_minus_97_5"]):+.2f})')
        bars.text(max(rho, 0) + 0.04, yi, label, fontsize=10, color=ink, va='center', fontweight='bold')
        bars.text(max(rho, 0) + 0.04, yi - 0.2, note, fontsize=7, color=ink, va='center')
    bars.set_yticks(y, names)
    bars.set_xlim(0, 1)
    bars.set_ylim(-0.7, len(names) - 0.5)
    bars.set_xlabel('Spearman rho with observed order')
    bars.set_title('Score: rank correlation with observed order', fontsize=10)

    # 2. model's predicted arrival day against observed day
    scatter.vlines(obs, low, high, color=accent, alpha=0.25, linewidth=1)
    scatter.plot(obs, model, 'o', color=accent, markersize=4)
    for r, x, m in zip(pred, obs, model):
        if r['iso3'] in ('CHN', 'AUS', 'IND', 'EGY', 'ZAF', 'CHL'):
            scatter.annotate(r['iso3'], (x, m), xytext=(3, 2), textcoords='offset points', fontsize=7, color=ink)
    scatter.set_xlabel('observed: days after 18 February 2009 (WHO first report)')
    scatter.set_ylabel('model: median arrival day (line: 5-95% of runs)')
    scatter.set_title('Model against observed dates', fontsize=10)

    # 3. ranks: model and effective distance against observed order
    obs_rank = rankdata(obs)
    ranks.plot([1, n], [1, n], color=muted, linewidth=1, linestyle=':')
    ranks.plot(obs_rank, rankdata(eff), 'o', color=muted, markersize=4, label=f'effective distance (rho {rhos[2]:.2f})')
    ranks.plot(obs_rank, rankdata(model), 'o', color=accent, markersize=4, label=f'model (rho {rhos[3]:.2f})')
    ranks.set_xlabel('observed order (1 = first reported)')
    ranks.set_ylabel('predicted order')
    ranks.set_title('Rank against rank; dotted line is perfect order', fontsize=10)
    ranks.legend(frameon=False, fontsize=8, loc='upper left')

    for ax in (bars, scatter, ranks):
        ax.spines[['top', 'right']].set_visible(False)
    for ax in (scatter, ranks):
        ax.grid(color='#e6e6e6', linewidth=0.6)
        ax.set_axisbelow(True)

    Path('figures').mkdir(exist_ok=True)
    fig.savefig('figures/scores.png', dpi=150)
    print('saved figures/scores.png')


def balcan_comparison(path='data/seasonality.csv', alphas=('none', '0.7', '0.6'), out='data/balcan_comparison.csv'):
    """Score the model's median arrival days (from python -m contagio.seasonality, no new simulation) as
    Balcan et al. did, next to our own scoring: rho, share of country pairs in the right order, Pearson r, and
    the slope of model day on observed day with its p-value (theirs: 0.98, p 2e-17, at alpha_min 0.7)."""
    from scipy.stats import linregress

    truth = list(csv.DictReader(open('data/ground_truth.csv')))
    medians = {r['iso3']: r for r in csv.DictReader(open(path))}
    day = lambda s: (datetime.date.fromisoformat(s) - START).days
    setups = [('78 held-out, WHO dates (ours)', ('held_out',), 'who_first_report'),
              ('held-out, Balcan dates', ('held_out',), 'balcan_date'),
              ('all 93, Balcan dates (theirs)', ('held_out', 'fitting', 'us', 'excluded'), 'balcan_date')]
    rows = []
    for name, sets, column in setups:
        keep = [r for r in truth if r['set'] in sets and r[column] and r['iso3'] in medians]
        obs = np.array([day(r[column]) for r in keep])
        i, j = np.triu_indices(len(obs), 1)
        for alpha in alphas:
            model = np.array([float(medians[r['iso3']][f'median_{alpha}']) for r in keep])
            fit = linregress(obs, model)
            right = np.mean(np.sign(model[i] - model[j]) * np.sign(obs[i] - obs[j]) > 0)
            rows.append({'countries': name, 'n': len(keep), 'alpha_min': alpha,
                         'rho': round(spearmanr(model, obs)[0], 3), 'pairs_right': round(right, 3),
                         'pearson': round(fit.rvalue, 3), 'slope': round(fit.slope, 3), 'slope_p': f'{fit.pvalue:.1e}'})
            r = rows[-1]
            print(f'{name:>30} (n {r["n"]}), alpha_min {alpha:>4}: rho {r["rho"]:.2f}, pairs right {right:.0%}, '
                  f'pearson {r["pearson"]:.2f}, slope {r["slope"]:.2f} (p {r["slope_p"]})')
    with open(out, 'w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f'saved {out}')


if __name__ == '__main__':
    import sys
    {'plot': plot, 'balcan': balcan_comparison}.get(sys.argv[1] if sys.argv[1:] else '', main)()
