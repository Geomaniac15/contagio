import csv
from pathlib import Path

import numpy as np

from contagio.metapop import load_network
from contagio.score import bootstrap_difference, effective_distance, ensemble, gateways, great_circle_km, observed, score

NAMES = ['unweighted', 'airlines', 'gravity', 'seats', 'passengers']  # crudest first


def from_csv(path, column, countries):
    """travel matrix over `countries` from a network CSV, averaged over the two directions like the passenger one."""
    index = {c: i for i, c in enumerate(countries)}
    m = np.zeros((len(countries), len(countries)))
    for r in csv.DictReader(open(path)):
        m[index[r['origin']], index[r['destination']]] = float(r[column])
    return (m + m.T) / 2


def gravity(links, populations, distance_km):
    """Traffic on each existing route from population sizes and distance alone: P_i P_j / d_ij, 0 off routes."""
    pop = np.asarray(populations, dtype=float)
    with np.errstate(divide='ignore'):
        return np.where(links > 0, np.outer(pop, pop) / distance_km, 0.0)


def networks(countries, populations, passengers):
    """{name: travel matrix}, every one scaled to the passenger network's total."""
    airlines = from_csv('data/network_airlines.csv', 'airlines', countries)
    gate = gateways()
    lat, lon = (np.array([gate.get(c, (np.nan, np.nan))[k] for c in countries]) for k in (0, 1))
    distance = great_circle_km(lat[:, None], lon[:, None], lat[None, :], lon[None, :])
    raw = {'unweighted': (airlines > 0).astype(float),
           'airlines': airlines,
           'gravity': gravity(airlines, populations, np.maximum(distance, 100)),  # floor: neighbours sharing a hub city
           'seats': from_csv('data/network_seats.csv', 'seats', countries),
           'passengers': passengers}
    return {name: m * passengers.sum() / m.sum() for name, m in raw.items()}


def main(runs=200, days=150, R0=1.5, initial=5, out='data/quality.csv'):
    countries, populations, passengers = load_network()
    mex = countries.index('MEX')
    obs = observed()
    medians, eff = {}, {}
    for name, travel in networks(countries, populations, passengers).items():
        arrivals = ensemble(countries, populations, travel, runs, days, initial, R0=R0)
        medians[name], eff[name] = np.median(arrivals, axis=0), effective_distance(travel, mex)
        rho, _, n = score(medians[name], obs, countries)
        print(f'{name:>11}: {len(arrivals)} runs took off; model rho {rho:.2f}, '
              f'effective distance rho {score(eff[name], obs, countries)[0]:.2f} ({n} countries)', flush=True)

    print('\nmodel on each network minus model on passengers, 95% interval from resampling countries:')
    for name in NAMES[:-1]:
        diff, low, high, _ = bootstrap_difference(medians[name], medians['passengers'], obs, countries)
        print(f'{name:>11}: {diff:+.2f} ({low:+.2f} to {high:+.2f})')

    index = {c: i for i, c in enumerate(countries)}
    with open(out, 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['iso3', 'observed_day'] + [f'model_{n}' for n in NAMES] + [f'effective_{n}' for n in NAMES])
        for c, day in sorted(obs.items(), key=lambda item: item[1]):
            if c in index:
                i = index[c]
                writer.writerow([c, day] + [medians[n][i] for n in NAMES] + [round(eff[n][i], 3) for n in NAMES])
    print(f'saved {out} (median arrival day and effective distance per held-out country and network)')


def plot(path='data/quality.csv', resamples=1000, seed=0):
    """figures/quality.png from data/quality.csv (no simulation): rho with a 95% interval from resampling countries."""
    import matplotlib.pyplot as plt
    from scipy.stats import spearmanr

    rows = list(csv.DictReader(open(path)))
    col = lambda name: np.array([float(r[name]) for r in rows])
    obs = col('observed_day')
    picks = np.random.default_rng(seed).integers(len(rows), size=(resamples, len(rows)))
    ink, muted, model_colour, eff_colour = '#333333', '#9a9a9a', '#c4342d', '#2b6cb0'

    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    x = np.arange(len(NAMES))
    for prefix, label, colour, shift in (('model', 'model (median of runs)', model_colour, -0.06),
                                         ('effective', 'effective distance', eff_colour, 0.06)):
        rho, low, high = [], [], []
        for name in NAMES:
            pred = col(f'{prefix}_{name}')
            rho.append(spearmanr(pred, obs)[0])
            boot = [spearmanr(pred[p], obs[p])[0] for p in picks]
            low.append(np.percentile(boot, 2.5))
            high.append(np.percentile(boot, 97.5))
        rho = np.array(rho)
        ax.errorbar(x + shift, rho, yerr=[rho - low, np.array(high) - rho], fmt='o-', color=colour,
                    linewidth=2, markersize=8, capsize=0, elinewidth=1, label=label)
    ax.set_xticks(x, ['unweighted\nroutes', 'airlines\nper route', 'gravity\nmodel', 'seat\ncapacity',
                      'passenger\nnumbers'])
    ax.set_xlabel('network, crudest to best (all scaled to the same total traffic)')
    ax.set_ylabel('Spearman rho with observed arrival order (bars: 95%)')
    ax.set_title(f'Does flight data quality matter? Arrival order in {len(rows)} held-out countries', fontsize=10)
    ax.legend(frameon=False, loc='lower right')
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(color='#e6e6e6', linewidth=0.6)
    ax.set_axisbelow(True)

    Path('figures').mkdir(exist_ok=True)
    fig.savefig('figures/quality.png', dpi=150)
    print('saved figures/quality.png')


if __name__ == '__main__':
    import sys
    plot() if sys.argv[1:] == ['plot'] else main()
