"""Milestone 6: fit R0 and initial infections to first-case dates: python -m contagio.fit

Like Balcan et al., the fit uses dates, not order: for each (R0, initial infections) an ensemble of
runs gives each fitting country a distribution of arrival days, and the observed day is scored
under it (a log-likelihood, summed over countries). Observed days are Balcan et al.'s own dates
(`balcan_date`: symptom onset, else arrival, else confirmation), which are closer to the model's
arrival than WHO report dates. Four fits: Mexico-only or Mexico-plus-US seeding, on the 11 fitting
countries or on all 12 (adding the US). The best Mexico-only fit on the 11 is then scored on the
held-out countries, as in milestone 5.

Not yet in the model: seasonality and the drop in R in Mexico from 24 April, so the fitted R0
absorbs both. Writes data/fit_grid.csv and data/fit_best.csv. Run from the project folder.
"""
import csv
import time

import numpy as np

from contagio.metapop import load_network
from contagio.score import ensemble, observed, score

R0S = np.round(np.arange(1.3, 2.21, 0.1), 2)
INITIALS = (1, 10, 100)
FITS = [  # (name, seeding countries, sets whose dates are fitted)
    ('Mexico, 11 countries', ['MEX'], ('fitting',)),
    ('Mexico, 12 countries', ['MEX'], ('fitting', 'us')),
    ('Mexico and US, 11 countries', ['MEX', 'USA'], ('fitting',)),
    ('Mexico and US, 12 countries', ['MEX', 'USA'], ('fitting', 'us')),
]


def log_likelihood(arrivals, obs, countries, days, bandwidth=3.0, floor=0.01):
    """Sum over countries in obs of log p(observed day), where p smooths the runs' arrival days
    with a Gaussian kernel of `bandwidth` days. A share `floor` of the probability is spread evenly
    over the window, so a day no run came near costs a lot but not infinitely much."""
    index = {c: i for i, c in enumerate(countries)}
    total = 0.0
    for c, day in obs.items():
        a = arrivals[:, index[c]]
        kernel = np.exp(-0.5 * ((day - a) / bandwidth) ** 2) / (bandwidth * np.sqrt(2 * np.pi))
        total += np.log((1 - floor) * kernel.mean() + floor / days)
    return total


def profile_interval(r0s, loglik, drop=1.92):
    """R0 values whose log-likelihood is within `drop` of the best (1.92: an approximate 95% interval).
    Returns (lowest, highest) R0 in that range on the grid."""
    r0s, loglik = np.asarray(r0s), np.asarray(loglik)
    inside = r0s[loglik >= loglik.max() - drop]
    return inside.min(), inside.max()


def grid(countries, populations, travel, origins, obs, runs, days):
    """Log-likelihood at every (R0, initial) on the grid: list of dicts."""
    rows, start = [], time.time()
    for k, (r0, initial) in enumerate([(r, i) for r in R0S for i in INITIALS], 1):
        arrivals = ensemble(countries, populations, travel, runs, days, initial, origins=origins, R0=r0)
        rows.append({'R0': r0, 'initial': initial, 'runs_took_off': len(arrivals),
                     'loglik': round(log_likelihood(arrivals, obs, countries, days), 2)})
        print(f'\r  {k}/{len(R0S) * len(INITIALS)} grid points, {time.time() - start:.0f}s', end='', flush=True)
    print()
    return rows


def main(runs=40, days=90):
    countries, populations, travel = load_network()
    all_rows, best_rows = [], []
    for name, origins, sets in FITS:
        obs = observed(sets, column='balcan_date')
        print(f'{name}: {len(obs)} dates, seeded in {"+".join(origins)}')
        rows = grid(countries, populations, travel, origins, obs, runs, days)
        best = max(rows, key=lambda r: r['loglik'])
        same_initial = [r for r in rows if r['initial'] == best['initial']]
        low, high = profile_interval([r['R0'] for r in same_initial], [r['loglik'] for r in same_initial])
        print(f'  best R0 {best["R0"]} (approx 95%: {low} to {high}), initial {best["initial"]} per country, '
              f'log-likelihood {best["loglik"]}')
        all_rows += [{'fit': name, **r} for r in rows]
        best_rows.append({'fit': name, 'R0': best['R0'], 'R0_low': low, 'R0_high': high,
                          'initial': best['initial'], 'loglik': best['loglik']})

    # score the main fit on the held-out countries, as in milestone 5 (200 runs, 150 days)
    main_fit = best_rows[0]
    arrivals = ensemble(countries, populations, travel, 200, 150, main_fit['initial'], R0=main_fit['R0'])
    rho, p, n = score(np.median(arrivals, axis=0), observed(), countries)
    print(f'\nheld-out score of the best Mexico-only fit (R0 {main_fit["R0"]}, initial {main_fit["initial"]}): '
          f'rho {rho:.2f} (p {p:.1e}, n {n}); unfitted model was 0.63')
    for r in best_rows:
        r['held_out_rho'] = round(rho, 3) if r is main_fit else ''

    for path, rows in (('data/fit_grid.csv', all_rows), ('data/fit_best.csv', best_rows)):
        with open(path, 'w', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        print(f'saved {path}')


if __name__ == '__main__':
    main()
