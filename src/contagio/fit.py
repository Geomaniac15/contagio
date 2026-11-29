import csv
import datetime
import time

import numpy as np

from contagio.metapop import load_network
from contagio.score import START, ensemble, observed, score

R0S = np.round(np.arange(1.3, 2.21, 0.1), 2)
INITIALS = (1, 2, 5, 10, 20, 50, 100)
# Balcan et al.'s extras (milestone 7, experiment 1): a third of infections asymptomatic and half as
# infectious, symptomatic people flying half as often, and R = 0.9 in Mexico from 24 April to 10 May
# (days 65 to 81 after 18 February)
BALCAN = dict(asymptomatic=0.33, asymptomatic_infectiousness=0.5, symptomatic_travel=0.5,
              interventions=[('MEX', 65, 81, 0.9)])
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


def profile(rows):
    """Best log-likelihood at each R0, over every number of initial cases. R0 and initial cases trade
    off (a slower epidemic from more cases arrives at the same time), so fixing initial at its best
    value would make the R0 range far too narrow. Returns (R0 values, best log-likelihoods)."""
    best = {}
    for r in rows:
        best[r['R0']] = max(best.get(r['R0'], -np.inf), r['loglik'])
    r0s = sorted(best)
    return r0s, [best[r] for r in r0s]


def grid(countries, populations, travel, origins, obs, runs, days, r0s=R0S, initials=INITIALS, model=None):
    """Log-likelihood at every (R0, initial) on the grid: list of dicts."""
    rows, start = [], time.time()
    for k, (r0, initial) in enumerate([(r, i) for r in r0s for i in initials], 1):
        arrivals = ensemble(countries, populations, travel, runs, days, initial, origins=origins, R0=r0, **(model or {}))
        rows.append({'R0': r0, 'initial': initial, 'runs_took_off': len(arrivals),
                     'loglik': round(log_likelihood(arrivals, obs, countries, days), 2)})
        print(f'\r  {k}/{len(r0s) * len(initials)} grid points, {time.time() - start:.0f}s', end='', flush=True)
    print()
    return rows


def main(runs=40, days=90, fits=FITS, r0s=R0S, initials=INITIALS, rescore=True, out='data/fit', model=None,
         start=START):
    countries, populations, travel = load_network()
    all_rows, best_rows = [], []
    for name, origins, sets in fits:
        obs = observed(sets, column='balcan_date', start=start)
        print(f'{name}: {len(obs)} dates, seeded in {"+".join(origins)}, starting {start}')
        rows = grid(countries, populations, travel, origins, obs, runs, days, r0s, initials, model)
        best = max(rows, key=lambda r: r['loglik'])
        low, high = profile_interval(*profile(rows))
        print(f'  best R0 {best["R0"]} (approx 95%: {low} to {high}), initial {best["initial"]} per country, '
              f'log-likelihood {best["loglik"]}')
        all_rows += [{'fit': name, **r} for r in rows]
        best_rows.append({'fit': name, 'R0': best['R0'], 'R0_low': low, 'R0_high': high,
                          'initial': best['initial'], 'loglik': best['loglik']})

    if rescore:
        rescore_held_out(countries, populations, travel, best_rows, model, start)

    for path, rows in ((f'{out}_grid.csv', all_rows), (f'{out}_best.csv', best_rows)):
        with open(path, 'w', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        print(f'saved {path}')


def rescore_held_out(countries, populations, travel, best_rows, model=None, start=START):
    """Score the main fit on the held-out countries, as in milestone 5 (200 runs, 150 days)."""
    main_fit = best_rows[0]
    arrivals = ensemble(countries, populations, travel, 200, 150, main_fit['initial'], R0=main_fit['R0'], **(model or {}))
    rho, p, n = score(np.median(arrivals, axis=0), observed(start=start), countries)
    print(f'\nheld-out score of the best Mexico-only fit (R0 {main_fit["R0"]}, initial {main_fit["initial"]}): '
          f'rho {rho:.2f} (p {p:.1e}, n {n}); unfitted model was 0.63')
    for r in best_rows:
        r['held_out_rho'] = round(rho, 3) if r is main_fit else ''


if __name__ == '__main__':
    import sys
    # --quick: only the main fit (Mexico, 11 countries), with more runs per grid point
    if '--quick' in sys.argv:
        main(runs=100, fits=FITS[:1])
    elif '--low-r0' in sys.argv:
        # does a low R0 fit as well given more initial cases? (the quick fit's best at R0 1.3 was its largest, 100)
        main(runs=100, fits=FITS[:1], r0s=(1.1, 1.2, 1.3, 1.4), initials=(100, 200, 500, 1000),
             rescore=False, out='data/fit_low_r0')
    elif '--balcan' in sys.argv:
        # the quick fit with Balcan et al.'s extras: does R0 move from 1.5 towards their 1.75?
        main(runs=100, fits=FITS[:1], out='data/fit_balcan', model=BALCAN)
    elif '--start' in sys.argv:
        # milestone 7: start a week earlier and a week later than 18 February (Balcan et al.: R0 1.65 and 1.89)
        for shift, name in ((-7, 'early'), (7, 'late')):
            main(runs=100, fits=FITS[:1], out=f'data/fit_start_{name}', start=START + datetime.timedelta(days=shift))
    else:
        main()
