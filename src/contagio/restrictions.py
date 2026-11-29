import csv

import numpy as np

from contagio.metapop import load_network
from contagio.score import ensemble, observed, score

ALERT = 65  # 24 April 2009, days after 18 February: WHO alert, after which traffic to and from Mexico fell
# (name, first day of the cut, share of passengers removed); 40% is the real drop (Bajardi et al. 2011)
SCENARIOS = [('none', 0, 0.0)] + [(f'{round(cut * 100)}% from 24 April', ALERT, cut) for cut in (0.4, 0.7, 0.9)] \
            + [(f'{round(cut * 100)}% from the start', 0, cut) for cut in (0.4, 0.7, 0.9)]


def delays(base, cut):
    """Per country: median arrival day with the cut minus without it (both arrays [run, country])."""
    return np.median(cut, axis=0) - np.median(base, axis=0)


def main(runs=200, days=150, R0=1.5, initial=5, out='data/restrictions.csv'):
    """Arrival of every country under each cut to Mexico's flights, at the main fit (milestone 6)."""
    countries, populations, travel = load_network()
    obs = observed(('fitting', 'us', 'held_out'))  # countries with a WHO report date
    reported = [countries.index(c) for c in obs]
    medians, base = {}, None
    for name, first, cut in SCENARIOS:
        model = dict(R0=R0, travel_cuts=[('MEX', first, days, cut)] if cut else [])
        arrivals = ensemble(countries, populations, travel, runs, days, initial, **model)
        medians[name] = np.median(arrivals, axis=0)
        if base is None:
            base = arrivals
        d = delays(base, arrivals)[reported]
        rho, _, n = score(medians[name], obs, countries)
        print(f'{name:>20}: {len(arrivals)} runs took off; delay over {n} reported countries: '
              f'median {np.median(d):.1f} days, 90th percentile {np.percentile(d, 90):.1f}, max {d.max():.1f}; '
              f'rho {rho:.2f}')

    with open(out, 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['iso3', 'reported'] + list(medians))
        for i, c in enumerate(countries):
            writer.writerow([c, c in obs] + [round(m[i], 1) for m in medians.values()])
    print(f'saved {out} (median arrival day per country and scenario; {days + 1} = never reached)')


if __name__ == '__main__':
    main()
