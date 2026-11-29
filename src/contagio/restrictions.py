import csv
from pathlib import Path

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


def growth_rate(R0=1.5, latent=1.1, infectious=2.5):
    """Early exponential growth rate r per day of the SEIR model: root of (1 + r latent)(1 + r infectious) = R0."""
    a, b, c = latent * infectious, latent + infectious, 1 - R0
    return (-b + np.sqrt(b * b - 4 * a * c)) / (2 * a)


def plot(path='data/restrictions.csv', R0=1.5):
    """figures/restrictions.png from data/restrictions.csv (no simulation)."""
    import matplotlib.pyplot as plt

    rows = [r for r in csv.DictReader(open(path)) if r['reported'] == 'True']
    col = lambda name: np.array([float(r[name]) for r in rows])
    base = col('none')
    ink, muted, start, alert = '#333333', '#9a9a9a', '#c4342d', '#2b6cb0'
    r = growth_rate(R0)

    fig, (cuts, days) = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    fig.suptitle(f'Cutting flights to and from Mexico delays H1N1 but does not contain it '
                 f'(model at R0 {R0}, {len(rows)} countries with WHO report dates)')

    # 1. median delay against size of cut, with 10-90% of countries, and the theory -ln(1 - cut) / r
    c = np.linspace(0, 0.92, 100)
    cuts.plot(c * 100, -np.log(1 - c) / r, color=muted, linewidth=2, linestyle=':')
    cuts.text(80, -np.log(0.2) / r + 1.2, f'theory: -ln(1 - cut) / r\n(r = {r:.3f} per day)', fontsize=8,
              color=ink, ha='right')
    for label, colour in (('from the start', start), ('from 24 April', alert)):
        x, mid, low, high = [0], [0], [0], [0]
        for cut in (40, 70, 90):
            d = col(f'{cut}% {label}') - base
            x.append(cut)
            mid.append(np.median(d))
            low.append(np.percentile(d, 10))
            high.append(np.percentile(d, 90))
        cuts.fill_between(x, low, high, color=colour, alpha=0.12, linewidth=0)
        cuts.plot(x, mid, 'o-', color=colour, linewidth=2, markersize=8)
        cuts.text(91, mid[-1], f'cut {label}\n(median {mid[-1]:.1f} days)', fontsize=8, color=ink, va='center')
    cuts.axvline(40, color=muted, linewidth=0.8)
    cuts.text(41, cuts.get_ylim()[1] * 0.95, 'real drop, about 40%\n(Bajardi et al. 2011)', fontsize=8, color=ink,
              va='top')
    cuts.set_xlim(0, 110)
    cuts.set_xticks([0, 20, 40, 60, 80, 90])
    cuts.set_xlabel('share of passengers removed (%)')
    cuts.set_ylabel('delay in median arrival day (days; band: 10-90% of countries)')
    cuts.set_title('Delay against size of cut', fontsize=10)

    # 2. the real cut, per country: only countries reached after 24 April are delayed
    d = col('40% from 24 April') - base
    days.axvline(ALERT, color=muted, linewidth=0.8)
    days.text(ALERT - 1, max(d) * 0.98, 'cut starts\n24 April', fontsize=8, color=ink, ha='right', va='top')
    days.plot(base, d, 'o', color=alert, markersize=5)
    for row, x, y in zip(rows, base, d):
        if y == max(d) or row['iso3'] in ('USA', 'CAN', 'GBR', 'AUS', 'CHN'):
            days.annotate(row['iso3'], (x, y), xytext=(3, 2), textcoords='offset points', fontsize=7, color=ink)
    days.set_xlabel('median arrival day with no cut (days after 18 February 2009)')
    days.set_ylabel('delay from the real cut (days)')
    days.set_title('The real cut (40% from 24 April), country by country', fontsize=10)

    for ax in (cuts, days):
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(color='#e6e6e6', linewidth=0.6)
        ax.set_axisbelow(True)

    Path('figures').mkdir(exist_ok=True)
    fig.savefig('figures/restrictions.png', dpi=150)
    print('saved figures/restrictions.png')


if __name__ == '__main__':
    import sys
    plot() if sys.argv[1:] == ['plot'] else main()
