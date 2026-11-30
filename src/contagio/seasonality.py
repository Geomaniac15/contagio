import csv
import datetime
from pathlib import Path

import numpy as np

from contagio.metapop import load_network
from contagio.score import START, ensemble, gateways, observed, score

TROPIC = 23.44  # degrees: no seasonality between the tropics (Balcan et al.)
NORTH_PEAK, SOUTH_PEAK = datetime.date(2009, 1, 15), datetime.date(2009, 7, 15)
SOUTH = ('AUS', 'ARG', 'CHL')  # southern-hemisphere countries reached in its winter
ALPHA_MINS = (0.9, 0.8, 0.7, 0.6, 0.5)  # Balcan et al.'s best was 0.6 to 0.7


def seasonal_factors(latitudes, days, alpha_min=0.6, alpha_max=1.1, start=START):
    """Balcan et al.'s seasonality: array [day, country] multiplying transmission. Outside the tropics a
    12-month sinusoid between alpha_min and alpha_max, peaking on 15 January in the north and 15 July in
    the south; 1 in the tropics, so R0 is the tropical value (Mexico's). A NaN latitude counts as tropical."""
    latitudes = np.asarray(latitudes, dtype=float)
    t = np.arange(days + 1)[:, None]
    peak = np.where(latitudes > 0, (NORTH_PEAK - start).days, (SOUTH_PEAK - start).days)
    wave = (alpha_max + alpha_min) / 2 + (alpha_max - alpha_min) / 2 * np.cos(2 * np.pi * (t - peak) / 365)
    return np.where(np.abs(np.nan_to_num(latitudes)) > TROPIC, wave, 1.0)


def main(runs=200, days=150, R0=1.5, initial=5, alpha_mins=ALPHA_MINS, out='data/seasonality.csv'):
    """Arrival of every country with and without seasonality, at the main fit (milestone 6).
    Scored on the 78 held-out countries, where Balcan et al. found it matters, with their check: the slope of
    simulated median arrival day against observed day (WHO first report), best when closest to 1."""
    countries, populations, travel = load_network()
    where = gateways()
    latitudes = [where[c][0] if c in where else np.nan for c in countries]
    obs = observed()
    held_out = [countries.index(c) for c in obs]
    observed_day = np.array(list(obs.values()))
    medians = {}
    print(f'{"alpha_min":>9}  runs  rho   slope  ' + '  '.join(f'{c} (obs {obs.get(c, "-")})' for c in SOUTH))
    for alpha_min in [None, *alpha_mins]:
        name = 'none' if alpha_min is None else f'{alpha_min}'
        model = dict(R0=R0)
        if alpha_min is not None:
            model['seasonality'] = seasonal_factors(latitudes, days, alpha_min)
        arrivals = ensemble(countries, populations, travel, runs, days, initial, **model)
        medians[name] = np.median(arrivals, axis=0)
        rho, _, _ = score(medians[name], obs, countries)
        slope = np.polyfit(observed_day, medians[name][held_out], 1)[0]
        south = '  '.join(f'{medians[name][countries.index(c)]:>13.1f}' for c in SOUTH)
        print(f'{name:>9}  {len(arrivals):>4}  {rho:.2f}  {slope:.2f}   {south}', flush=True)

    with open(out, 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['iso3', 'latitude', 'observed_day'] + [f'median_{n}' for n in medians])
        for i, c in enumerate(countries):
            writer.writerow([c, round(latitudes[i], 2), obs.get(c, '')] + [round(m[i], 1) for m in medians.values()])
    print(f'saved {out} (median arrival day per country; {days + 1} = never reached)')


def plot(path='data/seasonality.csv'):
    """figures/seasonality.png from data/seasonality.csv (no simulation)."""
    import matplotlib.pyplot as plt

    rows = list(csv.DictReader(open(path)))
    countries = [r['iso3'] for r in rows]
    names = [k[len('median_'):] for k in rows[0] if k.startswith('median_')]
    x = np.arange(len(names))
    held = [r for r in rows if r['observed_day']]
    observed_day = np.array([float(r['observed_day']) for r in held])
    obs = {r['iso3']: float(r['observed_day']) for r in held}
    rhos = [score(np.array([float(r[f'median_{n}']) for r in rows]), obs, countries)[0] for n in names]
    slopes = [np.polyfit(observed_day, [float(r[f'median_{n}']) for r in held], 1)[0] for n in names]
    ink, muted, accent = '#333333', '#9a9a9a', '#c4342d'
    south = {'AUS': '#c4342d', 'ARG': '#2b6cb0', 'CHL': '#6b8e23'}
    real = {r['iso3']: r for r in csv.DictReader(open('data/ground_truth.csv'))}

    fig, (rho_ax, slope_ax, days_ax) = plt.subplots(1, 3, figsize=(15, 4.8), constrained_layout=True)
    fig.suptitle(f'Seasonality (Balcan et al.) stretches arrival times but does not improve arrival order '
                 f'(model at R0 1.5, {len(held)} held-out countries)')
    labels = ['none' if n == 'none' else f'{n}' for n in names]

    rho_ax.plot(x, rhos, 'o-', color=accent, linewidth=2, markersize=8)
    for xi, v in zip(x, rhos):
        rho_ax.text(xi, v + 0.006, f'{v:.2f}', fontsize=8, color=ink, ha='center', va='bottom')
    rho_ax.set_title('Arrival order: Spearman rho with WHO first reports', fontsize=10)
    rho_ax.set_ylabel('rho')
    rho_ax.set_ylim(0.5, 0.7)

    slope_ax.axhline(1, color=muted, linewidth=1, linestyle=':')
    slope_ax.text(0, 0.98, 'perfect spread of arrival times', fontsize=8, color=ink, va='top')
    slope_ax.plot(x, slopes, 'o-', color=accent, linewidth=2, markersize=8)
    for xi, v in zip(x, slopes):
        slope_ax.text(xi, v + 0.01, f'{v:.2f}', fontsize=8, color=ink, ha='center', va='bottom')
    slope_ax.set_ylim(0.5, 1.05)
    slope_ax.set_title("Balcan et al.'s check: slope of model day on observed day", fontsize=10)
    slope_ax.set_ylabel('slope')

    for c, colour in south.items():
        i = countries.index(c)
        days = [float(rows[i][f'median_{n}']) for n in names]
        seen = (datetime.date.fromisoformat(real[c]['who_first_report']) - START).days
        days_ax.axhline(seen, color=colour, linewidth=1, linestyle=':')
        days_ax.plot(x, days, 'o-', color=colour, linewidth=2, markersize=7)
        days_ax.text(x[-1] + 0.15, days[-1], f'{c} model', fontsize=8, color=ink, va='center')
        reported = [k for k in south if (datetime.date.fromisoformat(real[k]['who_first_report']) - START).days == seen]
        if c == reported[0]:  # Argentina and Australia share a date: one label
            days_ax.text(x[-1] + 0.15, seen + 0.8, ' and '.join(reported) + ' reported', fontsize=8, color=ink)
    days_ax.set_xlim(-0.3, len(x) + 0.6)
    days_ax.set_title('Southern hemisphere: median arrival day (dotted: reported)', fontsize=10)
    days_ax.set_ylabel('days after 18 February 2009')

    for ax in (rho_ax, slope_ax, days_ax):
        ax.set_xticks(x, labels)
        ax.set_xlabel('alpha_min (seasonal low; none = no seasonality)')
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(color='#e6e6e6', linewidth=0.6)
        ax.set_axisbelow(True)

    Path('figures').mkdir(exist_ok=True)
    fig.savefig('figures/seasonality.png', dpi=150)
    print('saved figures/seasonality.png')


if __name__ == '__main__':
    import sys
    plot() if sys.argv[1:] == ['plot'] else main()
