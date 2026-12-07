"""Milestone 8: simulation-based inference. Neural posterior estimation (the `sbi` package) of R0, start date,
initial cases and detection delay from the first-case days of the 11 fitting countries.

python -m contagio.inference simulate 10000   # draws from the prior and simulates (all cores); data/sbi_sims.npz
python -m contagio.inference simulate 300000 3/10  # only part 3 of 10 (for a cluster job each); data/sbi_sims_part3.npz
python -m contagio.inference merge 10          # joins parts 0 to 9 into data/sbi_sims.npz
python -m contagio.inference check [N]         # trains on all but 1,000, checks the true values are recovered on them
python -m contagio.inference posterior [N]     # trains on everything: posterior for 2009 and predictive check
                                               # N: networks in the ensemble (default 5; 1 = a single network)
python -m contagio.inference windows           # R0 for narrower start dates, from the saved posterior draws
python -m contagio.inference plot              # figures/sbi_corner.png and figures/sbi_predictive.png
"""
import csv
import datetime
import os
import sys
import time

import numpy as np

from contagio.metapop import load_network, stochastic_seir
from contagio.score import START, observed

NAMES = ['R0', 'start_shift', 'log10_initial', 'delay']  # start_shift: days after 18 February
LOW = np.array([1.1, -21.0, 0.0, 0.0])
# R0 up to 3: with 2.2 the R0-start ridge ran into the edge; now the start bound (day 42) ends it instead
# start up to 1 April (day 42): the first fitting country's date is day 38. Initial 1 to 100 cases; delay: mean days
# from arrival to the recorded date
HIGH = np.array([3.0, 42.0, 2.0, 14.0])
HORIZON = 90  # days after 18 February; a country not reached by then gets HORIZON + 1
SIMS = 'data/sbi_sims.npz'

_network = None  # (countries, populations, travel, target indices), loaded once per process


def network():
    global _network
    if _network is None:
        countries, populations, travel = load_network()
        targets = [countries.index(c) for c in sorted(observed(('fitting',), column='balcan_date'))]
        _network = countries, populations, travel, targets
    return _network


def observed_x():
    """The 2009 data in the simulator's format: days after 18 February, fitting countries in ISO3 order."""
    obs = observed(('fitting',), column='balcan_date')
    return np.array([obs[c] for c in sorted(obs)], dtype=float)


def whole_cases(value, rng):
    """value cases as a whole number, rounded up with probability equal to the fraction (2.3: 3 with chance 0.3),
    so the count is right on average and the simulated data change smoothly with log10_initial."""
    return int(value) + int(rng.random() < value - int(value))


def simulate(theta, index, horizon=HORIZON, attempts=50):
    """First-case day of each fitting country for parameters theta = (R0, start_shift, log10_initial, delay).
    The run starts start_shift days after 18 February (not rounded: the run starts on the day before and the
    fraction is added to every date) with 10**log10_initial cases in Mexico (see whole_cases), and is
    repeated with new random numbers until it takes off (2009's did). Each reached country's date is its arrival
    plus an exponential delay with mean `delay` (detection and reporting), so a common delay is not just a shift,
    which the start date already is. Days count from 18 February; not reached by `horizon`: horizon + 1."""
    countries, populations, travel, targets = network()
    R0, shift, log_initial, delay = theta
    days = horizon - int(np.floor(shift))
    for attempt in range(attempts):
        initial = whole_cases(10 ** log_initial, np.random.default_rng([index, attempt, 2]))
        history, arrival = stochastic_seir(populations, days, seeds=[countries.index('MEX')], initial=initial,
                                           R0=R0, travel=travel, seed=[index, attempt])
        if len(history) == days + 1:
            break
    else:
        return np.full(len(targets), np.nan)  # never took off: dropped before training
    day = arrival[targets] + shift
    delays = np.random.default_rng([index, attempt, 1]).exponential(delay, len(targets)) if delay > 0 else 0
    day = day + delays
    return np.where(np.isnan(arrival[targets]) | (day > horizon), horizon + 1, day)


def _simulate_one(args):
    return simulate(*args)


def simulate_many(n, seed=0, workers=None, out=SIMS, part=None):
    """n draws from the uniform prior, simulated on all cores; saved to `out` as theta [n, 4] and x [n, 11].
    part=(i, k): only the i-th of k equal slices, saved as ..._part{i}.npz. Every draw keeps its index and so its
    random numbers, so the merged parts are exactly what one run of n would give."""
    from multiprocessing import Pool

    theta = LOW + (HIGH - LOW) * np.random.default_rng(seed).random((n, len(NAMES)))
    indices = np.arange(n)
    if part:
        i, k = part
        indices = indices[i * n // k:(i + 1) * n // k]
        out = out.replace('.npz', f'_part{i}.npz')
    # the cores Slurm gave this job (Linux), not every core on the node
    workers = workers or (len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count())
    start, x = time.time(), []
    with Pool(workers) as pool:
        for k, xi in enumerate(pool.imap(_simulate_one, [(theta[i], i) for i in indices], chunksize=8), 1):
            x.append(xi)
            if k % 100 == 0 or k == len(indices):
                print(f'\r  {k}/{len(indices)} simulations, {time.time() - start:.0f}s', end='', flush=True)
    print()
    x = np.array(x)
    np.savez(out, theta=theta[indices], x=x, low=LOW, high=HIGH)
    print(f'saved {out}: {np.isnan(x).any(axis=1).sum()} of {len(indices)} never took off')
    return theta[indices], x


def merge(k, out=SIMS):
    """Join parts 0 to k - 1 written by simulate_many(part=...) into `out`, in order."""
    parts = [np.load(out.replace('.npz', f'_part{i}.npz')) for i in range(k)]
    assert all((p['low'] == parts[0]['low']).all() and (p['high'] == parts[0]['high']).all() for p in parts)
    theta, x = (np.concatenate([p[key] for p in parts]) for key in ('theta', 'x'))
    np.savez(out, theta=theta, x=x, low=parts[0]['low'], high=parts[0]['high'])
    print(f'saved {out}: {len(x)} simulations from {k} parts')


def train(theta, x, low=LOW, high=HIGH, seed=0, networks=1):
    """Neural posterior estimate (normalising flow) on the simulations that took off. low, high: the prior the
    simulations were drawn from (stored with them, so older simulations are not trained against a newer prior).
    networks > 1: that many networks from different random starts, combined as an equal mixture; a single network
    tends to be overconfident and the mixture less so. Returns (posterior, list of the single networks' posteriors)."""
    import torch
    from sbi.inference import NPE, EnsemblePosterior
    from sbi.utils import BoxUniform

    keep = ~np.isnan(x).any(axis=1)
    prior = BoxUniform(torch.tensor(low, dtype=torch.float32), torch.tensor(high, dtype=torch.float32))
    singles = []
    for k in range(networks):
        torch.manual_seed(seed + k)
        inference = NPE(prior=prior)
        # sbi's default batch of 200 up to 60,000 simulations, larger beyond so an epoch takes the same number of steps
        inference.append_simulations(torch.tensor(theta[keep], dtype=torch.float32),
                                     torch.tensor(x[keep], dtype=torch.float32)).train(
            training_batch_size=max(200, int(keep.sum()) // 300))
        singles.append(inference.build_posterior())
    return (singles[0] if networks == 1 else EnsemblePosterior(singles)), singles


def sample(posterior, x, n=2000):
    import torch
    return posterior.sample((n,), x=torch.tensor(x, dtype=torch.float32), show_progress_bars=False).numpy()


def coverage(true, samples, level=0.9):
    """Per parameter: share of test cases whose true value lies inside the central `level` posterior interval.
    true [cases, parameters], samples [cases, draws, parameters]. Calibrated: close to `level`."""
    tail = (1 - level) / 2 * 100
    low, high = np.percentile(samples, tail, axis=1), np.percentile(samples, 100 - tail, axis=1)
    return ((true >= low) & (true <= high)).mean(axis=0)


def check(tests=1000, path=SIMS, networks=5):
    """Validation first: train on all but `tests` simulations, then recover the known parameters of the rest.
    Reports the first network alone and the ensemble of `networks`, so the gain from the ensemble shows directly.
    With 1,000 tests a coverage figure is good to about +-1 point (one standard error; 200 gave about +-2)."""
    data = np.load(path)
    theta, x = data['theta'], data['x']
    keep = np.flatnonzero(~np.isnan(x).any(axis=1))
    test, fit = keep[-tests:], keep[:-tests]
    ensemble, singles = train(theta[fit], x[fit], *prior_of(data), networks=networks)
    print(f'{len(fit)} training simulations, {len(test)} test cases with known parameters')
    versions = [('single network', singles[0])] + ([(f'ensemble of {networks}', ensemble)] if networks > 1 else [])
    for label, posterior in versions:
        samples = np.array([sample(posterior, x[i], 500) for i in test])
        cover = coverage(theta[test], samples)
        width = (np.percentile(samples, 95, axis=1) - np.percentile(samples, 5, axis=1)).mean(axis=0)
        print(label)
        for name, c, w, lo, hi in zip(NAMES, cover, width, *prior_of(data)):
            print(f'  {name:>13}: true value inside the 90% interval {c:.0%} of the time; '
                  f'interval width {w:.2f} (prior {hi - lo:.1f})', flush=True)


def prior_of(data):
    """(low, high) stored with the simulations; the first run's 10,000 predate storing them (start up to +21)."""
    if 'low' in data:
        return data['low'], data['high']
    return LOW, np.array([2.2, 21.0, 2.0, 14.0])


def posterior_2009(path=SIMS, out='data/sbi_posterior.csv', predictive=200, workers=None,
                   predictive_out='data/sbi_predictive.npz', networks=5):
    """Posterior for 2009, then the posterior predictive check: simulate `predictive` posterior draws and see
    whether the real dates look like typical simulated ones (data/sbi_predictive.npz)."""
    from multiprocessing import Pool

    data = np.load(path)
    low, high = prior_of(data)
    posterior, _ = train(data['theta'], data['x'], low, high, networks=networks)
    samples = sample(posterior, observed_x(), 10000)
    for name, s, lo, hi in zip(NAMES, samples.T, low, high):
        edge = ' (presses on the prior edge)' if min(np.percentile(s, 1) - lo, hi - np.percentile(s, 99)) < 0.02 * (hi - lo) else ''
        print(f'  {name:>13}: median {np.median(s):.2f} (90%: {np.percentile(s, 5):.2f} to {np.percentile(s, 95):.2f}){edge}')
    corr = np.corrcoef(samples.T)
    print(f'  correlation R0 and start_shift {corr[0, 1]:+.2f}, R0 and log10_initial {corr[0, 2]:+.2f}')
    with open(out, 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(NAMES)
        writer.writerows(np.round(samples, 4))
    print(f'saved {out} (10,000 posterior draws)')
    windows(out)

    draws = samples[:predictive]
    with Pool(workers or os.cpu_count()) as pool:  # indices past the training simulations: fresh random numbers
        x = np.array(pool.map(_simulate_one, [(t, 10**7 + i) for i, t in enumerate(draws)]))
    np.savez(predictive_out, theta=draws, x=x)
    print('posterior predictive check: where each real date falls among simulations from the posterior')
    for c, real, xs in zip(sorted(observed(('fitting',), column='balcan_date')), observed_x(), x.T):
        quantile = np.mean(xs < real) + 0.5 * np.mean(xs == real)
        flag = '  <- outside 5-95%' if not 0.05 <= quantile <= 0.95 else ''
        print(f'  {c}: real day {real:.0f}, simulated median {np.median(xs):.0f} '
              f'(5-95%: {np.percentile(xs, 5):.0f} to {np.percentile(xs, 95):.0f}), quantile {quantile:.2f}{flag}')
    print(f'saved {predictive_out}')


def plot(path='data/sbi_posterior.csv', sims=SIMS, predictive='data/sbi_predictive.npz', out='figures/sbi'):
    """figures/sbi_corner.png (posterior: each parameter and each pair) and figures/sbi_predictive.png."""
    from pathlib import Path

    import matplotlib.pyplot as plt

    samples = np.loadtxt(path, delimiter=',', skiprows=1)
    low, high = prior_of(np.load(sims))
    ink, muted, accent = '#333333', '#9a9a9a', '#c4342d'
    labels = ['R0', 'start (days after 18 Feb)', 'log10 initial cases', 'detection delay (days)']
    n = len(NAMES)
    Path('figures').mkdir(exist_ok=True)

    fig, axes = plt.subplots(n, n, figsize=(10, 10), constrained_layout=True)
    fig.suptitle(f'Posterior for 2009 from 11 first-case dates ({len(samples):,} draws; axes span the prior)')
    corr = np.corrcoef(samples.T)
    for i in range(n):
        for j in range(n):
            ax = axes[i, j]
            if j > i:
                ax.axis('off')
                continue
            if i == j:
                ax.hist(samples[:, i], bins=40, range=(low[i], high[i]), color=accent, alpha=0.8)
                lo, mid, hi = np.percentile(samples[:, i], [5, 50, 95])
                ax.set_title(f'{mid:.2f} ({lo:.2f} to {hi:.2f})', fontsize=9)
                ax.set_yticks([])
                if NAMES[i] == 'R0':
                    ax.axvline(1.75, color=ink, linewidth=1, linestyle=':')
                    ax.text(1.77, ax.get_ylim()[1] * 0.9, 'Balcan\n1.75', fontsize=7, color=ink)
                    ax.axvspan(1.4, 1.6, color=muted, alpha=0.2)
                    ax.text(1.41, ax.get_ylim()[1] * 0.9, 'Fraser', fontsize=7, color=ink)
            else:
                ax.hist2d(samples[:, j], samples[:, i], bins=40, range=[(low[j], high[j]), (low[i], high[i])],
                          cmap='Reds')
                ax.text(0.03, 0.95, f'r {corr[i, j]:+.2f}', transform=ax.transAxes, fontsize=8, color=ink, va='top')
                ax.set_ylim(low[i], high[i])
            ax.set_xlim(low[j], high[j])
            if i == n - 1:
                ax.set_xlabel(labels[j])
            else:
                ax.set_xticklabels([])
            if j == 0 and i > 0:
                ax.set_ylabel(labels[i])
            elif j > 0:
                ax.set_yticklabels([])
    fig.savefig(f'{out}_corner.png', dpi=150)
    print(f'saved {out}_corner.png')

    pred = np.load(predictive)['x']
    countries = sorted(observed(('fitting',), column='balcan_date'))
    real = observed_x()
    order = np.argsort(real)[::-1]
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    for y, k in enumerate(order):
        lo, mid, hi = np.percentile(pred[:, k], [5, 50, 95])
        ax.plot([lo, hi], [y, y], color=accent, linewidth=3, alpha=0.35, solid_capstyle='round')
        ax.plot(mid, y, 'o', color=accent, markersize=7)
        ax.plot(real[k], y, 'D', color=ink, markersize=6)
    ax.plot([], [], 'o', color=accent, label='simulated from the posterior: median, 5-95%')
    ax.plot([], [], 'D', color=ink, label='recorded date (Balcan et al.)')
    ax.set_yticks(range(len(order)), [countries[k] for k in order])
    ticks = [28, 42, 56, 70, 84]
    ax.set_xlim(24, HORIZON + 2)
    ax.set_xticks(ticks, [(START + datetime.timedelta(days=t)).strftime('%d %b') for t in ticks])
    ax.set_xlabel(f'first case (day {HORIZON + 1} = not reached by day {HORIZON})')
    ax.set_title('Posterior predictive check: do the real dates look like simulated ones?', fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=2)
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='x', color='#e6e6e6', linewidth=0.6)
    ax.set_axisbelow(True)
    fig.savefig(f'{out}_predictive.png', dpi=150)
    print(f'saved {out}_predictive.png')


WINDOWS = [(-21, 42), (-7, 7), (-3, 3), (7, 21), (21, 42)]


def windows(path='data/sbi_posterior.csv', windows=WINDOWS):
    """R0 if the start date is known to lie in a narrower window. The prior is uniform, so a narrower uniform
    prior on the start just cuts the posterior down: keep the draws inside the window, no new simulation.
    The 11 dates fix a ridge of R0 against start date, so this is how R0 depends on what is known of the start."""
    samples = np.loadtxt(path, delimiter=',', skiprows=1)
    print('R0 given the start date (days after 18 February):')
    rows = []
    for lo, hi in windows:
        keep = samples[(samples[:, 1] >= lo) & (samples[:, 1] <= hi)]
        r0 = keep[:, 0]
        rows.append([lo, hi, len(keep), np.median(r0), np.percentile(r0, 5), np.percentile(r0, 95),
                     10 ** np.median(keep[:, 2]), np.median(keep[:, 3])])
        print(f'  start {lo:+d} to {hi:+d}: {len(keep) / len(samples):5.1%} of draws, R0 {np.median(r0):.2f} '
              f'({np.percentile(r0, 5):.2f} to {np.percentile(r0, 95):.2f}), about {rows[-1][6]:.0f} initial cases, '
              f'delay {rows[-1][7]:.1f} days')
    return rows


if __name__ == '__main__':
    mode = sys.argv[1] if sys.argv[1:] else ''
    if mode == 'simulate':
        part = tuple(map(int, sys.argv[3].split('/'))) if sys.argv[3:] else None
        simulate_many(int(sys.argv[2]) if sys.argv[2:] else 10000, part=part)
    elif mode == 'merge':
        merge(int(sys.argv[2]))
    elif mode == 'check':
        check(networks=int(sys.argv[2]) if sys.argv[2:] else 5)
    elif mode == 'posterior':
        posterior_2009(networks=int(sys.argv[2]) if sys.argv[2:] else 5)
    elif mode == 'windows':
        windows()
    elif mode == 'plot':
        plot()
    else:
        print(__doc__)
