"""Milestone 8: simulation-based inference. Neural posterior estimation (the `sbi` package) of R0, start date,
initial cases and detection delay from the first-case days of the 11 fitting countries.

python -m contagio.inference simulate 10000   # draws from the prior and simulates (all cores); data/sbi_sims.npz
python -m contagio.inference check             # trains on 90%, checks the true values are recovered on the rest
python -m contagio.inference posterior         # trains on everything, posterior for 2009; data/sbi_posterior.csv
"""
import csv
import os
import sys
import time

import numpy as np

from contagio.metapop import load_network, stochastic_seir
from contagio.score import observed

NAMES = ['R0', 'start_shift', 'log10_initial', 'delay']  # start_shift: days after 18 February
LOW = np.array([1.1, -21.0, 0.0, 0.0])
HIGH = np.array([2.2, 21.0, 2.0, 14.0])  # initial 1 to 100 cases; delay: mean days from arrival to the date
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


def simulate(theta, index, horizon=HORIZON, attempts=50):
    """First-case day of each fitting country for parameters theta = (R0, start_shift, log10_initial, delay).
    The run starts start_shift days after 18 February with round(10**log10_initial) cases in Mexico, and is
    repeated with new random numbers until it takes off (2009's did). Each reached country's date is its arrival
    plus an exponential delay with mean `delay` (detection and reporting), so a common delay is not just a shift,
    which the start date already is. Days count from 18 February; not reached by `horizon`: horizon + 1."""
    countries, populations, travel, targets = network()
    R0, shift, log_initial, delay = theta
    shift, initial = int(round(shift)), int(round(10 ** log_initial))
    days = horizon - shift
    for attempt in range(attempts):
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


def simulate_many(n, seed=0, workers=None, out=SIMS):
    """n draws from the uniform prior, simulated on all cores; saved to `out` as theta [n, 4] and x [n, 11]."""
    from multiprocessing import Pool

    theta = LOW + (HIGH - LOW) * np.random.default_rng(seed).random((n, len(NAMES)))
    start, x = time.time(), []
    with Pool(workers or os.cpu_count()) as pool:
        for k, xi in enumerate(pool.imap(_simulate_one, [(t, i) for i, t in enumerate(theta)], chunksize=8), 1):
            x.append(xi)
            if k % 100 == 0 or k == n:
                print(f'\r  {k}/{n} simulations, {time.time() - start:.0f}s', end='', flush=True)
    print()
    x = np.array(x)
    np.savez(out, theta=theta, x=x)
    print(f'saved {out}: {np.isnan(x).any(axis=1).sum()} of {n} never took off')
    return theta, x


def train(theta, x, seed=0):
    """Neural posterior estimate (normalising flow) on the simulations that took off."""
    import torch
    from sbi.inference import NPE
    from sbi.utils import BoxUniform

    torch.manual_seed(seed)
    keep = ~np.isnan(x).any(axis=1)
    prior = BoxUniform(torch.tensor(LOW, dtype=torch.float32), torch.tensor(HIGH, dtype=torch.float32))
    inference = NPE(prior=prior)
    inference.append_simulations(torch.tensor(theta[keep], dtype=torch.float32),
                                 torch.tensor(x[keep], dtype=torch.float32)).train()
    return inference.build_posterior()


def sample(posterior, x, n=2000):
    import torch
    return posterior.sample((n,), x=torch.tensor(x, dtype=torch.float32), show_progress_bars=False).numpy()


def coverage(true, samples, level=0.9):
    """Per parameter: share of test cases whose true value lies inside the central `level` posterior interval.
    true [cases, parameters], samples [cases, draws, parameters]. Calibrated: close to `level`."""
    tail = (1 - level) / 2 * 100
    low, high = np.percentile(samples, tail, axis=1), np.percentile(samples, 100 - tail, axis=1)
    return ((true >= low) & (true <= high)).mean(axis=0)


def check(tests=200, path=SIMS):
    """Validation first: train on all but `tests` simulations, then recover the known parameters of the rest."""
    data = np.load(path)
    theta, x = data['theta'], data['x']
    keep = np.flatnonzero(~np.isnan(x).any(axis=1))
    test, fit = keep[-tests:], keep[:-tests]
    posterior = train(theta[fit], x[fit])
    samples = np.array([sample(posterior, x[i], 500) for i in test])
    cover = coverage(theta[test], samples)
    width = (np.percentile(samples, 95, axis=1) - np.percentile(samples, 5, axis=1)).mean(axis=0)
    print(f'{len(fit)} training simulations, {len(test)} test cases with known parameters')
    for name, c, w, lo, hi in zip(NAMES, cover, width, LOW, HIGH):
        print(f'  {name:>13}: true value inside the 90% interval {c:.0%} of the time; '
              f'interval width {w:.2f} (prior {hi - lo:.1f})')


def posterior_2009(path=SIMS, out='data/sbi_posterior.csv'):
    data = np.load(path)
    posterior = train(data['theta'], data['x'])
    samples = sample(posterior, observed_x(), 10000)
    for name, s in zip(NAMES, samples.T):
        print(f'  {name:>13}: median {np.median(s):.2f} (90%: {np.percentile(s, 5):.2f} to {np.percentile(s, 95):.2f})')
    corr = np.corrcoef(samples.T)
    print(f'  correlation R0 and start_shift {corr[0, 1]:+.2f}, R0 and log10_initial {corr[0, 2]:+.2f}')
    with open(out, 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(NAMES)
        writer.writerows(np.round(samples, 4))
    print(f'saved {out} (10,000 posterior draws)')


if __name__ == '__main__':
    mode = sys.argv[1] if sys.argv[1:] else ''
    if mode == 'simulate':
        simulate_many(int(sys.argv[2]) if sys.argv[2:] else 10000)
    elif mode == 'check':
        check()
    elif mode == 'posterior':
        posterior_2009()
    else:
        print(__doc__)
