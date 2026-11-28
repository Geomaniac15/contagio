import csv

import numpy as np

from contagio.network import populations as country_populations


def load_network(path='data/network_passengers.csv', pop=None):
    """(countries, populations, travel) for the countries in the passenger network.
    countries: sorted ISO3 codes; populations: 1-D array in the same order;
    travel[i, j]: passengers per day from countries[i] to countries[j]."""
    rows = list(csv.DictReader(open(path)))
    countries = sorted({r[k] for r in rows for k in ('origin', 'destination')})
    index = {c: i for i, c in enumerate(countries)}
    pop = country_populations() if pop is None else pop
    travel = np.zeros((len(countries), len(countries)))
    for r in rows:
        travel[index[r['origin']], index[r['destination']]] = float(r['passengers_per_day'])
    return countries, np.array([pop[c] for c in countries], dtype=np.int64), travel


def stochastic_seir(populations, days, seeds, initial=1, R0=1.75, latent=1.1, infectious=2.5, dt=0.1, seed=None, travel=None):
    """Stochastic SEIR in each country, with infected people (E and I) flying between countries.
    populations: 1-D array, one entry per country. travel[i, j]: passengers per day from i to j (None for no travel).
    Returns (history, arrival): history[day, compartment (S, E, I, R), country] of people, and
    arrival[country], the first day it had anyone exposed or infectious (NaN if never)."""
    rng = np.random.default_rng(seed)
    S = np.array(populations, dtype=np.int64)
    E, I, R = np.zeros_like(S), np.zeros_like(S), np.zeros_like(S)
    for country in seeds:
        S[country] -= initial
        I[country] += initial
    beta = R0 / infectious
    # dt / period, not 1 - exp(-dt / period): a stage then lasts exactly period / dt steps on average
    p_onset, p_recover = dt / latent, dt / infectious
    # chance per step that one person in country i flies to country j
    p_travel = None if travel is None else travel / np.asarray(populations)[:, None] * dt

    arrival = np.full(len(S), np.nan)
    arrival[list(seeds)] = 0

    steps_per_day = round(1 / dt)
    history = [np.stack([S, E, I, R])]
    for step in range(1, days * steps_per_day + 1):
        new_exposed = rng.binomial(S, -np.expm1(-beta * I / populations * dt))
        new_infectious = rng.binomial(E, p_onset)
        new_recovered = rng.binomial(I, p_recover)
        S, E, I, R = S - new_exposed, E + new_exposed - new_infectious, I + new_infectious - new_recovered, R + new_recovered

        if p_travel is not None:
            for X in (E, I):
                for i in np.flatnonzero(X):  # only countries with someone to move
                    p = p_travel[i]
                    moved = rng.multinomial(X[i], np.append(p, 1 - p.sum()))[:-1]
                    X[i] -= moved.sum()
                    X += moved
        arrival[np.isnan(arrival) & (E + I > 0)] = step / steps_per_day

        if step % steps_per_day == 0:
            history.append(np.stack([S, E, I, R]))
        if E.sum() + I.sum() == 0:  # died out: nothing more can happen
            if step % steps_per_day:
                history.append(np.stack([S, E, I, R]))  # keep the final state, even mid-day
            break
    return np.array(history), arrival
