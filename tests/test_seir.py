import math

import numpy as np
import pytest
from scipy.optimize import brentq

from contagio.seir import seir

N, R0, LATENT, INFECTIOUS = 1_000_000, 1.75, 1.1, 2.5


def test_population_is_conserved():
    out = seir(N, 1, 100)
    assert np.allclose(out.sum(axis=1), N)


def test_final_size_matches_theory():
    z = brentq(lambda z: z - 1 + math.exp(-R0 * z), 1e-6, 1)  # z = 1 - exp(-R0 z), about 0.713
    out = seir(N, 1, 365)
    assert out[-1, 3] / N == pytest.approx(z, rel=0.01)


def test_early_growth_rate_matches_theory():
    sigma, gamma = 1 / LATENT, 1 / INFECTIOUS
    r = brentq(lambda r: (1 + r / sigma) * (1 + r / gamma) - R0, 0, 5)  # about 0.183 per day
    out = seir(N, 1, 40, dt=0.01)  # Euler grows slightly slow; a small step keeps it within 1%
    days = np.arange(20, 41)  # past the start-up transient, while S is still about N
    fitted = np.polyfit(days, np.log(out[days, 2]), 1)[0]
    assert fitted == pytest.approx(r, rel=0.01)



def test_grid_cells_only_move_forward_and_fizzle_below_threshold():
    from contagio.seir import seir_grid
    history = seir_grid(30, 60, R0=4, jump_chance=0.1, seed=1)
    assert (np.diff(history, axis=0) >= 0).all()  # S -> E -> I -> R, never backwards
    assert (history[-1] == 3).mean() > 0.5
    # T = 0.30 per link with no jumps: below the 0.5 percolation threshold, so it stays small
    assert (seir_grid(30, 60, jump_chance=0, seed=1)[-1] > 0).mean() < 0.1


def test_every_town_gets_the_single_patch_final_size():
    from contagio.seir import seir_towns
    populations = np.full((5, 5), N)
    out = seir_towns(populations, 400, seeds=((0, 0),), airports=((4, 4),), seed=1)
    assert (out.sum(axis=1) == N).all()  # whole people are conserved in every town, every day
    final = out[-1, 3] / N
    assert np.allclose(final, seir(N, 1, 400)[-1, 3] / N, rtol=0.01)  # same final size as one patch


def test_growth_rate_matches_the_formula():
    from contagio.restrictions import growth_rate
    r = growth_rate(1.75)
    assert (1 + r * 1.1) * (1 + r * 2.5) == pytest.approx(1.75)
    assert r == pytest.approx(0.1828, abs=1e-3)  # as test_seir's growth rate check
