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

