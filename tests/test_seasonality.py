import datetime

import numpy as np
import pytest

from contagio.metapop import stochastic_seir
from contagio.seasonality import seasonal_factors


def test_seasonal_factors_peak_in_each_hemisphere_and_skip_the_tropics():
    start = datetime.date(2009, 1, 15)  # day 0 is the northern peak
    f = seasonal_factors([50, -35, 10, np.nan], 365, alpha_min=0.6, start=start)
    assert f[0, 0] == pytest.approx(1.1) and f[181, 0] == pytest.approx(0.6, abs=0.001)  # north: Jan high, Jul low
    assert f[181, 1] == pytest.approx(1.1, abs=0.001) and f[0, 1] == pytest.approx(0.6, abs=0.001)  # south: opposite
    assert (f[:, 2] == 1).all() and (f[:, 3] == 1).all()  # tropics and unknown latitude


def test_seasonality_scales_transmission_per_country():
    populations = np.array([100_000, 100_000])
    off = np.tile([1.0, 0.0], (51, 1))  # no transmission in country 1
    history, _ = stochastic_seir(populations, 50, seeds=[0, 1], initial=50, R0=2.0, seed=0, seasonality=off)
    assert history[-1, 3, 0] > 50_000  # country 0 has a full epidemic
    assert history[-1, 3, 1] == 50  # country 1: only its starting cases ever recover
