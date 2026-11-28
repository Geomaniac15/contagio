def stochastic_seir(populations, days, seeds, initial=1, R0=1.75, latent=1.1, infectious=2.5, dt=0.1, seed=None):
    """populations: 1-D array, one entry per country. Returns [day, compartment, country]."""
    if seed is not None:
        np.random.seed(seed)
    n = len(populations)
    compartments = np.zeros((int(days / dt), 4, n), dtype=int)
    compartments[0, 0] = populations - initial
    compartments[0, 1] = initial
    for day in range(1, int(days / dt)):
        S, E, I, R = compartments[day - 1]
        new_exposed = np.random.binomial(S, 1 - np.exp(-R0 * I / populations * dt / infectious))
        new_infectious = np.random.binomial(E, 1 - np.exp(-dt / latent))
        new_recovered = np.random.binomial(I, 1 - np.exp(-dt / infectious))
        compartments[day] = S - new_exposed, E + new_exposed - new_infectious, I + new_infectious - new_recovered, R + new_recovered
    return compartments