import numpy as np

def seir(population, initial_infectious, days, R0=1.75, latent=1.1, infectious=2.5, dt=0.1):
    S = population - initial_infectious
    E = 0
    I = initial_infectious
    R = 0
    delta = 1/latent
    gamma = 1/infectious
    beta = R0 * gamma
    steps_per_day = round(1/dt)
    history = [(S, E, I, R)]

    for step in range(1, days * steps_per_day + 1):
        dS = -beta * S * I / population
        dE = beta * S * I / population - delta * E
        dI = delta * E - gamma * I
        dR = gamma * I

        S += dS * dt
        E += dE * dt
        I += dI * dt
        R += dR * dt

        if step % steps_per_day == 0:
            history.append((S, E, I, R))

    return np.array(history)
    