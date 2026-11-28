def seir(population, initial_infectious, days, R0=1.75, latent=1.1, infectious=2.5, dt=0.1):
    S = population - initial_infectious
    E = 0
    I = initial_infectious
    R = 0
    delta = 1/latent
    gamma = 1/infectious
    beta = R0 * gamma
    t = 0

    while t < days:
        t += dt
        dS = -beta * S * I / population
        dE = beta * S * I / population - delta * E
        dI = delta * E - gamma * I
        dR = gamma * I
        S += dS * dt
        E += dE * dt
        I += dI * dt
        R += dR * dt
    