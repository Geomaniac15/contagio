import random, string, os, sys, time, json, logging, requests, re
import numpy as np

beta = 0.3
gamma = 0.1

def simulate_epidemic(population_size, initial_infected, days):
    susceptible = population_size - initial_infected
    infected = initial_infected
    recovered = 0

    results = []

    for day in range(days):
        new_infected = beta * susceptible * infected / population_size
        new_recovered = gamma * infected

        susceptible -= new_infected
        infected += new_infected - new_recovered
        recovered += new_recovered

        results.append({
            'day': day,
            'susceptible': susceptible,
            'infected': infected,
            'recovered': recovered
        })

    return results

def plot_results(results, plot_type='line'):
    import matplotlib.pyplot as plt

    days = [result['day'] for result in results]
    susceptible = [result['susceptible'] for result in results]
    infected = [result['infected'] for result in results]
    recovered = [result['recovered'] for result in results]

    if plot_type == 'line':
        plt.plot(days, susceptible, label='Susceptible')
        plt.plot(days, infected, label='Infected')
        plt.plot(days, recovered, label='Recovered')
    elif plot_type == 'bar':
        plt.bar(days, susceptible, label='Susceptible')
        plt.bar(days, infected, label='Infected')
        plt.bar(days, recovered, label='Recovered')
    elif plot_type == 'spatial':
        plt.scatter(days, susceptible, label='Susceptible', color='blue')
        plt.scatter(days, infected, label='Infected', color='red')
        plt.scatter(days, recovered, label='Recovered', color='green')

    plt.xlabel('Days')
    plt.ylabel('Population')
    plt.title('Epidemic Simulation')
    plt.legend()
    plt.show()

def simulate_spread(size, days, outbreaks=1, jump_chance=0.01, dt=0.1):
    # each cell holds the time (in days) it was infected, or NaN if still healthy
    grid = np.full((size, size), np.nan)
    # sample picks distinct cells, so two outbreaks never start in the same place
    for cell in random.sample(range(size * size), outbreaks):
        grid[divmod(cell, size)] = 0
    # the time each cell recovered, or NaN if it has not
    recovered = np.full((size, size), np.nan)
    # seeded from random, so random.seed() makes a whole run repeatable
    rng = np.random.default_rng(random.getrandbits(64))

    # rates per day become probabilities per step; beta is shared between 4 links
    p_link = -np.expm1(-beta * (1 - jump_chance) / 4 * dt)
    p_jump = -np.expm1(-beta * jump_chance * dt)
    p_recover = -np.expm1(-gamma * dt)

    # (source, target) slices for passing infection down, up, right and left
    all_, head, tail = slice(None), slice(None, -1), slice(1, None)
    links = [((head, all_), (tail, all_)), ((tail, all_), (head, all_)),
             ((all_, head), (all_, tail)), ((all_, tail), (all_, head))]

    steps = round(days / dt)
    for step in range(1, steps + 1):
        # taken from the previous step, so every cell updates at the same moment
        infectious = ~np.isnan(grid) & np.isnan(recovered)
        if not infectious.any():
            break
        exposed = np.zeros((size, size), dtype=bool)
        for source, target in links:
            sources = infectious[source]
            exposed[target] |= sources & (rng.random(sources.shape) < p_link)
        # long-range contacts, like a traveller meeting one random person anywhere
        jumps = rng.binomial(infectious.sum(), p_jump)
        exposed.flat[rng.integers(size * size, size=jumps)] = True

        now = step * days / steps
        grid[exposed & np.isnan(grid)] = now
        recovered[infectious & (rng.random((size, size)) < p_recover)] = now

    return grid, recovered

def plot_heatmap(grid, recovered, days):
    import matplotlib.pyplot as plt

    image = plt.imshow(grid, cmap='plasma', vmin=0, vmax=days)
    plt.colorbar(image, label='Day infected')
    # drawn on top of the heatmap, transparent wherever the value is NaN
    grey = plt.imshow(np.full(grid.shape, np.nan), cmap='gray', vmin=0, vmax=2)

    for day in range(days + 1):
        # hide cells that are not infected yet on this day
        image.set_data(np.where(grid <= day, grid, np.nan))
        grey.set_data(np.where(recovered <= day, 1, np.nan))
        plt.title(f'Day {day} (grey = recovered)')
        plt.pause(0.05)

    plt.show()

def main():
    population_size = 1000
    initial_infected = 10
    days = 160

    plot_type = 'line'

    results = simulate_epidemic(population_size, initial_infected, days)
    # plot_results(results, plot_type)

    grid_size = 201  # population is grid_size * grid_size
    outbreaks = 5
    spread_days = 365
    plot_heatmap(*simulate_spread(grid_size, spread_days, outbreaks), spread_days)

if __name__ == '__main__':
    main()
