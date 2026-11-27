import csv
import random
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import contagio

BETAS = [0.3, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7]
JUMPS = [0.0, 0.01]
SIZE, OUTBREAKS, DAYS = 201, 5, 600
LARGE = 0.1  # a "large" outbreak reaches this share of the population


def run_once(setting):
    beta, jump_chance, seed = setting
    # set inside the function so every worker process gets the right value
    contagio.beta = beta
    random.seed(seed)
    grid, recovered = contagio.simulate_spread(SIZE, DAYS, OUTBREAKS, jump_chance)
    infected = ~np.isnan(grid)
    return int(infected.sum()), bool((infected & np.isnan(recovered)).any())


def summarise(results, population):
    ever = np.array([count for count, _ in results])
    return {'runs': len(ever), 'median': float(np.median(ever)), 'min': int(ever.min()),
            'max': int(ever.max()), 'chance_large': float(np.mean(ever >= LARGE * population)),
            'still_active': sum(active for _, active in results)}


def main():
    runs = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    rows = []
    with ProcessPoolExecutor() as pool:
        for jump_chance in JUMPS:
            for beta in BETAS:
                results = []
                for result in pool.map(run_once, [(beta, jump_chance, seed) for seed in range(runs)]):
                    results.append(result)
                    # \r rewrites the same line; the longer results line below then covers it
                    print(f'\rbeta {beta}, jumps {jump_chance}: run {len(results)}/{runs}', end='', flush=True)
                print('\r', end='')
                row = {'beta': beta, 'jump_chance': jump_chance, **summarise(results, SIZE * SIZE)}
                print(row, flush=True)
                rows.append(row)

    with open('data/sweep.csv', 'w', newline='') as file:  # run from the project folder
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print('saved data/sweep.csv')


if __name__ == '__main__':
    main()
