import csv
from pathlib import Path

import numpy as np

from contagio import simulate_epidemic, simulate_spread


def count_cells(grid, recovered, days):
    # same format and day numbering as simulate_epidemic, where day 0 is after the first step
    results = []
    for day in range(days):
        ever = np.sum(grid <= day + 1)
        done = np.sum(recovered <= day + 1)
        results.append({'day': day, 'susceptible': grid.size - ever,
                        'infected': ever - done, 'recovered': done})
    return results


def save_csv(sir, spatial, path):
    keys = ['susceptible', 'infected', 'recovered']
    with open(path, 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['day'] + [f'sir_{k}' for k in keys] + [f'grid_{k}' for k in keys])
        for a, b in zip(sir, spatial):
            writer.writerow([a['day']] + [round(a[k], 2) for k in keys] + [b[k] for k in keys])


def print_summary(name, results):
    peak = max(results, key=lambda r: r['infected'])
    total = results[-1]['infected'] + results[-1]['recovered']
    print(f"{name:5} peak infected {peak['infected']:7.0f} on day {peak['day']:3}, ever infected {total:7.0f}")


def plot_comparison(sir, spatial):
    import matplotlib.pyplot as plt

    for key, color in [('susceptible', 'blue'), ('infected', 'red'), ('recovered', 'green')]:
        for results, style, model in [(sir, '-', 'SIR'), (spatial, '--', 'grid')]:
            plt.plot([r['day'] for r in results], [r[key] for r in results],
                     style, color=color, label=f'{key.title()} ({model})')

    plt.xlabel('Days')
    plt.ylabel('Population')
    plt.title('SIR equations vs grid model')
    plt.legend()
    # save before show, which leaves an empty figure once the window is closed
    Path('figures').mkdir(exist_ok=True)
    plt.savefig('figures/comparison.png', dpi=150)
    print('saved figures/comparison.png')
    plt.show()


def main():
    grid_size, outbreaks, days = 201, 5, 365

    # same population and starting cases, so the two models are comparable
    sir = simulate_epidemic(grid_size ** 2, outbreaks, days)
    # one random run: the grid numbers differ every time
    spatial = count_cells(*simulate_spread(grid_size, days, outbreaks), days)

    print_summary('SIR', sir)
    print_summary('grid', spatial)
    save_csv(sir, spatial, 'data/comparison.csv')  # run from the project folder
    print('saved data/comparison.csv')
    plot_comparison(sir, spatial)


if __name__ == '__main__':
    main()
