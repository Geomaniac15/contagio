from pathlib import Path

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
    

def plot_heatmap(days=120, population=1_000_000):
    """Two heatmaps filling in day by day: S, E, I, R at R0 = 1.75, and the infectious share for a range of R0."""
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 5), height_ratios=[1, 2], constrained_layout=True)

    out = seir(population, 1, days) / population
    top_im = top.imshow(out.T, aspect='auto', cmap='Blues', vmin=0, vmax=1, interpolation='nearest')
    top.set_yticks(range(4), ['S', 'E', 'I', 'R'])
    top.set_title('Share of the population in each compartment, R0 = 1.75')
    fig.colorbar(top_im, ax=top, label='share')

    r0s = np.round(np.arange(1.2, 3.01, 0.1), 1)
    infectious = np.array([seir(population, 1, days, R0=r0)[:, 2] / population for r0 in r0s])
    bottom_im = bottom.imshow(infectious, aspect='auto', cmap='Reds', origin='lower', interpolation='nearest',
                              vmin=0, vmax=infectious.max(),
                              extent=[-0.5, days + 0.5, r0s[0] - 0.05, r0s[-1] + 0.05])
    bottom.axhline(1.75, color='black', linewidth=1, linestyle=':')
    bottom.set_ylabel('R0')
    bottom.set_xlabel('day')
    bottom.set_title('Share infectious (I / N) by R0; dotted line is 1.75')
    fig.colorbar(bottom_im, ax=bottom, label='I / N')
    lines = [ax.axvline(0, color='black', linewidth=1) for ax in (top, bottom)]

    def draw(day):
        # days not reached yet are blank (NaN)
        top_im.set_data(np.where(np.arange(days + 1) <= day, out.T, np.nan))
        bottom_im.set_data(np.where(np.arange(days + 1) <= day, infectious, np.nan))
        for line in lines:
            line.set_xdata([day, day])
        return top_im, bottom_im, *lines

    animation = FuncAnimation(fig, draw, frames=days + 1, interval=50, blit=True)
    Path('figures').mkdir(exist_ok=True)
    animation.save('figures/seir_heatmap.gif', writer='pillow', fps=20)
    print('saved figures/seir_heatmap.gif')
    plt.show()


S, E, I, R = 0, 1, 2, 3


def seir_grid(size, days, R0=1.75, latent=1.1, infectious=2.5, outbreaks=5, jump_chance=0.3, dt=0.1, seed=None):
    """Stochastic SEIR on a size x size grid, one person per cell, like simulate_spread in __init__.
    Each infectious cell passes infection along each of its 4 links at rate beta (1 - jump_chance) / 4
    and to a random cell anywhere at rate beta * jump_chance. Returns the state of every cell, once per day.
    jump_chance defaults high because at R0 = 1.75 each link transmits with T = 0.30, below the
    grid's percolation threshold of 0.5, so with few jumps the outbreak dies out (see docs/model.md)."""
    rng = np.random.default_rng(seed)
    state = np.full((size, size), S, dtype=np.int8)
    state.flat[rng.choice(size * size, outbreaks, replace=False)] = I

    beta = R0 / infectious
    p_link = -np.expm1(-beta * (1 - jump_chance) / 4 * dt)
    p_jump = -np.expm1(-beta * jump_chance * dt)
    p_onset = -np.expm1(-dt / latent)
    p_recover = -np.expm1(-dt / infectious)

    # (source, target) slices for passing infection down, up, right and left
    all_, head, tail = slice(None), slice(None, -1), slice(1, None)
    links = [((head, all_), (tail, all_)), ((tail, all_), (head, all_)),
             ((all_, head), (all_, tail)), ((all_, tail), (all_, head))]

    steps_per_day = round(1 / dt)
    history = [state.copy()]
    for step in range(1, days * steps_per_day + 1):
        infected = state == I
        exposed = np.zeros_like(infected)
        for source, target in links:
            exposed[target] |= infected[source] & (rng.random(infected[source].shape) < p_link)
        exposed.flat[rng.integers(size * size, size=rng.binomial(infected.sum(), p_jump))] = True

        # every rule reads the old state, so all cells update at the same moment
        u = rng.random(state.shape)
        new = state.copy()
        new[(state == E) & (u < p_onset)] = I
        new[infected & (u < p_recover)] = R
        new[exposed & (state == S)] = E
        state = new
        if step % steps_per_day == 0:
            history.append(state.copy())
    return np.array(history)


def animate_grid(size=201, days=150, **kwargs):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    history = seir_grid(size, days, **kwargs)
    colours = ['#f2f2f2', '#e8a33d', '#c4342d', '#2f6fb0']  # S, E, I, R
    names = ['susceptible', 'exposed', 'infectious', 'recovered']

    fig, ax = plt.subplots(figsize=(6, 6.4), constrained_layout=True)
    image = ax.imshow(history[0], cmap=ListedColormap(colours), vmin=0, vmax=3, interpolation='nearest')
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(handles=[Patch(color=c, label=n) for c, n in zip(colours, names)],
              loc='upper center', bbox_to_anchor=(0.5, -0.01), ncol=4, frameon=False, fontsize=8)

    def draw(day):
        image.set_data(history[day])
        shares = [(history[day] == s).mean() for s in (S, E, I, R)]
        ax.set_title(f'Day {day}: ' + '  '.join(f'{n[0].upper()} {p:.0%}' for n, p in zip(names, shares)))
        return image,

    animation = FuncAnimation(fig, draw, frames=days + 1, interval=50)
    Path('figures').mkdir(exist_ok=True)
    animation.save('figures/seir_grid.gif', writer='pillow', fps=20, dpi=80)
    print('saved figures/seir_grid.gif')
    plt.show()


def neighbour_mean(x):
    """Mean of each cell's up, down, left and right neighbours (edge cells have fewer)."""
    total, count = np.zeros_like(x), np.zeros_like(x)
    for target, source in [((slice(1, None),), (slice(None, -1),)), ((slice(None, -1),), (slice(1, None),)),
                           ((slice(None), slice(1, None)), (slice(None), slice(None, -1))),
                           ((slice(None), slice(None, -1)), (slice(None), slice(1, None)))]:
        total[target] += x[source]
        count[target] += 1
    return total / count


def seir_towns(populations, days, seeds=((18, 5),), initial=10, R0=1.75, latent=1.1, infectious=2.5,
               mixing=0.05, airports=(), flying=0.005, dt=0.1, seed=None):
    """A grid of towns, each running the seir() equations with whole people and random chance.
    populations: 2D array of people per town. A share `mixing` of everyone's contacts are with people
    from the 4 neighbouring towns; in the `airports` towns a further share `flying` are with people
    from all the airport towns pooled, so infection can jump across the map.
    Returns an array [day, compartment (S, E, I, R), row, column] of people."""
    rng = np.random.default_rng(seed)
    S = np.array(populations, dtype=np.int64)
    E, I, R = np.zeros_like(S), np.zeros_like(S), np.zeros_like(S)
    for town in seeds:
        S[town] -= initial
        I[town] += initial
    beta = R0 / infectious
    # dt / period, not 1 - exp(-dt / period): a stage then lasts exactly period / dt steps on average
    p_onset, p_recover = dt / latent, dt / infectious
    air = np.zeros(S.shape, dtype=bool)
    for town in airports:
        air[town] = True
    away = mixing + flying * air  # share of contacts made outside the home town

    steps_per_day = round(1 / dt)
    history = [np.stack([S, E, I, R])]
    for step in range(1, days * steps_per_day + 1):
        share = I / populations
        air_share = I[air].sum() / populations[air].sum() if air.any() else 0
        force = beta * ((1 - away) * share + mixing * neighbour_mean(share) + flying * air * air_share)
        new_exposed = rng.binomial(S, -np.expm1(-force * dt))
        new_infectious = rng.binomial(E, p_onset)
        new_recovered = rng.binomial(I, p_recover)
        S -= new_exposed
        E += new_exposed - new_infectious
        I += new_infectious - new_recovered
        R += new_recovered
        if step % steps_per_day == 0:
            history.append(np.stack([S, E, I, R]))
    return np.array(history)


def animate_towns(size=25, days=280, airports=12, mixing=0.01, flying=0.05, seed=3, **kwargs):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    from matplotlib.lines import Line2D

    rng = np.random.default_rng(seed)
    populations = np.maximum(rng.lognormal(np.log(10_000), 1, (size, size)).astype(int), 500)
    hubs = [divmod(i, size) for i in np.argsort(populations, axis=None)[-airports:]]
    seeds = (hubs[-1],)
    people = seir_towns(populations, days, seeds=seeds, airports=hubs, mixing=mixing, flying=flying, seed=seed, **kwargs)
    infectious, ever = people[:, 2] / populations, (people[:, 2] + people[:, 3]) / populations
    national = people[:, 2].sum(axis=(1, 2)) / populations.sum()

    fig, (now, total, curve) = plt.subplots(1, 3, figsize=(14, 5.4), width_ratios=[1, 1, 1.2], constrained_layout=True)
    fig.suptitle(f'{size} x {size} towns, each square is one town of {populations.min():,} to {populations.max():,} people.\n'
                 f'{mixing:.0%} of contacts are with neighbouring towns; in airport towns, {flying:.0%} are with other airport towns.')

    maps = []
    for ax, data, cmap, vmax, title in [(now, infectious, 'Reds', np.quantile(infectious.max(axis=0), 0.9), ''),
                                        (total, ever, 'Blues', 1, 'Share of each town ever infected')]:
        maps.append(ax.imshow(data[0], cmap=cmap, vmin=0, vmax=vmax, interpolation='nearest'))
        # white lines between squares so each town reads as its own patch
        ax.set_xticks(np.arange(-0.5, size), minor=True)
        ax.set_yticks(np.arange(-0.5, size), minor=True)
        ax.grid(which='minor', color='white', linewidth=0.6)
        ax.tick_params(which='both', length=0, labelbottom=False, labelleft=False)
        ax.scatter([c for r, c in hubs], [r for r, c in hubs], marker='^', s=60, color='black')
        ax.scatter([c for r, c in seeds], [r for r, c in seeds], s=140, facecolors='none', edgecolors='black', linewidths=1.5)
        ax.set_title(title)
        fig.colorbar(maps[-1], ax=ax, shrink=0.7, format=lambda x, _: f'{x:.0%}')
    total.legend(handles=[Line2D([], [], marker='^', color='black', linestyle='', label='airport town'),
                          Line2D([], [], marker='o', markerfacecolor='none', color='black', linestyle='', label='outbreak starts (largest city)')],
                 loc='upper center', bbox_to_anchor=(0.5, -0.01), ncol=2, frameon=False)

    curve.plot(national, color='#c4342d', linewidth=2)
    curve.set_xlim(0, days)
    curve.set_ylim(0, national.max() * 1.1)
    curve.set_xlabel('day')
    curve.yaxis.set_major_formatter(lambda x, _: f'{x:.1%}')
    curve.set_title('All towns together: share infectious')
    curve.spines[['top', 'right']].set_visible(False)
    marker, = curve.plot([], [], 'o', color='black')

    def draw(day):
        maps[0].set_data(infectious[day])
        maps[1].set_data(ever[day])
        marker.set_data([day], [national[day]])
        now.set_title(f'Day {day}: share infectious now')
        return *maps, marker

    animation = FuncAnimation(fig, draw, frames=days + 1, interval=40)
    Path('figures').mkdir(exist_ok=True)
    animation.save('figures/seir_towns.gif', writer='pillow', fps=25, dpi=70)
    print('saved figures/seir_towns.gif')
    plt.show()


if __name__ == '__main__':
    animate_towns()
