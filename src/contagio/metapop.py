import csv

import numpy as np

from contagio.network import populations as country_populations


def load_network(path='data/network_passengers.csv', pop=None):
    """(countries, populations, travel) for the countries in the passenger network.
    countries: sorted ISO3 codes; populations: 1-D array in the same order;
    travel[i, j]: passengers per day from countries[i] to countries[j]."""
    rows = list(csv.DictReader(open(path)))
    countries = sorted({r[k] for r in rows for k in ('origin', 'destination')})
    index = {c: i for i, c in enumerate(countries)}
    pop = country_populations() if pop is None else pop
    travel = np.zeros((len(countries), len(countries)))
    for r in rows:
        travel[index[r['origin']], index[r['destination']]] = float(r['passengers_per_day'])
    return countries, np.array([pop[c] for c in countries], dtype=np.int64), travel


def stochastic_seir(populations, days, seeds, initial=1, R0=1.75, latent=1.1, infectious=2.5, dt=0.1, seed=None, travel=None):
    """Stochastic SEIR in each country, with infected people (E and I) flying between countries.
    populations: 1-D array, one entry per country. travel[i, j]: passengers per day from i to j (None for no travel).
    Returns (history, arrival): history[day, compartment (S, E, I, R), country] of people, and
    arrival[country], the first day it had anyone exposed or infectious (NaN if never)."""
    rng = np.random.default_rng(seed)
    S = np.array(populations, dtype=np.int64)
    E, I, R = np.zeros_like(S), np.zeros_like(S), np.zeros_like(S)
    for country in seeds:
        S[country] -= initial
        I[country] += initial
    beta = R0 / infectious
    # dt / period, not 1 - exp(-dt / period): a stage then lasts exactly period / dt steps on average
    p_onset, p_recover = dt / latent, dt / infectious
    # chance per step that one person in country i flies to country j
    p_travel = None if travel is None else travel / np.asarray(populations)[:, None] * dt

    arrival = np.full(len(S), np.nan)
    arrival[list(seeds)] = 0

    steps_per_day = round(1 / dt)
    history = [np.stack([S, E, I, R])]
    for step in range(1, days * steps_per_day + 1):
        new_exposed = rng.binomial(S, -np.expm1(-beta * I / populations * dt))
        new_infectious = rng.binomial(E, p_onset)
        new_recovered = rng.binomial(I, p_recover)
        S, E, I, R = S - new_exposed, E + new_exposed - new_infectious, I + new_infectious - new_recovered, R + new_recovered

        if p_travel is not None:
            for X in (E, I):
                for i in np.flatnonzero(X):  # only countries with someone to move
                    p = p_travel[i]
                    moved = rng.multinomial(X[i], np.append(p, 1 - p.sum()))[:-1]
                    X[i] -= moved.sum()
                    X += moved
        arrival[np.isnan(arrival) & (E + I > 0)] = step / steps_per_day

        if step % steps_per_day == 0:
            history.append(np.stack([S, E, I, R]))
        if E.sum() + I.sum() == 0:  # died out: nothing more can happen
            if step % steps_per_day:
                history.append(np.stack([S, E, I, R]))  # keep the final state, even mid-day
            break
    return np.array(history), arrival


def world_map(days=150, initial=10, seed=1, start='2009-02-18', path='figures/world.html'):
    """Animated world map of one run from Mexico: each country coloured by the share of its people
    infectious that day, with the infectious count over time for the first few countries reached.
    Writes an HTML page with a play button and a day slider; open it in a browser."""
    import datetime
    from pathlib import Path

    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    countries, populations, travel = load_network()
    history, arrival = stochastic_seir(populations, days, seeds=[countries.index('MEX')], initial=initial,
                                       travel=travel, seed=seed)
    days = len(history) - 1
    dates = [datetime.date.fromisoformat(start) + datetime.timedelta(d) for d in range(days + 1)]
    share = history[:, 2] / populations
    # log scale, since shares run from one person in millions up to a few percent
    log_share = np.where(share > 0, np.log10(np.maximum(share, 1e-12)), np.nan)
    ticks = {-7: '1 in 10M', -6: '1 in 1M', -5: '1 in 100k', -4: '1 in 10k', -3: '1 in 1,000', -2: '1 in 100'}

    def hover(day):
        return [f'{c}<br>infectious: {history[day, 2, i]:,}<br>'
                + (f'arrived day {arrival[i]:.0f} ({dates[min(int(arrival[i]), days)]:%d %b})' if arrival[i] <= day else 'not reached yet')
                for i, c in enumerate(countries)]

    def choropleth(day):
        return go.Choropleth(locations=countries, z=log_share[day], zmin=-7, zmax=-2, colorscale='Reds',
                             text=hover(day), hoverinfo='text', marker_line_color='white', marker_line_width=0.4,
                             colorbar=dict(title='share infectious', tickvals=list(ticks), ticktext=list(ticks.values()),
                                           len=0.6, y=0.7))

    fig = make_subplots(rows=2, cols=1, row_heights=[0.68, 0.32], vertical_spacing=0.06,
                        specs=[[{'type': 'geo'}], [{'type': 'xy'}]])
    fig.add_trace(choropleth(0), row=1, col=1)
    first = [i for i in np.argsort(arrival) if np.isfinite(arrival[i])][:6]
    for i in first:
        fig.add_trace(go.Scatter(x=dates, y=history[:, 2, i], name=countries[i], mode='lines'), row=2, col=1)
    fig.add_trace(go.Scatter(x=[dates[0], dates[0]], y=[1, history[:, 2].max()], mode='lines',
                             line=dict(color='black', width=1), showlegend=False, hoverinfo='skip'), row=2, col=1)
    marker = len(fig.data) - 1

    fig.frames = [go.Frame(name=str(d), traces=[0, marker],
                           data=[choropleth(d), go.Scatter(x=[dates[d], dates[d]], y=[1, history[:, 2].max()])])
                  for d in range(days + 1)]
    # fixed view, so the map does not re-centre on whichever countries are coloured each frame
    fig.update_geos(showland=True, landcolor='#e6e6e6', showcountries=False, showframe=False,
                    projection_type='natural earth', fitbounds=False, projection_rotation_lon=0,
                    lataxis_range=[-58, 85])
    fig.update_yaxes(type='log', title='people infectious', row=2, col=1)
    fig.update_layout(
        title=dict(text=f'H1N1 by air, one simulated run<br><sup>{initial} infectious people in Mexico on '
                        f'{dates[0]:%d %B %Y}, R0 = 1.75, travel from the passenger network. '
                        'Grey: no one infectious there that day. Hover a country for details.</sup>', x=0.5),
        height=900, margin=dict(l=20, r=20, t=80, b=20), legend=dict(title='First countries reached:', orientation='h', x=0, y=0.335),
        updatemenus=[dict(type='buttons', x=0, y=1.02, xanchor='left', buttons=[
            dict(label='Play', method='animate', args=[None, dict(frame=dict(duration=120), fromcurrent=True)]),
            dict(label='Pause', method='animate', args=[[None], dict(mode='immediate', frame=dict(duration=0))])])],
        # tick labels hidden (150 of them overlap); the current day shows above the slider
        sliders=[dict(active=0, y=-0.02, currentvalue=dict(prefix='Day ', font=dict(color='#333', size=14)), font=dict(color='rgba(0,0,0,0)'), steps=[
            dict(label=f'{d} ({dates[d]:%d %b})', method='animate', args=[[str(d)], dict(mode='immediate', frame=dict(duration=0))])
            for d in range(days + 1)])])

    Path(path).parent.mkdir(exist_ok=True)
    fig.write_html(path, include_plotlyjs='cdn', auto_play=False)
    print(f'saved {path}: open it in a browser')
    return fig


if __name__ == '__main__':
    world_map()
