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


def _travel_steps(p):
    """(chance per step of leaving each patch, every row's cumulative probabilities laid end to end, row i offset
    by 2 i so the whole thing is sorted: row sums are far below 1, so one searchsorted serves every origin)."""
    leave = p.sum(axis=1)
    assert leave.max() < 1, 'more than everyone leaves in one step: lower dt'
    return leave, (np.cumsum(p, axis=1) + 2.0 * np.arange(len(p))[:, None]).ravel()


def stochastic_seir(populations, days, seeds, initial=1, R0=1.75, latent=1.1, infectious=2.5, dt=0.1, seed=None, travel=None,
                    source=None, asymptomatic=0.0, asymptomatic_infectiousness=0.5, symptomatic_travel=1.0,
                    interventions=(), travel_cuts=(), seasonality=None, fast_travel=False):
    """Stochastic SEIR in each country, with infected people (E and I) flying between countries.
    populations: 1-D array, one entry per country. travel[i, j]: passengers per day from i to j (None for no travel).
    Returns (history, arrival): history[day, compartment (S, E, I, R), country] of people, and
    arrival[country], the first day it had anyone exposed or infectious (NaN if never).
    source: optional integer array of -1s, one per country; filled in with the country each one's
    first infected traveller came from (seed countries and countries never reached stay -1).

    Balcan et al.'s extras, all off by default:
    asymptomatic: share of infections with no symptoms, infecting at `asymptomatic_infectiousness` times
        the rate of symptomatic ones. R0 stays the average over both, so beta is raised to match.
    symptomatic_travel: how often symptomatic people fly, relative to everyone else (Balcan et al.: 0.5).
    interventions: (country index, first day, last day, R) entries; R applies in that country on those days.
    travel_cuts: (country index, first day, last day, cut) entries; flights to and from that country carry a
        share `cut` fewer passengers on those days (Bajardi et al. 2011: about 0.4 for Mexico from late April).
    seasonality: optional array [day, country] multiplying transmission on each day (see seasonal_factors).
    fast_travel: draw how many leave each patch, then each traveller's destination, all patches at once. The same
        distribution as one multinomial per patch but different random numbers; for thousands of patches (airports).
    I in history is symptomatic plus asymptomatic; the starting cases are symptomatic."""
    rng = np.random.default_rng(seed)
    S = np.array(populations, dtype=np.int64)
    E, I, A, R = (np.zeros_like(S) for _ in range(4))  # I: symptomatic infectious, A: asymptomatic
    for country in seeds:
        S[country] -= initial
        I[country] += initial
    # R0 = beta * infectious period * average infectiousness, averaged over symptomatic and asymptomatic
    mean_infectiousness = 1 - asymptomatic + asymptomatic * asymptomatic_infectiousness
    beta = R0 / infectious / mean_infectiousness
    # dt / period, not 1 - exp(-dt / period): a stage then lasts exactly period / dt steps on average
    p_onset, p_recover = dt / latent, dt / infectious
    # chance per step that one person in country i flies to country j
    p_travel = None if travel is None else travel / np.asarray(populations)[:, None] * dt
    if fast_travel and p_travel is not None:
        steps = _travel_steps(p_travel)

    arrival = np.full(len(S), np.nan)
    arrival[list(seeds)] = 0

    steps_per_day = round(1 / dt)
    history = [np.stack([S, E, I + A, R])]
    for step in range(1, days * steps_per_day + 1):
        day = step / steps_per_day
        scale = np.ones(len(S))
        for country, first, last, r in interventions:
            if first <= day < last + 1:
                scale[country] = r / R0
        if seasonality is not None:
            scale = scale * seasonality[min(int(day), len(seasonality) - 1)]
        infecting = I + asymptomatic_infectiousness * A if asymptomatic else I
        new_exposed = rng.binomial(S, -np.expm1(-beta * scale * infecting / populations * dt))
        onset = rng.binomial(E, p_onset)
        new_recovered = rng.binomial(I, p_recover)
        if asymptomatic:  # only when on, so runs with it off use exactly the same random numbers as before
            onset_asymptomatic = rng.binomial(onset, asymptomatic)
            recovered_asymptomatic = rng.binomial(A, p_recover)
            A = A + onset_asymptomatic - recovered_asymptomatic
        else:
            onset_asymptomatic = recovered_asymptomatic = 0
        S, E, I, R = (S - new_exposed, E + new_exposed - onset, I + onset - onset_asymptomatic - new_recovered,
                      R + new_recovered + recovered_asymptomatic)

        if p_travel is not None:
            p_now = p_travel
            for country, first, last, cut in travel_cuts:
                if first <= day < last + 1:
                    if p_now is p_travel:
                        p_now = p_travel.copy()
                    p_now[country] *= 1 - cut
                    p_now[:, country] *= 1 - cut
            groups = [(E, 1.0), (I, symptomatic_travel)] + ([(A, 1.0)] if asymptomatic else [])
            if fast_travel:
                leave, flat = steps if p_now is p_travel else _travel_steps(p_now)
                for X, rate in groups:
                    origin = np.repeat(np.arange(len(X)), rng.binomial(X, np.minimum(leave * rate, 1)))
                    if len(origin):
                        # destination: where a uniform draw lands in the origin's row of cumulative probabilities
                        u = origin * 2.0 + rng.random(len(origin)) * leave[origin]
                        dest = np.searchsorted(flat, u, side='right') - origin * len(X)
                        if source is not None:
                            newly = np.isnan(arrival[dest]) & (source[dest] < 0)
                            source[dest[newly]] = origin[newly]
                        X -= np.bincount(origin, minlength=len(X))
                        X += np.bincount(dest, minlength=len(X))
            for X, rate in ([] if fast_travel else groups):
                for i in np.flatnonzero(X):  # only countries with someone to move
                    p = p_now[i] * rate
                    moved = rng.multinomial(X[i], np.append(p, 1 - p.sum()))[:-1]
                    if source is not None:
                        newly = (moved > 0) & np.isnan(arrival) & (source < 0)
                        source[newly] = i
                    X[i] -= moved.sum()
                    X += moved
        arrival[np.isnan(arrival) & (E + I + A > 0)] = day

        if step % steps_per_day == 0:
            history.append(np.stack([S, E, I + A, R]))
        if E.sum() + I.sum() + A.sum() == 0:  # died out: nothing more can happen
            if step % steps_per_day:
                history.append(np.stack([S, E, I + A, R]))  # keep the final state, even mid-day
            break
    return np.array(history), arrival


def world_map(days=150, initial=10, seed=1, start='2009-02-18', path='figures/world.html'):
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


def flight_map(days=120, initial=5, R0=1.5, seed=0, start='2009-02-18', routes=400, path='figures/flights.html'):
    """Animated map of how one run spreads by air. Faint grey lines: the busiest routes in the passenger
    network. Red arcs: the flight that carried each country's first infected traveller, drawn on the day
    it landed (bright for the last 3 days). Dots: countries reached, sized by how many are infectious.
    Defaults are the milestone 6 fit (R0 1.5, 5 cases). Writes an HTML page; open it in a browser."""
    import datetime
    from pathlib import Path

    import plotly.graph_objects as go

    from contagio.score import gateways

    countries, populations, travel = load_network()
    mex = countries.index('MEX')
    while True:  # first run from `seed` on that does not die out
        source = np.full(len(countries), -1)
        history, arrival = stochastic_seir(populations, days, seeds=[mex], initial=initial, R0=R0,
                                           travel=travel, seed=seed, source=source)
        if len(history) == days + 1:
            break
        seed += 1
    gate = gateways()
    lat = np.array([gate[c][0] if c in gate else np.nan for c in countries])
    lon = np.array([gate[c][1] if c in gate else np.nan for c in countries])
    dates = [datetime.date.fromisoformat(start) + datetime.timedelta(d) for d in range(days + 1)]

    def lines(pairs):
        """One trace's worth of line coordinates, pairs separated by None."""
        la, lo = [], []
        for i, j in pairs:
            la += [lat[i], lat[j], None]
            lo += [lon[i], lon[j], None]
        return la, lo

    # background: the busiest routes, each pair once
    sym = np.triu(travel + travel.T)
    top = np.dstack(np.unravel_index(np.argsort(sym, axis=None)[::-1][:routes], sym.shape))[0]
    bg_lat, bg_lon = lines(top)

    def arcs(day, recent):
        reached = [j for j in range(len(countries)) if source[j] >= 0 and arrival[j] <= day
                   and (arrival[j] > day - 3) == recent]
        return lines([(source[j], j) for j in reached])

    def frame_data(day):
        old, new = arcs(day, False), arcs(day, True)
        here = [i for i in range(len(countries)) if arrival[i] <= day and np.isfinite(lat[i])]
        infectious = history[day, 2, here] + history[day, 1, here]
        text = [f'{countries[i]}: reached {dates[int(arrival[i])]:%d %b}'
                + (f' from {countries[source[i]]}' if source[i] >= 0 else ' (start)')
                + f'<br>exposed or infectious now: {history[day, 1, i] + history[day, 2, i]:,}' for i in here]
        return [
            go.Scattergeo(lat=old[0], lon=old[1], mode='lines', line=dict(color='rgba(196,52,45,0.45)', width=1),
                          hoverinfo='skip', name='first infected flight into a country'),
            go.Scattergeo(lat=new[0], lon=new[1], mode='lines', line=dict(color='#c4342d', width=2.5),
                          hoverinfo='skip', name='... in the last 3 days'),
            go.Scattergeo(lat=lat[here], lon=lon[here], mode='markers', text=text, hoverinfo='text',
                          marker=dict(size=4 + 3 * np.log10(1 + infectious), color='#c4342d',
                                      line=dict(color='white', width=0.5)), name='country reached'),
        ]

    fig = go.Figure([go.Scattergeo(lat=bg_lat, lon=bg_lon, mode='lines', hoverinfo='skip',
                                   line=dict(color='rgba(120,120,120,0.25)', width=0.6),
                                   name=f'{routes} busiest routes')] + frame_data(0))
    reached_by = lambda d: int(np.sum(arrival <= d))
    fig.frames = [go.Frame(name=str(d), traces=[1, 2, 3], data=frame_data(d),
                           layout=dict(title_text=title(d, dates, reached_by(d), len(countries))))
                  for d in range(days + 1)]
    fig.update_geos(projection_type='natural earth', showland=True, landcolor='#ececec', showcountries=True,
                    countrycolor='white', showocean=True, oceancolor='#f7f9fb', showframe=False,
                    lataxis_range=[-58, 85], fitbounds=False)
    fig.update_layout(
        title=dict(text=title(0, dates, reached_by(0), len(countries)), x=0.5), height=720,
        margin=dict(l=10, r=10, t=90, b=10), legend=dict(orientation='h', x=0.5, xanchor='center', y=-0.02),
        updatemenus=[dict(type='buttons', x=0, y=1.08, xanchor='left', buttons=[
            dict(label='Play', method='animate', args=[None, dict(frame=dict(duration=150), fromcurrent=True)]),
            dict(label='Pause', method='animate', args=[[None], dict(mode='immediate', frame=dict(duration=0))])])],
        sliders=[dict(active=0, y=0, currentvalue=dict(prefix='Day ', font=dict(color='#333', size=14)),
                      font=dict(color='rgba(0,0,0,0)'),  # 120 tick labels would overlap
                      steps=[dict(label=f'{d} ({dates[d]:%d %b})', method='animate',
                                  args=[[str(d)], dict(mode='immediate', frame=dict(duration=0))])
                             for d in range(days + 1)])])
    Path(path).parent.mkdir(exist_ok=True)
    fig.write_html(path, include_plotlyjs='cdn', auto_play=False)
    print(f'saved {path}: open it in a browser')
    return fig


def title(day, dates, reached, total):
    return (f'How H1N1 travels: {dates[day]:%d %B %Y}, {reached} of {total} countries reached'
            '<br><sup>One simulated run from 5 cases in Mexico on 18 February, R0 1.5 (milestone 6 fit). '
            'Red arcs: the flight that carried each country\'s first infected traveller. Hover a dot.</sup>')


if __name__ == '__main__':
    import sys
    flight_map() if sys.argv[1:] == ['flights'] else world_map()
