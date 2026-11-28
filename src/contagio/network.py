import csv, json, subprocess, collections, calendar
from pathlib import Path

FIXES = {'Macau': 'MO', 'Brunei': 'BN', 'Burma': 'MM', 'Cape Verde': 'CV', 'Congo (Brazzaville)': 'CG', 'Congo (Kinshasa)': 'CD',
'East Timor': 'TL', 'Faroe Islands': 'FO', 'Kyrgyzstan': 'KG', 'Micronesia': 'FM',
'Saint Helena': 'SH', 'Saint Kitts and Nevis': 'KN', 'Saint Lucia': 'LC', 'Saint Pierre and Miquelon': 'PM',
'Saint Vincent and the Grenadines': 'VC', 'Svalbard': 'SJ', 'Swaziland': 'SZ', 'Virgin Islands': 'VI',
'Wallis and Futuna': 'WF', 'West Bank': 'PS'}  # the 20 not in the OpenFlights list

WB_CACHE = Path('data/raw/worldbank/countries.json')
POP_CACHE = Path('data/raw/worldbank/population_2009.json')

country_api = 'https://api.worldbank.org/v2/country?format=json&per_page=400'
population_api = 'https://api.worldbank.org/v2/country/all/indicator/SP.POP.TOTL?date=2009&format=json&per_page=400'

def country_iso2():
    names = {r[0]: r[1] for r in csv.reader(open('data/raw/openflights/countries.dat', encoding='utf-8'))}
    return {**names, **FIXES}

# airports used by routes but missing from airports.dat; the rest (about 140, under 1% of routes) are dropped
MISSING_AIRPORTS = {'INC': 'CHN', 'NTG': 'CHN', 'MRA': 'LBY', 'MLH': 'FRA', 'FSZ': 'JPN'}


def airport_country(iso2_to_iso3):
    iso2 = country_iso2()
    airports = {r[4]: iso2_to_iso3.get(iso2.get(r[3]))  # IATA code -> ISO3
                for r in csv.reader(open('data/raw/openflights/airports.dat', encoding='utf-8'))
                if r[4] != '\\N'}
    return {**airports, **MISSING_AIRPORTS}

def iso2_to_iso3():
    if not WB_CACHE.exists():
        WB_CACHE.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(['curl', '-sSfL', '-o', str(WB_CACHE), country_api], check=True)
    _, countries = json.loads(WB_CACHE.read_text())
    codes = {c['iso2Code']: c['id'] for c in countries}
    # not in World Bank data: Netherlands Antilles (dissolved 2010), Taiwan, Jersey, Guernsey,
    # Guadeloupe, Martinique, Reunion, Mayotte (French overseas), Cook Islands
    return {**codes, 'AN': 'ANT', 'TW': 'TWN', 'JE': 'JEY', 'GG': 'GGY',
            'GP': 'GLP', 'MQ': 'MTQ', 'RE': 'REU', 'YT': 'MYT', 'CK': 'COK'}

def country_network(airports, routes, weight=lambda route: 1):
    """{(origin ISO3, destination ISO3): summed weight of operating airlines' routes}.
    A route listed only as codeshares counts once, using its first codeshare row."""
    operating = collections.defaultdict(list)  # (src airport, dst airport) -> rows
    codeshare = {}
    for r in routes:
        src, dst = airports.get(r[2]), airports.get(r[4])
        if src is None or dst is None or src == dst:
            continue
        if r[6] == 'Y':
            codeshare.setdefault((r[2], r[4]), r)
        else:
            operating[r[2], r[4]].append(r)

    network = collections.Counter()
    for pair in operating.keys() | codeshare.keys():
        rows = operating.get(pair) or [codeshare[pair]]
        network[airports[pair[0]], airports[pair[1]]] += sum(weight(r) for r in rows)
    return network


def seats_per_route(table='data/aircraft_seats.csv', default=150):
    """Weight for country_network: mean seats of the aircraft types listed on a route.
    shortcut: assumes one flight per airline per day, since OpenFlights has no frequencies."""
    seats = {r['iata']: int(r['seats']) for r in csv.DictReader(open(table))}

    def weight(route):
        # types not in the table (under 5% of mentions) get a typical narrow-body
        types = [seats.get(t, default) for t in route[8].split()] or [default]
        return sum(types) / len(types)
    return weight


def check_against_khan(network, unit):
    """Rank correlation between our weights from Mexico and Khan et al.'s 2008 passengers from Mexico."""
    from scipy.stats import rankdata, spearmanr

    khan = {r['iso3']: int(r['passengers']) for r in csv.DictReader(open('data/khan_destinations.csv'))}
    ours = {d: w for (o, d), w in network.items() if o == 'MEX'}
    countries = sorted(khan, key=khan.get, reverse=True)
    rho, p = spearmanr([khan[c] for c in countries], [ours.get(c, 0) for c in countries])

    # 'average' ranks, as spearmanr uses, so tied countries share a rank
    our_rank = dict(zip(countries, rankdata([-ours.get(c, 0) for c in countries])))
    print(f'{"country":8}{"Khan rank":>10}{"passengers":>12}{"our rank":>10}{unit:>10}')
    for i, c in enumerate(countries, 1):
        print(f'{c:8}{i:>10}{khan[c]:>12,}{our_rank[c]:>10g}{ours.get(c, 0):>10,.0f}')
    print(f'Spearman rho = {rho:.2f} (p = {p:.3f}) on {len(countries)} countries')
    return rho

def passenger_network(seats, months=((2009, 2), (2009, 3), (2009, 4)), load=0.68):
    """Passengers/day per country pair: official counts where available, else seats * load."""
    days = sum(calendar.monthrange(y, m)[1] for y, m in months)
    totals = collections.defaultdict(collections.Counter)
    for r in csv.DictReader(open('data/passengers_monthly.csv')):
        if (int(r['year']), int(r['month'])) in months:
            totals[r['source']][r['origin'], r['destination']] += int(r['passengers'])
    network = {pair: (s * load, 'seats') for pair, s in seats.items()}
    for source in ('Eurostat', 'BTS T-100', 'ANAC Brazil'):  # later sources overwrite earlier ones
        network.update({pair: (p / days, source) for pair, p in totals[source].items()})
    for r in csv.DictReader(open('data/passengers_manual.csv')):
        network[r['origin'], r['destination']] = (int(r['passengers']) / 365, r['source'])
    return symmetric(network)


def symmetric(network):
    """Average each pair's two directions, as Balcan et al. assume. Also repairs one-sided gaps
    such as ANAC's March 2009 Mexico->Brazil (976 against 5,530 the other way)."""
    out = {}
    for (o, d), (p, source) in network.items():
        if (d, o) in network:
            back, back_source = network[d, o]
            p, source = (p + back) / 2, source if source == back_source else f'{source}+{back_source}'
        out[o, d] = (p, source)
    return out

def populations():
    if not POP_CACHE.exists():
        POP_CACHE.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(['curl', '-sSfL', '-o', str(POP_CACHE), population_api], check=True)
    _, rows = json.loads(POP_CACHE.read_text())
    pop = {r['countryiso3code']: r['value'] for r in rows if r['value'] is not None}

    for r in csv.DictReader(open('data/populations_manual.csv')):
        pop.setdefault(r['iso3'], int(r['population']))  # World Bank wins if it ever has the country
    
    return pop

if __name__ == '__main__':
    airports = airport_country(iso2_to_iso3())
    
    routes = list(csv.reader(open('data/raw/openflights/routes.dat', encoding='utf-8')))
    dropped = [r for r in routes if airports.get(r[2]) is None or airports.get(r[4]) is None]
    print(f'routes dropped (unknown airport): {len(dropped)} of {len(routes)}')
    
    found = set(airports.values())
    missing = [r['iso3'] for r in csv.DictReader(open('data/ground_truth.csv')) if r['iso3'] not in found]
    
    print('ground truth countries with no airport:', missing)
    for name, unit, weight in [('airlines', 'airlines', lambda route: 1), ('seats', 'seats/day', seats_per_route())]:
        network = country_network(airports, routes, weight)
        with open(f'data/network_{name}.csv', 'w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['origin', 'destination', name])
            writer.writerows((o, d, round(w)) for (o, d), w in sorted(network.items()))
        print(f'\nsaved data/network_{name}.csv ({len(network)} country pairs)')
        check_against_khan(network, unit)

    passengers = passenger_network(network)
    with open('data/network_passengers.csv', 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['origin', 'destination', 'passengers_per_day', 'source'])
        writer.writerows((o, d, round(p), source) for (o, d), (p, source) in sorted(passengers.items()))
    print(f'\nsaved data/network_passengers.csv ({len(passengers)} country pairs)')
    check_against_khan({pair: p for pair, (p, _) in passengers.items()}, 'pass/day')

    pop = populations()
    print('network countries with no population:',
          sorted({c for pair in passengers for c in pair} - pop.keys()))
