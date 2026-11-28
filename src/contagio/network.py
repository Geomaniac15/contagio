import csv, json, subprocess, collections
from pathlib import Path

FIXES = {'Macau': 'MO', 'Brunei': 'BN', 'Burma': 'MM', 'Cape Verde': 'CV', 'Congo (Brazzaville)': 'CG', 'Congo (Kinshasa)': 'CD',
'East Timor': 'TL', 'Faroe Islands': 'FO', 'Kyrgyzstan': 'KG', 'Micronesia': 'FM',
'Saint Helena': 'SH', 'Saint Kitts and Nevis': 'KN', 'Saint Lucia': 'LC', 'Saint Pierre and Miquelon': 'PM',
'Saint Vincent and the Grenadines': 'VC', 'Svalbard': 'SJ', 'Swaziland': 'SZ', 'Virgin Islands': 'VI',
'Wallis and Futuna': 'WF', 'West Bank': 'PS'}  # the 20 not in the OpenFlights list

WB_CACHE = Path('data/raw/worldbank/countries.json')
worldbank_api = 'https://api.worldbank.org/v2/country?format=json&per_page=400'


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
        subprocess.run(['curl', '-sSfL', '-o', str(WB_CACHE), worldbank_api], check=True)
    _, countries = json.loads(WB_CACHE.read_text())
    codes = {c['iso2Code']: c['id'] for c in countries}
    # not in World Bank data: Netherlands Antilles (dissolved 2010), Taiwan, Jersey, Guernsey,
    # Guadeloupe, Martinique, Reunion, Mayotte (French overseas), Cook Islands
    return {**codes, 'AN': 'ANT', 'TW': 'TWN', 'JE': 'JEY', 'GG': 'GGY',
            'GP': 'GLP', 'MQ': 'MTQ', 'RE': 'REU', 'YT': 'MYT', 'CK': 'COK'}

def country_network(airports):
    operators = collections.defaultdict(set)
    for r in csv.reader(open('data/raw/openflights/routes.dat', encoding='utf-8')):
        src, dst = airports.get(r[2]), airports.get(r[4])
        if src is None or dst is None or src == dst:
            continue
        operators[r[2], r[4]]  # creates the entry, so codeshare-only routes still count
        if r[6] != 'Y':
            operators[r[2], r[4]].add(r[0])  # airline code

    network = collections.Counter()
    for (a, b), airlines in operators.items():
        network[airports[a], airports[b]] += max(len(airlines), 1)

    return network


def check_against_khan(network):
    """Rank correlation between airlines from Mexico and Khan et al.'s 2008 passengers from Mexico."""
    from scipy.stats import rankdata, spearmanr

    khan = {r['iso3']: int(r['passengers']) for r in csv.DictReader(open('data/khan_destinations.csv'))}
    ours = {d: w for (o, d), w in network.items() if o == 'MEX'}
    countries = sorted(khan, key=khan.get, reverse=True)
    rho, p = spearmanr([khan[c] for c in countries], [ours.get(c, 0) for c in countries])

    # 'average' ranks, as spearmanr uses, so tied countries share a rank
    our_rank = dict(zip(countries, rankdata([-ours.get(c, 0) for c in countries])))
    print(f'{"country":8}{"Khan rank":>10}{"passengers":>12}{"our rank":>10}{"airlines":>10}')
    for i, c in enumerate(countries, 1):
        print(f'{c:8}{i:>10}{khan[c]:>12,}{our_rank[c]:>10g}{ours.get(c, 0):>10}')
    print(f'Spearman rho = {rho:.2f} (p = {p:.3f}) on {len(countries)} countries')
    return rho


if __name__ == '__main__':
    airports = airport_country(iso2_to_iso3())
    
    routes = list(csv.reader(open('data/raw/openflights/routes.dat', encoding='utf-8')))
    dropped = [r for r in routes if airports.get(r[2]) is None or airports.get(r[4]) is None]
    print(f'routes dropped (unknown airport): {len(dropped)} of {len(routes)}')
    
    found = set(airports.values())
    missing = [r['iso3'] for r in csv.DictReader(open('data/ground_truth.csv')) if r['iso3'] not in found]
    
    print('ground truth countries with no airport:', missing)
    network = country_network(airports)
    with open('data/network_airlines.csv', 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['origin', 'destination', 'airlines'])
        writer.writerows((o, d, w) for (o, d), w in sorted(network.items()))
    print(f'saved data/network_airlines.csv ({len(network)} country pairs)')
    check_against_khan(network)