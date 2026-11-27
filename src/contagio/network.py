import csv, json, subprocess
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

def airport_country(iso2_to_iso3):
    iso2 = country_iso2()
    return {r[4]: iso2_to_iso3.get(iso2.get(r[3]))  # IATA code -> ISO3
            for r in csv.reader(open('data/raw/openflights/airports.dat', encoding='utf-8'))
            if r[4] != '\\N'}

def iso2_to_iso3():
    if not WB_CACHE.exists():
        WB_CACHE.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(['curl', '-sSfL', '-o', str(WB_CACHE), worldbank_api], check=True)
    _, countries = json.loads(WB_CACHE.read_text())
    codes = {c['iso2Code']: c['id'] for c in countries}
    # not in World Bank data: dissolved in 2010, and Taiwan
    return {**codes, 'AN': 'ANT', 'TW': 'TWN'}

if __name__ == '__main__':
    import collections
    airports = airport_country(iso2_to_iso3())
    routes = list(csv.reader(open('data/raw/openflights/routes.dat', encoding='utf-8')))
    unmatched = collections.Counter(r[2] for r in routes if airports.get(r[2]) is None)
    print('routes from airports with no ISO3:', sum(unmatched.values()), unmatched.most_common(10))

    found = set(airports.values())
    truth = [r['iso3'] for r in csv.DictReader(open('data/ground_truth.csv'))]
    print('ground truth countries with no airport:', [c for c in truth if c not in found])