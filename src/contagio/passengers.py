"""Official monthly passenger counts by country pair, 2008-2009: python -m contagio.passengers

Sources, all counting passengers per flight segment (connecting passengers are counted at the hub):
- BTS T-100 International Segment: every international flight to or from the US
- Eurostat avia_par_*: flights to and from airports in Europe
- ANAC (Brazil) Dados Estatisticos: flights between Brazil and Mexico only

Downloads are cached in data/raw/. Writes data/passengers_monthly.csv. Run from the project folder.
"""
import collections
import csv
import html
import io
import json
import re
import subprocess
import urllib.parse
import zipfile
from pathlib import Path

from contagio.network import iso2_to_iso3

MONTHS = [(year, month) for year in (2008, 2009) for month in range(1, 13)]
RAW = Path('data/raw')


def curl(*args):
    return subprocess.run(['curl', '-sSfL', '-A', 'Mozilla/5.0', *args], check=True, capture_output=True).stdout


# BTS ------------------------------------------------------------------------

BTS_URL = 'https://www.transtats.bts.gov/DL_SelectFields.aspx?gnoyr_VQ=FJE&QO_fu146_anzr=Nv4%20Pn44vr45'
BTS_FIELDS = ['PASSENGERS', 'ORIGIN_COUNTRY', 'DEST_COUNTRY', 'YEAR', 'MONTH']


def bts_month(year, month):
    """Rows of the T-100 International Segment table for one month, downloaded through BTS's web form."""
    path = RAW / 'bts' / f'{year}_{month:02d}.zip'
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        jar = path.parent / 'cookies'
        page = curl('-c', str(jar), BTS_URL).decode()
        form = {m[1]: html.unescape(m[2])
                for m in re.finditer(r'<input type="hidden" name="([^"]+)" id="[^"]*" value="([^"]*)"', page)}
        form.update({'cboGeography': 'All', 'cboYear': str(year), 'cboPeriod': str(month), 'btnDownload': 'Download'})
        form.update({field: 'on' for field in BTS_FIELDS})
        data = curl('-b', str(jar), '-e', BTS_URL, '--data', urllib.parse.urlencode(form), BTS_URL)
        assert data[:2] == b'PK', 'BTS did not return a zip file'
        path.write_bytes(data)
    with zipfile.ZipFile(path) as z:
        text = z.read(z.namelist()[0]).decode('utf-8-sig')
    return list(csv.DictReader(io.StringIO(text)))


def bts_pairs(rows, iso3):
    """{(year, month, origin ISO3, destination ISO3): passengers}"""
    pairs = collections.Counter()
    for r in rows:
        o, d = iso3.get(r['ORIGIN_COUNTRY']), iso3.get(r['DEST_COUNTRY'])
        if o and d and o != d:
            pairs[int(r['YEAR']), int(r['MONTH']), o, d] += float(r['PASSENGERS'])
    return pairs


# Eurostat -------------------------------------------------------------------

EUROSTAT_URL = 'https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/'
# reporting countries with an avia_par_* table (Eurostat codes: EL is Greece, UK the United Kingdom)
REPORTERS = 'at be bg ch cy cz de dk ee el es fi fr hr hu ie is it lt lu lv mt nl no pl pt ro se si sk uk'.split()
EUROSTAT_ISO2 = {'EL': 'GR', 'UK': 'GB'}


def eurostat_records(country, measure):
    """[(airport pair, 'YYYY-MM', passengers)] for one reporting country and measure."""
    path = RAW / 'eurostat' / f'{country}_{measure}.json'
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        times = ''.join(f'&time={y}-{m:02d}' for y, m in MONTHS)
        url = f'{EUROSTAT_URL}avia_par_{country}?format=JSON&lang=EN&freq=M&unit=PAS&tra_meas={measure}{times}'
        # no -f: Eurostat answers 404 with a JSON error for tables it does not publish
        text = subprocess.run(['curl', '-sSL', '-A', 'Mozilla/5.0', url], check=True, capture_output=True).stdout
        errors = json.loads(text).get('error', [])
        if errors and errors[0].get('status') != 404:
            raise RuntimeError(f'Eurostat {country} {measure}: {errors}')
        path.write_bytes(text)
    d = json.loads(path.read_text())
    if 'value' not in d:
        print(f'Eurostat has no avia_par_{country} {measure} for 2008-2009')
        return []
    dims, sizes = d['id'], d['size']
    labels = {dim: {i: k for k, i in d['dimension'][dim]['category']['index'].items()} for dim in dims}
    records = []
    for key, value in d['value'].items():
        # Eurostat flattens the dimensions into one index, last dimension fastest
        key, at = int(key), {}
        for dim, size in zip(reversed(dims), reversed(sizes)):
            at[dim] = labels[dim][key % size]
            key //= size
        records.append((at['airp_pr'], at['time'], value))
    return records


def eurostat_pairs(arrivals, departures, iso3):
    """{(year, month, origin ISO3, destination ISO3): passengers} from one reporting country's records.
    A pair label is REPORTER_AIRPORT_PARTNER_AIRPORT. Departures to other reporting countries are
    skipped, since those countries' arrivals already count the same flights."""
    reporting = {EUROSTAT_ISO2.get(c.upper(), c.upper()) for c in REPORTERS}

    def country(code):
        code = EUROSTAT_ISO2.get(code, code)
        return code, iso3.get(code)

    pairs = collections.Counter()
    for records, arriving in ((arrivals, True), (departures, False)):
        for pair, time, value in records:
            rep, _, partner, _ = pair.split('_')
            (_, here), (partner_iso2, there) = country(rep), country(partner)
            if not here or not there or here == there or (not arriving and partner_iso2 in reporting):
                continue
            year, month = map(int, time.split('-'))
            o, d = (there, here) if arriving else (here, there)
            pairs[year, month, o, d] += value
    return pairs


# ANAC (Brazil) --------------------------------------------------------------

ANAC_URL = ('https://sistemas.anac.gov.br/dadosabertos/Voos%20e%20opera%C3%A7%C3%B5es%20a%C3%A9reas/'
            'Dados%20Estat%C3%ADsticos%20do%20Transporte%20A%C3%A9reo/Dados_Estatisticos.csv')
ANAC_COUNTRIES = {'BRASIL': 'BRA', 'MÉXICO': 'MEX'}


def anac_pairs():
    """{(year, month, origin ISO3, destination ISO3): passengers} between Brazil and Mexico.
    The full file is 360 MB, so the Brazil-Mexico rows are cached separately."""
    small = RAW / 'anac' / 'brazil_mexico_2008_2009.csv'
    if not small.exists():
        full = RAW / 'anac' / 'Dados_Estatisticos.csv'
        if not full.exists():
            full.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(['curl', '-sSfL', '-A', 'Mozilla/5.0', '-o', str(full), ANAC_URL], check=True)
        with open(full, encoding='utf-8-sig') as f, open(small, 'w', newline='', encoding='utf-8') as out:
            next(f)  # 'Atualizado em: ...' line before the header
            reader = csv.DictReader(f, delimiter=';')
            writer = csv.DictWriter(out, fieldnames=reader.fieldnames)
            writer.writeheader()
            for r in reader:
                if r['ANO'] in ('2008', '2009') and {r['AEROPORTO_DE_ORIGEM_PAIS'], r['AEROPORTO_DE_DESTINO_PAIS']} == set(ANAC_COUNTRIES):
                    writer.writerow(r)
    pairs = collections.Counter()
    for r in csv.DictReader(open(small, encoding='utf-8')):
        o, d = ANAC_COUNTRIES[r['AEROPORTO_DE_ORIGEM_PAIS']], ANAC_COUNTRIES[r['AEROPORTO_DE_DESTINO_PAIS']]
        passengers = sum(float(r[k] or 0) for k in ('PASSAGEIROS_PAGOS', 'PASSAGEIROS_GRATIS'))
        pairs[int(r['ANO']), int(r['MES']), o, d] += passengers
    return pairs


def main():
    iso3 = iso2_to_iso3()
    sources = {}

    bts = collections.Counter()
    for year, month in MONTHS:
        bts += bts_pairs(bts_month(year, month), iso3)
    sources['BTS T-100'] = bts

    eurostat = collections.Counter()
    for country in REPORTERS:
        eurostat += eurostat_pairs(eurostat_records(country, 'PAS_CRD_ARR'), eurostat_records(country, 'PAS_CRD_DEP'), iso3)
    sources['Eurostat'] = eurostat

    sources['ANAC Brazil'] = anac_pairs()

    with open('data/passengers_monthly.csv', 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['source', 'year', 'month', 'origin', 'destination', 'passengers'])
        for name, pairs in sources.items():
            writer.writerows((name, *key, round(p)) for key, p in sorted(pairs.items()))
            print(f'{name}: {len(pairs)} rows')
    print('saved data/passengers_monthly.csv')


if __name__ == '__main__':
    main()
