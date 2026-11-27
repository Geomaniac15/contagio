import csv

FIXES = {'Macau': 'MO', 'Burma': 'MM'}  # the 20 not in the OpenFlights list

def country_iso2():
    names = {r[0]: r[1] for r in csv.reader(open('data/raw/openflights/countries.dat', encoding='utf-8'))}
    return {**names, **FIXES}

def airport_country(iso2_to_iso3):
    iso2 = country_iso2()
    return {r[4]: iso2_to_iso3.get(iso2.get(r[3]))  # IATA code -> ISO3
            for r in csv.reader(open('data/raw/openflights/airports.dat', encoding='utf-8'))
            if r[4] != '\\N'}