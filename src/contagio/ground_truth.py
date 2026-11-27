import csv
import datetime
import html
import re
import subprocess
import time
from pathlib import Path

WHO_URL = 'https://www.who.int/emergencies/disease-outbreak-news/item/'
CACHE = Path('data/raw/who')

# WHO's archive keeps about one H1N1 update per day (updates 7, 9, 11 ... and 36 are not online)
UPDATES = '''2009_04_24 2009_04_26 2009_04_27 2009_04_28 2009_04_29 2009_04_30_a 2009_05_01a 2009_05_02a
2009_05_03a 2009_05_04a 2009_05_05a 2009_05_06d 2009_05_07a 2009_05_08a 2009_05_09 2009_05_10 2009_05_11
2009_05_12 2009_05_13 2009_05_14 2009_05_15 2009_05_16 2009_05_17 2009_05_18 2009_05_19 2009_05_20
2009_05_21 2009_05_23 2009_05_25 2009_05_26 2009_05_27a 2009_05_29 2009_06_01a 2009_06_03 2009_06_05
2009_06_08 2009_06_10a 2009_06_11 2009_06_12 2009_06_15 2009_06_17 2009_06_19 2009_06_22 2009_06_24
2009_06_26 2009_06_29 2009_07_01a 2009_07_03 2009_07_06'''.split()


def fetch(name):
    path = CACHE / f'{name}-en.html'
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        # curl, because WHO's server rejects Python's default client
        subprocess.run(['curl', '-sSfL', '-A', 'Mozilla/5.0', '-o', str(path), WHO_URL + f'{name}-en'], check=True)
        time.sleep(0.3)
    return path.read_text(encoding='utf-8')


def body_text(page):
    """Lower-case words of the update itself, without the site's menus and footer."""
    page = re.sub(r'<script.*?</script>|<style.*?</style>', '', page, flags=re.S)
    text = html.unescape(re.sub(r'<[^>]+>', ' ', page))
    parts = text.split('See all DONs related to this event')
    assert len(parts) == 3, 'page layout changed'
    return ' ' + re.sub(r'[^a-z]+', ' ', parts[1].lower()) + ' '


def first_reports(texts, names):
    """texts: [(date, body_text)] in date order. names: {country: [names as they appear in text]}.
    Returns {country: first date its name appears}."""
    # longest names first, removed once matched, so 'netherlands antilles' is not also 'netherlands'
    patterns = sorted(((name, country) for country, ns in names.items() for name in ns),
                      key=lambda p: -len(p[0]))
    first = {}
    for date, text in texts:
        for name, country in patterns:
            if f' {name} ' in text:
                text = text.replace(f' {name} ', ' | ')
                # before 27 April, other countries are only named as labs or advisers, not as having cases
                if date >= '2009-04-27' or country in ('Mexico', 'United States'):
                    first.setdefault(country, date)
    return first


def main():
    rows = list(csv.DictReader(open('data/balcan_dates.csv', newline='')))
    names = {r['country']: r['who_names'].split('|') for r in rows}
    texts = [(name[:10].replace('_', '-'), body_text(fetch(name))) for name in UPDATES]
    first = first_reports(texts, names)

    for r in rows:
        r['who_first_report'] = first.get(r['country'], '')
        # Balcan et al.'s own rule: onset, else arrival, else confirmation
        r['balcan_date'] = r['onset'] or r['arrival'] or r['confirmed'] or r['table6']
        if r['who_first_report'] and r['balcan_date']:
            r['who_minus_balcan_days'] = (datetime.date.fromisoformat(r['who_first_report'])
                                          - datetime.date.fromisoformat(r['balcan_date'])).days
        else:
            r['who_minus_balcan_days'] = ''
        del r['who_names']

    with open('data/ground_truth.csv', 'w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    missing = [r['country'] for r in rows if not r['who_first_report']]
    print(f'saved data/ground_truth.csv ({len(rows)} countries, {len(missing)} not found in WHO updates: {missing})')


if __name__ == '__main__':
    main()
