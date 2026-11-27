import csv

from contagio.ground_truth import first_reports


def test_first_reports_matches_whole_names_longest_first():
    names = {'Netherlands': ['netherlands'], 'Netherlands Antilles': ['netherlands antilles'],
             'Dominica': ['dominica'], 'Dominican Republic': ['dominican republic'],
             'Canada': ['canada'], 'United States': ['united states']}
    texts = [('2009-04-24', ' united states cases confirmed in canada '),
             ('2009-04-27', ' canada netherlands antilles dominican republic '),
             ('2009-04-28', ' netherlands dominica ')]
    assert first_reports(texts, names) == {
        'United States': '2009-04-24', 'Canada': '2009-04-27', 'Netherlands Antilles': '2009-04-27',
        'Dominican Republic': '2009-04-27', 'Netherlands': '2009-04-28', 'Dominica': '2009-04-28'}


def test_balcan_dates_table_complete():
    rows = list(csv.DictReader(open('data/balcan_dates.csv', newline='')))
    sets = [r['set'] for r in rows]
    # Mexico, then Balcan et al.'s 12 (Table 5) and 81 (Table 6, Solomon Islands and Puerto Rico excluded), 93 in all
    assert (sets.count('origin'), sets.count('us'), sets.count('fitting'), sets.count('held_out'), sets.count('excluded')) == (1, 1, 11, 79, 2)
    assert len({r['iso3'] for r in rows}) == len(rows)
