from contagio.passengers import bts_pairs, eurostat_pairs

ISO3 = {'ES': 'ESP', 'FR': 'FRA', 'MX': 'MEX', 'GR': 'GRC', 'US': 'USA'}


def test_eurostat_directions_and_no_double_counting():
    arrivals = [('ES_LEMD_MX_MMMX', '2009-04', 100),   # Mexico -> Spain
                ('ES_LEMD_FR_LFPG', '2009-04', 30),    # France -> Spain
                ('EL_LGAV_ES_LEMD', '2009-04', 7)]     # Spain -> Greece (Eurostat calls Greece EL)
    departures = [('ES_LEMD_MX_MMMX', '2009-04', 90),  # Spain -> Mexico
                  ('ES_LEMD_FR_LFPG', '2009-04', 40),  # Spain -> France: France's arrivals count this
                  ('ES_LEMD_ES_LEBL', '2009-04', 5)]   # domestic
    assert eurostat_pairs(arrivals, departures, ISO3) == {
        (2009, 4, 'MEX', 'ESP'): 100, (2009, 4, 'FRA', 'ESP'): 30,
        (2009, 4, 'ESP', 'GRC'): 7, (2009, 4, 'ESP', 'MEX'): 90}


def test_bts_sums_by_country_and_skips_unknown():
    rows = [{'PASSENGERS': '10', 'ORIGIN_COUNTRY': 'MX', 'DEST_COUNTRY': 'US', 'YEAR': '2009', 'MONTH': '4'},
            {'PASSENGERS': '5.0', 'ORIGIN_COUNTRY': 'MX', 'DEST_COUNTRY': 'US', 'YEAR': '2009', 'MONTH': '4'},
            {'PASSENGERS': '3', 'ORIGIN_COUNTRY': 'ZZ', 'DEST_COUNTRY': 'US', 'YEAR': '2009', 'MONTH': '4'}]
    assert bts_pairs(rows, ISO3) == {(2009, 4, 'MEX', 'USA'): 15}
