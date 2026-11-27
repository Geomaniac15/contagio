from contagio.sweep import summarise


def test_summarise():
    row = summarise([(5, False), (9, False), (50, True)], population=100)
    assert row == {'runs': 3, 'median': 9, 'min': 5, 'max': 50,
                   'chance_large': 1 / 3, 'still_active': 1}
