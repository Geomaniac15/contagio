# contagio

Predicts the order in which countries reported their first H1N1 case in 2009, from air travel alone. A stochastic SEIR model runs in each of 218 countries, seeded in Mexico, with infected people flying between them. Based on [Balcan et al. (2009)](https://doi.org/10.1186/1741-7015-7-45).

![Arrival order: model against three baselines](figures/scores.png)

## Results

Scored on 78 countries not used for fitting, by Spearman rho between predicted and observed arrival order. Observed: first appearance in WHO's daily H1N1 updates.

| Experiment | Result |
| --- | --- |
| Model against baselines | Model 0.62. Effective distance 0.53, passengers from Mexico 0.33, distance from Mexico City 0.03. |
| Scored as Balcan et al. did | 93 countries including the fitted ones: rho 0.72, slope 1.10, against their slope of 0.98. |
| R0, grid fit | 1.5 (1.4 to 1.6), start fixed at 18 February. Balcan et al.: 1.75 (1.64 to 1.88). |
| R0, simulation-based inference | 1.65 (about 1.45 to 1.92) for a start within a week of 18 February. R0 and start date trade off: a later start needs a faster epidemic. A rerun with 300,000 simulations, R0 up to 3 and no rounding gives 1.68 (1.51 to 2.00). |
| Travel cuts to Mexico | The real 40% cut from 24 April delays arrival by a median of 1.5 days. 90% from the start: 19 days. |
| Seasonality | Does not improve the order: rho 0.62 to 0.57. |
| Flight data quality | Unweighted routes 0.47, airlines per route 0.53, gravity model 0.51, seats 0.58, passengers 0.62. Seats are within noise of passengers. |
| Airports instead of countries | 2,938 airport patches with domestic flights: rho 0.59 against 0.62, no difference. R0 refits to 1.5. |

![Score against flight data quality](figures/quality.png)

Setup, numbers and caveats for each step: [docs/PLAN.md](docs/PLAN.md). The other figures are in [figures/](figures/).

## Setup

```bash
uv sync
uv run pytest
```

The OpenFlights files go in `data/raw/openflights/`:

```bash
mkdir -p data/raw/openflights
for f in airports routes countries; do
  curl -sSfL -o data/raw/openflights/$f.dat https://raw.githubusercontent.com/jpatokal/openflights/master/data/$f.dat
done
```

World Bank codes and populations download on first use.

## Run

Each step writes to `data/`. Most take a few minutes; `plot` draws the figure from saved results.

```bash
uv run python -m contagio.ground_truth             # observed first-case dates
uv run python -m contagio.network                  # flight networks
uv run python -m contagio.score                    # model against baselines (then: plot, balcan)
uv run python -m contagio.fit                      # R0 grid fit (--quick, --low-r0, --balcan, --start)
uv run python -m contagio.restrictions             # travel cuts (then: plot)
uv run python -m contagio.seasonality              # seasonality (then: plot)
uv run python -m contagio.inference simulate 30000 # about 20 minutes on 10 cores (then: check, posterior, plot)
uv run python -m contagio.quality                  # flight data quality (then: plot)
uv run python -m contagio.airports build           # airport network, downloads GeoNames cities
uv run python -m contagio.airports                 # airport model fit and score, about 30 minutes (--fine)
uv run python -m contagio.metapop                  # animated world map, figures/world.html
```

## Limitations

- OpenFlights routes are from 2014 and have no frequencies, so weekly flights count as daily.
- First reports depend on each country's testing, not only on when the virus arrived.
- Spread within a country is ignored, apart from between airports in the airport model.
- The start of the outbreak is uncertain, and R0 depends on it.

The earlier toy models (SIR equations, grid, towns) are described in [docs/model.md](docs/model.md).
