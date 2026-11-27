# Models, results and limitations

An illustrative simulator. It is not fitted to any disease and should not be used for predictions.

## Models

Both use `beta = 0.3` and `gamma = 0.1` per day (set in `src/contagio/__init__.py`).

### SIR equations (`simulate_epidemic`)

Deterministic, well-mixed population, solved with 1-day Euler steps. R0 = beta / gamma = 3.

### Grid (`simulate_spread`)

Stochastic, one person per cell on a square grid.

- Each cell is susceptible, infectious or recovered. Recovered cells stay immune.
- An infectious cell transmits to each of its 4 neighbours independently, at rate `beta * (1 - jump_chance) / 4`.
- It also makes long-range contacts with random cells, at rate `beta * jump_chance` (default `jump_chance = 0.01`).
- It recovers at rate `gamma`.
- Time advances in steps of `dt` (default 0.1 days). Each rate becomes a probability `1 - exp(-rate * dt)`, and all cells update from the previous step.

`beta` means the same total contact rate in both models, but contacts that hit a non-susceptible cell are wasted locally, so the two do not produce matching curves.

## Running

```bash
uv run python src/contagio/__init__.py   # heatmap animation
uv run python -m contagio.compare        # SIR vs grid: summary, data/comparison.csv, figures/comparison.png
uv run python -m contagio.sweep          # many seeds per beta: data/sweep.csv (100 runs per setting)
```

`data/comparison.csv` is overwritten on each run. The grid columns come from one random run. A copy generated before independent-link transmission and `dt` were added does not match the current model.

## Transmissibility and threshold

The chance a link passes infection before the infectious cell recovers, as `dt` approaches 0 and with no jumps:

T = (beta / 4) / (beta / 4 + gamma) = 0.43 at beta = 0.3

Bond percolation on the 4-neighbour square lattice has threshold 0.5. The mapping is exact only for a fixed infectious period. Here recovery is random, which correlates the links from one cell, so the critical average T is at least 0.5 (beta of at least 0.4). At beta = 0.3 large outbreaks are therefore not expected without jumps.

## Results: beta sweep

201 x 201 grid (40,401 cells), 5 starting cases, gamma = 0.1, dt = 0.1, 600 days, seeds 0 to 9. Median number of cells ever infected:

| beta | T per link (no jumps) | No jumps | 1% jumps |
|---|---|---|---|
| 0.30 | 0.43 | 217 | 186 |
| 0.40 | 0.50 | 1,215 | 29,187 |
| 0.45 | 0.53 | 5,947 | 33,168 |
| 0.50 | 0.56 | 22,378 | 35,772 |
| 0.55 | 0.58 | 32,971 | 37,238 |
| 0.60 | 0.60 | 36,150 | 38,155 |
| 0.70 | 0.64 | 38,807 | 39,129 |

- Without jumps, large outbreaks appear around beta 0.45 to 0.5. Most runs near there were still spreading at day 600, so the threshold is not pinned down.
- 1% jumps lowers the takeoff noticeably. The T column and the 0.5 threshold do not apply to that column.
- A median hides rare large runs: at beta = 0.3 with jumps, the largest run reached 6,005 cells.

## Results: time step

beta = 0.7, no jumps, day 300, 10 runs each:

| dt (days) | Median ever infected | Range |
|---|---|---|
| 0.5 | 32,045 | 18,635 to 36,428 |
| 0.1 | 32,429 | 22,656 to 36,214 |
| 0.02 | 31,184 | 25,144 to 34,297 |

The differences are small next to run-to-run variation. This was checked at one beta only.

`python -m contagio.sweep 10` repeats the settings of the beta sweep. It reports the median, range, share of runs reaching at least 10% of the population (`chance_large`) and runs still active at day 600. The time-step script is not part of the repository.

## Limitations

- **Not calibrated:** `beta`, `gamma` and `jump_chance` are illustrative values.
- **Contacts:** everyone has the same 4 neighbours (fewer at edges) plus uniformly random jumps. No households, workplaces, age groups or variation between people.
- **Disease course:** no latent (exposed) stage, and infectious periods are exponentially distributed. No waning immunity, deaths, births or interventions.
- **SIR time step:** 1-day Euler steps. At the default settings this puts the peak about 4% high and 3 days late compared with dt = 0.01.
- **Sample size:** the tables above use 10 runs per setting, too few to estimate the probability of a large outbreak.
- **Grid size:** only 201 x 201 was swept, so edge and size effects are unmeasured.

## Next steps

1. Run the many-seed sweep and update the results above.
2. Choose one disease and setting.
3. Add an exposed stage (SEIR) and realistic infectious periods.
4. Improve the contact structure.
5. Fit to data, then test against data not used in fitting.
