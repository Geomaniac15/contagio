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

201 x 201 grid (40,401 cells), 5 starting cases, gamma = 0.1, dt = 0.1, 600 days, 100 runs per setting (seeds 0 to 99). Source: `data/sweep.csv`.

"Median", "Min" and "Max" count cells ever infected. "Large outbreaks" is the share of runs infecting at least 10% of the grid by day 600. "Still active" is the number of runs, out of 100, still spreading at day 600.

### No jumps

| beta | T per link | Median | Min | Max | Large outbreaks | Still active |
|---|---|---|---|---|---|---|
| 0.30 | 0.43 | 159 | 7 | 618 | 0% | 0 |
| 0.40 | 0.50 | 1,482 | 21 | 5,489 | 4% | 29 |
| 0.45 | 0.53 | 7,142 | 155 | 15,817 | 81% | 93 |
| 0.50 | 0.56 | 20,372 | 5,089 | 30,590 | 100% | 100 |
| 0.55 | 0.58 | 32,042 | 10,182 | 36,099 | 100% | 100 |
| 0.60 | 0.60 | 36,786 | 25,738 | 37,792 | 100% | 89 |
| 0.70 | 0.64 | 38,816 | 35,011 | 39,046 | 100% | 29 |

### 1% long-range jumps

The T column and the 0.5 percolation threshold do not apply here.

| beta | Median | Min | Max | Large outbreaks | Still active |
|---|---|---|---|---|---|
| 0.30 | 324 | 6 | 7,201 | 5% | 20 |
| 0.40 | 29,140 | 7 | 30,523 | 98% | 2 |
| 0.45 | 33,512 | 7 | 34,302 | 98% | 0 |
| 0.50 | 35,806 | 7 | 36,270 | 98% | 0 |
| 0.55 | 37,236 | 9 | 37,782 | 99% | 0 |
| 0.60 | 38,150 | 9 | 38,416 | 99% | 0 |
| 0.70 | 39,104 | 12 | 39,286 | 99% | 0 |

### Reading the results

- Without jumps, the share of large outbreaks rises from 4% at beta 0.4 to 81% at 0.45. Many runs at these values were unfinished (29 and 93), so this places the takeoff for this run length and cutoff, not the true threshold.
- With 1% jumps the takeoff moves lower, between beta 0.3 and 0.4.
- With jumps, 1% to 2% of runs stayed below the cutoff at beta 0.4 and above, some with only 7 to 12 cells ever infected. The median hides these early die-outs.
- beta 0.3 with jumps is unsettled: 20 runs were still active and the largest had reached 7,201 cells.

## Results: time step

beta = 0.7, no jumps, day 300, 10 runs each:

| dt (days) | Median ever infected | Range |
|---|---|---|
| 0.5 | 32,045 | 18,635 to 36,428 |
| 0.1 | 32,429 | 22,656 to 36,214 |
| 0.02 | 31,184 | 25,144 to 34,297 |

The differences are small next to run-to-run variation. This was checked at one beta only.

`python -m contagio.sweep` repeats the beta sweep (pass a number to change the runs per setting). The time-step script is not part of the repository.

## Limitations

- **Not calibrated:** `beta`, `gamma` and `jump_chance` are illustrative values.
- **Contacts:** everyone has the same 4 neighbours (fewer at edges) plus uniformly random jumps. No households, workplaces, age groups or variation between people.
- **Disease course:** no latent (exposed) stage, and infectious periods are exponentially distributed. No waning immunity, deaths, births or interventions.
- **SIR time step:** 1-day Euler steps. At the default settings this puts the peak about 4% high and 3 days late compared with dt = 0.01.
- **Sample size:** 100 runs per setting leaves sampling error in the outbreak shares, and no confidence intervals are reported.
- **Run length and cutoff:** results depend on the 600-day limit and the 10% definition of a large outbreak.
- **Time-step check:** the table above used 10 runs per `dt`.
- **Grid size:** only 201 x 201 was swept, so edge and size effects are unmeasured.

## Next steps

1. Pin down the threshold: longer runs and more beta values between 0.35 and 0.45.
2. Choose one disease and setting.
3. Add an exposed stage (SEIR) and realistic infectious periods.
4. Improve the contact structure.
5. Fit to data, then test against data not used in fitting.
