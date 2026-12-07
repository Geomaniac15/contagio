# Plan: H1N1 2009 by air

Next step 2 in [model.md](model.md) was to choose one disease and setting. This is that choice: the 2009 H1N1 pandemic, spreading between countries by air.

## Aim

Seed H1N1 in Mexico in spring 2009, spread it through the airline network, and predict the order in which countries confirmed their first case. Compare with what happened.

Main question: how much of the 2009 arrival order does air travel explain on its own?

[Khan et al. (2009)](https://pubmed.ncbi.nlm.nih.gov/19564630/) found that 16 of the 20 countries receiving the most passengers from Mexico had travel-linked cases by 25 May 2009. That is a correlation. The aim here is to get the same pattern out of a model.

## Relation to Balcan et al.

[Balcan et al. (2009)](https://doi.org/10.1186/1741-7015-7-45) did close to this: GLEaM fitted to the arrival dates of 12 countries seeded by Mexico, giving R0 = 1.75 (95% CI 1.64 to 1.88) and a generation time of 3.6 days. Their dates and sources are in Additional file 1, Tables 5 and 6.

Their setup, for comparison:

- **Start:** fixed at 18 February 2009 near La Gloria. Starting a week earlier lowered R0 to 1.65; a week later raised it to 1.89.
- **Disease:** latent period 1.1 days (assumed), infectious period 2.5 days (fitted). 33% of cases asymptomatic, at half the infectiousness. Half of symptomatic people stop travelling.
- **Mexico:** R set to 0.9 from 24 April to 10 May for control measures (0.5 to 1.2 tested, R0 barely changed), plus US-Mexico border commuting.
- **Travel:** each day, each person travels from j to l with probability seats(j, l) / population(j), drawn as a multinomial. Connecting flights up to two legs.
- **Arrival time:** the first symptomatic case arriving in, or falling ill in, a country. Asymptomatic cases do not count. The 12 countries were those seeded by Mexico both in reality and in at least 90% of simulated runs.
- **Detection:** assumed prompt. Moving all arrival dates 7 days earlier raised R0 to 1.87.
- **Seasonality:** no effect on the 12-country R0 fit, since those countries were seeded from tropical Mexico. Its strength was fitted separately on 93 countries infected by 18 June.

The first part of this project approximates that with a simpler country-level model, so there is a published answer to compare against.

Two extensions go beyond it:

- **Inference:** neural simulation-based inference instead of Monte Carlo maximum likelihood (milestone 8).
- **Data quality:** whether free, crude flight data predicts as well as real passenger numbers (milestone 9).

## Origin and seeding

Seeding everything in Mexico is a simplification.

- The first human outbreak was in Mexico in early 2009 ([Mena et al., 2016](https://doi.org/10.7554/eLife.16777)). In La Gloria, Veracruz, 616 of 2,155 people fell ill between 5 March and 10 April ([CDC MMWR, June 2009](https://www.cdc.gov/mmwr/preview/mmwrhtml/mm5821a2.htm)).
- The swine virus behind it evolved in central Mexico (Mena et al., 2016).
- The virus was first identified in two children in southern California, reported on 21 April 2009. None of the early US cases had been to Mexico in the week before falling ill ([CDC MMWR, April 2009](https://www.cdc.gov/mmwr/preview/mmwrhtml/mm5816a7.htm)). The US already had local spread by early April.

Consequences:

1. **Two candidate seedings.** Mexico only, started early enough for the model to infect the US itself, or Mexico and the US both seeded. Compare which fits the fitting countries better.
2. **Mexico and the US excluded from scoring.** Their first-case dates are discovery dates, not arrival dates. Balcan et al. did include the US among their 12 countries (symptom onset 28 March), so a 12-country fit is also run for direct comparison.
3. **Start date fixed at first.** 18 February, as Balcan et al. used. The human outbreak goes back to at least early March and the swine origin further, so fitting the start date is an extension.

## Data

| Dataset | Source | Contents | Caveat |
|---|---|---|---|
| First case per country | Balcan et al. Additional file 1: Table 5 (12 countries) and Table 6 (93 countries by 18 June). Checked against the [Wikipedia timeline](https://en.wikipedia.org/wiki/2009_swine_flu_pandemic_timeline) and WHO regional reports, e.g. [WPRO](https://ojs.wpro.who.int/ojs/index.php/wpsar/article/view/108/8) | Symptom onset where known, else flight arrival, else confirmation date | Mixed date types. Confirmation can lag onset by weeks (Cuba: arrival 25 April, confirmed 13 May). Table 6 is headed "Confirmation" but the text says it uses onset where known, and some dates look early (Austria 17 April, Italy 23 April, Panama 24 April) |
| WHO first report per country | [WHO Disease Outbreak News](https://www.who.int/emergencies/disease-outbreak-news), H1N1 updates 24 April to 6 July 2009 | Date each country first appears in WHO's daily update | Reporting date, a day or more after national confirmation. About one update per day survives, and update 36 (22 May) is missing |
| Flight network | [OpenFlights](https://openflights.org/data) (`airports.dat`, `routes.dat`, [GitHub](https://github.com/jpatokal/openflights/tree/master/data)) | 67,663 routes, 3,321 airports, 548 airlines | Routes only, no passenger numbers. Last updated June 2014 |
| Passengers by country pair, 2008-2009 | [BTS T-100 International Segment](https://www.transtats.bts.gov), [Eurostat avia_par](https://ec.europa.eu/eurostat/web/transport/database), [ANAC Brazil](https://sistemas.anac.gov.br/dadosabertos/), Costa Rica DGAC and Chile SERNATUR yearbooks, Mexico's 2010 air transport presentation | Monthly or yearly passengers per flight segment | Segment counts include connecting passengers. No public data for Cuba, Argentina, Guatemala, Colombia, Panama, Venezuela |
| Populations | World Bank, 2009 | One population per country | Only needed at country level |

Ground truth goes in a table of country, date, source and set (fitting or held out). The fitting set is Balcan et al.'s 12 countries minus the US: Canada, El Salvador, United Kingdom, Spain, Cuba, Costa Rica, Netherlands, Germany, France, Guatemala, Colombia. The held-out set is the 81 countries and territories in their Table 6, which includes territories such as Hong Kong, Puerto Rico and Bermuda, so patches must cover them. Each date records its type (onset, arrival or confirmation). The WHO first-report date is one type for every country, so it is the default for scoring order on the held-out set. Dates that look like reporting artefacts get flagged.

OpenFlights gives routes but not passenger numbers, so routes need weights. Options:

1. Number of airlines on the route
2. Gravity model: weight proportional to (pop_i x pop_j) / distance^k
3. Seat capacity from aircraft type (`equipment`) x an assumed load factor

Check on the network: Khan et al. report 2.35 million passengers from Mexico to 1,018 cities in 164 countries in March and April 2008. The weighted network should rank roughly the same countries highest for flights out of Mexico. Their Supplementary Table 1 gives passengers to the top 50 cities (74.6% of departures), which is the comparison used.

## Model

- **Patches:** one per country to start. GLEaM uses 3,362 airport-centred subpopulations in 220 countries ([Balcan et al., PNAS 2009](https://doi.org/10.1073/pnas.0906910106)), which is the later upgrade.
- **Within a patch:** SEIR, frequency-dependent mixing. Stochastic while case numbers are small.
- **Travel:** stochastic. Early on the question is whether any infected person boards a route on a given day, so fractional travellers are meaningless.
- **Fixed parameters:** latent 1.1 and infectious 2.5 days, as Balcan et al. [Fraser et al. (2009)](https://doi.org/10.1126/science.1176062) found transmissibility substantially higher than seasonal flu.
- **Mexico control measures:** R = 0.9 in Mexico from 24 April to 10 May.
- **Arrival in the model:** first symptomatic case, as Balcan et al., so the model needs an asymptomatic share (33%).
- **Fitted parameters:** R0 and number initially infected, with the start date fixed (see Origin and seeding). Fraser et al. estimated about 23,000 infections in Mexico by late April, which bounds the seeding.
- **Fitting target:** first-case days in the fitting countries, not their ranks. Ranks carry little information about timing.
- **Detection:** a delay between first infected arrival and first confirmed case. Without it predicted dates will be early. Balcan et al. assumed none; this is a departure from their setup. A constant delay and the start date both shift all arrival days, so they are hard to separate: fix one or give it an informative prior.

## Evaluation

Scored on arrival order, not exact dates, since reporting noise affects dates more than order. Only held-out countries are scored, so the fitted model gets no advantage over the baselines from having seen their dates.

- **Metric:** rank correlation (Spearman or Kendall) between observed order and the median predicted arrival day from an ensemble of runs, with the spread reported.
- **Baselines**, weakest to strongest:
    1. Great-circle distance from Mexico City
    2. Passenger weight from Mexico (roughly Khan et al.)
    3. Effective distance ([Brockmann and Helbing, 2013](https://doi.org/10.1126/science.1245200)), which predicts arrival order from the network with no simulation
- **R0 check:** fitted value against Balcan et al.'s 1.75 (1.64 to 1.88).

Not beating effective distance would still be a result.

## Milestones

- [x] 1. **Ground truth.** Country, first-case date, date type, source, set.
    - Done: Tables 5 and 6 of Balcan et al. Additional file 1 entered. Each Table 6 date checked against another source and its type recorded, since the table does not say which it is.
    - Status: entered in `data/balcan_dates.csv`. `python -m contagio.ground_truth` adds the date each country first appeared in WHO's daily H1N1 updates and writes `data/ground_truth.csv`. Flagged countries checked, results in the `checked_*` columns: Austria, Italy and Macau use arrival dates; Panama's date is unsupported; Australia's is a later cluster; Solomon Islands had no confirmed case by 18 June and Puerto Rico's first case was linked to a cruise with no checkable date, so both are excluded.
- [x] 2. **Flight network.** OpenFlights loaded, airports grouped by country, one weighting applied.
    - Done: top destinations from Mexico roughly match Khan et al.
    - Roughly is doing alot of work here, I am off
    - Status: `python -m contagio.network` writes two country-pair networks from OpenFlights, dropping 559 of 67,663 routes for unknown airports. A route listed only as codeshares counts once. Each is checked against Khan et al.'s passengers from Mexico (Supplementary Table 1, top 50 cities summed by country, `data/khan_destinations.csv`) on 15 countries:
        - `data/network_airlines.csv`, airlines per route: Spearman rho = 0.51 (p = 0.053). Counting airlines ignores aircraft size, so it misrepresents connection strength: France (Khan 3rd, ours 10th) and Argentina, Guatemala, Brazil (6th to 8th, ours tied 13th) are underrated, and the UK (9th, ours 3rd) overrated by holiday charter airlines out of Cancun. It also has no scale, so it cannot give passengers per day. Kept as the crude baseline for milestone 9.
        - `data/network_seats.csv`, seats per day: mean seats of the aircraft types listed on each route (`data/aircraft_seats.csv`, typical layouts for the 73 types covering 95% of international mentions; others get 150), assuming one flight per airline per day. Spearman rho = 0.66 (p = 0.007). Total from Mexico is 56,752 seats/day against Khan's 38,525 passengers/day, a ratio of 0.68, similar to a load factor, and close for the US (0.61) and France (0.69).
        - Main gap: OpenFlights has no flight frequencies, so weekly flights count as daily. Seasonal and charter routes are overrated: compared with the average passengers-per-seat ratio of 0.68, Canada (0.41) is overrated about 1.7 times and the UK (0.09) about 7.5 times. Use the seat network for the model, scaled by about 0.68 to passengers. If arrival order for these countries matters, Khan's numbers for flights out of Mexico are the fallback, at the cost of this check.
        - Official passenger counts, 2008-2009, `python -m contagio.passengers` writes `data/passengers_monthly.csv` (monthly, by country pair): BTS T-100 (every international flight to or from the US), Eurostat `avia_par_*` (flights to and from 30 European countries; no Czech table published), ANAC (Brazil-Mexico). Hand-entered from documents, with table and page: `data/passengers_manual.csv` (Costa Rica, Chile, 2009, each direction) and `data/mexico_air_traffic_regions.csv` (Mexico's yearly passengers by region, scheduled and charter, which covers Canada).
        - Coverage of Khan et al.'s 15 countries with official counts: US, Spain, France, UK, Germany, Brazil (monthly), Canada, Costa Rica, Chile (yearly). No public data found for Cuba, Argentina, Guatemala, Colombia, Panama (regions only) or Venezuela: these stay on seat estimates.
        - Checks: BTS Mexico to US in 2009 is 8.54 million each way, about 17.1 million both ways, matching Mexico's own figure of 17.1 million scheduled. OpenFlights seats to the US (37,451/day) match BTS seats in April 2009 (about 38,400/day). Brazil: ANAC 16,543 Mexico-Brazil passengers in March-April 2008 against Khan's 17,642 to Sao Paulo.
        - Segment counts are not final destinations: European counts are 1.3 to 3 times Khan's, since they include connecting passengers and all airports. Infected travellers seed mainly their final destination (transit stops are short and contacts are other travellers), so either model connections or prefer final-destination data for hubs.
        - The outbreak is visible: passengers from Mexico fell about 50% from April to May 2009 (BTS 881,645 to 437,716; Eurostat 88,968 to 47,049). Use the monthly counts for the travel-restrictions experiment.
        - `data/network_passengers.csv`, passengers per day, the network for the model: the February-April 2009 average of the official monthly counts (ANAC over BTS over Eurostat where they overlap), then the 2009 yearly counts for Costa Rica and Chile, and seats times 0.68 for every other pair. Each pair is then averaged over its two directions, as Balcan et al. assume, which also repairs one-sided gaps such as ANAC's March 2009 Mexico to Brazil (976 against 5,530 the other way). 4,651 pairs (126 official routes missing from OpenFlights). A `source` column records where each number came from. Spearman rho = 0.75 (p = 0.001).
        - Still off: Guatemala (Khan 7th, ours 14th), seat-based, and short frequent routes are the most undercounted by one flight a day. Brazil (8th, ours 13th): Brazil-Mexico traffic in early 2009 was about 40% below the 2008 period Khan used. UK (9th, ours 5th): Eurostat counts Cancun charters and passengers connecting in London. Canada stays on seats, since Mexico's regional figures are a yearly check, not a pair count.
- [x] 3. **Single-patch SEIR.**
    - Done: final size matches z = 1 - exp(-R0 z), early growth rate matches theory.
    - Status: `seir()` in `src/contagio/seir.py`, deterministic, Euler steps of dt = 0.1 days, returning S, E, I, R once per day. Balcan et al.'s values: R0 = 1.75, latent 1.1 days, infectious 2.5 days, beta = R0 / infectious. Checked in `tests/test_seir.py` with N = 1,000,000 and one initial case:
        - Final size 0.7140 against theory 0.7127 (0.2% off), and 0.7133 at dt = 0.05, so the gap is the Euler step.
        - Growth rate from the slope of log(I) over days 20-40: 0.1809/day at dt = 0.1 and within 1% at dt = 0.01, against theory 0.1828/day from (1 + r/sigma)(1 + r/gamma) = R0 (doubling every 3.8 days). Euler grows slightly slow, since each step multiplies by 1 + r dt rather than exp(r dt).
        - S + E + I + R stays equal to N.
        - Not yet included: asymptomatic cases (33% at half infectiousness in Balcan et al.) and seasonality, both for later milestones.
- [x] 4. **Stochastic patches and travel.**
    - Done: starting from one infectious case, with exponential infectious periods, the share of runs that die out early (across all patches) is close to 1/R0.
    - Status: `stochastic_seir()` in `src/contagio/metapop.py`, one patch per country, whole people, binomial steps of dt = 0.1 days. `load_network()` gives the 218 countries of `data/network_passengers.csv`, their 2009 populations and a travel matrix of passengers per day:
        - Populations: World Bank 2009 (`network.populations()`), plus `data/populations_manual.csv` for the 9 countries it lacks (Taiwan, Netherlands Antilles, Reunion, Guadeloupe, Martinique, Mayotte, Jersey, Guernsey, Cook Islands), each with its source; Mayotte and the Cook Islands are interpolated between censuses.
        - Stage lengths: the chance per step of leaving E or I is dt / period, not 1 - exp(-dt / period). The latter makes the infectious period 2.55 days on average instead of 2.5, raising R0 by about 2% (final size 0.727 instead of 0.714).
        - Travel: each step, a person in country i flies to j with probability travel[i, j] / population[i] * dt, drawn as a multinomial over destinations. Only E and I move: with a symmetric network, susceptible and recovered travellers cancel out on average, so populations stay fixed. 72 country pairs carry traffic one way only (10,289 of 3.0 million passengers/day), so infection flow is slightly lopsided there.
        - Arrival day per country: the first day anyone there is exposed or infectious, recorded inside the loop.
        - Extinction check: from one infectious case in a patch of 10,000, a run counts as dying out if fewer than 100 people are ever infected within 60 days. 3,000 runs give 0.578 against 1/R0 = 0.571 (standard error 0.009); halving dt barely changes it. A 30-day window biases it high (0.599), since slow starters have not reached 100 yet. `tests/test_metapop.py` runs 1,000 (0.542, within ±0.05).
        - One 150-day run on all 218 countries takes under a second. Started from 100 cases in Mexico, the US is reached on day 6, then Canada, Spain, China and the UK by day 22, and every country by day 120. From 10 cases on 18 February (the map's run), the US peaks at about 20 million infectious at once in early June: far too large for 2009, since seasonality and the drop in R in Mexico are not in yet.
        - `python -m contagio.metapop` writes `figures/world.html`, an animated world map of one run (share infectious per country by day, with curves for the first countries reached).
- [x] 5. **Scoring.** Ensembles, rank correlation, three baselines.
    - Done: scores for the unfitted model and each baseline on the same held-out countries.
    - Status: `python -m contagio.score` writes `data/scores.csv` and `data/arrival_predictions.csv`; `python -m contagio.score plot` draws `figures/scores.png`. Observed order is each held-out country's first appearance in WHO's daily updates, as days after 18 February 2009 (78 of the 79 have one). The model is 200 runs of `stochastic_seir()` from 10 cases in Mexico on 18 February, R0 = 1.75, unfitted; 199 took off. A country's predicted arrival is its median first day with anyone exposed or infectious; a country a run never reaches counts as day 151 in that run. A constant detection delay would not change rank correlation, so none is added.
        - Baselines: great-circle distance from Mexico City airport to each country's airport with the most routes; direct passengers per day from Mexico (no direct flights tie last); effective distance (Brockmann and Helbing: link length 1 - ln of the share of outgoing passengers, shortest path from Mexico).
        - Spearman rho on the 78 countries: distance 0.02, passengers 0.33, effective distance 0.53, model 0.63 (p = 7e-10). Single runs score 0.42 to 0.61 (5-95%), so the median of runs beats any one run by averaging out each run's noise.
        - Paired bootstrap, resampling the 78 countries 1,000 times and scoring both predictions on each resample: model minus distance +0.60 (95%: +0.38 to +0.82), minus passengers +0.30 (+0.14 to +0.47), minus effective distance +0.09 (+0.02 to +0.18). The model is higher in every resample against all three. Its edge over effective distance is real on these countries but small: the network alone gives most of the order, and the simulation adds country size and the time hubs take to start exporting.
        - Not in the interval: the model's own run-to-run noise (fixed seeds; a different 200 runs would move 0.63 slightly) and errors in the WHO dates.
        - The model's arrival days run earlier and narrower than the reports: medians from about day 45 to 100 against observed days 69 to 124. Brazil, Japan, China, Argentina and Chile are predicted early (about day 48) but were reported around day 80 to 90. The gap is mostly the detection delay and the missing drop in R in Mexico from late April, both for milestones 6 and 7.
- [x] 6. **Fitting.** R0 and initial infections, Mexico-only vs Mexico plus US, on the 11 fitting countries and on all 12.
    - Done: fitted values compared with Balcan et al. and Fraser et al., and held-out scores reported.
    - Status: `python -m contagio.fit` (all four fits, 40 runs per grid point), `--quick` (Mexico-only on the 11, 100 runs) and `--low-r0` (the check below). Fitted to Balcan et al.'s own dates (`balcan_date`: onset, else arrival, else confirmation; days 38 to 74 after 18 February), not WHO report dates. For each (R0, initial infections) an ensemble of runs, each stopped at day 90, gives every fitting country a distribution of arrival days, smoothed with a 3-day Gaussian kernel, with 1% of the probability spread evenly so a missed country costs log(0.01/90) rather than minus infinity. Log-likelihoods are summed over countries. Start date fixed at 18 February; random seeds shared across grid points.
        - R0 and initial infections trade off: a slower epidemic from more cases reaches the fitting countries at the same time. Along the ridge: R0 1.3 with 100 cases (log-likelihood -41.2), 1.4 with 20 (-39.0), 1.5 with 5 (-38.3, best), 1.6 with 1 to 2 (-39.0), 1.7 with 1 (-42.9). The R0 range is therefore the profile over initial infections (best log-likelihood at each R0), within 1.92 of the best.
        - Main fit (Mexico-only, 11 countries, 100 runs, initial infections 1, 2, 5, 10, 20, 50, 100): R0 = 1.5, approximate 95% range 1.4 to 1.6, from 5 infectious people in Mexico on 18 February. An earlier run that fixed initial infections at its best value reported 1.5 to 1.5, far too narrow.
        - Lower end checked (`--low-r0`, R0 1.1 to 1.4 with 100 to 1,000 cases): more cases do not rescue a low R0. Best at R0 1.3 stays -41.2 (100 cases; 200 gives -46.0), 1.2 reaches -46.0 and 1.1 -52.5. The dates constrain the growth rate, not just the timing: Canada (11 April) to Colombia (3 May) spread over the right span only at about R0 1.5. R0 1.3 is borderline, about 1 unit outside the cutoff, near the noise from 100 runs.
        - Against the literature: matches Fraser et al. (1.4 to 1.6), below Balcan et al. (1.75, 1.64 to 1.88). Not seasonality, which they found had no effect on the 12-country fit (see Balcan et al.'s setup above). Likely reasons are parts of their model not in ours: symptomatic people travel half as often (p_t 50%) and a third of infections are asymptomatic and half as infectious, so fewer infected travellers leave Mexico and a higher R0 is needed for the same dates; and R in Mexico falls to 0.9 from 24 April. Generation time is the same (1.1 + 2.5 = 3.6 days). To test in milestone 7 by adding both and refitting.
        - Seeding and the US date, from the first run (40 runs, initial infections 1, 10, 100 only, so less reliable): Mexico-plus-US seeding fits no better (best -40.7 against -39.0 for Mexico-only, same number of parameters); adding the US's 28 March onset makes every fit worse by 4 to 9 units, consistent with it being a discovery date. All four fits gave R0 1.5.
        - Held-out score of the main fit (R0 1.5, 5 cases, 200 runs): rho 0.62 against 0.63 unfitted, within run-to-run noise. Arrival order is set by the network, not by R0.
- [x] 7. **Experiments.** Seasonality, travel restrictions, start date.
    - Balcan et al.'s extras (`python -m contagio.fit --balcan`, the main fit with 100 runs): 33% of infections asymptomatic at half the infectiousness (R0 kept as the average over both), symptomatic people travelling half as often, and R = 0.9 in Mexico on days 65 to 81 (24 April to 10 May). R0 does not move: 1.5, approximate 95% range 1.3 to 1.7, from 10 cases, log-likelihood -41.1 against -38.3 without them. The profile is flatter rather than shifted (best at each R0: 1.3 -42.4, 1.4 -42.8, 1.5 -41.1, 1.6 -42.1, 1.7 -42.7, 1.8 -54.6), so 1.7 enters the range only because 1.5 got worse; 1.8 stays ruled out. 1.4 scoring below 1.3 is noise from 100 runs. Held-out score 0.61, unchanged. The cut in Mexico starts on 24 April, about when most fitting countries had already been reached, and the two travel changes partly cancel (symptomatic people fly half as often, the asymptomatic third flies normally). These features do not explain the gap to Balcan et al.'s 1.75.
    - Start date (`python -m contagio.fit --start`, the main fit with the plain model, 100 runs, starting a week either side of 18 February). Same direction as Balcan et al. (1.65 and 1.89), a similar size of shift:
        - 11 February: R0 1.5, approximate 95% range 1.3 to 1.5, from 1 case, log-likelihood -40.0. With an extra week the fit wants a smaller epidemic, but 1 case is the floor (only about a third of 1-case runs take off, and only those are kept), so only a lower R0 can slow it: the range moves down while the best stays at 1.5. Best at each R0: 1.3 -41.7, 1.4 -40.4, 1.5 -40.0, 1.6 -44.9, 1.7 -54.2.
        - 25 February: R0 1.7, range 1.6 to 1.7, from 1 case, log-likelihood -36.0, the best of all fits so far (2.2 better than 18 February, about twice the noise from 100 runs). Best at each R0: 1.4 -39.1, 1.5 -38.5, 1.6 -37.7, 1.7 -36.0, 1.8 -42.0, 1.9 -52.3.
        - Held-out scores 0.60 and 0.62, unchanged: arrival order is set by the network.
        - So part of the gap to Balcan et al.'s 1.75 is a trade-off between R0 and start date: in our model a 25 February start with R0 1.7 matches the dates slightly better than their 18 February. Next step if needed: fit the start date as a third parameter (11 February to 11 March, weekly), to see whether the fit keeps improving past 25 February.
    - Travel restrictions (`python -m contagio.restrictions`, then `plot` for `figures/restrictions.png`): the main fit (R0 1.5, 5 cases, 200 runs of 150 days, the same random numbers in every scenario), with flights to and from Mexico cut by 40%, 70% and 90%, either from 24 April (day 65, the WHO alert) or from the start. Delay in median arrival day over the 90 countries with WHO report dates:
        - From 24 April: 1.5 days for the real 40% drop (90th percentile 3.3, max 4.5), 3.3 for 70%, 5.4 for 90% (max 14.6). Countries reached before 24 April (US, Canada, Spain, UK) are not delayed at all; the delay falls on countries reached in the following weeks, which Mexico was still seeding.
        - From the start: 3.9, 9.8 and 18.8 days, matching the delay -ln(1 - cut) / r expected when exponential growth (r = 0.127 per day at R0 1.5) has to make up for fewer travellers: 4.0, 9.5 and 18.2 days. Even a 90% cut from the start is worth about 3.5 doubling times (5.5 days each), never containment.
        - Arrival order is unchanged (rho 0.70 to 0.72 over the 90 countries, not comparable with the 78 held-out countries' 0.63): every route out of Mexico is cut alike. Matches Bajardi et al.'s conclusion that the drop delayed spread by days and did not contain it.
    - Seasonality (`python -m contagio.seasonality`, then `plot` for `figures/seasonality.png`): Balcan et al.'s 12-month sinusoid between alpha_min and 1.1 outside the tropics (peaks 15 January north, 15 July south; latitude of each country's busiest airport), 1 in the tropics so R0 stays Mexico's. Main fit (R0 1.5, 5 cases, 200 runs of 150 days), scored on the 78 held-out countries:
        - alpha_min none, 0.9, 0.8, 0.7, 0.6, 0.5: rho 0.62, 0.61, 0.60, 0.60, 0.57, 0.57; slope of median model day on observed day 0.57, 0.62, 0.70, 0.77, 0.78, 0.79.
        - Balcan et al.'s check (slope closest to 1) levels off from 0.7, matching their 0.6 to 0.7: spring damps the northern hubs, so countries reached through them arrive later and arrival times spread out more like the reports.
        - Arrival order does not improve. Paired bootstrap against no seasonality: 0.7 gives -0.02 (95% -0.06 to +0.03), noise; 0.6 gives -0.05 (-0.10 to +0.005), better in only 4% of resamples.
        - Southern hemisphere: Australia (reported day 80) moves from day 93 to 102 to 108 (0.7, 0.6), further from the report; Argentina (80) and Chile (89) stay at about 70 and 72, seeded straight from tropical Mexico. Not checked which countries seed Australia in the model (the `source` array would show it).
        - Seasonality changes the spread of arrival times, not their order, so R0 was not refitted with it.
    - Against Balcan et al.'s own check (`python -m contagio.score balcan`, from the seasonality runs, no new simulation; `data/balcan_comparison.csv`). They scored GLEaM by the slope of simulated median arrival day on their compiled date for all 93 countries infected by 18 June: 0.98 (p 2e-17) at alpha_min 0.7, 1.09 at 0.6. Scored the same way, our model gets slope 1.10 (p 4e-18), Pearson 0.75, rho 0.72 at 0.7; 0.84 with no seasonality (rho 0.74). Similar p on the same 93 countries means a similar correlation, so the simple country-level model holds up against GLEaM on this check.
        - The gap from our usual scores is the scoring, not the model. On the 78 held-out countries with WHO dates: rho 0.62, 69% of country pairs in the right order, slope 0.57 (0.77 at 0.7). Switching to Balcan et al.'s dates for the held-out countries: rho 0.63, 71%, slope 0.62 (0.84). Adding the 12 fitting countries, reached early (from day 38) and used to fit R0, lifts it to rho 0.74, 76%.
        - Their check includes the countries they fitted R0 on, so the held-out 0.62 remains the honest score for prediction. On their setup our slope crosses 1 between alpha_min 0.8 and 0.7, slightly milder seasonality than their 0.6 to 0.7, with a lower R0 fitted without seasonality.
- [x] 8. **Simulation-based inference.**
    - Done: known parameters recovered from synthetic data, then a posterior for 2009 compared with R0 = 1.75.
    - Status: `python -m contagio.inference simulate N`, `check`, `posterior`. Neural posterior estimation (`sbi` 0.27) of R0 (1.1 to 2.2), start date (18 February +-21 days), log10 initial cases (1 to 100) and detection delay (mean 0 to 14 days, exponential per country, so not just a shift like the start date), uniform priors. Data: first-case days of the 11 fitting countries (`balcan_date`), not reached by day 90 = 91; runs that die out are repeated, as 2009's did not.
        - First run, 10,000 simulations (7.5 minutes on 10 cores). Check on 200 held-back simulations: true value inside the 90% interval 88% of the time for R0, 84% initial cases, 81% start date, 80% delay, so slightly overconfident apart from R0; more simulations needed. The 11 dates constrain R0 (interval 0.54 of the prior's 1.1) much more than start date (27.6 of 42 days) or delay (10.3 of 14).
        - 2009 posterior: R0 1.83 (90%: 1.52 to 2.11), start +15 days (5 March; -3 to +20), about 4 initial cases (1 to 27), delay 5.8 days (1.0 to 11.7). R0 and start correlate +0.56: freeing the start date gives the late-start, higher-R0 trade-off the start-date runs hinted at. Balcan et al.'s 1.75 is central, Fraser et al.'s 1.4 to 1.6 at the bottom edge. The start date presses on its prior's upper edge (+21), so the prior was too narrow.
        - Second run, start prior widened to +42 (1 April; the first fitting date is day 38), 30,000 simulations (21 minutes). Check: 83% R0, 90% start, 86% initial, 80% delay. Three times the simulations did not fix R0 or delay, so the overconfidence is probably not sample size; likely suspects are the rounded start and initial cases and the censored day 91, which make the data lumpy. Open: an ensemble of networks, 1,000 test cases, or unrounded parameters.
        - 2009 posterior: R0 1.96 (90%: 1.57 to 2.17, against the 2.2 edge; 22% of draws above 2.1), start +25 (15 March; -2 to +37), about 9 initial cases (1 to 66), delay 4.1 days (0.7 to 9.2; near 0 is a real bound). R0 and start correlate +0.70. Posterior predictive check (200 posterior draws simulated, `figures/sbi_predictive.png`): every real date inside its simulated 5-95% range, El Salvador lowest (quantile 0.12), but the ranges are about 35 days wide, so it is a weak test.
        - Main finding: the 11 dates fix a ridge, a later start with a faster epidemic, not R0 alone. Widening the start prior only slid the posterior along it until R0 hit its edge. R0 from arrival dates therefore depends on what is known of the start, which Balcan et al. fixed from La Gloria (their sensitivity: 1.65 to 1.89 for a week either way).
        - R0 given the start (`python -m contagio.inference windows`: with a uniform prior, a narrower start window just keeps the posterior draws inside it):

            | Start | Share of draws | R0 median (90%) |
            |---|---|---|
            | anywhere (-21 to +42) | 100% | 1.96 (1.57 to 2.17) |
            | 18 February +-7 days | 7.8% | 1.64 (1.47 to 1.91) |
            | 18 February +-3 days | 3.4% | 1.63 (1.49 to 1.87) |
            | 25 February to 11 March | 24% | 1.83 (1.59 to 2.13) |
            | 11 March to 1 April | 65% | 2.03 (1.75 to 2.18) |

            With Balcan et al.'s start, R0 is 1.64 (1.47 to 1.91): above the grid fit's 1.5, mainly because the per-country delay is now modelled, and Balcan et al.'s 1.75 is inside. The 18 February +-7 window has only about 780 draws, so its interval edges are rough. A start as late as mid-March is hard to square with the first US onset on 28 March (day 38) and La Gloria's cases from February, so a start prior from that evidence (say 1 February to 10 March), with R0 allowed up to 3, is the next run if needed.
        - Calibration, rechecked (`check [N]`: 1,000 test cases, each coverage figure good to about +-1 point; a single network against an ensemble of 5 from different random starts, `sbi`'s `EnsemblePosterior`). Single network: R0 87%, start 86%, initial 85%, delay 83%; ensemble: 87%, 86%, 84%, 84%, same widths. The 200-case figures were partly noise (R0 83% was really 87%). The ensemble changing nothing means every network learns the same slightly narrow posterior: the cause is systematic, most likely the lumpy data (whole-number start and initial cases, censoring at day 91), not training noise. Intervals are about 10% too narrow for R0 and 15 to 20% for the others (assuming roughly normal posteriors). Removing the rounding needs new simulations and would only tighten intervals already within that margin, so left open.
        - Ensemble posterior (`posterior`, 5 networks; now the committed one): R0 1.99 (1.61 to 2.17), start +26, R0-start correlation +0.65; with the start at 18 February +-7 days, R0 1.65 (1.47 to 1.90), about 1.45 to 1.92 allowing for the calibration. Predictive check passes again (El Salvador lowest, 0.12). Edge flags on initial cases (at 1) and delay (near 0) are real bounds; R0's is the ridge reaching 2.2.
        - Third run, on hex (`hex/sbi.sh`, `hex/train.sh`): R0 prior widened to 3.0, initial cases 1 to 100 now continuous (rounded up at random, `whole_cases`) and the start shift no longer rounded; 300,000 simulations (10 jobs of 30,000, about 35 minutes each; 2 never took off), one network (the ensemble changed nothing before; one network took 8.5 hours, 411 epochs). Calibration (1,000 test cases): R0 87%, start 88%, initial 87%, delay 86%, against 87/86/84/84%, so unrounding helped slightly but the intervals are still a little narrow. Widths: R0 0.96 of 1.9, start 32 of 63 days, initial 1.69 of 2.0, delay 9.4 of 14.
        - 2009 posterior: R0 2.19 (90%: 1.70 to 2.80), start +32 (22 March; +12 to +41, against the +42 edge), about 7 initial cases, delay 3.6 days (0.6 to 9.3). R0 and start correlate +0.64. Widening R0 slid the posterior further up the ridge, as widening the start did before, until the start hit its edge; the unconditioned R0 is set by the priors, not the data. Predictive check passes (El Salvador lowest, quantile 0.09; Canada 0.14). Given the start: 18 February +-7 days, 2.1% of draws (about 210), R0 1.68 (1.51 to 2.00); +-3 days, 1.66 (1.52 to 1.94); 25 February to 11 March, 1.84 (1.60 to 2.17). The same as the second run within noise, so the conditional R0 holds; the +-7 window now has fewer draws, so its edges are rougher.
    - Result: from the 11 first-case dates alone, R0 and the start date are confounded along a ridge (later start, faster epidemic). Given Balcan et al.'s start, R0 = 1.65 (about 1.45 to 1.92), above the grid fit's 1.5 because a per-country detection delay is now modelled, and consistent with Balcan et al.'s 1.75 (1.64 to 1.88) and the upper end of Fraser et al.'s 1.4 to 1.6.
- [x] 9. **Flight data quality.**
    - Done: change in score between the crudest and best network measured.
    - Setup (`python -m contagio.quality`, then `plot`): the main fit (R0 1.5, 5 cases, 200 runs) on five networks, crudest first: unweighted routes, airlines per route, a gravity model (population times population over great-circle distance between main airports, on existing routes only), seat capacity, passenger numbers. Airlines and seats are averaged over both directions like the passenger network, and every network is scaled to the passenger network's total, so they differ only in how traffic is spread. Monaco, Syria and Kosovo appear only in the passenger network (official counts), so they have no flights in the other four. Scored on the 78 held-out countries, with effective distance on each network as a baseline. Writes `data/quality.csv` and `figures/quality.png`.
    - Model rho: unweighted 0.47, airlines 0.53, gravity 0.51, seats 0.58, passengers 0.62. Effective distance: 0.28, 0.46, 0.45, 0.52, 0.53.
    - Against passengers, paired bootstrap: unweighted -0.14 (-0.28 to -0.02), airlines -0.08 (-0.16 to -0.02), gravity -0.11 (-0.31 to +0.08), seats -0.03 (-0.11 to +0.04). Unweighted and airlines are clearly worse; seats are not distinguishable from passengers.
    - The gravity model does no better than counting airlines and is the least reliable: guessing traffic from population and distance helps some countries and badly hurts others.
    - The simulation helps most when the data is crude: it beats effective distance by 0.19 on unweighted routes but 0.06 to 0.08 from airlines on, probably because it gives big countries more travellers even when route weights are missing, while effective distance only sees each country's route shares.
    - Result: the curve is gentle, not flat or steep. Route lists alone cost real accuracy, but free seat capacity from OpenFlights gets within noise of official passenger counts, enough for early warning.
- [x] 10. **Airport-level model.**
    - Done: the held-out score of the airport model measured against the country model's 0.62, and R0 refitted on it.
    - Plan: see Extension 3.
    - Network (`python -m contagio.airports build`, seconds): 2,938 patches from 3,245 airports with routes (307 second airports in a city joined their nearest patch), 36,049 links, 42% of passengers domestic. International totals match the passenger network for every country pair (largest difference 0.2 passengers/day); patch populations add up to the World Bank totals within 0.03%. Mexico has 57 patches, Mexico City 33.7 million. Writes `data/airport_populations.csv` and `data/network_airports.csv`; GeoNames' `cities1000.zip` goes in `data/raw/geonames/`.
    - Shortcut: a few tiny remote airports have more passengers per day than people (a Bahamas patch of 84 people with 3.6 times that flying daily), since OpenFlights counts weekly flights as daily. Left as is: only infected people's travel matters and the flows are symmetric.
    - Speed: with the vectorised travel step (`fast_travel=True`, checked against the multinomial in `tests/test_metapop.py`) one airport run of 150 days takes 0.4 seconds, faster than the country model's 218 patches with one multinomial each.
    - Fit (`python -m contagio.airports`, the main fit on the 11 fitting countries with Balcan et al.'s dates, 100 runs per grid point, about 30 minutes; `data/airport_grid.csv`, `data/airport_output.txt`): R0 1.5, approximate 95% range 1.5 to 1.5, from 1 case at Mexico City, log-likelihood -38.9 against the country model's -38.3. Best at each R0: 1.3 -40.9, 1.4 -40.9, 1.5 -38.9, 1.6 -41.7, 1.7 -52.2, 1.8 -68.4. 1.3 and 1.4 miss the 1.92 cutoff by 0.1, within the noise of 100 runs, so the range is really about 1.3 to 1.5. 1 case is the floor, as in the early-start fit, so the airport model wants a slightly slower start than the country model: the virus now has to leave the Mexico City patch, not all of Mexico.
    - Settled (`--fine`: R0 1.2 to 1.7, 1 to 10 cases, 400 runs per point; `data/airport_fine_*`): R0 1.5, approximate 95% range 1.4 to 1.5, from 1 case, log-likelihood -39.4. Best at each R0: 1.2 -63.1, 1.3 -48.9, 1.4 -40.9, 1.5 -39.4, 1.6 -41.5, 1.7 -47.2. With 100 runs 1.3 had looked as good as 1.4; it is not. 1.6 misses the cutoff by 0.2, so in effect 1.4 to 1.6, the same as the country model.
    - Held-out (200 runs; `data/airport_scores.csv`): rho 0.59 at the best fit and 0.59 at the country model's R0 1.5 with 5 cases, against 0.62. Paired: -0.03 (-0.11 to +0.05) and -0.02 (-0.09 to +0.04), no difference. The patches change which countries are right, not how many: Russia moves from day 74 to 94 (observed 94), since in the country model a traveller to any Russian airport infected the whole country at once; Malaysia, Thailand, Singapore and Vietnam also improve. Portugal, Poland, Nicaragua and Iceland get worse.
    - Result: the airport model gives the same R0 (1.5, about 1.4 to 1.6) and the same held-out score (0.59 against 0.62, paired difference -0.02, -0.09 to +0.04). Country patches were not what held the score at about 0.6.

## Experiments

- **Travel restrictions.** Restrictions and advisories contributed to a drop of about 40% in air traffic to and from Mexico, without containing the virus ([Bajardi et al., 2011](https://doi.org/10.1371/journal.pone.0016591)). Runs with no cut, the 40% cut and harsher cuts, measuring the delay per country.
- **Seasonality.** Balcan et al. scaled R0 by a 12-month sinusoid, opposite in each hemisphere and absent in the tropics, between 0.6-0.7 and 1.1 of its value, peaking on 15 January in the north and 15 July in the south. They chose the minimum by regressing simulated median arrival day on observed day and taking the slope closest to 1. Compare runs with and without it on the held-out countries, which are where it matters, and on Australia, Argentina and Chile.
- **Start date.** Fit it, or shift it by a week either way, and compare with Balcan et al.'s 18 February.

## Extension 1: simulation-based inference

The simulator is stochastic and its output is an arrival order, so it has no closed-form likelihood. Simulation-based inference (SBI) trains a neural network on simulator runs drawn from a prior, mapping simulated data to a posterior over parameters.

- **Parameters:** R0, start date, initial infections, detection delay.
- **Observation:** a summary of first-case days in the fitting countries. Ranks alone cannot identify timing. Choosing the summary is the main design decision.
- **Tool:** [`sbi`](https://github.com/sbi-dev/sbi) (PyTorch). Simulator wrapper and summary statistics written here.
- **Validation first:** simulate with known parameters, run inference, check the true values fall inside the posterior.
- **Output:** the full posterior, including correlations such as R0 against start date, not only a point estimate.

## Extension 2: does flight data quality matter?

The network built at increasing quality, scoring each:

1. Unweighted routes
2. Airlines per route
3. Gravity model
4. Seat capacity
5. Real passenger numbers, if any can be found for 2009 (to check: whether Khan et al. or its supplement give usable figures for flights out of Mexico)

Score plotted against network quality. A flat curve means free data is enough for early warning. A steep one means passenger numbers matter most.

## Extension 3: airports instead of countries

Balcan et al.'s GLEaM has a patch for each of about 3,300 airports, not each country. With countries as patches, the virus reaches all of a big country at once: one case landing in Los Angeles can fly on from New York the same day. Airports as patches remove that.

- **Airport populations.** Balcan et al. split gridded population into the area nearest each airport (within 200 km). Free approximation here: each GeoNames city of 1,000 or more people goes to the nearest airport with scheduled routes in its country, and each airport gets that share of the country's population (World Bank 2009). Countries with airports but no cities placed split their population equally.
- **Airport network.** OpenFlights routes between airports, weighted by seats (as in milestone 2), including domestic flights, which the country model leaves out. International flows are scaled so each country pair's total matches `data/network_passengers.csv`; domestic flows take seats times the 0.68 load factor. Official country pairs with no airport routes go between the two countries' busiest airports.
- **Speed.** The travel step draws a multinomial for each patch with anyone infected, every 0.1 days. With 3,300 patches that is too slow, so a vectorised step draws how many leave each patch (binomial) and then each traveller's destination: the same distribution, different random numbers. The country model keeps the original step, so its results stay exactly reproducible.
- **Scoring.** A country's arrival is its first airport reached. Scored on the same 78 held-out countries, against the country model's 0.62 with the paired bootstrap.
- **Then:** refit R0 on the 11 fitting countries (grid fit or inference), using hex for the larger ensembles.

## Limitations (expected)

- **Flight data:** OpenFlights routes are from 2014, not 2009, and have no passenger numbers.
- **Ground truth:** a mix of onset, arrival and confirmation dates, which depend on each country's testing.
- **Patches:** whole countries, so spread within a country is ignored. The comparison with Balcan et al. is therefore approximate.
- **Seeding:** the true start and early spread in Mexico and the US are uncertain.

## Sources

| Source | Used for |
|---|---|
| [Khan et al. (2009), NEJM 361:212](https://pubmed.ncbi.nlm.nih.gov/19564630/) | Passenger flows from Mexico vs confirmed importations |
| [Fraser et al. (2009), Science 324:1557](https://doi.org/10.1126/science.1176062) | Early transmissibility, severity, infections in Mexico by late April |
| [Balcan et al. (2009), BMC Medicine 7:45](https://doi.org/10.1186/1741-7015-7-45) | GLEaM fitted to arrival dates of 12 countries, R0 = 1.75. Additional file 1 ([via Europe PMC](https://europepmc.org/article/PMC/PMC2755471)) has the arrival dates |
| [Balcan et al. (2009), PNAS 106:21484](https://doi.org/10.1073/pnas.0906910106) | GLEaM structure: airport subpopulations, air and commuting flows |
| [Bajardi et al. (2011), PLoS ONE 6:e16591](https://doi.org/10.1371/journal.pone.0016591) | 40% traffic drop and effect of travel restrictions |
| [Brockmann and Helbing (2013), Science 342:1337](https://doi.org/10.1126/science.1245200) | Effective distance baseline |
| [Mena et al. (2016), eLife 5:e16777](https://doi.org/10.7554/eLife.16777) | Swine origin of the virus in central Mexico |
| [CDC MMWR, 24 April 2009](https://www.cdc.gov/mmwr/preview/mmwrhtml/mm5816a7.htm) | First US cases, no travel to Mexico |
| [CDC MMWR, 5 June 2009](https://www.cdc.gov/mmwr/preview/mmwrhtml/mm5821a2.htm) | Outbreak in Mexico, La Gloria |
| [Cranmer, Brehmer and Louppe (2020), PNAS 117:30055](https://doi.org/10.1073/pnas.1912789117) | Review of simulation-based inference |
| [Tejero-Cantero et al. (2020), JOSS 5:2505](https://doi.org/10.21105/joss.02505) | `sbi` package |
| [OpenFlights](https://openflights.org/data) | Airports and routes |
| [Wikipedia: 2009 swine flu pandemic timeline](https://en.wikipedia.org/wiki/2009_swine_flu_pandemic_timeline) | First confirmed case per country |
| [McCallum and Partridge, WPSAR](https://ojs.wpro.who.int/ojs/index.php/wpsar/article/view/108/8) | First cases in the Western Pacific Region |
