# contagio

An epidemic simulator, built up in stages.

## Stages

1. Deterministic compartmental model (ODEs)
2. Stochastic version
3. Metapopulation model with mobility between patches
4. Fit parameters to real case data
5. ML surrogate of the simulator (optional)

## Setup

```bash
uv sync
uv run pytest
```

## Run

```bash
uv run python src/contagio/__init__.py   # heatmap of spread on a grid
uv run python -m contagio.compare        # compare with the SIR equations
```

How the models work, results so far and limitations: [docs/model.md](docs/model.md).
