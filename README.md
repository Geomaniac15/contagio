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
