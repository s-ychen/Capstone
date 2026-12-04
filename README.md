# GoalPath-Bond

MIE479 capstone. A goal-based bond portfolio optimizer that tracks the corporate and Treasury part of the iShares AGG with at most `k_max` bonds, aiming for an annual active return goal within a risk tolerance. Model and code are described in `documentation/`.

## Setup

Install [uv](https://docs.astral.sh/uv/), then from the repo root:

```sh
uv sync
```

The optimizer uses Gurobi through `gurobipy`, which needs a Gurobi license (free for academic use).

## Data

The processed data is not in the repo. Request OneDrive access from Victor Hau (victor.hau@mail.utoronto.ca) and copy it to `data/processed/`. The code reads:

```
data/processed/
  agg_holdings_monthly.parquet
  bond_universe.parquet
  prices_daily.parquet
  yield_curve_daily.parquet
```

To rebuild it from WRDS instead (needs WRDS credentials in `.env`, see `.env.example`), run `uv run python -m src.data_cleaning.run_pipeline`. See `src/data_cleaning/README.md`.

## Reproduce the main results

```sh
uv run python -m src.reproduce
```

This runs four backtests (tracking and return mode, on the training window 2018-03 to 2019-11 and the test window 2021-01 to 2025-11), prints Table 11 of the final report, checks every value against the report, and writes the tracking and return mode figures (section 6.3 and 6.4). Output goes to `results/reproduce/`. The first run takes about 4 minutes, since it also builds the parameter cache in `results/cache/`. Later runs take about 3.

## Other entry points

| command | does |
| --- | --- |
| `uv run python -m src.backtest configs/goal.toml` | one backtest of the config, saved under `results/runs/` |
| `uv run python -m src.backtest configs/goal.toml --sweep risk_tol=low,medium,high` | a grid of backtests, saved under `results/sweeps/` |
| `uv run python -m src.analytics [run]` | plots and a summary of a saved run |
| `uv run streamlit run app/main.py` | the front end |
| `uv run pytest` | tests |

## Layout

```
app/                  Streamlit front end
configs/
  goal.toml           run config, test window
  sandbox.toml        run config, training window (for sweeps)
data/processed/       processed data (not in the repo, see Data)
deliverables/         course deliverables
documentation/        model and code documentation
src/
  data_cleaning/      WRDS pulls and cleaning, builds data/processed/
  params/             estimation of the optimizer inputs at each rebalance date
  optimize/           optimization model, solvers and baselines
  backtest/           monthly backtest loop and run configs
  analytics/          metrics and figures of a run
  reproduce.py        reproduces the report's main results
tests/
```
