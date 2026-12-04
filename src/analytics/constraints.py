"""Realised value, bounds and binding flag of every constraint in solve_rebalance at h = 0, per rebalance.

Constraint table, rebuilt after the run from the saved holdings and
the Params cache the run used (the relative bands need the benchmark exposures). Budget, no shorting and exits hold by
construction and are left out. Cached in <run>/analytics/constraints.parquet.
"""

import pickle
from dataclasses import fields

import numpy as np
import pandas as pd

from src.data_cleaning import config as C
from src.backtest.results import Run
from src.optimize.model import Settings, bands

from .daily import _params_dir

RTOL, ATOL = (
    1e-3,
    1e-6,
)  # binding: within this of a bound (loose enough for the heuristic)
COLS = ["date", "constraint", "value", "lower", "upper"]


def _settings(run: Run) -> Settings:
    names = {f.name for f in fields(Settings)}
    return Settings(**{k: v for k, v in run.meta["settings"].items() if k in names})


def _rows(P, x: np.ndarray, m: pd.Series, s: Settings) -> list:
    q, sc = P.periods[0], m.delta_scale
    a = x - q.b_hat
    held = x > 1e-9
    bd = bands(q, s)
    rows = [
        ("bonds held", int(held.sum()), 0, s.k_max),
        ("min lot: min x / ell", float((x[held] / q.ell[held]).min()), 1, np.inf),
        (
            "max overweight (%)",
            100 * float(a[held].max()),
            -np.inf,
            np.inf if s.max_active_w is None else 100 * s.max_active_w,
        ),
        ("active duration (yrs)", float(q.D @ a), -bd["D"] * sc, bd["D"] * sc),
        ("active DTS", float(q.dts @ a), -bd["DTS"] * sc, bd["DTS"] * sc),
        ("active convexity", float(q.C @ a), -bd["C"] * sc, bd["C"] * sc),
    ]
    rows += [
        (f"active KRD {t.lower()}", float(v), -w * sc, w * sc)
        for t, v, w in zip(C.KEY_RATES, q.K.T @ a, bd["K"])
    ]
    if s.te_cap is not None:
        rows.append(("ex-ante TE (bp/yr)", 1e4 * m.te_fcst_ann, 0, 1e4 * s.te_cap * sc))
    if s.objective == "tracking":
        hard = s.goal_penalty is None and not m.goal_dropped
        rows.append(
            (
                "goal margin (bp/mo)",
                1e4 * (m.robust_active - m.goal_req),
                0 if hard else -np.inf,
                np.inf,
            )
        )
    return rows


def constraints(run: Run, out_dir) -> pd.DataFrame:
    """Long frame: date, constraint, value, lower, upper, binding, util. util is how close the value is to the bound it
    leans toward, 0 to 1 (1 = binding), NaN when that bound is 0 and not binding (goal margin).
    """
    f = out_dir / "constraints.parquet"
    if f.exists():
        return pd.read_parquet(f)
    pdir, s = _params_dir(run), _settings(run)
    out = []
    for d, m in run.monthly.iterrows():
        d = pd.Timestamp(d)
        P = pickle.loads((pdir / f"{d.date()}.pkl").read_bytes())
        x = (
            run.holdings[run.holdings.date == d]
            .set_index("cusip")
            .x.reindex(P.cusips)
            .fillna(0.0)
            .to_numpy()
        )
        out += [(d, *r) for r in _rows(P, x, m, s)]
    t = pd.DataFrame(out, columns=COLS)
    near = lambda b: np.isclose(t.value, b, rtol=RTOL, atol=ATOL)
    t["binding"] = near(t.lower) | near(t.upper)
    up, lo = np.isfinite(t.upper) & (t.upper > 0), np.isfinite(t.lower)
    with np.errstate(divide="ignore", invalid="ignore"):
        u = np.where(
            up & (t.value >= 0),
            t.value / t.upper,
            np.where(
                lo & (t.lower < 0) & (t.value < 0),
                t.value / t.lower,
                np.where(lo & (t.lower > 0), t.lower / t.value, np.nan),
            ),
        )
    t["util"] = np.where(t.binding, 1.0, np.clip(u, 0, 1))
    out_dir.mkdir(parents=True, exist_ok=True)
    t.to_parquet(f)
    return t
