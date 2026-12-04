"""uv run python -m src.analytics.report [--out deliverables/final_report/final_figures]

Rebuilds the final report's figures from saved sweeps under results/sweeps (the latest folder with each name):
  s6t_base, s6r_risk          tracking and return base runs: their per-run analytics plots, copied with a prefix
  s6t_goal, s6r_risk          frontier.png, goal_attainment.png
  base_test, base_test_g0     with s6t_base and s6r_risk: wealth.png (monthly cumulative active return)
  s6_stress                   stress.png, 2019-12 to 2020-12 (start=2019-12 T=1.0833333 mode=tracking,return)
Run the sweeps first (configs/goal.toml, see the report's section 6). Figures 1 and 2 are not built here.
"""
import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from src.backtest.results import RESULTS, load_run

from . import daily as D
from .metrics import build
from .plots import PLOTS, SERIES, plt, render

TRACKING = ["relative", "monthly_active", "te", "te_realised_source", "active_duration", "active_krd",
            "active_sector", "turnover", "cost"]
RETURN = ["te", "active_sector", "concentration"]
COLOR = {"tracking": SERIES[0], "return": SERIES[1]}
NEUTRAL = "#191919"


def sweep(name: str) -> Path:
    found = sorted((RESULTS / "sweeps").glob(f"*_{name}"))
    if not found:
        raise SystemExit(f"no sweep named {name} under {RESULTS / 'sweeps'}")
    return found[-1]


def one(name: str, pattern: str = "*") -> Path:
    runs = [p for p in sweep(name).glob(pattern) if (p / "run.json").exists()]
    if len(runs) != 1:
        raise SystemExit(f"expected one run matching {pattern} in {sweep(name).name}, found {len(runs)}")
    return runs[0]


def monthly(path: Path) -> pd.DataFrame:
    m = pd.read_parquet(path / "monthly.parquet")
    m.index = pd.to_datetime(m["date"]) if "date" in m else pd.to_datetime(m.index)
    return m


def analytics(path: Path) -> Path:
    """The run's analytics folder, built if missing (same as python -m src.analytics)."""
    out = path / "analytics"
    if not all((out / f"{p.name}.png").exists() for p in PLOTS):
        run = load_run(path)
        mx = build(run, D.daily_paths(run, out))
        for p in PLOTS:
            render(p, mx, out / f"{p.name}.png")
    return out


def _style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", fontsize=12)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.grid(True, color="#e7e7e7")
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)


def frontier(out: Path):
    g = pd.read_csv(sweep("s6t_goal") / "sweep.csv").sort_values("g_annual")
    r = pd.read_csv(sweep("s6r_risk") / "sweep.csv").set_index("risk_tol").loc[["low", "medium", "high"]]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(g.te_ann * 1e4, g.active_ann * 1e4, "-o", color=COLOR["tracking"], lw=2.5, ms=9,
            label="tracking mode, high risk tol, goal 0 to 100 bp")
    for _, x in g.iterrows():
        ax.annotate(f"g={1e4 * x.g_annual:.0f}", (x.te_ann * 1e4, x.active_ann * 1e4), xytext=(8, -4),
                    textcoords="offset points", color="#666666")
    ax.plot(r.te_ann * 1e4, r.active_ann * 1e4, "-s", color=COLOR["return"], lw=2.5, ms=9,
            label="return mode, low / medium / high")
    for k, x in r.iterrows():
        ax.annotate(k, (x.te_ann * 1e4, x.active_ann * 1e4), xytext=(8, -4), textcoords="offset points",
                    color="#666666")
    ax.set_ylim(0, None)
    _style(ax, "Realized tracking error vs active return", "realized TE, monthly (bp/yr)", "active return (bp/yr)")
    ax.legend(loc="upper left", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "frontier.png", dpi=110); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot([0, 100], [0, 100], "--", color=NEUTRAL, lw=1.5, label="goal met exactly")
    ax.plot(g.g_annual * 1e4, g.active_ann * 1e4, "-o", color=COLOR["tracking"], lw=2.5, ms=9,
            label="achieved")
    ax.set(xlim=(-5, 105), ylim=(-5, 105))
    _style(ax, "Achieved vs target active return, tracking mode, high risk tolerance", "target active return g (bp/yr)",
           "achieved active return (bp/yr)")
    ax.legend(loc="upper left", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "goal_attainment.png", dpi=110); plt.close(fig)


def _wealth(r: pd.Series) -> pd.Series:
    """Growth of 1 from monthly returns. Return k is measured to the next rebalance, the last one to the month-end
    after, and the path starts at 1 on the first rebalance."""
    ends = r.index[1:].append(pd.DatetimeIndex([r.index[-1] + pd.offsets.MonthEnd(0) + pd.offsets.MonthEnd(1)]))
    return pd.concat([pd.Series([1.0], index=r.index[:1]), (1 + r).cumprod().set_axis(ends)])


def baselines(out: Path):
    """wealth.png: monthly cumulative active return of the five test-window portfolios. Portfolios take matplotlib's
    default colour cycle (C0 to C4)."""
    R = {
        "top 150": monthly(one("base_test", "*methodtop")),
        "stratified": monthly(one("base_test", "*methodstratified")),
        "tracking, g = 0": monthly(one("base_test_g0")),
        "tracking, g = 50": monthly(one("s6t_base")),
        "return": monthly(one("s6r_risk", "*-medium-*")),
    }
    bench = R["tracking, g = 0"].ret_bench
    for k, m in R.items():
        if not np.allclose(m.ret_bench.values, bench.values):
            raise SystemExit(f"{k} has a different benchmark or window")
    fig, ax = plt.subplots(figsize=(10, 6))
    for i, (k, m) in enumerate(R.items()):
        a = 1e4 * (_wealth(m.active) - 1)
        ax.plot(a.index, a, color=f"C{i}", alpha=0.5, lw=2.5, label=f"{k} ({a.iloc[-1]:+.0f} bp)")
    ax.axhline(0, color="#999999", lw=1)
    _style(ax, "Cumulative active return, test window, monthly", "", "cumulative active return (bp)")
    ax.legend(loc="upper left", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "wealth.png", dpi=110); plt.close(fig)


def stress(out: Path):
    """stress.png: cumulative active return of both modes over 2019-12 to 2020-12."""
    fig, ax = plt.subplots(figsize=(10, 6))
    for mode in ("tracking", "return"):
        a = 1e4 * (_wealth(monthly(one("s6_stress", f"*_{mode}-*")).active) - 1)
        ax.plot(a.index, a, "-o", color=COLOR[mode], lw=2.5, ms=6, label=f"{mode} mode ({a.iloc[-1]:+.0f} bp)")
    ax.axhline(0, color="#999999", lw=1)
    _style(ax, "Cumulative active return, 2019-12 to 2020-12", "", "cumulative active return (bp)")
    ax.legend(loc="lower right", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "stress.png", dpi=110); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(prog="python -m src.analytics.report", description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="deliverables/final_report/final_figures")
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    for prefix, path, names in (("tracking", one("s6t_base"), TRACKING),
                                ("return", one("s6r_risk", "*-medium-*"), RETURN)):
        src = analytics(path)
        for n in names:
            shutil.copy(src / f"{n}.png", out / f"{prefix}_{n}.png")
    frontier(out)
    baselines(out)
    stress(out)
    print(f"saved report figures to {out}")


if __name__ == "__main__":
    main()
