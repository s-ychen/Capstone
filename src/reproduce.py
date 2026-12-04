"""Reproduce the final report's main results: Table 11 (section 6.1) and the tracking and return mode figures.

    uv run python -m src.reproduce [--out results/reproduce] [--no-figures]

Runs four backtests from configs/goal.toml (tracking and return mode, medium risk tolerance, on the training window
2018-03 to 2019-11 and the test window 2021-01 to 2025-11), prints Table 11 next to the report's values, and checks
they match at the precision printed. Writes to --out:

    runs/<name>/        the saved runs (see src/backtest/results.py)
    table11.csv         the table
    figures/            tracking_*.png and return_*.png, from the two test window runs

Needs data/processed (see README). The first run builds the parameter cache under results/cache (about 1 s per
rebalance date); later runs reuse it. Exits 1 if any number differs from the report.
"""

import argparse
import logging
import shutil
import sys
from pathlib import Path

import pandas as pd

from src.backtest import Context, RunConfig, run
from src.backtest.results import RESULTS

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "goal.toml"
TRAIN = dict(start="2018-03", T=1.75)  # 21 rebalances, 2018-03-29 to 2019-11-29
RUNS = {  # name -> changes to configs/goal.toml (test window, tracking, g = 50 bp)
    "tracking_train": TRAIN,
    "return_train": dict(mode="return", g_annual=0.0, **TRAIN),
    "tracking_test": {},
    "return_test": dict(mode="return", g_annual=0.0),
}

# row -> (summary value at the printed precision, format)
ROWS = {
    "cumulative return, portfolio (%)": (
        lambda s: round(100 * s["cum_port"], 2),
        "{:.2f}",
    ),
    "cumulative return, benchmark (%)": (
        lambda s: round(100 * s["cum_bench"], 2),
        "{:.2f}",
    ),
    "active return (bp/yr)": (lambda s: round(1e4 * s["active_ann"], 1), "{:.1f}"),
    "goal met": (
        lambda s: ("yes" if s["goal_met"] else "no") if s["goal_ann"] > 0 else "n/a",
        "{}",
    ),
    "realized TE, monthly (bp/yr)": (lambda s: round(1e4 * s["te_ann"], 1), "{:.1f}"),
    "ex-ante TE, average (bp/yr)": (
        lambda s: round(1e4 * s["te_fcst_ann_avg"], 1),
        "{:.1f}",
    ),
    "realized / ex-ante TE": (
        lambda s: round(s["te_ann"] / s["te_fcst_ann_avg"], 1),
        "{:.1f}",
    ),
    "information ratio": (lambda s: round(s["info_ratio"], 2), "{:.2f}"),
    "hit rate (%)": (lambda s: round(100 * s["hit_rate"]), "{:.0f}"),
    "turnover, average after first month (%)": (
        lambda s: round(100 * s["turnover_avg_ex_first"], 1),
        "{:.1f}",
    ),
    "trading cost, total (bp)": (lambda s: round(s["cost_bp_total"], 1), "{:.1f}"),
}

# Table 11 as printed in the report, columns in RUNS order
REPORT = {
    "tracking_train": [12.25, 10.92, 68.4, "yes", 53.9, 13.7, 3.9, 1.27, 71, 7.5, 15.2],
    "return_train": [12.68, 10.92, 90.4, "n/a", 56.7, 21.2, 2.7, 1.59, 67, 5.9, 7.0],
    "tracking_test": [0.49, -1.66, 44.1, "no", 39.2, 20.7, 1.9, 1.12, 63, 13.5, 42.4],
    "return_test": [3.64, -1.66, 107.3, "n/a", 58.1, 38.4, 1.5, 1.85, 71, 11.4, 34.5],
}


def main():
    ap = argparse.ArgumentParser(
        prog="python -m src.reproduce", description=__doc__.splitlines()[0]
    )
    ap.add_argument("--out", type=Path, default=RESULTS / "reproduce")
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for name in ("gurobipy", "cvxpy"):
        logging.getLogger(name).setLevel(logging.WARNING)

    base = RunConfig.from_toml(CONFIG)
    runs, ctx = {}, None
    for name, changes in RUNS.items():
        cfg = base.with_(**changes)
        if ctx is None or not ctx.fits(cfg):
            ctx = Context(cfg)
        r = run(cfg, ctx, save=False)
        folder = args.out / "runs" / name
        if folder.exists():
            shutil.rmtree(folder)
        r.save(args.out / "runs", name=name)
        runs[name] = r

    ours = pd.DataFrame(
        {k: [f(r.summary) for f, _ in ROWS.values()] for k, r in runs.items()},
        index=list(ROWS),
    )
    report = pd.DataFrame(REPORT, index=list(ROWS))
    ours.to_csv(args.out / "table11.csv")
    show = pd.DataFrame(
        {
            k: [fmt.format(v) for v, (_, fmt) in zip(ours[k], ROWS.values())]
            for k in ours
        },
        index=ours.index,
    )
    print("\nTable 11: tracking and return mode, medium risk tolerance\n")
    print(show.to_string())
    bad = [
        (row, k, ours.at[row, k], report.at[row, k])
        for row in ROWS
        for k in RUNS
        if ours.at[row, k] != report.at[row, k]
    ]
    for row, k, got, want in bad:
        print(f"MISMATCH {k}, {row}: got {got}, report {want}")
    print(
        f"\n{'all' if not bad else len(ROWS) * len(RUNS) - len(bad)} of {len(ROWS) * len(RUNS)} values match "
        f"the report. Saved to {args.out}"
    )

    if not args.no_figures:
        from src.analytics import daily as D
        from src.analytics import figures as F
        from src.analytics.metrics import build

        fig_dir = args.out / "figures"
        for name, draw in (("tracking_test", F.tracking), ("return_test", F.returns)):
            r = runs[name]
            draw(build(r, D.daily_paths(r, r.path / "analytics")), fig_dir)
        print(f"figures saved to {fig_dir}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
