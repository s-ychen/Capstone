"""Final report figures of one tracking mode run and one return mode run, in the report's style.

    tracking(mx, out)   tracking_{relative, monthly_active, te, te_realised_source, active_duration, active_krd,
                        active_sector, turnover, cost}.png
    returns(mx, out)    return_{te, active_sector, concentration}.png

mx is src.analytics.metrics.build(run, daily). Used by src.reproduce.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

from .metrics import TE_WINDOW_D, TE_WINDOW_M, Metrics

DPI = 300
WIDTH = 6.5  # LaTeX \textwidth in inches
HEIGHT = 2.4
TALL = 2.9  # figures with a legend below the plot, and the KRD heat map
FONT = 8
LW, LW_REF, MS = 1.3, 0.9, 3
SURFACE, INK, MUTED, GRID, AXIS = "#ffffff", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SERIES = [
    "#257de0",
    "#f47230",
    "#00b894",
    "#f2a600",
    "#ee7fac",
    "#008a17",
    "#6a4ce2",
    "#ec4647",
]
PORT = SERIES[0]
SECTOR = dict(
    zip(["treasury", "industrial", "financial", "utility", "mbs_passthrough"], SERIES)
)
OTHER = "#8a8a8a"
DIVERGING = LinearSegmentedColormap.from_list("div", ["#ec4647", "#efefef", "#257de0"])

STYLE = {
    "font.size": FONT,
    "axes.labelsize": FONT,
    "axes.titlesize": FONT + 1,
    "xtick.labelsize": FONT - 0.5,
    "ytick.labelsize": FONT - 0.5,
    "legend.fontsize": FONT - 0.5,
    "legend.frameon": False,
    "axes.labelcolor": MUTED,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "lines.linewidth": LW,
}


def _axes(ylabel, height=HEIGHT):
    fig, ax = plt.subplots(figsize=(WIDTH, height), layout="constrained")
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0)
    ax.tick_params(axis="x", which="both", length=3, color=AXIS)
    ax.tick_params(axis="x", which="minor", length=1.5)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_minor_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    for k, sp in ax.spines.items():
        sp.set_visible(k == "bottom")
        sp.set_color(AXIS)
    return fig, ax


def _zero(ax):
    ax.axhline(0, color=AXIS, lw=0.8, zorder=1)


def _bars(ax, x, y, bottom=None, **kw):
    ax.bar(x, y, width=22, bottom=bottom, edgecolor=SURFACE, linewidth=0.5, **kw)


def _legend_below(fig, ax, ncol):
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=ncol)


def _save(fig, out: Path, name: str):
    fig.savefig(out / f"{name}.png", dpi=DPI)
    plt.close(fig)


def _label(k):
    return k.replace("_", " ")


def _te(mx: Metrics, out: Path, name: str):
    fig, ax = _axes("TE (bp/yr)")
    m, d = mx.monthly, mx.daily
    ax.step(
        m.index,
        1e4 * m.te_fcst_ann,
        where="post",
        color=SERIES[1],
        label="Ex-ante (optimizer)",
    )
    ax.plot(
        d.index,
        1e4 * d.te_roll,
        color=PORT,
        label=f"Realized, daily, rolling {TE_WINDOW_D} days",
    )
    ax.plot(
        mx.te_roll_m.index,
        1e4 * mx.te_roll_m,
        color=SERIES[2],
        label=f"Realized, monthly, rolling {TE_WINDOW_M} months",
    )
    if m.te_cap_ann.notna().any():
        ax.step(
            m.index,
            1e4 * m.te_cap_ann,
            where="post",
            color=INK,
            lw=LW_REF,
            ls="--",
            label="Cap",
        )
    ax.set_ylim(0, 1.3 * ax.get_ylim()[1])
    ax.legend(loc="upper left", ncol=2)
    _save(fig, out, name)


def _active_sector(mx: Metrics, out: Path, name: str):
    fig, ax = _axes("Active weight (pct points)", TALL)
    w = mx.sectors.pivot(index="date", columns="sector", values="w_active")
    present = set(w.columns)
    _zero(ax)
    for k in [k for k in SECTOR if k in present] + sorted(present - set(SECTOR)):
        ax.plot(w.index, 100 * w[k], color=SECTOR.get(k, OTHER), label=_label(k))
    _legend_below(fig, ax, ncol=5)
    _save(fig, out, name)


def tracking(mx: Metrics, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        m, d = mx.monthly, mx.daily

        fig, ax = _axes("Active return (bp)")
        _zero(ax)
        ax.plot(d.index, 1e4 * d.goal, color=INK, lw=LW_REF, ls="--", label="Goal path")
        ax.plot(d.index, 1e4 * d.rel, color=PORT, label="Portfolio vs benchmark")
        ax.legend(loc="upper left")
        _save(fig, out, "tracking_relative")

        fig, ax = _axes("Active return (bp/month)", TALL)
        _zero(ax)
        _bars(
            ax,
            m.index,
            1e4 * m.active,
            color=PORT,
            label="Realized active return (net)",
        )
        ax.step(
            m.index,
            1e4 * m.goal_req,
            where="mid",
            color=INK,
            lw=LW_REF,
            ls="--",
            label="Required (catch-up goal)",
        )
        _legend_below(fig, ax, ncol=2)
        _save(fig, out, "tracking_monthly_active")

        _te(mx, out, "tracking_te")

        fig, ax = _axes("TE (bp/yr)", TALL)
        s = mx.real_src
        pos, neg = np.zeros(len(s)), np.zeros(len(s))
        for c in s:
            v = s[c].fillna(0).to_numpy()
            _bars(
                ax,
                s.index,
                1e4 * v,
                bottom=1e4 * np.where(v >= 0, pos, neg),
                color=SECTOR.get(c, OTHER),
                label=_label(c),
            )
            pos += np.where(v >= 0, v, 0)
            neg += np.where(v < 0, v, 0)
        ax.plot(
            mx.te_roll_m.index,
            1e4 * mx.te_roll_m,
            color=INK,
            lw=LW_REF,
            ls="--",
            label="Realized TE (monthly)",
        )
        _zero(ax)
        _legend_below(fig, ax, ncol=4)
        _save(fig, out, "tracking_te_realised_source")

        fig, ax = _axes("Active duration (years)")
        dD = mx.run.meta["settings"]["delta_D"]
        _zero(ax)
        for i, v in enumerate((-dD, dD)):
            ax.axhline(
                v,
                color=INK,
                lw=LW_REF,
                ls="--",
                label=r"Bound $\pm\delta_D$" if i else None,
            )
        ax.plot(
            m.index,
            m.act_D,
            color=PORT,
            marker="o",
            ms=MS,
            mec=SURFACE,
            mew=0.5,
            label="Active duration",
        )
        ax.set_ylim(-1.5 * dD, 1.5 * dD)
        ax.legend(loc="upper left", ncol=2)
        _save(fig, out, "tracking_active_duration")

        fig, ax = _axes("Key-rate tenor", TALL)
        cols = [c for c in m if c.startswith("act_krd_")]
        z = m[cols].to_numpy().T
        lim = np.nanmax(np.abs(z)) or 1.0
        x = mdates.date2num(m.index)
        edges = np.r_[
            x[0] - (x[1] - x[0]) / 2, (x[1:] + x[:-1]) / 2, x[-1] + (x[-1] - x[-2]) / 2
        ]
        im = ax.pcolormesh(
            edges,
            np.arange(len(cols) + 1),
            z,
            cmap=DIVERGING,
            norm=TwoSlopeNorm(0, -lim, lim),
            edgecolors=SURFACE,
            linewidth=0.3,
        )
        ax.set_yticks(np.arange(len(cols)) + 0.5, [c[8:].upper() for c in cols])
        ax.grid(False)
        cb = fig.colorbar(im, ax=ax, pad=0.01, aspect=25)
        cb.set_label("Active KRD (years)", color=MUTED)
        cb.outline.set_visible(False)
        cb.ax.tick_params(colors=MUTED, length=0)
        _save(fig, out, "tracking_active_krd")

        _active_sector(mx, out, "tracking_active_sector")

        fig, ax = _axes("Bought (% of portfolio)")
        t = m.iloc[1:]  # the first month buys the whole portfolio from cash
        _bars(ax, t.index, 100 * t.turnover, color=PORT)
        _save(fig, out, "tracking_turnover")

        fig, ax = _axes("Cost (bp)")
        trade = 1 - (1 - m.cost) / (1 - m.exit_cost)
        _bars(ax, m.index, 1e4 * trade, color=PORT, label="Rebalance trades")
        _bars(
            ax,
            m.index,
            1e4 * m.exit_cost,
            bottom=1e4 * trade,
            color=SERIES[1],
            label="Forced sales (index exits)",
        )
        ax.legend(loc="upper left")
        _save(fig, out, "tracking_cost")


def returns(mx: Metrics, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        _te(mx, out, "return_te")
        _active_sector(mx, out, "return_active_sector")

        fig, ax = _axes("Share (%)", TALL)
        c = mx.conc
        for (col, name), color in zip(
            [
                ("top1", "Largest weight"),
                ("top10", "Top 10 weights"),
                ("coverage", "Benchmark weight in held names"),
            ],
            SERIES,
        ):
            ax.plot(c.index, 100 * c[col], color=color, label=name)
        ax.plot(
            mx.monthly.index,
            100 * mx.monthly.active_share,
            color=INK,
            lw=LW_REF,
            ls="--",
            label="Active share",
        )
        ax.set_ylim(0, 100)
        _legend_below(fig, ax, ncol=4)
        _save(fig, out, "return_concentration")
