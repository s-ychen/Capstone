"""Investor personality quiz: the landing page of the dashboard, one question per screen.

Five scored questions sort the user into a risk level (Beginner, Intermediate, Advanced = risk_tol low, medium, high);
the rest ask for every other user input of a run, so finishing the quiz fills the whole basic RunConfig:

    question            RunConfig field     widget
    personality 1-5     risk_tol            multiple choice, scored 0-2 each (the user can switch level after)
    bond types          asset_types         pills (multi)
    amount              W                   select slider
    holdings            k_max               select slider
    game plan           mode                radio
    goal                g_annual            slider, capped at IR_MAX x te_cap of the level so the run is feasible
    catch-up            catch_up.on         radio, tracking mode only (the loop ignores it in return mode)
    horizon / start     T, start            slider, select slider (limited by the data's month-ends)

Answers live in q_* session keys; finish() copies them to the b_* keys the sidebar inputs use (and adv_cu), so the
sidebar can still fine-tune them. Solver, estimation and candidate-set settings stay in the Advanced view.
"""
import math

import pandas as pd
import streamlit as st

from src.optimize.presets import IR_MAX, RISK_TOL, WARMUP

LEVELS = {      # risk_tol -> (name, icon, blurb)
    "low": ("Beginner", ":material/eco:",
            "You like steady and predictable. Your portfolio stays close to the bond index, with tight limits on "
            "duration and sector bets and a cautious read of return forecasts."),
    "medium": ("Intermediate", ":material/explore:",
               "You're okay with some ups and downs. Your portfolio can lean away from the index "
               "within standard limits on duration and sector bets."),
    "high": ("Advanced", ":material/rocket_launch:",
             "You're happy to take swings for a bigger edge. Your portfolio gets twice the room for duration and "
             "sector bets and puts more trust in return forecasts."),
}

# (key, question, options): an option's score is its position, 0 (cautious) to 2 (bold)
PERSONALITY = [
    ("q_p1", "How would you describe your investing experience?", [
        "I'm just getting started",
        "I've invested a bit: index funds, maybe some bonds",
        "I follow markets closely and manage my own portfolio",
    ]),
    ("q_p2", "Bond markets have a rough month and your portfolio slips behind the index. What do you do?", [
        "Lose sleep. I want to stay as close to the index as possible",
        "Shrug. It should even out over time",
        "Smile. It's a chance to position for the rebound",
    ]),
    ("q_p3", "Say bonds earn 4% this year. Where would you be comfortable ending up?", [   # ±te_cap of each level
        "3.75% to 4.25%: stay close to the market",
        "3.5% to 4.5%: a bit of room to do better",
        "3% to 5%: bigger swings for a bigger chance to beat it",
    ]),
    ("q_p4", "A friend brags about a stock gamble that's beating the market. You...", [
        "Stick with my plan. No surprises, please",
        "Look into it and maybe tilt a little",
        "Already on it. I like having a view",
    ]),
    ("q_p5", "How long could you trail the index before you'd want to change course?", [
        "A month or two",
        "About six months",
        "A year or more, if I believe in the plan",
    ]),
]
CUTS = (3, 6)   # total score <= 3 is low, <= 6 medium, else high (max 10)

ASSETS = {"corporate": "Corporate bonds", "treasury": "US Treasuries", "mbs": "Mortgage-backed (MBS)"}
ASSET_HELP = {"corporate": "Loans to companies: more yield, more credit risk.",
              "treasury": "Loans to the US government: the safest bonds.",
              "mbs": "Pools of home loans: yield with prepayment risk."}
AMOUNTS = [10_000, 25_000, 50_000, 100_000, 250_000, 500_000, 1_000_000, 2_500_000, 5_000_000, 10_000_000,
           50_000_000, 100_000_000, 1_000_000_000]
HOLDINGS = [10, 25, 50, 100, 150, 250, 500]
# Minimum lots decide what a portfolio can hold (src.backtest.loop.candidates): a bond is a candidate only if one lot
# is at most half of 1/k_max and at most its benchmark weight + max_active_w (2%). Typical lots in the data: corporate
# $2,000 (72%) or $1,000 (21%), treasury $100, MBS none (frictions.DEFAULT_DENOM $1,000).
LOTS = {"corporate": 1_000, "treasury": 100, "mbs": 1_000}            # smallest common lot, $ face
MIN_W = {"corporate": 100_000, "treasury": 5_000, "mbs": 50_000}      # typical lot / 2%: below this few bonds fit


def max_holdings(W: float, assets) -> int:
    """Most bonds W can spread over with lots of the given types (one lot <= 1 / (2 k_max), 5% price margin)."""
    return int(W / (2.1 * max(LOTS[a] for a in assets)))


def min_amount(assets) -> int:
    return max(MIN_W[a] for a in assets)
MODES = {
    "tracking": ("Steady climber", "Stay close to the index and aim for my target. If I'm on track, keep it calm."),
    "return": ("Edge seeker", "Earn as much extra return as my risk level allows. The target is just a yardstick."),
}


def money(v: float) -> str:
    for div, unit in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if v >= div:
            return f"${v / div:g}{unit}"
    return f"${v:,.0f}"


def month(m: str) -> str:
    return f"{pd.Timestamp(m):%b %Y}"


def _nearest(options: list, v):
    return min(options, key=lambda o: abs(o - v))


def score() -> int:
    ss = st.session_state
    return sum(opts.index(ss[k]) for k, _, opts in PERSONALITY if ss.get(k) in opts)


def scored_level() -> str:
    s = score()
    return "low" if s <= CUTS[0] else "medium" if s <= CUTS[1] else "high"


def goal_cap_bp(level: str) -> float:
    return 1e4 * IR_MAX * RISK_TOL[level]["te_cap"]


def t_max(ends) -> float:
    """Longest horizon in quarter-years that still leaves a start month: N = 12 T <= len(ends) - WARMUP - 1."""
    return min(7.5, math.floor((len(ends) - WARMUP - 1) / 3) / 4)


def start_months(ends, T: float) -> list[str]:
    N = round(12 * T)
    return [f"{d:%Y-%m}" for d in ends[WARMUP: len(ends) - N]]


# ---------- state ----------

def init():
    """Quiz answers default to the sidebar's current values (configs/goal.toml on first load)."""
    ss = st.session_state
    ss.setdefault("quiz_done", False)
    ss.setdefault("quiz_at", "intro")
    for k, _, _ in PERSONALITY:
        ss.setdefault(k, None)
    _prefill(overwrite=False)


def _prefill(overwrite: bool):
    ss = st.session_state
    vals = dict(q_level=ss.b_risk, q_assets=list(ss.b_assets), q_W=_nearest(AMOUNTS, ss.b_W),
                q_kmax=_nearest(HOLDINGS, ss.b_kmax), q_mode=ss.b_mode, q_g=float(ss.b_g), q_cu=bool(ss.adv_cu),
                q_T=float(ss.b_T), q_start=ss.b_start, q_name="")
    for k, v in vals.items():
        if overwrite:
            ss[k] = v
        else:
            ss.setdefault(k, v)


def restart():
    """on_click of Retake the quiz: back to the first question, answers prefilled from the sidebar."""
    _prefill(overwrite=True)
    st.session_state.quiz_done = False
    st.session_state.quiz_at = "intro"


def skip():
    st.session_state.quiz_done = True


def finish():
    """on_click of Build my portfolio: hand the answers to the sidebar inputs and run on the next rerun."""
    ss = st.session_state
    ss.update(b_risk=ss.q_level, b_assets=list(ss.q_assets), b_W=int(ss.q_W), b_kmax=int(ss.q_kmax),
              b_mode=ss.q_mode, b_g=float(ss.q_g), b_T=float(ss.q_T), b_start=ss.q_start, adv_cu=bool(ss.q_cu))
    ss.quiz_done = True
    ss.auto_run = True
    ss.pending_name = ss.q_name.strip()


# ---------- steps ----------

def _band_bars():
    """Q3 visual: where $100,000 ends a 4% market year under each answer, as dollar ranges. Half-widths are the
    te_cap of each level; the picked answer is highlighted and spelled out below."""
    key, _, opts = PERSONALITY[2]
    pick = opts.index(st.session_state[key]) if st.session_state.get(key) in opts else None
    names = ("Stay close", "Some room", "Bigger swings")
    span = 1.25                                          # axis: 4% ± 1.25%
    pos = lambda r: 50 + 50 * (r - 4) / span             # return in % -> left offset in %
    rows = []
    for i, lvl in enumerate(LEVELS):
        w = 1e2 * RISK_TOL[lvl]["te_cap"]
        lo, hi = 100_000 * (1 + (4 - w) / 100), 100_000 * (1 + (4 + w) / 100)
        on = i == pick
        bar = "#e8505b" if on else "rgba(127,127,127,0.30)"
        rows.append(f"""<div style="margin:10px 0;opacity:{1 if on or pick is None else 0.55}">
          <div style="display:flex;justify-content:space-between;font-size:0.85rem;font-weight:{600 if on else 400};
                      font-variant-numeric:tabular-nums;margin-bottom:3px">
            <span>{names[i]}</span><span>${lo:,.0f} to ${hi:,.0f}</span></div>
          <div style="position:relative;height:14px">
            <div style="position:absolute;inset:5px 0;border-radius:2px;background:rgba(127,127,127,0.15)"></div>
            <div style="position:absolute;left:{pos(4 - w)}%;width:{pos(4 + w) - pos(4 - w)}%;height:100%;
                        border-radius:7px;background:{bar}"></div>
            <div style="position:absolute;left:50%;top:-3px;bottom:-3px;width:2px;background:currentColor;
                        opacity:.5"></div>
          </div></div>""")
    st.html(f"""<div style="font-family:inherit">
      <div style="font-size:0.8rem;opacity:.7">Where $100,000 ends the year, most years</div>
      {"".join(rows)}
      <div style="display:flex;justify-content:space-between;font-size:0.72rem;opacity:.6">
        <span>3%</span><span>market 4%</span><span>5%</span></div></div>""")
    if pick is None:
        st.caption("Pick an answer to see what it means for your money.")
    else:
        w = 1e3 * RISK_TOL[list(LEVELS)[pick]]["te_cap"] * 100
        st.caption(rf"If the market makes \$4,000 on \$100,000, you'd usually make between \${4000 - w:,.0f} and "
                   rf"\${4000 + w:,.0f}. About 1 year in 3 lands outside that range.")


EXTRAS = {"q_p3": _band_bars}     # extra content under a personality question


def _personality(i: int):
    key, q, opts = PERSONALITY[i]

    def step(ends) -> bool:
        st.markdown(f"### {q}")
        st.radio(q, opts, key=key, label_visibility="collapsed")
        if key in EXTRAS:
            EXTRAS[key]()
        return st.session_state[key] is not None
    return step


def _intro(ends) -> bool:
    st.markdown("## What kind of bond investor are you?")
    st.markdown("Answer a few quick questions and we'll build a bond portfolio around you, then replay it through "
                "real market history to show how it would have done against the bond index.")
    st.caption(f"{len(PERSONALITY)} personality questions, then a few about your plan.")
    return True


def _reveal(ends) -> bool:
    ss = st.session_state
    auto = scored_level()
    name, icon, blurb = LEVELS[ss.q_level]
    st.caption("Your investor personality")
    st.markdown(f"## {icon} {name}")
    st.markdown(blurb)
    r = RISK_TOL[ss.q_level]
    st.caption(f"Tracking error cap {1e4 * r['te_cap']:.0f} bp/yr · exposure limits ×{r['tol_scale']:g} · "
               f"forecast caution ε₂ = {r['eps2']:g} · goals up to {goal_cap_bp(ss.q_level):.0f} bp/yr")
    st.segmented_control("Not quite you? Pick another level.", list(LEVELS), key="q_level", required=True,
                         format_func=lambda k: LEVELS[k][0] + (" (your result)" if k == auto else ""))
    return True


def _assets(ends) -> bool:
    ss = st.session_state
    st.markdown("### Which kinds of bonds would you like to own?")
    st.pills("Bond types", list(ASSETS), key="q_assets", selection_mode="multi", format_func=ASSETS.get,
             label_visibility="collapsed")
    for a in ss.q_assets:
        st.caption(f"**{ASSETS[a]}**: {ASSET_HELP[a]}")
    st.caption("Your benchmark is the AGG index restricted to these types.")
    if not ss.q_assets:
        st.warning("Pick at least one.")
    return bool(ss.q_assets)


def _amount(ends) -> bool:
    st.markdown("### How much are you investing?")
    st.select_slider("Amount", AMOUNTS, key="q_W", format_func=money, label_visibility="collapsed")
    ss = st.session_state
    need = min_amount(ss.q_assets)
    if ss.q_W < need:
        kinds = ", ".join(ASSETS[a].lower() for a in ss.q_assets if MIN_W[a] > ss.q_W)
        st.warning(f"Bonds trade in minimum lots, and {kinds} need at least {money(need)} to build a portfolio. "
                   "Pick a larger amount, or go back and choose US Treasuries only.", icon=":material/warning:")
        return False
    st.caption(f"Bonds trade in minimum lots: at {money(ss.q_W)} you can spread over up to "
               f"{max_holdings(ss.q_W, ss.q_assets):,} different bonds.")
    return True


def _holdings(ends) -> bool:
    ss = st.session_state
    st.markdown("### How many different bonds are you happy to own, at most?")
    cap = max_holdings(ss.q_W, ss.q_assets)
    opts = [h for h in HOLDINGS if h <= cap] or HOLDINGS[:1]
    if ss.q_kmax not in opts:
        ss.q_kmax = max(h for h in opts if h <= max(ss.q_kmax, opts[0]))
    if len(opts) > 1:
        st.select_slider("Max bonds", opts, key="q_kmax", format_func=lambda v: f"{v} bonds",
                         label_visibility="collapsed")
    else:
        st.markdown(f"**{opts[0]} bonds**")
    if opts[-1] < HOLDINGS[-1]:
        st.caption(f"Minimum lot sizes limit {money(ss.q_W)} to about {cap:,} bonds.")
    k = ss.q_kmax
    st.caption("A focused portfolio: simple to follow, but it drifts further from the index." if k <= 25 else
               "A balanced mix of simplicity and closeness to the index." if k <= 100 else
               "A broad portfolio that can follow the index closely.")
    return True


def _mode(ends) -> bool:
    st.markdown("### What's your game plan?")
    st.radio("Mode", list(MODES), key="q_mode", format_func=lambda m: MODES[m][0],
             captions=[MODES[m][1] for m in MODES], label_visibility="collapsed")
    return True


def _goal(ends) -> bool:
    ss = st.session_state
    cap = goal_cap_bp(ss.q_level)
    ss.q_g = min(max(float(ss.q_g), 0.0), cap)
    st.markdown("### How much do you want to beat the index by each year?")
    st.slider("Goal (bp / year)", 0.0, cap, step=5.0, key="q_g", format="%.0f bp", label_visibility="collapsed")
    g = ss.q_g
    st.caption(f"{g / 100:.2f}% a year, about {money(g / 1e4 * ss.q_W)} a year on {money(ss.q_W)}. "
               f"As a{'n' if ss.q_level != 'low' else ''} {LEVELS[ss.q_level][0]} you can aim for up to "
               f"{cap:.0f} bp: beating the index by more than your risk budget is rarely sustainable.")
    if ss.q_mode == "return":
        st.caption("As an edge seeker you go for as much as your level allows. This is the bar you're measured against.")
    return True


def _catch_up(cap: float):
    def step(ends) -> bool:
        st.markdown("### If you fall behind your target, should the portfolio push harder to catch up?")
        st.radio("Catch-up", [True, False], key="q_cu", label_visibility="collapsed",
                 format_func=lambda v: "Yes, push to catch up" if v else "No, keep a steady pace",
                 captions=[f"Each month it re-aims at the rate that still reaches your goal, up to {cap:g}× the "
                           "usual monthly target.", "The monthly target stays the same whatever happened before."])
        return True
    return step


def _horizon(ends) -> bool:
    ss = st.session_state
    hi = t_max(ends)
    ss.q_T = min(max(float(ss.q_T), 0.25), hi)
    st.markdown("### How long do you plan to stay invested?")
    st.slider("Years", 0.25, hi, step=0.25, key="q_T", format="%.2f years", label_visibility="collapsed")
    st.caption(f"Rebalanced every month: {round(12 * ss.q_T)} rebalances.")
    months = start_months(ends, ss.q_T)
    if ss.q_start not in months:
        ss.q_start = months[-1] if ss.q_start > months[-1] else months[0]
    st.markdown("### Pick a moment in history to start")
    st.select_slider("Start", months, key="q_start", format_func=month, label_visibility="collapsed")
    end = ends[WARMUP + months.index(ss.q_start) + round(12 * ss.q_T)]     # the month-end the last return runs to
    st.caption(f"We replay real markets from {month(ss.q_start)} to {end:%b %Y}. Data allows starts from "
               f"{month(months[0])} to {month(months[-1])} at this length.")
    return True


def _summary(ends, name_error) -> bool:
    ss = st.session_state
    lvl = ss.q_level
    rows = [
        ("Investor level", f"{LEVELS[lvl][0]}", f"risk_tol = {lvl}"),
        ("Bonds", ", ".join(ASSETS[a] for a in ss.q_assets), f"asset_types = {', '.join(ss.q_assets)}"),
        ("Investing", money(ss.q_W), f"W = {ss.q_W:,}"),
        ("At most", f"{ss.q_kmax} bonds", f"k_max = {ss.q_kmax}"),
        ("Game plan", MODES[ss.q_mode][0], f"mode = {ss.q_mode}"),
        ("Goal", f"beat the index by {ss.q_g:.0f} bp/yr", f"g_annual = {ss.q_g / 1e4:g}"),
    ]
    if ss.q_mode == "tracking":
        rows.append(("If behind", "push to catch up" if ss.q_cu else "steady pace", f"catch_up.on = {ss.q_cu}"))
    rows.append(("Journey", f"{ss.q_T:g} years from {month(ss.q_start)}", f"T = {ss.q_T:g}, start = {ss.q_start}"))
    st.markdown(f"## {LEVELS[lvl][1]} Your plan")
    st.dataframe(pd.DataFrame(rows, columns=["", "Your answer", "Model input"]).set_index(""), width="stretch")
    st.text_input("Name this portfolio (optional)", key="q_name", max_chars=40, placeholder="e.g. My first bonds")
    err = name_error(ss.q_name.strip())
    if err:
        st.error(err)
    st.caption("You can fine-tune any answer later in the sidebar.")
    return not err


def steps(cu_cap: float, name_error) -> list[tuple[str, str, object]]:
    """(name, section, render) in order. The catch-up step exists only in tracking mode."""
    out = [("intro", "", _intro)]
    out += [(f"p{i + 1}", "Your personality", _personality(i)) for i in range(len(PERSONALITY))]
    out += [("reveal", "Your personality", _reveal),
            ("assets", "Your portfolio", _assets), ("amount", "Your portfolio", _amount),
            ("holdings", "Your portfolio", _holdings),
            ("mode", "Your plan", _mode), ("goal", "Your plan", _goal)]
    if st.session_state.q_mode == "tracking":
        out.append(("catch_up", "Your plan", _catch_up(cu_cap)))
    out += [("horizon", "Your plan", _horizon), ("summary", "", lambda ends: _summary(ends, name_error))]
    return out


def _go(names: list[str], to: int):
    ss = st.session_state
    if names[to] == "reveal" and ss.quiz_at != "reveal" and names.index(ss.quiz_at) < to:
        ss.q_level = scored_level()        # arriving from the questions: show the scored level
    ss.quiz_at = names[to]


# ---------- page ----------

def render(ends, cu_cap: float, name_error):
    """The quiz in the main area. cu_cap is the catch-up cap of the base config, name_error validates run names."""
    ss = st.session_state
    st.sidebar.button("Skip the quiz", on_click=skip, width="stretch",
                      help="Go straight to the sidebar inputs.")
    all_steps = steps(cu_cap, name_error)
    names = [n for n, _, _ in all_steps]
    if ss.quiz_at not in names:
        ss.quiz_at = "intro"
    i = names.index(ss.quiz_at)
    _, section, fn = all_steps[i]

    _, mid, _ = st.columns([1, 3, 1])
    with mid:
        st.progress(i / (len(names) - 1), text=section or ("Ready" if i else "GoalPath-Bond"))
        with st.container(border=True):
            ok = fn(ends)
        back, nxt = st.columns(2)
        if i > 0:
            back.button("Back", on_click=_go, args=(names, i - 1), width="stretch", icon=":material/arrow_back:")
        if names[i] == "summary":
            nxt.button("Build my portfolio", type="primary", on_click=finish, width="stretch",
                       disabled=not ok, icon=":material/play_arrow:")
        else:
            nxt.button("Start" if i == 0 else "Next", type="primary", on_click=_go, args=(names, i + 1),
                       disabled=not ok, width="stretch", icon=":material/arrow_forward:")


def profile():
    """Sidebar card once the quiz is done: the level and plan, with a retake button."""
    ss = st.session_state
    name, icon, _ = LEVELS[ss.b_risk]
    with st.sidebar.container(border=True):
        st.markdown(f"**{icon} {name} investor**")
        plan = MODES[ss.b_mode][0].lower()
        st.caption(f"{plan} · goal {ss.b_g:g} bp/yr · {money(ss.b_W)} · {ss.b_T:g} yrs from {month(ss.b_start)}")
        st.button("Retake the quiz", on_click=restart, width="stretch", icon=":material/quiz:")
