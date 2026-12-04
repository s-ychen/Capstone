"""Rule-based baselines with the same candidate set, k_max and monthly rebalance as the optimizer, no solver.

* "top": the k_max largest candidates by benchmark weight, weighted in proportion to it
* "stratified": cells of sector x duration bucket. k_max names are split across cells in proportion to each cell's
  benchmark weight (largest remainder), the largest candidates in each cell are taken, and each cell is given its
  full benchmark weight, split in proportion to benchmark weight within the cell
"""

import time

import numpy as np

D_EDGES = (3.0, 5.0, 7.0, 10.0)  # duration buckets in years: <3, 3-5, 5-7, 7-10, 10+


def _top(b: np.ndarray, ok: np.ndarray, k: int) -> np.ndarray:
    w = np.zeros(len(b))
    idx = np.flatnonzero(ok)
    pick = idx[np.argsort(-b[idx])[:k]]
    w[pick] = b[pick]
    return w


def _stratified(P, S, b_full: np.ndarray, ok: np.ndarray, k: int) -> np.ndarray:
    q = P.periods[0]
    cell_full = np.char.add(P.sector.astype(str), np.digitize(q.D, D_EDGES).astype(str))
    cell = cell_full[S]
    names = np.unique(cell_full[b_full > 0])
    target = np.array([b_full[cell_full == c].sum() for c in names])
    avail = np.array([(ok & (cell == c)).sum() for c in names])
    # largest remainder allocation of k names, capped by what each cell has
    raw = k * target / target.sum()
    n = np.minimum(np.floor(raw).astype(int), avail)
    for i in np.argsort(-(raw - np.floor(raw))):
        if n.sum() >= k:
            break
        if n[i] < avail[i]:
            n[i] += 1
    while (
        n.sum() < k and (n < avail).any()
    ):  # cells that ran out pass their names to the largest open cells
        n[np.argmax(np.where(n < avail, target, -1))] += 1
    b = b_full[S]
    w = np.zeros(len(S))
    for c, t, m in zip(names, target, n):
        if m == 0:
            continue
        idx = np.flatnonzero(ok & (cell == c))
        pick = idx[np.argsort(-b[idx])[:m]]
        w[pick] = t * b[pick] / b[pick].sum()
    return w


def solve_baseline(P, S, x_init, s):
    from .model import _solution

    t0 = time.time()
    q = P.periods[0]
    b = q.b_hat[S]
    ok = (b > 0) & ~q.exits[S]
    w = (
        _top(b, ok, s.k_max)
        if s.method == "top"
        else _stratified(P, S, q.b_hat, ok, s.k_max)
    )
    w = np.maximum(w, np.where(w > 0, q.ell[S], 0.0))  # minimum lots
    x = w / w.sum()
    d = x - x_init
    return _solution(
        P,
        S,
        [x] * s.H,
        d.clip(0),
        (-d).clip(0),
        x > 0,
        "baseline",
        1.0,
        False,
        t0,
        {"method": s.method},
        s,
    )
