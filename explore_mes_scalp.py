"""
explore_mes_scalp.py -- STEP 0 of the exit lab (user, 2026-12-04: a higher-frequency $0.40-0.60 SPY-move target with short
hold limits, on MES). Base rates from RANDOM entries -- the bar any entry signal has to clear -- before any entry or exit
is engineered. Descriptive.

PATH     SPY's last price per 15 seconds from the option tape (explore_breach_patterns.path), 09:30-16:00, 2023-10-26 ..
         2026-11-13. $1.00 of SPY ~= 10 ES points ~= $50 on one MES ($5 per ES point), so P&L is in SPY dollars x $50 / MES.
ENTRIES  every 5 minutes 09:35 .. 15:30, LONG and SHORT (both) -- random with respect to any signal.
GRID     target T $0.30 / 0.40 / 0.50 / 0.60 / 0.80; stop X $0.20 / 0.30 / 0.40 / 0.50 / 0.60 / 0.80; time limit N 2 / 5 /
         10 / 20 minutes (exit at the price then). First of target / stop / time on the 15-second path; a stop books the
         price where it triggered (it can be past the stop -- a market exit), a target books the limit.
COSTS    (MES, conservative retail) fees $0.62 per side; entry at market +1 tick (0.25 ES pt = $0.025 SPY); stop and time
         exits -1 tick; a limit TARGET counts only when price trades ONE TICK THROUGH it (no slip). Net per trade =
         gross - $1.24 fees - ticks x $1.25.
NULL     8 random walks per session: the day's own 15-second moves with their signs flipped at random (same volatility
         clock, no structure) -- does real SPY at this scale behave differently from noise?
RESULT 2026-12-04 (757 sessions, 109k random entries per cell): real SPY at this scale = a random walk (real minus null
  gross per trade: median -$0.02, all 120 cells within +-$0.12). Every cell loses $3.9-5.5 per MES trade NET: fees + ticks
  $2.5-3.7 plus the frictions of a tick-through target and stops that trigger past their price (~$1). A $0.50 target is
  slow: within 10 min it is hit first on ~18-24% of entries. Break-even needs a big ENTRY edge, e.g. T $0.50 / X $0.30 /
  10 min: target first 20% -> 34% needed (+14 pts; each point ~$0.34); T 0.60 / X 0.40 / 20 min: 25% -> 37%.
  (A first pass booked stops at the stop price even when price jumped past it -- flattered tight stops; fixed same day.)
"""
from __future__ import annotations

import datetime as dt
import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
import explore_breach_patterns as E      # noqa: E402

CACHE = os.path.join("_cue_cache", "mes_scalp.pkl")
TARGETS = (0.30, 0.40, 0.50, 0.60, 0.80)
STOPS = (0.20, 0.30, 0.40, 0.50, 0.60, 0.80)
LIMITS = (2, 5, 10, 20)
TICK = 0.025                       # one ES tick in SPY dollars
FEES = 1.24                        # $ per MES round trip
PER = 50.0                         # $ per SPY dollar per MES
N_NULL = 8
H = 20 * 60 // E.BAR               # 20 minutes of 15-second bars


def score(c, rng=None):
    """{(T, X, N): [sum_net, sum_gross, n, n_target, n_stop]} over every entry of one path."""
    out = {}
    starts = [(34200 + 5 * 60 + 300 * k - 34200) // E.BAR for k in range(72)]       # 09:35, 09:40, ... 15:30
    starts = [s for s in starts if s + H < len(c)]
    if not starts:
        return out
    M = np.array([c[s + 1:s + 1 + H] - c[s] for s in starts])                      # long moves; short = -M
    for side in (1, -1):
        mv = side * M
        for N in LIMITS:
            n = N * 60 // E.BAR
            w = mv[:, :n]
            for T in TARGETS:
                hitT = w >= T + TICK                                               # a tick through the limit
                iT = np.where(hitT.any(1), hitT.argmax(1), 10 ** 6)
                for X in STOPS:
                    hitX = w <= -X
                    iX = np.where(hitX.any(1), hitX.argmax(1), 10 ** 6)
                    tgt = iT < iX
                    stp = (iX < iT)
                    # a stop is a MARKET exit once triggered: it books the price where it triggered (can be past -X
                    # when price jumps between 15-second snapshots); a target is a resting limit and books T
                    stop_px = np.take_along_axis(w, np.minimum(iX, w.shape[1] - 1)[:, None], 1)[:, 0]
                    gross = np.where(tgt, T, np.where(stp, np.minimum(stop_px, -X), w[:, -1]))
                    ticks = np.where(tgt, 1, 2)                                     # entry tick (+ exit tick unless target)
                    net = gross * PER - FEES - ticks * TICK * PER
                    k = (T, X, N)
                    a = out.setdefault(k, np.zeros(5))
                    a += (net.sum(), (gross * PER).sum(), len(net), tgt.sum(), stp.sum())
    return out


def one_day(day):
    P = E.path(day)
    c = P.get("SPY")
    if c is None:
        return day, {}, {}
    real = score(c)
    rng = np.random.default_rng(int(day.strftime("%Y%m%d")))
    steps = np.diff(c)
    null = {}
    for _ in range(N_NULL):
        w = np.r_[c[0], c[0] + np.cumsum(steps * rng.choice([-1.0, 1.0], len(steps)))]
        for k, v in score(w).items():
            null.setdefault(k, np.zeros(5))
            null[k] += v
    return day, real, null


def build():
    days = sorted(dt.date.fromisoformat(p.split("date=")[1][:10]) for p in glob.glob("lake/silver/trades-core/date=*"))
    days = [d for d in days if d <= dt.date(2026, 11, 13)]
    print(f"building: {len(days)} sessions", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for day, real, null in ex.map(one_day, days, chunksize=4):
            for kind, dd in (("REAL", real), ("NULL", null)):
                for (T, X, N), v in dd.items():
                    rows.append(dict(day=day, kind=kind, T=T, X=X, N=N, net=v[0], gross=v[1], n=v[2], nt=v[3], ns=v[4]))
    df = pd.DataFrame(rows)
    os.makedirs("_cue_cache", exist_ok=True)
    df.to_pickle(CACHE)
    return df


def main():
    df = build() if ("--rebuild" in sys.argv or not os.path.exists(CACHE)) else pd.read_pickle(CACHE)
    g = df.groupby(["kind", "T", "X", "N"])[["net", "gross", "n", "nt", "ns"]].sum().reset_index()
    g["net_tr"], g["gross_tr"] = g.net / g.n, g.gross / g.n
    g["p_t"], g["p_s"] = g.nt / g.n * 100, g.ns / g.n * 100
    R, Nl = g[g.kind == "REAL"].set_index(["T", "X", "N"]), g[g.kind == "NULL"].set_index(["T", "X", "N"])
    print(f"{df.day.nunique()} sessions; {int(R.n.iloc[0]):,} random entries per cell (long + short); $ per MES per trade")
    print(f"cost per round trip: ${FEES:.2f} fees + 1-2 ticks (${TICK * PER:.2f} each) -> ${FEES + TICK * PER:.2f} (target exit) "
          f"to ${FEES + 2 * TICK * PER:.2f} (stop / time exit)")
    for N in LIMITS:
        print(f"\n== time limit {N} min: target% / stop% | gross $ | NET $ per trade   [random walk: target% / gross $]")
        print("   T \\ X  " + "".join(f"{x:>31.2f}" for x in STOPS))
        for T in TARGETS:
            row = f"  {T:5.2f}  "
            for X in STOPS:
                r, n = R.loc[(T, X, N)], Nl.loc[(T, X, N)]
                row += f"  {r.p_t:3.0f}/{r.p_s:3.0f} {r.gross_tr:+5.1f} {r.net_tr:+5.1f} [{n.p_t:3.0f}/{n.gross_tr:+4.1f}]"
            print(row)
    best = R.sort_values("net_tr", ascending=False).head(5)
    print("\nbest NET cells (random entries): " + "; ".join(f"T {t} X {x} N {n}m {v.net_tr:+.2f}" for (t, x, n), v in best.iterrows()))
    gap = (R.gross_tr - Nl.gross_tr)
    print(f"real minus random-walk GROSS per trade across all {len(gap)} cells: median {gap.median():+.2f} $, "
          f"range {gap.min():+.2f} .. {gap.max():+.2f}")


if __name__ == "__main__":
    main()
