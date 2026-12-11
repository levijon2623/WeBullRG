"""
explore_btc_updown.py -- Polymarket BTC Up/Down 5m / 15m: is the opening minute mispriced, and does the user's trade pay?
(user, 2026-12-11; 4 live wins: bought Up at 22-26c early in the window, sold at 45-60c). DISCOVERY: ODD months only
(collect_btc_updown.py --months odd). LOCAL ONLY -- Polymarket work is never pushed.

PRICE PATH  per window, from every trade: the Up price = price of an Up trade, or 1 - price of a Down trade; per second the
            last trade's value, carried forward. "Side" below = Up or Down, symmetric (Down price = 1 - Up).
Q1 CALIBRATION  at elapsed t (5 / 30 / 60 / 90 / 120 s, mid-window, end - 60 s) the CHEAP side's price (<= 0.5) vs how often it
            WON: win rate - price, by price bin (0-.1 .. .4-.5). The user's claim predicts the early columns are off.
Q2 THE USER'S TRADE  trigger = a side's first trade <= L (0.30 / 0.25) within the first E seconds (60 / 90 / 120); entry = that
            trade's price (fill A, optimistic) or the next trade on that side + 1c (fill B); target u (0.40 / 0.45 / 0.50 / 0.60):
            first trade >= u before end - 10 s = sold at u, else held to resolution (1 or 0). NULL: a fair martingale reaches u
            before settling with probability p / u and the EV is exactly 0 before fees. Fees: taker entry 0.05 p (1 - p) per
            share; exit at u as a resting sell (maker, 0) or a taker (0.05 u (1 - u)).
Q3 HOLD     the same triggers held to resolution: win rate vs entry price, EV after the entry fee.
SPLITS      kind (5m / 15m); 15m by year (2025 vs 2026: fees only from 2026); day-block bootstrap intervals.

RESULT (2026-12-11, odd months; 5m 747 windows 2026-03..11, 15m 1,057 windows 2025-11..2026-11; _btc_updown_odd.txt):
  Q1 the opening minute is NOT mispriced in the dip-buyer's favour: cheap-side win rate - price is ~0 on 15m at every t
     (+-3 pts, CIs span 0); on 5m early cheap sides win LESS than their price (5 s 30-40c -7.3 [-13.6,-0.1]; 60 s 10-20c
     -10.5 [-15.5,-4.2]) -- dips tend to continue, not snap back.
  Q2 the user's trade (dip <= 25/30c in the first 60-120 s, sell at 40-60c, else hold): 5m hit rates 4-11 pts BELOW the
     fair-chance p/u, EV -1.9..-5.3c/share even with a free (maker) exit; 15m about at the null (-6..+5 pts), EV -0.3..-4.5c
     (best cell L .25 E 60 +0.4..+1.3c, n 61, CI +-5c). Taker exits ~0.6c worse.
  Q3 holding the dip to resolution: 5m -0.9..+0.03c, 15m +0.3..+5c, every CI spans 0.
  READ: no edge in the first-minute dip on these markets; 5m dip-buying loses. The user's 4 wins sit inside the
     ~45-55% hit rates. Even months unread.

    python -X utf8 explore_btc_updown.py
"""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict

import numpy as np
import pandas as pd
import polars as pl

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
C = "_btc_updown_cache"
FEE = 0.05
rng = np.random.default_rng(20261211)


def load(kind):
    mp, tp = f"{C}/{kind}_odd_markets.jsonl", f"{C}/{kind}_odd_trades.parquet"
    if not (os.path.exists(mp) and os.path.exists(tp)):
        return None, None
    M = {}
    for l in open(mp):
        m = json.loads(l)
        if m.get("status") == "ok":
            M[m["slug"]] = m
    T = pl.read_parquet(tp).filter(pl.col("slug").is_in(list(M)))
    return M, T


def paths(M, T):
    """slug -> (sec array from window start, up price array) one value per traded second, sorted."""
    T = (T.with_columns(pl.when(pl.col("outcome_index") == 0).then(pl.col("price")).otherwise(1 - pl.col("price")).alias("up"))
         .sort(["slug", "ts"]))
    out = {}
    for (slug,), g in T.group_by(["slug"]):
        m = M[slug]
        s = (g["ts"].to_numpy() - m["start"])
        u = g["up"].to_numpy()
        keep = (s >= 0) & (s <= m["end"] - m["start"])
        if keep.sum() < 10:
            continue
        s, u = s[keep], u[keep]
        # last trade per second
        last = np.r_[s[1:] != s[:-1], True]
        out[slug] = (s[last], u[last])
    return out


def at(s, u, t):
    i = np.searchsorted(s, t, side="right") - 1
    return u[i] if i >= 0 else np.nan


def boot(vals, days, nb=2000):
    vals, days = np.asarray(vals, float), np.asarray(days)
    ud = np.unique(days)
    idx = {d: np.flatnonzero(days == d) for d in ud}
    sums = np.array([vals[idx[d]].sum() for d in ud]); cnts = np.array([len(idx[d]) for d in ud])
    pick = rng.integers(0, len(ud), (nb, len(ud)))
    bs = sums[pick].sum(1) / cnts[pick].sum(1)
    return vals.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def calibration(M, P, kind):
    L = M[next(iter(M))]["end"] - M[next(iter(M))]["start"]
    ts = [5, 30, 60, 90, 120, L // 2, L - 60]
    rows = []
    for slug, (s, u) in P.items():
        win_up = M[slug]["winner"] == "Up"
        day = M[slug]["start"] // 86400
        for t in ts:
            p = at(s, u, t)
            if not (p == p):
                continue
            cheap, won = (p, win_up) if p <= 0.5 else (1 - p, not win_up)
            rows.append((t, cheap, float(won), day))
    D = pd.DataFrame(rows, columns=["t", "p", "won", "day"])
    print(f"\n-- Q1 CALIBRATION {kind}: cheap side's price at elapsed t vs win rate (win - price, pts; n)")
    bins = [0, .1, .2, .3, .4, .5001]
    labs = ["0-10", "10-20", "20-30", "30-40", "40-50"]
    D["bin"] = pd.cut(D.p, bins, labels=labs, include_lowest=True)
    tab = []
    for t in ts:
        r = {"t_s": t}
        for b in labs:
            g = D[(D.t == t) & (D.bin == b)]
            if len(g) >= 30:
                m, lo, hi = boot(g.won - g.p, g.day)
                r[b] = f"{m * 100:+5.1f} [{lo * 100:+.1f},{hi * 100:+.1f}] n{len(g)}"
        tab.append(r)
    tb = pd.DataFrame(tab).set_index("t_s")
    print(tb[[c for c in labs if c in tb.columns]].to_string())
    return D


def trade_sim(M, P, kind):
    L = M[next(iter(M))]["end"] - M[next(iter(M))]["start"]
    rows = []
    for slug, (s, u) in P.items():
        win_up = M[slug]["winner"] == "Up"
        day = M[slug]["start"] // 86400
        yr = pd.Timestamp(M[slug]["start"], unit="s").year
        for side in ("Up", "Down"):
            px = u if side == "Up" else 1 - u
            won = float(win_up == (side == "Up"))
            for Lv in (0.30, 0.25):
                for E in (60, 90, 120):
                    hit = np.flatnonzero((px <= Lv) & (s <= E))
                    if not len(hit):
                        continue
                    i = hit[0]
                    pA = px[i]
                    pB = (px[i + 1] + 0.01) if i + 1 < len(px) else np.nan
                    for u_ in (0.40, 0.45, 0.50, 0.60):
                        later = np.flatnonzero((px[i + 1:] >= u_) & (s[i + 1:] <= L - 10))
                        reached = len(later) > 0
                        for fill, p0 in (("A", pA), ("B", pB)):
                            if not (p0 == p0) or p0 >= u_:
                                continue
                            fee_in = FEE * p0 * (1 - p0)
                            exit_v = u_ if reached else won
                            ev_maker = exit_v - p0 - fee_in
                            ev_taker = ev_maker - (FEE * u_ * (1 - u_) if reached else 0)
                            rows.append(dict(kind=kind, yr=yr, day=day, side=side, L=Lv, E=E, u=u_, fill=fill, p0=p0,
                                             reached=float(reached), null=p0 / u_, won=won, ev_maker=ev_maker,
                                             ev_taker=ev_taker, hold=won - p0 - fee_in, t_in=s[i]))
    return pd.DataFrame(rows)


def report_trades(R, kind):
    print(f"\n-- Q2 USER'S TRADE {kind}: hit rate vs fair-chance p/u, EV per share in cents (maker exit / taker exit), "
          f"Q3 hold-to-resolution EV")
    out = []
    for (Lv, E, u_, fill), g in R.groupby(["L", "E", "u", "fill"]):
        if len(g) < 30:
            continue
        hm, hl, hh = boot(g.reached - g.null, g.day)
        em, el, eh = boot(g.ev_maker, g.day)
        tm = g.ev_taker.mean()
        qm, ql, qh = boot(g.hold, g.day)
        out.append(dict(L=Lv, E=E, u=u_, fill=fill, n=len(g), p0=round(g.p0.mean(), 3), hit=round(g.reached.mean(), 3),
                        p_over_u=round(g.null.mean(), 3), hit_vs_null=f"{hm * 100:+.1f} [{hl * 100:+.1f},{hh * 100:+.1f}]",
                        ev_maker_c=f"{em * 100:+.2f} [{el * 100:+.2f},{eh * 100:+.2f}]", ev_taker_c=round(tm * 100, 2),
                        hold_c=f"{qm * 100:+.2f} [{ql * 100:+.2f},{qh * 100:+.2f}]"))
    print(pd.DataFrame(out).to_string(index=False))


def main():
    pd.set_option("display.width", 250)
    for kind in ("5m", "15m"):
        M, T = load(kind)
        if M is None:
            print(kind, "not collected yet"); continue
        P = paths(M, T)
        days = {M[s]["start"] // 86400 for s in P}
        print(f"\n{'=' * 110}\n{kind}: {len(P)} windows with trades on {len(days)} days "
              f"({pd.Timestamp(min(M[s]['start'] for s in P), unit='s').date()} .. "
              f"{pd.Timestamp(max(M[s]['start'] for s in P), unit='s').date()}); Up won {np.mean([M[s]['winner'] == 'Up' for s in P]):.3f}")
        calibration(M, P, kind)
        R = trade_sim(M, P, kind)
        report_trades(R, kind)
        if kind == "15m":
            for yr, g in R[(R.fill == "A") & (R.L == 0.30) & (R.E == 60)].groupby("yr"):
                print(f"   15m {yr}: L .30 E 60 fill A  n {len(g)}  maker EV {g.ev_maker.mean() * 100:+.2f}c  hold {g.hold.mean() * 100:+.2f}c")
        R.to_pickle(f"{C}/{kind}_odd_trades_sim.pkl")


if __name__ == "__main__":
    main()
