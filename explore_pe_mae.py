"""
explore_pe_mae.py -- adverse excursion of the user's underdogs (user, 2026-12-06). LOCAL ONLY. ODD MONTHS ONLY.

Underdogs priced 0.40-0.50 at the listed start, >= $200k games, trade paths after the first play (as pe_features.py).
MAE = entry p - lowest in-game print, in cents. Split by eventual winners / losers, and the dip BEFORE the resting
sell (0.55 / 0.58) fills -- the part a stop has to survive. Then the user's rule with a stop: resting sell at u (maker,
free); stop = sell on the first print <= s, filled at that print - 0.5c half spread - taker fee 0.0695 p(1-p).
Null reminder: on a fair price a stop changes nothing in expectation ((p - s) / (u - s) fills); it trades many small
losses for fewer full ones.

    python -X utf8 explore_pe_mae.py
"""
from __future__ import annotations

import datetime as dt
import json

import numpy as np
import pandas as pd

from explore_probability_expansion import CACHE, VMIN, FEE_RATE, HALF_SPREAD, bad_starts
from pe_features import keep_day, load, minute_price_at

STOPS = (None, 0.35, 0.30, 0.25, 0.20, 0.15)
SELLS = (0.55, 0.58)


def paths(months="odd"):
    mk, ctx = load()
    bad = bad_starts()
    prices = {}
    for line in open(f"{CACHE}/prices.jsonl"):
        g = json.loads(line)
        if g["id"] in ctx:
            prices[g["id"]] = g
    out = []
    for line in open(f"{CACHE}/trades_all.jsonl"):
        tr = json.loads(line)
        gid = tr["id"]
        if gid not in ctx or gid in bad or gid not in prices:
            continue
        g, c, m = prices[gid], ctx[gid], mk[gid]
        if float(g["volume"] or 0) < VMIN or not all(g["hist"]):
            continue
        day = dt.datetime.fromtimestamp(g["t0"], dt.timezone.utc).date()
        if not keep_day(day, months):
            continue
        won = [float(x) for x in json.loads(m["outcomePrices"])]
        if sorted(won) != [0.0, 1.0]:
            continue
        play_ts = sorted(p[0] for p in c["plays"])
        t_first, dur = play_ts[0], max(play_ts[-1] - play_ts[0], 1.0)
        for oi in (0, 1):
            p = minute_price_at(g["hist"][oi], g["t0"])
            if not (0.40 <= p < 0.50):
                continue
            P, T = [], []
            for ts, x, sz in sorted((ts, pr if o == oi else 1 - pr, sz) for ts, pr, sz, sd, o, tx in tr["trades"]):
                if ts <= t_first:
                    continue
                P.append(x); T.append(ts)
                if x >= 0.99 or x <= 0.01:
                    break
            if len(P) < 5:
                continue
            out.append(dict(id=gid, day=day, league=c["league"], p=p, win=won[oi], P=np.array(P),
                            prog=(np.array(T) - t_first) / dur))
    return out


def stats(rows):
    recs = []
    for r in rows:
        P, p, win = r["P"], r["p"], r["win"]
        imin = int(np.argmin(P))
        rec = dict(league=r["league"], day=r["day"], p=p, win=win, mae=(p - P.min()) * 100, prog_at_min=r["prog"][imin])
        for u in SELLS:
            hit = np.nonzero(P >= u)[0]
            tag = f"u{int(u * 100)}"
            rec[f"{tag}_touch"] = len(hit) > 0
            pre = P[:hit[0] + 1] if len(hit) else P
            rec[f"{tag}_mae_pre"] = (p - pre.min()) * 100        # dip before the sell fills (whole game if never)
            for s in STOPS:
                if s is None:
                    pnl = (u - p) if len(hit) else (win - p)
                else:
                    stop = np.nonzero(P <= s)[0]
                    first_stop = stop[0] if len(stop) else None
                    first_hit = hit[0] if len(hit) else None
                    if first_hit is not None and (first_stop is None or first_hit < first_stop):
                        pnl = u - p
                    elif first_stop is not None:
                        x = P[first_stop]
                        pnl = (x - HALF_SPREAD - FEE_RATE * x * (1 - x)) - p
                    else:
                        pnl = win - p
                rec[f"{tag}_s{s or 0:.2f}"] = pnl * 100
        recs.append(rec)
    return pd.DataFrame(recs)


def main():
    df = stats(paths("odd"))
    print(f"UNDERDOGS 0.40-0.50 at the listed start, odd months, >= $200k: {len(df)} sides; mean p {df.p.mean():.3f}; "
          f"won {df.win.mean():.1%}")
    q = [0.25, 0.5, 0.75, 0.9]
    print("\nMAE over the whole game (cents below entry), quantiles 25/50/75/90%:")
    for lab, d in (("winners", df[df.win == 1]), ("losers", df[df.win == 0])):
        print(f"  {lab:8s} n={len(d):5d}  " + "  ".join(f"{x:.0f}" for x in d.mae.quantile(q)) +
              f"   share that dipped >= 10c {np.mean(d.mae >= 10):.0%}, >= 15c {np.mean(d.mae >= 15):.0%}, "
              f">= 20c {np.mean(d.mae >= 20):.0%}")
    W = df[df.win == 1]
    print("  winners' low point by game phase (wall-clock share at the low):",
          ", ".join(f"{k} {v:.0%}" for k, v in pd.cut(W.prog_at_min, [-.01, 1 / 3, 2 / 3, 1.01],
                                                        labels=["early", "mid", "late"]).value_counts(normalize=True).sort_index().items()))
    print("  winners by league, median MAE (c):", ", ".join(f"{k} {v:.0f}" for k, v in W.groupby("league").mae.median().items()))

    for u in SELLS:
        tag = f"u{int(u * 100)}"
        T = df[df[f"{tag}_touch"]]
        print(f"\nSELL {u:.2f}: {len(T)} of {len(df)} sides reached it.  Dip BEFORE the fill (c), quantiles 25/50/75/90%: "
              + "  ".join(f"{x:.0f}" for x in T[f"{tag}_mae_pre"].quantile(q)))
        print("  share of eventual fills that first dipped to <= stop:  " + "  ".join(
            f"{s:.2f}: {np.mean(T.p - T[f'{tag}_mae_pre'] / 100 <= s):.0%}" for s in STOPS if s))
        print(f"  P&L by stop (c/share, maker sell, stop = taker at the trigger print):")
        for s in STOPS:
            col = f"{tag}_s{s or 0:.2f}"
            x = df[col]
            losses = x[x < 0]
            print(f"    stop {('none' if s is None else f'{s:.2f}'):5s} mean {x.mean():+.2f}  win rate {np.mean(x > 0):.0%}  "
                  f"avg loss {losses.mean():+.1f}  worst 5% avg {np.sort(x)[:max(1, len(x) // 20)].mean():+.1f}")


if __name__ == "__main__":
    main()
