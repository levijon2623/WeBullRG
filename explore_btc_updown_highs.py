"""
explore_btc_updown_highs.py -- BTC Up/Down: what happens after a side first touches 90c .. 97c? Win rate, adverse excursion,
stop-losses (user, 2026-12-12: "the typical adverse excursion and win rate once it touches every level from 90% to 97% --
I have stop-losses in mind, and don't want to spend the holdout too early"). DISCOVERY, ODD months only (same trade paths
as explore_btc_updown.py). LOCAL ONLY (Polymarket).

ENTRY   per window and per level L in 90..97c: the FIRST trade at which a side's price >= L (Up price, or 1 - Up for Down);
        entry price = L (a buyer bidding L at that moment), seconds left recorded. A window can appear at several levels.
WIN     the side won. Break-even = L + taker fee 0.05 L (1 - L).
MAE     adverse excursion = L - the lowest trade price of that side after the touch (cents), for winners and losers separately;
        "winners stopped" = share of eventual winners that traded at or below a stop level (a stop there kills them).
STOPS   hard stop s (85 / 80 / 70 / 60 / 50c): exit at the FIRST trade <= s at THAT trade's price (gaps through the stop count),
        taker fee on both legs; otherwise held to resolution. EV per share in cents; day-block bootstrap for no-stop EV.
SPLITS  5m and 15m; touches with > 60 s left vs <= 60 s left.

RESULT (2026-12-12, odd months; _btc_updown_highs_odd.txt; levels overlap within a window, many cells -> exploratory):
  5m all touches: win 91.8-97.4%, 1.3-1.9 pts above break-even at 90-95c -> +1.4..+1.9c/share (91-95c CIs > 0); 96-97c ~0.
     Touches with <= 60 s left: +1.9..+2.7c (93-96c CIs > 0); > 60 s left: +0.3..+1.7c, CIs span 0.
  15m: all -0.1..-0.6c; > 60 s left -0.7..-1.2c; <= 60 s left +1.0..+4.5c (90-91c CIs > 0, n ~140).
  WINNERS' adverse excursion: median 0-4c, p75 2-14c, p90 8-35c, p95 13-50c -> an 80-85c stop kills 4-47% of winners.
  STOPS lower EV in almost every cell (5m 85/80c stops turn +1.4..+1.9c into -0.1..-1.0c; 70/60/50c keep part); the only
     "help" is 15m early touches where holding is negative anyway. Fills gap through stops.
  Holdout candidate (one rule, written before reading): 5m, a side first touches 93-95c with <= 60 s left, hold, no stop.

    python -X utf8 explore_btc_updown_highs.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import explore_btc_updown as B

FEE = 0.05
LEVELS = [0.90, 0.91, 0.92, 0.93, 0.94, 0.95, 0.96, 0.97]
STOPS = [0.85, 0.80, 0.70, 0.60, 0.50]
rng = np.random.default_rng(20261212)


def events(M, P):
    rows = []
    for slug, (s, u) in P.items():
        m = M[slug]
        L = m["end"] - m["start"]
        win_up = m["winner"] == "Up"
        day = m["start"] // 86400
        for side in ("Up", "Down"):
            px = u if side == "Up" else 1 - u
            won = float(win_up == (side == "Up"))
            for lv in LEVELS:
                hit = np.flatnonzero(px >= lv - 1e-9)
                if not len(hit):
                    continue
                i = hit[0]
                after = px[i + 1:]
                low = after.min() if len(after) else lv
                r = dict(day=day, side=side, level=lv, left=L - s[i], won=won, low=low, mae=(lv - min(low, lv)) * 100)
                fee_in = FEE * lv * (1 - lv)
                r["ev_hold"] = won - lv - fee_in
                for st in STOPS:
                    j = np.flatnonzero(after <= st + 1e-9)
                    if len(j):
                        fill = after[j[0]]
                        r[f"ev_s{int(st * 100)}"] = fill - FEE * fill * (1 - fill) - lv - fee_in
                        r[f"hit_s{int(st * 100)}"] = 1.0
                    else:
                        r[f"ev_s{int(st * 100)}"] = r["ev_hold"]
                        r[f"hit_s{int(st * 100)}"] = 0.0
                rows.append(r)
    return pd.DataFrame(rows)


def boot(v, d, nb=2000):
    v, d = np.asarray(v, float), np.asarray(d)
    ud = np.unique(d)
    sums = np.array([v[d == x].sum() for x in ud]); cnt = np.array([(d == x).sum() for x in ud])
    pk = rng.integers(0, len(ud), (nb, len(ud)))
    bs = sums[pk].sum(1) / cnt[pk].sum(1)
    return np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def report(E, label):
    print(f"\n{'=' * 120}\n{label}")
    out = []
    for lv, g in E.groupby("level"):
        w, l_ = g[g.won == 1], g[g.won == 0]
        lo, hi = boot(g.ev_hold, g.day)
        out.append(dict(level=f"{lv * 100:.0f}c", n=len(g), win=f"{g.won.mean() * 100:.1f}%",
                        breakeven=f"{(lv + FEE * lv * (1 - lv)) * 100:.1f}%",
                        ev_hold_c=f"{g.ev_hold.mean() * 100:+.2f} [{lo * 100:+.2f},{hi * 100:+.2f}]",
                        sec_left_med=int(g.left.median()),
                        win_mae_med=round(w.mae.median(), 1), win_mae_p75=round(w.mae.quantile(.75), 1),
                        win_mae_p90=round(w.mae.quantile(.90), 1), win_mae_p95=round(w.mae.quantile(.95), 1),
                        loss_n=len(l_)))
    print("WIN RATE + ADVERSE EXCURSION (cents below the entry level; winners only unless noted)")
    print(pd.DataFrame(out).to_string(index=False))
    out = []
    for lv, g in E.groupby("level"):
        r = {"level": f"{lv * 100:.0f}c", "no stop": f"{g.ev_hold.mean() * 100:+.2f}"}
        for st in STOPS:
            k = int(st * 100)
            w = g[g.won == 1]
            r[f"stop {k}c"] = f"{g[f'ev_s{k}'].mean() * 100:+.2f} (fires {g[f'hit_s{k}'].mean() * 100:.0f}%, kills {w[f'hit_s{k}'].mean() * 100:.0f}% of winners)"
        out.append(r)
    print("\nSTOP-LOSS EV per share (cents), fill = first trade at/below the stop; fires = share of entries stopped; "
          "kills = share of eventual WINNERS stopped out")
    print(pd.DataFrame(out).to_string(index=False))


def main():
    pd.set_option("display.width", 260)
    pd.set_option("display.max_colwidth", 60)
    for kind in ("5m", "15m"):
        M, T = B.load(kind)
        P = B.paths(M, T)
        E = events(M, P)
        report(E, f"{kind}: all touches ({E.day.nunique()} days)")
        report(E[E.left > 60], f"{kind}: touches with MORE than 60 s left")
        report(E[E.left <= 60], f"{kind}: touches with 60 s or less left")


if __name__ == "__main__":
    main()
