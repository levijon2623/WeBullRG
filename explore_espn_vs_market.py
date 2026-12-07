"""
explore_espn_vs_market.py -- ESPN's in-game win probability vs the Polymarket price (user, 2026-12-07). LOCAL ONLY.
ODD MONTHS ONLY (the even months stay unread; games from 2026-12-07 on are the forward tier).

ESPN   `winprobability` from the site-API game summary: home win % after each play, timed by the play's wallclock
       (collect_game_context.py winprob). NBA / WNBA / NFL / CFB per play, MLB per plate appearance; no NHL feed.
MARKET combined trade path for the home side (own prints + 1 - away prints), >= $200k games, bad starts dropped.
GRID   every 60 s from the first play to the last; ESPN = last value at or before t; market = last print at or before
       t + 15 s (the market reprices 4-16 s after the ESPN wallclock); skipped if the market has no print in 5 min.

A  accuracy: Brier score per game (mean over its grid points), ESPN vs market, by league and game phase (thirds).
B  disagreement: |market - ESPN| distribution; share of game-minutes >= 5 / 10 / 20 pts.
C  who is right: episodes = |gap| first reaches k (5 / 10 / 20) after being < k / 2. Orient to the side ESPN rates
   higher: mean ESPN, mean market, actual win rate (+ taker P&L of buying that side at the market price, held).
D  convergence: over the next 5 / 15 min, does the market move toward ESPN, or ESPN toward the market?
E  lead-lag: at big ESPN updates (|change| >= 8 pts in one play), the market's move in the same direction measured
   from 2 min before the play wallclock to -60 / -30 / 0 / +15 / +30 / +60 / +120 s.

    python -X utf8 explore_espn_vs_market.py
"""
from __future__ import annotations

import datetime as dt
import json
import os

import numpy as np
import pandas as pd

from explore_probability_expansion import CACHE, VMIN, FEE_RATE, HALF_SPREAD, bad_starts
from pe_features import keep_day, load

LEAGUES = ("nba", "wnba", "nfl", "cfb", "mlb")
LAG, STALE = 15, 300


def taker(p):
    return HALF_SPREAD + FEE_RATE * p * (1 - p)


def series(months="odd"):
    mk, ctx = load()
    bad = bad_starts()
    WP = {}
    for lg in LEAGUES:
        fn = f"{CACHE}/winprob_{lg}.jsonl"
        if os.path.exists(fn):
            for line in open(fn):
                r = json.loads(line)
                WP[r["id"]] = r
    t0 = {}
    for line in open(f"{CACHE}/prices.jsonl"):
        g = json.loads(line)
        if g["id"] in WP:
            t0[g["id"]] = (g["t0"], float(g["volume"] or 0))
    out = []
    for line in open(f"{CACHE}/trades_all.jsonl"):
        tr = json.loads(line)
        gid = tr["id"]
        if gid not in WP or gid not in ctx or gid in bad or gid not in t0:
            continue
        start, vol = t0[gid]
        day = dt.datetime.fromtimestamp(start, dt.timezone.utc).date()
        if vol < VMIN or not keep_day(day, months):
            continue
        w, c = WP[gid], ctx[gid]
        won = [float(x) for x in json.loads(mk[gid]["outcomePrices"])]
        if sorted(won) != [0.0, 1.0] or w["home_oi"] is None:
            continue
        hoi = w["home_oi"]
        wp = sorted((ts, h) for ts, h, tie in w["wp"] if h is not None)
        if len(wp) < 20:
            continue
        play_ts = sorted(p[0] for p in c["plays"])
        t_first, t_last = play_ts[0], play_ts[-1]
        pr = sorted((ts, x if o == hoi else 1 - x) for ts, x, sz, sd, o, tx in tr["trades"])
        MT = np.array([t for t, _ in pr]); MP = np.array([x for _, x in pr])
        ET = np.array([t for t, _ in wp]); EP = np.array([x for _, x in wp])
        out.append(dict(id=gid, day=day, league=w["league"], y=won[hoi], t_first=t_first, t_last=t_last,
                        MT=MT, MP=MP, ET=ET, EP=EP))
    return out


def grid(games):
    rows = []
    for g in games:
        ts = np.arange(g["t_first"] + 60, g["t_last"], 60.0)
        ie = np.searchsorted(g["ET"], ts, side="right") - 1
        im = np.searchsorted(g["MT"], ts + LAG, side="right") - 1
        ok = (ie >= 0) & (im >= 0)
        ok[ok] &= (ts[ok] + LAG - g["MT"][im[ok]]) <= STALE
        dur = max(g["t_last"] - g["t_first"], 1)
        for k in np.nonzero(ok)[0]:
            rows.append((g["id"], g["day"], g["league"], g["y"], ts[k], (ts[k] - g["t_first"]) / dur,
                         g["EP"][ie[k]], g["MP"][im[k]]))
    G = pd.DataFrame(rows, columns=["id", "day", "league", "y", "t", "prog", "espn", "mkt"])
    G["phase"] = pd.cut(G.prog, [-0.01, 1 / 3, 2 / 3, 1.01], labels=["early", "mid", "late"])
    G["gap"] = (G.mkt - G.espn) * 100
    return G


def boot_mean(df, col, n=2000, seed=11):
    by = {k: v[col].values for k, v in df.groupby("day")}
    days = np.array(list(by)); rng = np.random.default_rng(seed)
    m = [np.concatenate([by[k] for k in rng.choice(days, len(days))]).mean() for _ in range(n)]
    return np.percentile(m, [2.5, 97.5])


def part_a(G):
    print("\nA. ACCURACY -- Brier score (lower = better), per game then averaged; diff = market - ESPN (negative = market better)")
    G = G.assign(b_e=(G.espn - G.y) ** 2, b_m=(G.mkt - G.y) ** 2)
    for by in ("league", "phase"):
        P = G.groupby(["id", "day", by], observed=True)[["b_e", "b_m"]].mean().reset_index()
        P["diff"] = P.b_m - P.b_e
        rows = []
        for k, v in P.groupby(by, observed=True):
            lo, hi = boot_mean(v, "diff")
            rows.append(dict(**{by: k}, games=v.id.nunique(), brier_espn=v.b_e.mean(), brier_mkt=v.b_m.mean(),
                             diff=v["diff"].mean(), lo=lo, hi=hi))
        print(pd.DataFrame(rows).round(4).to_string(index=False))
    P = G.groupby(["id", "day"])[["b_e", "b_m"]].mean().reset_index(); P["diff"] = P.b_m - P.b_e
    lo, hi = boot_mean(P, "diff")
    print(f"  ALL: {len(P)} games, ESPN {P.b_e.mean():.4f}  market {P.b_m.mean():.4f}  diff {P['diff'].mean():+.4f} [{lo:+.4f}, {hi:+.4f}]")


def part_b(G):
    print("\nB. DISAGREEMENT |market - ESPN| in points (game-minutes)")
    a = G.gap.abs()
    t = G.assign(a=a).groupby("league").a.agg(
        minutes="size", median="median", p90=lambda x: x.quantile(0.9),
        ge5=lambda x: (x >= 5).mean(), ge10=lambda x: (x >= 10).mean(), ge20=lambda x: (x >= 20).mean())
    print(t.round(3).to_string())
    print("  by phase:", ", ".join(f"{k} median {v.median():.1f} / >=10: {(v >= 10).mean():.0%}"
                                   for k, v in G.assign(a=a).groupby("phase", observed=True).a))
    # mid-range only (both between 0.15 and 0.85) -- excludes decided games where tiny % gaps are cheap
    mid = G[(G.espn.between(0.15, 0.85)) & (G.mkt.between(0.15, 0.85))]
    print(f"  mid-range (both 15-85%): median {mid.gap.abs().median():.1f}, >=10 {np.mean(mid.gap.abs() >= 10):.0%}, "
          f"mean signed gap (market - ESPN, home) {mid.gap.mean():+.2f}")


def episodes(G, k):
    eps = []
    for gid, g in G.groupby("id", sort=False):
        armed = True
        gap = g.gap.values
        for i in range(len(g)):
            a = abs(gap[i])
            if armed and a >= k:
                eps.append(g.index[i]); armed = False
            elif a < k / 2:
                armed = True
    return eps


def part_cd(G, games):
    print("\nC/D. EPISODES -- gap first reaches k (re-armed after it shrinks below k/2); oriented to the side ESPN rates higher")
    byid = {g["id"]: g for g in games}
    for k in (5, 10, 20):
        E = G.loc[episodes(G, k)].copy()
        # orient: s = +1 if ESPN rates home higher than the market
        s = np.where(E.espn > E.mkt, 1, -1)
        E["e"] = np.where(s > 0, E.espn, 1 - E.espn)
        E["m"] = np.where(s > 0, E.mkt, 1 - E.mkt)
        E["win"] = np.where(s > 0, E.y, 1 - E.y)
        E["pnl"] = (E.win - E.m - taker(E.m)) * 100
        mv = {}
        for h in (300, 900):
            dm, de = [], []
            for (_, r), sg in zip(E.iterrows(), s):
                g = byid[r.id]
                t = r.t
                im0 = np.searchsorted(g["MT"], t + LAG, side="right") - 1
                im1 = np.searchsorted(g["MT"], t + LAG + h, side="right") - 1
                ie0 = np.searchsorted(g["ET"], t, side="right") - 1
                ie1 = np.searchsorted(g["ET"], t + h, side="right") - 1
                dm.append(sg * (g["MP"][im1] - g["MP"][im0]) * 100)      # + = market moved toward ESPN
                de.append(-sg * (g["EP"][ie1] - g["EP"][ie0]) * 100)     # + = ESPN moved toward the market
            E[f"mkt_to_espn_{h // 60}m"] = dm
            E[f"espn_to_mkt_{h // 60}m"] = de
        lo, hi = boot_mean(E, "pnl")
        E["w_minus_m"] = (E.win - E.m) * 100
        lo2, hi2 = boot_mean(E, "w_minus_m")
        print(f"\n  k = {k} pts: {len(E)} episodes in {E.id.nunique()} games; mean gap {abs(E.gap).mean():.1f}")
        print(f"    ESPN says {E.e.mean():.3f}, market says {E.m.mean():.3f}, actual {E.win.mean():.3f}"
              f"   -> win - market {E.w_minus_m.mean():+.2f}c [{lo2:+.2f}, {hi2:+.2f}]; taker buy-and-hold {E.pnl.mean():+.2f}c [{lo:+.2f}, {hi:+.2f}]")
        print(f"    next 5 min: market toward ESPN {E['mkt_to_espn_5m'].mean():+.2f} pts, ESPN toward market {E['espn_to_mkt_5m'].mean():+.2f};"
              f"  next 15 min: {E['mkt_to_espn_15m'].mean():+.2f} / {E['espn_to_mkt_15m'].mean():+.2f}")
        t = E.groupby("league").agg(n=("win", "size"), espn=("e", "mean"), mkt=("m", "mean"), win=("win", "mean"),
                                    m2e_5=("mkt_to_espn_5m", "mean"), e2m_5=("espn_to_mkt_5m", "mean"))
        print(t.round(3).to_string())
        t = E.groupby("phase", observed=True).agg(n=("win", "size"), espn=("e", "mean"), mkt=("m", "mean"),
                                                  win=("win", "mean"))
        print("    by phase: " + ", ".join(f"{i} n={int(r.n)} E {r.espn:.2f} M {r.mkt:.2f} W {r.win:.2f}" for i, r in t.iterrows()))


def part_e(games):
    print("\nE. LEAD-LAG at big ESPN updates (|change| >= 8 pts in one play): market move in the same direction (pts),"
          " measured from 2 min before the play wallclock")
    offs = (-60, -30, 0, 15, 30, 60, 120)
    rows = []
    for g in games:
        dE = np.diff(g["EP"])
        for j in np.nonzero(np.abs(dE) >= 0.08)[0]:
            t, sg = g["ET"][j + 1], np.sign(dE[j])
            i0 = np.searchsorted(g["MT"], t - 120, side="right") - 1
            if i0 < 0:
                continue
            base = g["MP"][i0]
            r = {"league": g["league"], "jump": abs(dE[j]) * 100}
            for o in offs:
                i = np.searchsorted(g["MT"], t + o, side="right") - 1
                r[o] = sg * (g["MP"][i] - base) * 100
            rows.append(r)
    R = pd.DataFrame(rows)
    print(R.groupby("league")[["jump", *offs]].mean().round(2).assign(n=R.groupby("league").size()).to_string())
    print("  share of the +120 s move already done by t=0 (play wallclock):",
          ", ".join(f"{k} {v[0].mean() / v[120].mean():.0%}" for k, v in R.groupby("league")))


def part_f(G, games):
    """Robustness: is the 'side ESPN prefers wins more than priced' result just the market's reaction lag? Enter LATER:
    buy that side at the market price 1 / 2 / 5 min after the episode start (taker), hold to settlement."""
    print("\nF. DELAYED ENTRY on episodes (side ESPN rates higher; taker buy at the market d min later, held). cents/share")
    byid = {g["id"]: g for g in games}
    for k in (10, 20):
        E = G.loc[episodes(G, k)].copy()
        s = np.where(E.espn > E.mkt, 1, -1)
        E["win"] = np.where(s > 0, E.y, 1 - E.y)
        out = []
        for d in (0, 60, 120, 300):
            m = []
            for (_, r), sg in zip(E.iterrows(), s):
                g = byid[r.id]
                i = np.searchsorted(g["MT"], r.t + LAG + d, side="right") - 1
                x = g["MP"][i]
                m.append(x if sg > 0 else 1 - x)
            m = np.array(m)
            E["wm"] = (E.win - m) * 100
            E["pnl"] = (E.win - m - taker(m)) * 100
            lo, hi = boot_mean(E, "pnl")
            out.append(f"+{d // 60}m: mkt {m.mean():.3f} win-mkt {E.wm.mean():+.2f} taker {E.pnl.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]")
            if d == 120:
                per = E.groupby("league").pnl.agg(["mean", "size"])
                per_txt = ", ".join(f"{i} {r['mean']:+.1f} ({int(r['size'])})" for i, r in per.iterrows())
                yr = E.groupby(E.day.map(lambda x: x.year)).pnl.agg(["mean", "size"])
                yr_txt = ", ".join(f"{i} {r['mean']:+.1f} ({int(r['size'])})" for i, r in yr.iterrows())
        print(f"  k={k} (n {len(E)}): " + " | ".join(out))
        print(f"     at +2m by league: {per_txt};  by year: {yr_txt}")


if __name__ == "__main__":
    games = series("odd")
    G = grid(games)
    print(f"ODD months: {len(games)} games with ESPN win probability ({', '.join(f'{k} {v}' for k, v in pd.Series([g['league'] for g in games]).value_counts().items())}); {len(G):,} game-minutes")
    part_a(G)
    part_b(G)
    part_cd(G, games)
    part_e(games)
    part_f(G, games)
