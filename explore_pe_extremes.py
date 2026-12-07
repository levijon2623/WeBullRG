"""
explore_pe_extremes.py -- Probability Expansion at the price extremes (user, 2026-12-06). LOCAL ONLY. ODD MONTHS ONLY.

User: "10% to 20% is 100% gain; 20% to 30% is 50% gain -- check out the extremes too." Null: a fair price is a
martingale, so P(reach u before 0 | bought at p) = p / u (10 -> 20: 50%), EV 0 per share and per dollar before costs.
Per dollar a 1c edge at 15c is 6.7%, but so is a 1c tick, and the taker fee is ~6% of the stake at 15c.

A. IN-GAME DROPS (trade paths; the >= $200k games of the study, bad starts dropped). Both sides of each game. For entry
   level L in 0.30 / 0.20 / 0.15 / 0.10, the FIRST in-game print <= L:
     cause   DRIVEN = the side's margin fell within 120 s (hoops: -4 within 180 s) or an adverse catalyst within 120 s
             (own penalty, own injury, own pitcher pulled); else FLOW (mirror of the touch causes in pe_features.py)
     phase   wall-clock thirds of the game
     entries maker = a resting bid at L, filled only if a print <= L - 0.01 follows within 5 min (price-time priority);
             taker = buy at the last print within 60 s after the touch + half spread + fee
     exits   hold to settlement; or a resting sell at 1.5 L / 2 L (filled on a print >= target + 0.01), else settlement
     edge60  win - price 60 s after the touch (did the market under- or over-shoot?)
B. PREGAME LONGSHOTS (minute series, all >= $200k games, any start price): sides at 0.10-0.20 / 0.20-0.30 / 0.30-0.40
   at the listed start: win - p (longshot bias), hit rate of 1.5 p / 2 p vs the fair p / u, P&L per share and per dollar.

    python -X utf8 explore_pe_extremes.py
"""
from __future__ import annotations

import datetime as dt
import json

import numpy as np
import pandas as pd

from explore_probability_expansion import CACHE, VMIN, FEE_RATE, HALF_SPREAD, bad_starts
from pe_features import keep_day, load, load_events, catalysts, score_events, state_at, minute_price_at

FORWARD = dt.date(2026, 12, 7)     # games from here on = the untouched forward tier

LEVELS = (0.30, 0.20, 0.15, 0.10)
SPORT = {"MLB": "baseball", "NHL": "hockey", "NBA": "basketball", "WNBA": "basketball", "NFL": "football", "CFB": "football"}
ADVERSE = {"OWN_PEN", "INJ_OWN", "PITCH_OWN"}


def taker_cost(p):
    return HALF_SPREAD + FEE_RATE * p * (1 - p)


def sell_target(P, T, t_from, target, win):
    hit = (T > t_from) & (P >= target + 0.01)
    return target if hit.any() else win


def build_drops(months="odd"):
    mk, ctx = load()
    E = load_events()
    bad = bad_starts()
    prices = {}
    for line in open(f"{CACHE}/prices.jsonl"):
        g = json.loads(line)
        if g["id"] in ctx:
            prices[g["id"]] = g
    rows = []
    for line in open(f"{CACHE}/trades_all.jsonl"):
        tr = json.loads(line)
        gid = tr["id"]
        if gid not in ctx or gid in bad or gid not in prices:
            continue
        g, c, m = prices[gid], ctx[gid], mk[gid]
        if float(g["volume"] or 0) < VMIN:
            continue
        day = dt.datetime.fromtimestamp(g["t0"], dt.timezone.utc).date()
        if not keep_day(day, months):
            continue
        won = [float(x) for x in json.loads(m["outcomePrices"])]
        if sorted(won) != [0.0, 1.0]:
            continue
        play_ts = sorted(p[0] for p in c["plays"])
        t_first, t_last = play_ts[0], play_ts[-1]
        dur = max(t_last - t_first, 1.0)
        hoops = c["league"] in ("NBA", "WNBA")
        for oi in (0, 1):
            side_home = oi == c["home_oi"]
            ev = score_events(c, side_home)
            cat = catalysts(E, c, side_home) or []
            path = []
            for ts, x, sz in sorted((ts, pr if o == oi else 1 - pr, sz) for ts, pr, sz, sd, o, tx in tr["trades"]):
                if ts <= t_first:
                    continue
                path.append((ts, x))
                if x >= 0.99 or x <= 0.01:
                    break
            if len(path) < 5:
                continue
            T = np.array([t for t, _ in path]); P = np.array([x for _, x in path])
            win = won[oi]
            p_start = minute_price_at(g["hist"][oi], g["t0"])
            for L in LEVELS:
                hit = np.nonzero(P <= L)[0]
                if not len(hit):
                    continue
                i = hit[0]; t = T[i]
                if P[i] <= 0.01:                     # the resolution print itself, nothing to trade
                    continue
                margin = state_at(ev, t, side_home)[0]
                win_s, need = (180, 4) if hoops else (120, 1)
                fell = state_at(ev, t - win_s, side_home)[0] - margin >= need
                adverse = any(f in ADVERSE for ts, f in cat if t - 120 <= ts <= t)
                px60 = P[np.nonzero(T <= t + 60)[0][-1]]
                maker_fill = bool(((T >= t) & (T <= t + 300) & (P <= L - 0.01)).any())
                r = dict(id=gid, day=day, year=day.year, league=c["league"], sport=SPORT[c["league"]], L=L, win=win,
                         p_start=p_start, cause="DRIVEN" if (fell or adverse) else "FLOW",
                         prog=(t - t_first) / dur, px_touch=P[i], px60=px60, maker_fill=maker_fill, margin=margin)
                r["phase"] = "early" if r["prog"] < 1 / 3 else ("mid" if r["prog"] < 2 / 3 else "late")
                # descriptive extras (12-07, H5 x ESPN study): when / which side, and prices around the drop
                pre = np.nonzero(T <= t - 600)[0]
                r.update(t=t, side_home=side_home, px_m10=P[pre[-1]] if len(pre) else np.nan,
                         px120=P[np.nonzero(T <= t + 120)[0][-1]], px300=P[np.nonzero(T <= t + 300)[0][-1]])
                # maker entry at L: exits after the touch
                for k in (1.5, 2.0):
                    r[f"mk_x{k}"] = (sell_target(P, T, t, k * L, win) - L) if maker_fill else np.nan
                r["mk_hold"] = (win - L) if maker_fill else np.nan
                # taker entry at the price 60 s later
                cost = px60 + taker_cost(px60)
                r["tk_hold"] = win - cost
                r["tk_x2"] = sell_target(P, T, t + 60, min(2 * px60, 0.98), win) - cost
                r["hit2"] = bool(((T > t) & (P >= 2 * L + 0.01)).any())
                rows.append(r)
    return pd.DataFrame(rows)


def boot(df, col, n=2000, seed=7):
    d = df[["day", col]].dropna()
    if len(d) < 10:
        return np.nan, np.nan
    days = d.day.unique()
    by = {k: v[col].values for k, v in d.groupby("day")}
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(n):
        pick = rng.choice(days, len(days))
        v = np.concatenate([by[k] for k in pick])
        means.append(v.mean())
    return np.percentile(means, 2.5), np.percentile(means, 97.5)


def report_drops(D):
    D = D.copy()
    D["edge60"] = (D.win - D.px60) * 100
    print(f"\nA. IN-GAME DROPS (odd months, trade paths): {len(D)} first-touches, {D.id.nunique()} games")
    print("   cents per share unless 'per$' (= P&L / entry price). maker = resting bid at L (filled on a print <= L-1c);"
          " taker = buy at the 60-s price + costs")
    for L in LEVELS:
        X = D[D.L == L]
        print(f"\n--- L = {L:.2f}   (fair: hit 2L before 0 = 50%, 1.5L = 67%)")
        g = X.groupby("cause").agg(n=("win", "size"), win=("win", "mean"), px60=("px60", "mean"), edge60=("edge60", "mean"),
                                   maker_fill=("maker_fill", "mean"), hit2=("hit2", "mean"),
                                   mk_hold=("mk_hold", "mean"), mk_x2=("mk_x2.0", "mean"), mk_x15=("mk_x1.5", "mean"),
                                   tk_hold=("tk_hold", "mean"), tk_x2=("tk_x2", "mean"))
        for k in ("mk_hold", "mk_x2", "mk_x15", "tk_hold", "tk_x2"):
            g[k] *= 100
        g["mk_hold_per$"] = g.mk_hold / (L * 100)
        g["tk_hold_per$"] = g.tk_hold / (X.groupby("cause").px60.mean() * 100)
        print(g.round(3).to_string())
        for cause in ("DRIVEN", "FLOW"):
            lo, hi = boot(X[X.cause == cause], "edge60")
            lo2, hi2 = boot(X[X.cause == cause].assign(t=lambda d: d.tk_hold * 100), "t")
            print(f"   {cause:6s} edge60 95% CI [{lo:+.1f}, {hi:+.1f}]c   taker hold CI [{lo2:+.1f}, {hi2:+.1f}]c")
        print("  by sport x cause (edge60 c, taker hold c):")
        s = X.groupby(["sport", "cause"]).agg(n=("win", "size"), edge60=("edge60", "mean"), tk_hold=("tk_hold", lambda v: v.mean() * 100))
        print(s.round(2).unstack("cause").to_string())
        print("  by phase x cause:")
        s = X.groupby(["phase", "cause"]).agg(n=("win", "size"), edge60=("edge60", "mean"), tk_hold=("tk_hold", lambda v: v.mean() * 100))
        print(s.round(2).unstack("cause").to_string())
        print("  by year x cause (edge60):")
        print(X[X.year >= 2025].groupby(["year", "cause"]).edge60.agg(["size", "mean"]).round(2).unstack("cause").to_string())


def build_pregame(months="odd"):
    rows = []
    for line in open(f"{CACHE}/prices.jsonl"):
        g = json.loads(line)
        if float(g.get("volume") or 0) < VMIN or not g.get("hist") or not all(g["hist"]):
            continue
        day = dt.datetime.fromtimestamp(g["t0"], dt.timezone.utc).date()
        if not keep_day(day, months):
            continue
        won = [float(x) for x in json.loads(g["outcomePrices"])]
        if sorted(won) != [0.0, 1.0]:
            continue
        for oi in (0, 1):
            h = g["hist"][oi]
            p = minute_price_at(h, g["t0"])
            if not (0.05 <= p < 0.95):
                continue
            after = np.array([x for ts, x in h if ts > g["t0"]])
            if len(after) < 10:
                continue
            r = dict(id=g["id"], day=day, year=day.year, league=g["league"], sport=SPORT.get(g["league"], g["league"]),
                     p=p, win=won[oi])
            for k in (1.5, 2.0):
                u = min(k * p, 0.98)
                r[f"hit{k}"] = bool((after >= u).any())
                r[f"fair{k}"] = p / u
                r[f"x{k}"] = (u if r[f"hit{k}"] else won[oi]) - p
            rows.append(r)
    return pd.DataFrame(rows)


def report_pregame(B):
    B = B.copy()
    B["bucket"] = pd.cut(B.p, [0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95])
    B["res"] = (B.win - B.p) * 100
    print(f"\nB. PREGAME PRICE BUCKETS (odd months, minute series, >= $200k): {len(B)} sides, {B.id.nunique()} games")
    print("   res = win - p (c);  hit vs fair = touched k*p after the start vs p/u;  x = P&L of a maker buy at p with a resting"
          " sell at k*p, else settlement (c / share)")
    g = B.groupby("bucket", observed=True).agg(n=("win", "size"), p=("p", "mean"), win=("win", "mean"), res=("res", "mean"),
                                                hit2=("hit2.0", "mean"), fair2=("fair2.0", "mean"),
                                                hit15=("hit1.5", "mean"), fair15=("fair1.5", "mean"),
                                                x2=("x2.0", "mean"), x15=("x1.5", "mean"))
    g[["x2", "x15"]] *= 100
    g["x2_per$"] = g.x2 / (g.p * 100)
    print(g.round(3).to_string())
    for lo, hi in ((0.10, 0.20), (0.20, 0.30)):
        X = B[(B.p >= lo) & (B.p < hi)]
        a = boot(X, "res")
        print(f"   {lo:.2f}-{hi:.2f}: res 95% CI [{a[0]:+.1f}, {a[1]:+.1f}]c;  by sport res (n): " +
              ", ".join(f"{s} {v.res.mean():+.1f} ({len(v)})" for s, v in X.groupby("sport")))


if __name__ == "__main__":
    D = build_drops()
    D.to_pickle(f"{CACHE}/pe_extremes_odd.pkl")
    report_drops(D)
    report_pregame(build_pregame())
