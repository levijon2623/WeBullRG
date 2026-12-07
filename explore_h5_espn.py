"""
explore_h5_espn.py -- does ESPN's win probability explain the H5 bounce? (user, 2026-12-07). LOCAL ONLY. ODD MONTHS ONLY.

H5 (holdout PASS 12-06, forward test locked): an in-game first drop to <= 0.30 / 0.20 / 0.15 / 0.10 with no score or
adverse catalyst in the prior 120 s (FLOW) is followed by a bounce vs the price 60 s later. Two readings:
  overreaction  the market fell, the game state didn't -> ESPN's model stays well above the market -> bounce
  justified     something real the event tags miss (a run, fouls, lineup) -> ESPN falls too -> no bounce
SPLIT at each drop (side perspective; ESPN = home win % oriented to the side, value at t + 30 s):
  gap    = ESPN - market price at the touch (pts): <= 3 "ESPN agrees" | 3-10 | >= 10 "ESPN disagrees"
  share  = ESPN's change / the market's change over the 10 min before the touch (how much of the drop ESPN followed)
EDGE   win - the market price 60 s / 2 min / 5 min after the touch (later entries guard against reaction lag).
Leagues with ESPN win probability: NBA, WNBA, NFL, CFB, MLB (no NHL). Any refinement found here goes to the forward
tier as a SECONDARY readout only (the even months are spent for H5).

    python -X utf8 explore_h5_espn.py
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from explore_probability_expansion import CACHE
from explore_pe_extremes import build_drops


def espn_series():
    out = {}
    for lg in ("nba", "wnba", "nfl", "cfb", "mlb"):
        fn = f"{CACHE}/winprob_{lg}.jsonl"
        if os.path.exists(fn):
            for line in open(fn):
                r = json.loads(line)
                wp = sorted((ts, h) for ts, h, tie in r["wp"] if h is not None)
                if len(wp) >= 20:
                    out[r["id"]] = (np.array([a for a, _ in wp]), np.array([b for _, b in wp]))
    return out


def at(ET, EP, t):
    i = np.searchsorted(ET, t, side="right") - 1
    return EP[i] if i >= 0 else np.nan


def boot(df, col, n=2000, seed=5):
    d = df[["day", col]].dropna()
    if len(d) < 20:
        return np.nan, np.nan
    by = {k: v[col].values for k, v in d.groupby("day")}
    days = np.array(list(by)); rng = np.random.default_rng(seed)
    m = [np.concatenate([by[k] for k in rng.choice(days, len(days))]).mean() for _ in range(n)]
    return tuple(np.percentile(m, [2.5, 97.5]))


def main():
    D = build_drops("odd")
    W = espn_series()
    D = D[D.id.isin(W.keys())].copy()
    e_now, e_pre = [], []
    for _, r in D.iterrows():
        ET, EP = W[r.id]
        a, b = at(ET, EP, r.t + 30), at(ET, EP, r.t - 600)
        if not r.side_home:
            a, b = 1 - a, 1 - b
        e_now.append(a); e_pre.append(b)
    D["e_now"], D["e_pre"] = e_now, e_pre
    D = D.dropna(subset=["e_now"])
    D["gap"] = (D.e_now - D.px_touch) * 100
    D["dm"] = (D.px_touch - D.px_m10) * 100
    D["de"] = (D.e_now - D.e_pre) * 100
    D["share"] = np.where(D.dm < -2, D.de / D.dm, np.nan)
    for k, col in (("e60", "px60"), ("e120", "px120"), ("e300", "px300")):
        D[k] = (D.win - D[col]) * 100
    D["gapb"] = pd.cut(D.gap, [-1e9, 3, 10, 1e9], labels=["agrees (<=3)", "3-10", "disagrees (>=10)"])
    D["shareb"] = pd.cut(D.share, [-1e9, 0.33, 0.67, 1e9], labels=["followed <1/3", "1/3-2/3", "followed >2/3"])

    print(f"ODD months, drops in games with ESPN win probability: {len(D)} ({D.id.nunique()} games); "
          + ", ".join(f"{k} {v}" for k, v in D.league.value_counts().items()))
    for cause in ("FLOW", "DRIVEN"):
        X = D[D.cause == cause]
        print(f"\n===== {cause} drops: n={len(X)}  edge60 {X.e60.mean():+.2f}  e120 {X.e120.mean():+.2f}  e300 {X.e300.mean():+.2f}"
              f"   (median gap ESPN - market {X.gap.median():+.1f} pts)")
        for by in ("gapb", "shareb"):
            rows = []
            for k, v in X.groupby(by, observed=True):
                lo, hi = boot(v, "e120")
                rows.append(dict(group=k, n=len(v), espn=v.e_now.mean(), mkt=v.px_touch.mean(), win=v.win.mean(),
                                 e60=v.e60.mean(), e120=v.e120.mean(), lo120=lo, hi120=hi, e300=v.e300.mean()))
            print(f"  by {'ESPN - market gap at the touch' if by == 'gapb' else 'share of the 10-min drop ESPN followed'}:")
            print(pd.DataFrame(rows).round(3).to_string(index=False))
        if cause == "FLOW":
            print("  by sport x gap (e120 c, n):")
            t = X.groupby(["sport", "gapb"], observed=True).e120.agg(["mean", "size"]).round(2)
            print(t.unstack("gapb").to_string())
            print("  by year x gap (e120 c):")
            t = X[X.year >= 2025].groupby(["year", "gapb"], observed=True).e120.agg(["mean", "size"]).round(2)
            print(t.unstack("gapb").to_string())
    D.to_pickle(f"{CACHE}/h5_espn_odd.pkl")


if __name__ == "__main__":
    main()
