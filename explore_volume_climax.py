"""
explore_volume_climax.py
========================
SINGLE-DAY VOLUME CLIMAX AT A NEW 20-SESSION EXTREME (user, 2026-12-05: "that settles it [OBV divergence]. Let's test the
single-day volume climax.")

EXPLORATORY on the ODD months of the daily series built by explore_obv_divergence (ETF SPY / QQQ / IWM 2023-10 ..
2026-11; ES / NQ / RTY front month 2019-01 .. 2026-11, roll gaps removed). PROTOCOL NOTE: forward returns after new
20-session extremes were already looked at in BOTH halves (explore_obv_divergence odd, check_obv_divergence_holdout even),
so neither is a clean holdout for this -- the holdout will be PRE-2019 daily history of SPY / QQQ / IWM from a public
source (never used here), pre-registered after this discovery.

EVENT    session t closes at a new 20-session closing LOW (below the min of the prior 19 closes) or HIGH (mirror).
CLIMAX   RVOL_t = volume_t / median(volume of the 20 prior sessions) >= 2.0 (primary); also >= 1.5 and the top decile
         of RVOL among extreme days (shape).
COMPARE  climax extremes vs non-climax extremes of the same kind (RVOL < the threshold).
OUTCOME  forward z-return over 1 / 5 / 10 sessions (log return / (20-session daily sd x sqrt(k))), as before.
EFFECT   REVERSAL = mean over {LOW, HIGH} of [ +(climax - other) at lows, -(climax - other) at highs ]; > 0 = climaxes
         reverse more (the volume-climax reading).
SECONDARY  the classic climax BAR: a climax low that closes in the UPPER half of its range (CLV > 0), a climax high in the
           lower half, vs other extremes.
Intervals: resampling calendar months (2,000).

RESULT 2026-12-05 (odd months): climax days are RARE (RVOL >= 2.0 at a new extreme: ETF 11 lows / 5 highs, futures 18 /
  4; >= 1.5: 35 / 14 and 64 / 25). The pre-declared primary (REVERSAL pooled over lows and highs, RVOL >= 2.0) is NULL:
  ETF 1d -0.285 [-0.596, +0.448], futures +0.098 [-0.514, +0.696] -- because the two sides go opposite ways:
    LOWS: climax lows bounce more than other new lows in both samples -- 1d ETF +0.71 vs +0.45 (>= 2.0), +0.58 vs +0.42
      (>= 1.5); futures +0.67 vs +0.15, +0.51 vs +0.09 (n 64); 5d futures +0.69 / +0.53 vs ~+0.1, ETF not.
    HIGHS: climax highs do NOT fade -- they lean up (ETF 1d +0.89 vs +0.06), tiny n.
  The climax BAR variant has 0-3 events (ignore its flags). LEAD, chosen after looking: a SELLING CLIMAX (new 20-session
  low on >= 1.5-2x volume) bounces more the next session. Holdout = pre-2019 daily SPY / QQQ / IWM from a public source.

Usage: python explore_volume_climax.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from explore_obv_divergence import CACHE, LB

KS = (1, 5, 10)


def events(df):
    ev = []
    for name, g in df.groupby("name"):
        g = g.sort_values("day").reset_index(drop=True)
        P, V = g["P"].to_numpy(), g["V"].to_numpy()
        clv = np.where(g["H"] > g["L"], ((g["C"] - g["L"]) - (g["H"] - g["C"])) / (g["H"] - g["L"]), 0.0)
        for i in range(LB, len(g) - 1):
            prior = P[i - LB + 1:i]
            kind = "HIGH" if P[i] > prior.max() else "LOW" if P[i] < prior.min() else None
            if kind is None:
                continue
            med = np.median(V[i - LB:i])
            ev.append(dict(name=name, asset=g["asset"][0], day=g["day"][i], kind=kind,
                           rvol=V[i] / med if med > 0 else np.nan, clv=clv[i],
                           **{f"f{k}": g[f"f{k}"][i] for k in KS}))
    e = pd.DataFrame(ev)
    e["month"] = e["day"].map(lambda d: d.year * 100 + d.month)
    return e


def reversal(sub, f, flag):
    out = []
    for kind, sgn in (("LOW", 1), ("HIGH", -1)):
        a = sub[(sub.kind == kind) & sub[flag]][f]
        b = sub[(sub.kind == kind) & ~sub[flag]][f]
        if len(a) and len(b):
            out.append(sgn * (a.mean() - b.mean()))
    return np.mean(out) if out else np.nan


def boot(sub, fn, rng, n=2000):
    um = np.unique(sub.month)
    grp = {m: sub[sub.month == m] for m in um}
    bs = [fn(pd.concat([grp[um[j]] for j in rng.integers(0, len(um), len(um))])) for _ in range(n)]
    return np.nanpercentile(bs, [2.5, 97.5])


def main():
    rng = np.random.default_rng(7)
    e = events(pd.read_pickle(CACHE))
    e = e[e["day"].map(lambda d: d.month % 2 == 1)].dropna(subset=["rvol"]).copy()
    q90 = e.groupby("asset")["rvol"].transform(lambda s: s.quantile(0.9))
    e["c20"], e["c15"], e["c90"] = e.rvol >= 2.0, e.rvol >= 1.5, e.rvol >= q90
    e["bar"] = e["c20"] & (((e.kind == "LOW") & (e.clv > 0)) | ((e.kind == "HIGH") & (e.clv < 0)))
    for asset in ("ETF", "FUT"):
        A = e[e.asset == asset]
        print(f"\n{'#' * 100}\n{asset} odd months: {len(A)} extreme sessions ({(A.kind == 'LOW').sum()} lows, "
              f"{(A.kind == 'HIGH').sum()} highs); RVOL median {A.rvol.median():.2f}, 90th pct {A.rvol.quantile(.9):.2f}")
        for flag, lab in (("c20", "RVOL >= 2.0 (primary)"), ("c15", "RVOL >= 1.5"), ("c90", "RVOL top decile"),
                          ("bar", "climax BAR (>= 2.0, closes off the extreme)")):
            nl = int((A[flag] & (A.kind == "LOW")).sum()); nh = int((A[flag] & (A.kind == "HIGH")).sum())
            print(f"\n   {lab}: climax lows {nl}, climax highs {nh}")
            for k in KS:
                f = f"f{k}"; S = A.dropna(subset=[f])
                cl = S[(S.kind == "LOW") & S[flag]][f].mean(); ol = S[(S.kind == "LOW") & ~S[flag]][f].mean()
                ch = S[(S.kind == "HIGH") & S[flag]][f].mean(); oh = S[(S.kind == "HIGH") & ~S[flag]][f].mean()
                r = reversal(S, f, flag); lo, hi = boot(S, lambda s: reversal(s, f, flag), rng)
                print(f"     {k:>2}d  LOW climax {cl:+.2f} other {ol:+.2f}   HIGH climax {ch:+.2f} other {oh:+.2f}   "
                      f"REVERSAL {r:+.3f} [{lo:+.3f}, {hi:+.3f}]" + ("  <--" if lo > 0 or hi < 0 else ""))


if __name__ == "__main__":
    main()
