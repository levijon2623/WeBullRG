"""
explore_cross9_fade.py -- WHY did the 5x9 counter-cross level fade? (user, 2026-12-08). DESCRIPTIVE: every ES / NQ / RTY
session (the cross9 holdout is spent, so both halves are read here); any explanation found needs a forward test.

The level (check_cross9_holdout, PASS ES even + NQ): a 5x9 counter-cross inside an aligned 1-min 5/9/21 stack resumes
the trend (15-min 1-sigma barrier race) more often than a sign-flip random walk; by year on ES even months
2019 +5.4 .. 2024 +2.3, 2025 -0.5, 2026 +0.0.

EVENTS  explore_ema_cross9.events, 1-min, every counter-cross (first and later -- the holdout showed no difference),
        regular hours 09:30-15:29 (RTH) and overnight 19:00-09:00 (ON). NULL: 3 sign-flipped paths per session.
        STAT = pooled FALSE-break share real minus null (pts), interval by resampling sessions.
HYPOTHESES (each a split of the same statistic)
  H0 noise      year by year with intervals; 2019-22 vs 2023-26 difference with an interval
  H1 vol        prior-20-session mean of the daily RTH 1-min sigma, terciles per instrument: does the era gap
                vanish inside a vol tercile?
  H2 0DTE       (a) ON vs RTH by era -- overnight has no 0DTE hedging flow; (b) SPX added Tuesday (2022-04-18) and
                Thursday (2022-05-11) expiries: ES RTH, Tue/Thu vs Mon/Wed/Fri, before vs after 2022-05-16
                (difference-in-differences); (c) prior-day SPY net GEX sign (2022-03-30 on)
  H3 crowding   do ES, NQ and RTY fade together (H0 per instrument)?

RESULT (2026-12-08; printout _cross9_fade.txt)
  H0 REAL on ES RTH: 2019-22 +3.84 [+2.59, +5.20] -> 2023-26 +0.60 [-0.65, +1.81], change -3.24 [-4.96, -1.52].
     NQ -1.23 (n.s., 1.57 -> 0.34); RTY never had much (+0.8 -> +0.1).
  H1 NOT vol mix: high-vol days fell 45% -> 21%, but ES fades INSIDE every tercile (low -6.2 [-9.6,-2.7], mid -2.3,
     high -2.1); the low-vol tercile faded most.
  H2a RTH-SPECIFIC: ES overnight barely faded (+2.41 -> +1.49 [+0.64, +2.28], change -0.92 n.s.) while RTH lost -3.24;
     NQ overnight ROSE (+1.16 -> +2.03); RTY overnight +2.26 -> +1.23. The effect survives where there is no 0DTE flow.
  H2b day-of-week DiD does NOT support the expiry-day mechanism: Tue/Thu (new SPX 0DTE days from 2022-05) lost LESS than
     Mon/Wed/Fri (ES DiD +1.96 [-1.55, +5.77], NQ +2.16) -- but 0DTE grew on every day after 2022, so it is not clean.
  H2c GEX: 2023-26 GEX+ days -0.15 vs GEX- +0.92 (dampening in the expected direction, both ~0); GEX+ day share 10% ->
     29%; the fade happens within GEX- days too (+4.93 -> +0.92), so the GEX mix is not the explanation.
  H3 not uniform: ES faded most, NQ some, RTY had little to lose -- the S&P complex, where 0DTE is concentrated.
  READ: a real, regular-hours, mostly-S&P change since 2022, not volatility or GEX mix; consistent with the 0DTE /
  intraday-hedging era (or RTH crowding), but the day-of-week test does not isolate expiries. Live today: ES / NQ / RTY
  OVERNIGHT still show it (+1.2..+2.0, 2023-26) -- descriptive, a forward-test candidate.

    python -X utf8 explore_cross9_fade.py
"""
from __future__ import annotations

import datetime as dt
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import explore_sessions as X                                       # noqa: E402
import explore_ema_stack as E                                      # noqa: E402
from explore_ema_cross9 import events                              # noqa: E402

CACHE = os.path.join(ROOT, "_ema_stack_cache")
NNULL = 3
FWD = dt.date(2026, 12, 7)
E.rng = np.random.default_rng(20261211)
rng = np.random.default_rng(20261212)
DID_CUT = dt.date(2022, 5, 16)


def build():
    rows = []
    for inst in ("ES", "NQ", "RTY"):
        S = X.sessions(inst)
        print(f"  {inst}: {len(S)} sessions", flush=True)
        for k, (day, (O, H, L, C, V)) in enumerate(S.items()):
            if day >= FWD:
                continue
            o, h, l, c = X.fill(O, H, L, C)
            sig = float(np.std(np.diff(np.log(c[930:1320]))))
            paths = [("real", (o, h, l, c))] + [("null", E.flip(o, h, l, c)) for _ in range(NNULL)]
            for kind, p in paths:
                agg = {}
                for r in events(*p, V, 1, 60, 1290, 1290, 1.0, None):
                    win = "RTH" if r["t"] >= 930 else "ON"
                    a = agg.setdefault(win, [0, 0, 0.0, 0])
                    r15 = r.get("r15")
                    if r15 in (1, -1):
                        a[0] += r15 == 1
                        a[1] += 1
                    if r15 in (1, -1, 0) and np.isfinite(r.get("hold", np.nan)):
                        a[2] += 1e4 * r["hold"] / r["P"]
                        a[3] += 1
                for win, a in agg.items():
                    rows.append(dict(inst=inst, day=day, kind=kind, win=win, cont=a[0], dec=a[1], hold=a[2], nh=a[3],
                                     sig=sig))
            if k % 400 == 0:
                print(f"    {k}", flush=True)
    D = pd.DataFrame(rows)
    D.to_pickle(os.path.join(CACHE, "cross9_fade.pkl"))
    return D


def per_day(D):
    """one row per (inst, day, win): real and null tallies side by side."""
    r = D[D.kind == "real"].set_index(["inst", "day", "win"])[["cont", "dec", "hold", "nh", "sig"]]
    n = D[D.kind == "null"].groupby(["inst", "day", "win"])[["cont", "dec"]].sum().rename(columns=lambda c: "n" + c)
    return r.join(n, how="inner").reset_index()


def stat(P, nb=1000):
    if len(P) < 20:
        return dict(est=np.nan, lo=np.nan, hi=np.nan, n=0)
    a = P[["cont", "dec", "ncont", "ndec"]].to_numpy(float)
    est = 100 * (a[:, 0].sum() / a[:, 1].sum() - a[:, 2].sum() / a[:, 3].sum())
    idx = rng.integers(0, len(a), (nb, len(a)))
    s = a[idx].sum(1)
    bs = 100 * (s[:, 0] / s[:, 1] - s[:, 2] / s[:, 3])
    return dict(est=est, lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), n=int(a[:, 1].sum()))


def diff(Pa, Pb, nb=1000):
    """stat(Pa) - stat(Pb), independent day resamples."""
    def arr(P):
        return P[["cont", "dec", "ncont", "ndec"]].to_numpy(float)
    A, B = arr(Pa), arr(Pb)
    f = lambda s: 100 * (s[..., 0] / s[..., 1] - s[..., 2] / s[..., 3])   # noqa: E731
    est = f(A.sum(0)) - f(B.sum(0))
    ia, ib = rng.integers(0, len(A), (nb, len(A))), rng.integers(0, len(B), (nb, len(B)))
    bs = f(A[ia].sum(1)) - f(B[ib].sum(1))
    return est, np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def fmt(s):
    return f"{s['est']:+5.2f} [{s['lo']:+5.2f}, {s['hi']:+5.2f}] n{s['n']}"


def main():
    p = os.path.join(CACHE, "cross9_fade.pkl")
    D = pd.read_pickle(p) if os.path.exists(p) and "--rebuild" not in sys.argv else build()
    P = per_day(D)
    P["year"] = P.day.map(lambda d: d.year)
    P["era"] = np.where(P.year <= 2022, "2019-22", "2023-26")
    # H1: prior-20-session vol regime (causal), terciles per instrument
    P = P.sort_values(["inst", "win", "day"])
    sigd = P[P.win == "RTH"][["inst", "day", "sig"]].drop_duplicates().sort_values(["inst", "day"])
    sigd["rv20"] = sigd.groupby("inst").sig.transform(lambda s: s.shift(1).rolling(20, min_periods=15).mean())
    sigd["volT"] = sigd.groupby("inst").rv20.transform(lambda s: pd.qcut(s, 3, labels=["low", "mid", "high"]))
    P = P.merge(sigd[["inst", "day", "volT"]], on=["inst", "day"], how="left")

    print("=" * 100 + "\nH0 / H3  by year: FALSE-break share real minus random walk (pts) [95%], RTH\n" + "=" * 100)
    for inst in ("ES", "NQ", "RTY"):
        Q = P[(P.inst == inst) & (P.win == "RTH")]
        print(f"  {inst}: " + " | ".join(f"{y} {stat(g)['est']:+.1f} [{stat(g)['lo']:+.1f},{stat(g)['hi']:+.1f}]"
                                         for y, g in Q.groupby("year")))
        e1, e2 = Q[Q.era == "2019-22"], Q[Q.era == "2023-26"]
        d, lo, hi = diff(e2, e1)
        print(f"     2019-22 {fmt(stat(e1))}   2023-26 {fmt(stat(e2))}   change {d:+.2f} [{lo:+.2f}, {hi:+.2f}]")

    print("\n" + "=" * 100 + "\nH1  vol regime (prior-20-session RTH sigma tercile) x era, RTH\n" + "=" * 100)
    for inst in ("ES", "NQ", "RTY"):
        Q = P[(P.inst == inst) & (P.win == "RTH")]
        print(f"  {inst}: era mix of vol terciles (2023-26 share of high-vol days "
              f"{100 * (Q[Q.era == '2023-26'].volT == 'high').mean():.0f}% vs 2019-22 "
              f"{100 * (Q[Q.era == '2019-22'].volT == 'high').mean():.0f}%)")
        for vt in ("low", "mid", "high"):
            a, b = Q[(Q.volT == vt) & (Q.era == "2019-22")], Q[(Q.volT == vt) & (Q.era == "2023-26")]
            d, lo, hi = diff(b, a)
            print(f"     {vt:4}: 2019-22 {fmt(stat(a))} | 2023-26 {fmt(stat(b))} | change {d:+.2f} [{lo:+.2f}, {hi:+.2f}]")

    print("\n" + "=" * 100 + "\nH2a  overnight (no 0DTE hedging) vs regular hours, by era\n" + "=" * 100)
    for inst in ("ES", "NQ", "RTY"):
        for win in ("RTH", "ON"):
            Q = P[(P.inst == inst) & (P.win == win)]
            a, b = Q[Q.era == "2019-22"], Q[Q.era == "2023-26"]
            d, lo, hi = diff(b, a)
            print(f"  {inst} {win:3}: 2019-22 {fmt(stat(a))} | 2023-26 {fmt(stat(b))} | change {d:+.2f} [{lo:+.2f}, {hi:+.2f}]")

    print("\n" + "=" * 100 + f"\nH2b  difference-in-differences: SPX Tue/Thu 0DTE expiries from {DID_CUT} (ES/NQ/RTY RTH)\n" + "=" * 100)
    for inst in ("ES", "NQ", "RTY"):
        Q = P[(P.inst == inst) & (P.win == "RTH") & (P.day >= dt.date(2019, 1, 1))]
        tt = Q.day.map(lambda d: d.weekday() in (1, 3))
        aft = Q.day >= DID_CUT
        cells = {(t, a_): Q[(tt == t) & (aft == a_)] for t in (True, False) for a_ in (False, True)}
        st = {k: stat(v) for k, v in cells.items()}
        est = (st[(True, True)]["est"] - st[(True, False)]["est"]) - (st[(False, True)]["est"] - st[(False, False)]["est"])
        bs = []
        for _ in range(500):
            vals = {}
            for k, v in cells.items():
                a = v[["cont", "dec", "ncont", "ndec"]].to_numpy(float)
                s = a[rng.integers(0, len(a), len(a))].sum(0)
                vals[k] = 100 * (s[0] / s[1] - s[2] / s[3])
            bs.append((vals[(True, True)] - vals[(True, False)]) - (vals[(False, True)] - vals[(False, False)]))
        print(f"  {inst}: Tue/Thu before {st[(True, False)]['est']:+.2f} after {st[(True, True)]['est']:+.2f} | "
              f"Mon/Wed/Fri before {st[(False, False)]['est']:+.2f} after {st[(False, True)]['est']:+.2f} | "
              f"DiD {est:+.2f} [{np.percentile(bs, 2.5):+.2f}, {np.percentile(bs, 97.5):+.2f}]  "
              f"(0DTE story predicts NEGATIVE: Tue/Thu lose more once they get expiries)")

    print("\n" + "=" * 100 + "\nH2c  prior-day SPY net GEX sign (2022-03-30 on), RTH\n" + "=" * 100)
    import polars as pl
    g = pl.read_parquet("historical/GEXSPY.parquet", columns=["date", "net_gex_prior"]).to_pandas()
    gex = dict(zip(g.date, np.sign(g.net_gex_prior)))
    for inst in ("ES", "NQ", "RTY"):
        Q = P[(P.inst == inst) & (P.win == "RTH")].copy()
        Q["gex"] = Q.day.map(gex)
        out = []
        for sgn, lab in ((1, "GEX+"), (-1, "GEX-")):
            for era in ("2019-22", "2023-26"):
                s = stat(Q[(Q.gex == sgn) & (Q.era == era)])
                out.append(f"{lab} {era} {fmt(s)}")
        print(f"  {inst}: " + " | ".join(out))
        print(f"      share of GEX+ days: 2022 {100 * (Q[Q.year == 2022].gex == 1).mean():.0f}%, 2023-26 "
              f"{100 * (Q[Q.era == '2023-26'].gex == 1).mean():.0f}%")


if __name__ == "__main__":
    main()
