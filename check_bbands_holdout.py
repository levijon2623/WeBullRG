"""
check_bbands_holdout.py -- PRE-REGISTERED 2026-12-09 (user: "Yes, lock it and run the holdout"). Committed BEFORE any
even-month row is built or read. Runs ONCE (writes _ema_stack_cache/BBANDS_RESULT.txt and refuses to run again).

CLAIM (explore_bbands.py / explore_bbands_screen.py / explore_bbands_gexnow.py, odd months): the Bollinger stretch
behaves differently by the PRIOR-DAY dealer gamma regime -- after a positive-GEX day stretches beyond 2 sigma snap back
(the further, the harder), after a negative-GEX day they do not (and walk past ~2.5 sigma). Discovery, odd months
2024-08..2026-11, |z| >= 2 rows: GEX- minus GEX+ HOLD +0.67 bp [+0.07, +1.30] ES 1-min, +0.69 [+0.11, +1.29] SPY 1-min.
Secondary: a stretch carrying price AWAY from VWAP walks more than one heading back toward it (VW_DIR, IC ~+0.02).

DEFINITIONS (explore_bbands_screen.session_rows, unchanged): 1-minute bars; z = (close - SMA20) / SD20 (population SD,
20 one-minute bars); rows = every bar 09:30-15:29 with |z| >= 1.5 whose 15-min outcome is decided or timed out (both
barriers in one minute excluded); s = sign(z). HOLD (bp) = +barrier if the barrier on the stretch side is hit first,
-barrier if the other, else the stretch-direction 15-min log move; barrier = sigma1 x sqrt(15), sigma1 = std of 1-min
log returns over the prior 60 min. GEX = sign of historical/GEXSPY.parquet net_gex_prior for the session date (the
prior day's SPY net GEX, known before the open), days 2022-03-30 on. VW_DIR = s x sign(close - session VWAP from 09:30).
ES = lake futures 1-min (explore_sessions.sessions); SPY = historical/SPY.parquet (08:00 warm-up).

STATISTICS (rows with |z| >= 2, sessions in EVEN calendar months before 2026-12-07; interval by resampling days, 2,000;
one-sided lower bound = 5th percentile)
  H   ES 1-min:   mean HOLD on GEX- days minus mean HOLD on GEX+ days.          PASS = lower bound > 0.
  R   SPY 1-min:  the same.                                                     REPLICATED = lower bound > 0.
  S1  ES 1-min:   mean HOLD with VW_DIR = +1 minus VW_DIR = -1 (secondary claim, own verdict: lower bound > 0;
      SPY 1-min replication reported the same way).
VERDICT: PASS + replicated = a fact for the user's discretion (fade stretches after GEX+ days, let them run after GEX- days);
PASS alone = partial; no PASS = nothing, whatever SPY shows. Descriptive (not scored): HOLD by |z| bucket x GEX, by year.
MACHINERY (first, on ODD months -- discovery, already read; a failure stops the run before any even month is built):
  M1 the builder reproduces the cached discovery rows (_ema_stack_cache/bb_screen_odd.pkl) for 40 ES and 20 SPY odd
     sessions: same row count and HOLD within 1e-9;
  M2 GEX labels shuffled across odd-month days, 20 times: mean of the ES statistic within +-0.3 bp of 0.
WHAT A PASS BUYS: context for manual trading -- tiny (well under 1 bp), not a standalone trade.

RESULT (run once, 2026-12-09; _ema_stack_cache/BBANDS_RESULT.txt): machinery OK (M1 rows identical ES 4,376 / SPY 2,164;
  M2 shuffled -0.083 bp).
  H  ES even months (575 days): GEX- minus GEX+ +0.454 bp [+0.015, +0.897], one-sided lower +0.088 -> PASS.
  R  SPY even months (375 days): +0.090 bp [-0.546, +0.653] -> not replicated.
  S1 ES VW_DIR away minus toward +0.439 bp [-0.057, +0.943], one-sided lower +0.013 -> PASS (barely); SPY -0.081 -> not.
  VERDICT (GEX claim): PASS, not replicated (partial).
  Descriptive: ES by year 2022 +1.38, 2023 +0.92, 2024 +0.35, 2025 -0.03, 2026 +0.53; SPY 2023 +0.64, 2024 +0.34,
  2025 -0.46, 2026 +0.14 -- the pass leans on 2022-23 (SPY starts 2023-10). ES GEX+ snaps back at 2-2.5 sigma (-0.38)
  but not at 3+ (+0.28): the "harder the further" shape did not repeat. All under 1 bp.

    python -X utf8 check_bbands_holdout.py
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
import explore_bbands_screen as B                                  # noqa: E402

OUT = os.path.join(B.CACHE, "BBANDS_RESULT.txt")
FWD = dt.date(2026, 12, 7)
GEX0 = dt.date(2022, 3, 30)
rng = np.random.default_rng(20261216)


def gexmap():
    import polars as pl
    g = pl.read_parquet("historical/GEXSPY.parquet", columns=["date", "net_gex_prior"]).to_pandas()
    return dict(zip(pd.to_datetime(g.date).dt.date, np.sign(g.net_gex_prior)))


def rows_for(inst, keep, gex, limit=None):
    S = X.sessions("ES") if inst == "ES" else E.spy_days()
    fill = X.fill if inst == "ES" else E.fill
    r0, last, mod0 = (930, 1290, 1080) if inst == "ES" else (90, 450, 480)
    rth = (930, 1320) if inst == "ES" else (90, 480)
    sigs, rngs, out, n = [], [], [], 0
    for k, (day, (O, H, L, C, V)) in enumerate(S.items()):
        o, h, l, c = fill(O, H, L, C)
        sigs.append(float(np.std(np.diff(np.log(c[rth[0]:rth[1]])))))
        rngs.append(float(np.max(h[rth[0]:rth[1]]) - np.min(l[rth[0]:rth[1]])))
        if k < 21 or not keep(day):
            continue
        rows = B.session_rows(o, h, l, c, V, 1, r0, last, mod0, float(np.mean(sigs[-21:-1])), float(np.mean(rngs[-21:-1])),
                              gex.get(day, np.nan), None, None, None)
        for r in rows:
            r.update(inst=inst, day=day, tf=1)
        out += rows
        n += 1
        if limit and n >= limit:
            break
    return pd.DataFrame(out)


def split(D, col, a, b, nb=2000):
    X_ = D[(D.AZ >= 2) & D[col].isin([a, b])]
    g = X_.groupby(["day", col]).hold.agg(["sum", "size"]).unstack(col).fillna(0)
    arr = g.to_numpy(float)
    cols = list(g.columns)
    sa, ca, sb, cb = cols.index(("sum", a)), cols.index(("size", a)), cols.index(("sum", b)), cols.index(("size", b))
    f = lambda s: s[..., sa] / s[..., ca] - s[..., sb] / s[..., cb]    # noqa: E731
    est = f(arr.sum(0))
    bs = f(arr[rng.integers(0, len(arr), (nb, len(arr)))].sum(1))
    return dict(est=est, lo5=np.percentile(bs, 5), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5),
                na=int(arr[:, ca].sum()), nb=int(arr[:, cb].sum()), days=len(arr))


def fmt(name, s, a="GEX-", b="GEX+"):
    return (f"{name}: {s['est']:+.3f} bp [95% {s['lo']:+.3f}, {s['hi']:+.3f}; one-sided lower {s['lo5']:+.3f}] "
            f"({a} rows {s['na']}, {b} rows {s['nb']}, {s['days']} days)")


def main():
    if os.path.exists(OUT):
        sys.exit(f"{OUT} exists -- run once")
    L = []
    gex = gexmap()
    # M1: builder == cached discovery rows
    cache = pd.read_pickle(os.path.join(B.CACHE, "bb_screen_odd.pkl"))
    ok1 = True
    for inst, lim in (("ES", 40), ("SPY", 20)):
        new = rows_for(inst, lambda d: d.month % 2 == 1 and d < FWD, gex, limit=lim)
        old = cache[(cache.inst == inst) & (cache.tf == 1) & cache.day.isin(set(new.day))]
        same = len(new) == len(old) and np.allclose(np.sort(new.hold.to_numpy()), np.sort(old.hold.to_numpy()), atol=1e-9)
        ok1 &= bool(same)
        L.append(f"M1 {inst}: {len(new)} rebuilt rows vs {len(old)} cached -> {'same' if same else 'DIFFERENT'}")
    # M2: shuffled GEX labels on odd months
    odd = cache[(cache.inst == "ES") & (cache.tf == 1) & (cache.day >= GEX0)].copy()
    odd["GEX"] = odd.day.map(gex)
    dl = sorted(set(odd.day))
    sh = []
    for _ in range(20):
        perm = dict(zip(dl, rng.permutation([gex.get(d) for d in dl])))
        sh.append(split(odd.assign(GEX=odd.day.map(perm)), "GEX", -1.0, 1.0, nb=50)["est"])
    m2 = float(np.mean(sh))
    ok = ok1 and abs(m2) <= 0.3
    L.append(f"M2 shuffled GEX labels (ES odd): mean statistic {m2:+.3f} bp (+-0.3) -> {'OK' if ok else 'STOP'}")
    print("\n".join(L), flush=True)
    if not ok:
        open(OUT, "w").write("\n".join(L) + "\nmachinery failed -- nothing read\n")
        sys.exit("machinery failed -- nothing read")
    even = lambda d: d.month % 2 == 0 and d < FWD and d >= GEX0     # noqa: E731
    ES = rows_for("ES", even, gex)
    SP = rows_for("SPY", even, gex)
    H = split(ES, "GEX", -1.0, 1.0)
    passed = H["lo5"] > 0
    L.append(fmt("H  ES 1-min EVEN months, GEX- minus GEX+ HOLD at |z|>=2", H) + f"  -> {'PASS' if passed else 'FAIL'}")
    R = split(SP, "GEX", -1.0, 1.0)
    rep = R["lo5"] > 0
    L.append(fmt("R  SPY 1-min EVEN months (replication)", R) + f"  -> {'REPLICATED' if rep else 'not replicated'}")
    S1 = split(ES, "VW_DIR", 1.0, -1.0)
    L.append(fmt("S1 ES 1-min VW_DIR away minus toward", S1, "away", "toward") + f"  -> {'PASS' if S1['lo5'] > 0 else 'FAIL'}")
    S1r = split(SP, "VW_DIR", 1.0, -1.0)
    L.append(fmt("   SPY 1-min VW_DIR (replication)", S1r, "away", "toward") + f"  -> {'REPLICATED' if S1r['lo5'] > 0 else 'not replicated'}")
    for nm, D in (("ES", ES), ("SPY", SP)):
        t = D[D.GEX.isin([1.0, -1.0])].assign(azb=pd.cut(D.AZ, [1.5, 2, 2.5, 3, 99], right=False, labels=["1.5-2", "2-2.5", "2.5-3", "3+"]))
        g = t.groupby(["GEX", "azb"], observed=True).hold.agg(["mean", "size"])
        L.append(f"     descriptive {nm} HOLD by |z| x GEX: " + " | ".join(
            f"{'GEX+' if a > 0 else 'GEX-'} {b} {r['mean']:+.2f} (n{int(r['size'])})" for (a, b), r in g.iterrows()))
        by = []
        for y, g2 in D.groupby(D.day.map(lambda d: d.year)):
            try:
                by.append(f"{y} {split(g2, 'GEX', -1.0, 1.0, nb=200)['est']:+.2f}")
            except ValueError:
                pass
        L.append(f"     descriptive {nm} by year: " + ", ".join(by))
    verdict = ("PASS + replicated" if passed and rep else "PASS, not replicated (partial)" if passed else
               "FAIL (nothing, whatever SPY shows)")
    L.append(f"VERDICT (GEX claim): {verdict}")
    print("\n".join(L[3:]))
    open(OUT, "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
