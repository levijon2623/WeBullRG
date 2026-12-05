"""
explore_vwap_age.py
===================
DOES VWAP "MATURE"? DAILY BY TIME OF DAY, AND WEEKLY / MONTHLY ANCHORED VWAP (user, 2026-12-04, after a Trader Dale
article claiming a fresh VWAP is unreliable and should be left alone for ~5 hours / 2 days / 10 days: "watch for anything
unusual rather than only something specific -- his priors aren't great, so let's remain open to other leads").

EXPLORATORY / DESCRIPTIVE, ETF ODD months only (2023-11 .. 2026-11; the even months are spent for VWAP-touch questions by
check_vwap_magnet). Anything worth confirming goes to the ES / NQ / RTY 2019-01 .. 2023-09 futures, pre-registered first.

SAME MACHINERY AS check_vwap_magnet (imported, unchanged): 15-second path (explore_breach_patterns.path / smooth), TOUCH =
within 2 bp after >= 15 bp away on one side, 09:45-15:30; BOUNCE = 15 bp back the way it came first, BREAK = 15 bp
through first, within 30 min, else NEITHER; FAKES = the same level x (1 +- 0.5%), pooled.
LEVELS  DAILY    session VWAP from 09:30 through the previous minute (close x volume, historical/{T} RTH minutes)
        WEEKLY   the same, anchored at the week's first session's 09:30 (RTH minutes only); on the week's first session
                 it equals the daily VWAP
        MONTHLY  the same, anchored at the month's first session
AGE     daily: touch time 09:45-10:30 / 10:30-12:00 / 12:00-14:30 / 14:30-15:30 (Dale's "5 hours" ~ 14:30 for a 6.5-hour
        session); weekly: session 1 (= daily) / 2 / 3+ of the week; monthly: session 1 / 2-10 / 11+ of the month.
REPORTED, per level x age: touches per session (real vs fakes: does price come to it more than to a nearby line?),
        BOUNCE / BREAK / NEITHER for real and fakes, and real - fake BOUNCE and NEITHER gaps with a 95% session-block
        bootstrap. Also by ticker and by approach side. Looking for anything that stands out, not one claim.

RESULT 2026-12-04 (385 odd-month sessions x SPY / QQQ / IWM):
  DAILY -- NO MATURING. The magnet (bounce below fakes, lingering above) holds at EVERY age: bounce gap 09:45-10:30 -17.0
    [-22.9, -11.6], 10:30-12:00 -14.7, 12:00-14:30 -12.3, 14:30-15:30 -15.0 [-22.0, -8.1]; what changes with age is the
    replacement: early touches BREAK through (50.7% vs fakes 39.4%), later ones LINGER (neither 7.8% -> 37%). Dale's
    "trust it after ~5 hours" is not seen -- the old VWAP is no more a bounce level than the young one. Real VWAP is
    touched ~3x as often as a line 0.5% away (3.16 vs 1.10 per session): mechanical, it follows price.
  WEEKLY -- after its first session (= the daily) it is an ordinary line: bounce gap session 2 -0.5 [-7.4, +7.0],
    sessions 3+ -0.1 [-4.1, +3.7]; a little lingering on session 2 (+8.0) that fades by 3+ (+3.1, interval touches 0).
  MONTHLY -- THE UNUSUAL ONE: sessions 2-10 of the month BOUNCE MORE than fakes, +10.9 [+5.0, +17.1] (48.4% vs 37.5%,
    353 touches), with no lingering (-4.3) -- the opposite of Dale's "leave it alone for 10 days"; sessions 11+ nothing
    (-0.1 [-6.1, +6.2]); session 1 is the daily. Present for all three tickers in the pooled monthly row (+2..+4, not
    split by age per ticker). Sessions 2-10 split: SPY 54.7 vs 35.7, QQQ 44.0 vs 35.1, IWM 48.1 vs 41.1; from above +10.1,
    from below +11.9; 2024 +13, 2025 +12, 2026 +11. ~40 cells x 2 gaps were looked at, so this is a LEAD for the futures
    holdout, not a finding.

Usage: python explore_vwap_age.py [--rebuild]
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import pickle
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
import explore_breach_patterns as E      # noqa: E402
from check_vwap_magnet import touches    # noqa: E402

CACHE = os.path.join("_exit_lab_cache", "vwap_age.pkl")
FAKE = 0.005
TICKERS = ("SPY", "QQQ", "IWM")


def rth_minutes(tk):
    import polars as pl
    h = (pl.scan_parquet(f"historical/{tk}.parquet")
         .with_columns(sec=pl.col("minute_et").dt.hour().cast(pl.Int64) * 3600 + pl.col("minute_et").dt.minute().cast(pl.Int64) * 60,
                       d=pl.col("date").cast(pl.Utf8).str.slice(0, 10))
         .filter((pl.col("sec") >= 34200) & (pl.col("sec") < 57600)).select("d", "sec", "close", "volume")
         .collect().to_pandas())
    out = {}
    for d, g in h.groupby("d"):
        g = g.sort_values("sec")
        out[dt.date.fromisoformat(d)] = (g["sec"].to_numpy(), g["close"].to_numpy(float), g["volume"].to_numpy(float))
    return out


def one_day(args):
    day, info = args          # info: {tk: (secs, close, vol, prior_week_pv, prior_week_v, prior_month_pv, prior_month_v)}
    P = E.path(day)
    out = []
    for tk, c in P.items():
        if tk not in info:
            continue
        secs, cl, vo, wpv, wv, mpv, mv = info[tk]
        pv, vv = np.cumsum(cl * vo), np.cumsum(vo)
        prev_pv, prev_v = np.r_[0.0, pv[:-1]], np.r_[0.0, vv[:-1]]     # through the PREVIOUS minute
        lv = {}
        for lab, apv, av in (("DAILY", 0.0, 0.0), ("WEEKLY", wpv, wv), ("MONTHLY", mpv, mv)):
            den = prev_v + av
            lv[lab] = dict(zip(secs, np.where(den > 0, (prev_pv + apv) / np.maximum(den, 1e-9), np.nan)))
        s = E.smooth(c)
        mins = [(34200 + i * E.BAR) // 60 * 60 for i in range(len(s))]
        for lab, mp in lv.items():
            ref = np.array([mp.get(m, np.nan) for m in mins])
            for grid, r in ((lab, ref), (lab + "_FAKE", ref * (1 + FAKE)), (lab + "_FAKE", ref * (1 - FAKE))):
                for i, side, res in touches(s, r):
                    out.append(dict(tk=tk, day=day, level=lab, real=not grid.endswith("FAKE"), side=side, out=res,
                                    sec=34200 + i * E.BAR))
    return out


def build():
    data = {tk: rth_minutes(tk) for tk in TICKERS}
    days_all = sorted(set().union(*[set(v) for v in data.values()]))
    # trading-session index within week / month, and prior-session sums inside the anchor
    jobs, meta = [], {}
    for tk in TICKERS:
        D = data[tk]
        wk, mo = {}, {}
        for d in sorted(D):
            wkey, mkey = d.isocalendar()[:2], (d.year, d.month)
            wk.setdefault(wkey, []).append(d); mo.setdefault(mkey, []).append(d)
        for d in sorted(D):
            wl = wk[d.isocalendar()[:2]]; ml = mo[(d.year, d.month)]
            wprior = [x for x in wl if x < d]; mprior = [x for x in ml if x < d]
            s = lambda xs, k: float(sum((D[x][1] * D[x][2]).sum() if k == 0 else D[x][2].sum() for x in xs))  # noqa: E731
            meta[(tk, d)] = (D[d][0], D[d][1], D[d][2], s(wprior, 0), s(wprior, 1), s(mprior, 0), s(mprior, 1),
                             len(wprior) + 1, len(mprior) + 1)
    days = [d for d in days_all if d.month % 2 == 1 and dt.date(2023, 10, 26) <= d <= dt.date(2026, 11, 25)]
    for d in days:
        info = {tk: meta[(tk, d)][:7] for tk in TICKERS if (tk, d) in meta}
        if info:
            jobs.append((d, info))
    print(f"{len(jobs)} odd-month sessions", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for i, r in enumerate(ex.map(one_day, jobs, chunksize=2), 1):
            rows += r
            if i % 50 == 0:
                print(f"  {i}/{len(jobs)}", flush=True)
    df = pd.DataFrame(rows)
    df["wk_n"] = [meta[(t, d)][7] for t, d in zip(df.tk, df.day)]
    df["mo_n"] = [meta[(t, d)][8] for t, d in zip(df.tk, df.day)]
    pickle.dump(dict(df=df, n_sessions=len(jobs)), open(CACHE, "wb"))
    return df, len(jobs)


def age(r):
    if r.level == "DAILY":
        s = r.sec
        return ("1) 09:45-10:30" if s < 37800 else "2) 10:30-12:00" if s < 43200 else "3) 12:00-14:30" if s < 52200
                else "4) 14:30-15:30")
    if r.level == "WEEKLY":
        return "1) session 1 (= daily)" if r.wk_n == 1 else "2) session 2" if r.wk_n == 2 else "3) sessions 3+"
    return "1) session 1 (= daily)" if r.mo_n == 1 else "2) sessions 2-10" if r.mo_n <= 10 else "3) sessions 11+"


def table(sub, label, n_sess, rng):
    real, fake = sub[sub.real], sub[~sub.real]
    if len(real) < 20:
        return
    days = sorted(sub.day.unique())
    di = {d: i for i, d in enumerate(days)}

    def counts(df):
        a = np.zeros((len(days), 3))
        for d, o in zip(df.day, df.out):
            a[di[d], ("BOUNCE", "BREAK", "NEITHER").index(o)] += 1
        return a
    A, F = counts(real), counts(fake)
    idx = rng.integers(0, len(days), size=(2000, len(days)))

    def gap(k):
        ra = A[idx].sum(1); fa = F[idx].sum(1)
        g = ra[:, k] / np.maximum(ra.sum(1), 1) - fa[:, k] / np.maximum(fa.sum(1), 1)
        return np.percentile(g, [2.5, 97.5]) * 100
    pr = A.sum(0) / A.sum() * 100; pf = F.sum(0) / max(F.sum(), 1) * 100
    lb, hb = gap(0); ln, hn = gap(2)
    flag = "  <--" if (lb > 0 or hb < 0 or ln > 0 or hn < 0) else ""
    print(f"   {label:26}{len(real):>6}{len(real) / n_sess:>6.2f}{len(fake) / 2 / n_sess:>6.2f}   "
          f"{pr[0]:>5.1f}/{pr[1]:>4.1f}/{pr[2]:>4.1f}  {pf[0]:>5.1f}/{pf[1]:>4.1f}/{pf[2]:>4.1f}   "
          f"{pr[0] - pf[0]:>+6.1f} [{lb:>+5.1f},{hb:>+5.1f}]  {pr[2] - pf[2]:>+6.1f} [{ln:>+5.1f},{hn:>+5.1f}]{flag}")


def report(df, n_sess):
    rng = np.random.default_rng(7)
    df = df.copy()
    df["age"] = [age(r) for r in df.itertuples()]
    hdr = (f"   {'':26}{'touches':>6}{'/sess':>6}{'fake':>6}   {'real B/Br/N %':>16}  {'fake B/Br/N %':>16}   "
           f"{'BOUNCE gap [95%]':>20}  {'NEITHER gap [95%]':>20}")
    for lvl in ("DAILY", "WEEKLY", "MONTHLY"):
        L = df[df.level == lvl]
        print(f"\n== {lvl} VWAP  ({n_sess} odd-month sessions x 3 tickers; /sess = touches per ticker-session, fake = per "
              f"fake line)")
        print(hdr)
        table(L, "ALL", n_sess * 3, rng)
        for a in sorted(L.age.unique()):
            s = L[L.age == a]
            table(s, a, s.day.nunique() * 3, rng)
        for tk in TICKERS:
            table(L[L.tk == tk], f"ticker {tk}", n_sess, rng)
        for sd, nm in ((1, "from above (support)"), (-1, "from below (resistance)")):
            table(L[L.side == sd], nm, n_sess * 3, rng)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    a = ap.parse_args()
    if a.rebuild or not os.path.exists(CACHE):
        df, n = build()
    else:
        z = pickle.load(open(CACHE, "rb")); df, n = z["df"], z["n_sessions"]
    report(df, n)
