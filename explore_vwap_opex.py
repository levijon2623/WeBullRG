"""
explore_vwap_opex.py
====================
ANCHOR THE VWAP TO MONTHLY OPEX (user, 2026-12-04: "one more discovery question before we lock -- what if we anchor to
OPEX?"), side by side with the calendar-month anchor whose sessions 2-10 bounced more than fakes (explore_vwap_age).

WHY IT IS A GOOD QUESTION: sessions 2-10 of a calendar month always fall BEFORE that month's OPEX (the 3rd Friday is the
15th at the earliest) -- they are the back half of the previous OPEX cycle. If expiry positioning is what makes the
early-month monthly VWAP hold, an OPEX-anchored VWAP should show it more cleanly; if not, the calendar month it is.

EXPLORATORY, ETF ODD months only (touch day in an odd month), the machinery of explore_vwap_age / check_vwap_magnet
unchanged (15-second path, 2 bp touch after 15 bp away, bounce / break 15 bp within 30 min, fakes x (1 +- 0.5%)).
ANCHORS (RTH minutes only, VWAP through the previous minute)
  MONTH       first session of the calendar month                  (= explore_vwap_age MONTHLY)
  OPEX_DAY    09:30 of monthly OPEX (3rd Friday; the prior session if that is a holiday) -- OPEX is session 1
  POST_OPEX   the first session AFTER monthly OPEX -- the new expiry cycle's session 1
AGE  session in the anchor's cycle: 1 (= the daily VWAP) / 2-5 / 6-10 / 11-15 / 16+.

RESULT 2026-12-04 (385 odd-month sessions; bounce gap real - fakes, 95% session-block):
  MONTH      2-5 +7.5 [-0.7, +15.8]   6-10 +15.3 [+6.5, +24.6]   11-15 -1.0   16+ +0.9      (session 1 = daily magnet)
  OPEX_DAY   2-5 -0.9                 6-10 +1.5                  11-15 -0.7   16+ +5.8 [-5.9, +16.3]
  POST_OPEX  2-5 -6.7 [-13.5, -0.2]   6-10 +0.5                  11-15 +1.7   16+ +1.3
  -> NOT expiry positioning: no OPEX-anchored VWAP is a bounce level at any age. And NOT the calendar dates: days ~8-14,
     where the month anchor is strongest, are sessions ~16-20 of the OPEX-day cycle, and that line shows nothing there.
     It is the MONTH-TO-DATE VWAP line itself (a real institutional execution benchmark -- a hypothesis, not shown),
     building through sessions 2-5 to a peak in 6-10 and gone from 11. The holdout claim stays the one made BEFORE this
     split: calendar-month VWAP, sessions 2-10 (6-10 is a finer cut of the same lead, reported only).

Usage: python explore_vwap_opex.py [--rebuild]
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
import explore_breach_patterns as E      # noqa: E402
import market_calendar as MC             # noqa: E402
from check_vwap_magnet import touches    # noqa: E402
from explore_vwap_age import FAKE, TICKERS, rth_minutes, table   # noqa: E402

CACHE = os.path.join("_exit_lab_cache", "vwap_opex.pkl")
ANCHORS = ("MONTH", "OPEX_DAY", "POST_OPEX")


def monthly_opex(y, m):
    d = dt.date(y, m, 15)
    d += dt.timedelta(days=(4 - d.weekday()) % 7)
    return d if MC.is_trading_day(d) else MC.previous_trading_day(d)


def cycle_key(d, anchor):
    """(cycle id) the session d belongs to under `anchor`."""
    if anchor == "MONTH":
        return (d.year, d.month)
    ox = monthly_opex(d.year, d.month)
    if anchor == "OPEX_DAY":                       # cycle starts ON opex
        if d >= ox:
            return (d.year, d.month)
        pm = (d.replace(day=1) - dt.timedelta(days=1))
        return (pm.year, pm.month)
    if d > ox:                                     # POST_OPEX: starts the session after opex
        return (d.year, d.month)
    pm = (d.replace(day=1) - dt.timedelta(days=1))
    return (pm.year, pm.month)


def one_day(args):
    day, info = args                 # info: {tk: (secs, close, vol, {anchor: (prior_pv, prior_v)})}
    P = E.path(day)
    out = []
    for tk, c in P.items():
        if tk not in info:
            continue
        secs, cl, vo, pri = info[tk]
        pv, vv = np.cumsum(cl * vo), np.cumsum(vo)
        prev_pv, prev_v = np.r_[0.0, pv[:-1]], np.r_[0.0, vv[:-1]]
        s = E.smooth(c)
        mins = [(34200 + i * E.BAR) // 60 * 60 for i in range(len(s))]
        for lab, (apv, av) in pri.items():
            den = prev_v + av
            mp = dict(zip(secs, np.where(den > 0, (prev_pv + apv) / np.maximum(den, 1e-9), np.nan)))
            ref = np.array([mp.get(m, np.nan) for m in mins])
            for real, r in ((True, ref), (False, ref * (1 + FAKE)), (False, ref * (1 - FAKE))):
                for i, side, res in touches(s, r):
                    out.append(dict(tk=tk, day=day, level=lab, real=real, side=side, out=res, sec=34200 + i * E.BAR))
    return out


def build():
    data = {tk: rth_minutes(tk) for tk in TICKERS}
    meta, nidx = {}, {}
    for tk in TICKERS:
        D = data[tk]
        tot = {d: (float((D[d][1] * D[d][2]).sum()), float(D[d][2].sum())) for d in D}
        pri = {}
        for an in ANCHORS:
            run, cur = (0.0, 0.0), None
            n = 0
            for d in sorted(D):
                k = cycle_key(d, an)
                if k != cur:
                    run, cur, n = (0.0, 0.0), k, 0
                n += 1
                pri.setdefault(d, {})[an] = run
                nidx[(tk, d, an)] = n
                run = (run[0] + tot[d][0], run[1] + tot[d][1])
        for d in D:
            meta[(tk, d)] = (D[d][0], D[d][1], D[d][2], pri[d])
    days = sorted({d for (_tk, d) in meta if d.month % 2 == 1 and dt.date(2023, 10, 26) <= d <= dt.date(2026, 11, 25)})
    jobs = [(d, {tk: meta[(tk, d)] for tk in TICKERS if (tk, d) in meta}) for d in days]
    print(f"{len(jobs)} odd-month sessions", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for r in ex.map(one_day, jobs, chunksize=2):
            rows += r
    df = pd.DataFrame(rows)
    df["n"] = [nidx[(t, d, a)] for t, d, a in zip(df.tk, df.day, df.level)]
    pickle.dump(dict(df=df, n_sessions=len(jobs)), open(CACHE, "wb"))
    return df, len(jobs)


def bucket(n):
    return ("1) session 1 (= daily)" if n == 1 else "2) sessions 2-5" if n <= 5 else "3) sessions 6-10" if n <= 10
            else "4) sessions 11-15" if n <= 15 else "5) sessions 16+")


def report(df, n_sess):
    rng = np.random.default_rng(7)
    df = df.copy()
    df["age"] = [bucket(n) for n in df.n]
    hdr = (f"   {'':26}{'touches':>6}{'/sess':>6}{'fake':>6}   {'real B/Br/N %':>16}  {'fake B/Br/N %':>16}   "
           f"{'BOUNCE gap [95%]':>20}  {'NEITHER gap [95%]':>20}")
    for an in ANCHORS:
        L = df[df.level == an]
        print(f"\n== {an} anchored VWAP ({n_sess} odd-month sessions)")
        print(hdr)
        table(L, "ALL", n_sess * 3, rng)
        for a in sorted(L.age.unique()):
            s = L[L.age == a]
            table(s, a, s.day.nunique() * 3, rng)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    a = ap.parse_args()
    if a.rebuild or not os.path.exists(CACHE):
        df, n = build()
    else:
        z = pickle.load(open(CACHE, "rb")); df, n = z["df"], z["n_sessions"]
    report(df, n)
