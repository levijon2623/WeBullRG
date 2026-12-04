"""
check_condor_delayed.py -- EXPLORATORY: open the band condor LATER, re-centred on where price is (user, 2026-12-03: "given
the Shootout work, and that 0DTE theta doesn't get crazy until later -- wait until things cool down, price ought to be
stretched a bit, then open the condor from current spot with the same distances as the day's IM bands. Or from the 65% band
once touched."). Descriptive, seen data, nothing pre-registered.

EXIT QUOTES (fixed 2026-12-03): a leg with no quote in the last 10 minutes before an exit is priced at its intrinsic
value + a penny (check_band_followups.xquote). The first runs DROPPED those trades -- and a far 0DTE leg goes quiet
exactly when price has run AWAY from it, so big one-way days were silently removed and every result was flattered.
THE DAY'S DISTANCES  from the live am band (implied_move.RATIOS on the 09:35 straddle S and anchor A): up = hi65 - A,
                     down = A - lo65 (the 65% band's half-widths).
ENTRIES (same-day expiry, wings $2 / $3, user fills, exit 15:55; also the L1 stop = close at loss >= the mid credit):
  BASE      09:36, shorts at the band itself (= check_condor_band, for comparison)
  RECENTRE  at the clock-stage boundaries (stage_clock_frozen: SHOOTOUT end -- SPY 10:35 / QQQ 10:14 / IWM 10:16;
            SETTLING end ~11:30; 12:00; 13:00; MIDDAY end 14:00 / 14:15): shorts = first strikes beyond spot + up / spot - down
  SCALED    the same entries with the distances shrunk to the time left: x sqrt((15:59 - t) / (15:59 - 09:35)) -- a
            control: the full-day distance from a 13:00 spot is a much wider condor than the move left in the day
  TOUCH     the first 1-minute close beyond the 65% band (09:37-15:00): re-centred there with the full-day distances
STRETCH   (spot - A) / S at entry: how far price already ran, in straddles. RECENTRE results split by |stretch|.
EXPIRY (12-03): CONDOR_DTE=0 (default) trades the same-day expiry; CONDOR_DTE=1 sells the NEXT listed expiry at the same
09:36 strikes and still closes everything at 15:55 the same day (prop-style intraday 1DTE). Caches get a _1dte suffix.
"""
from __future__ import annotations

import datetime as dt
import glob
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
import check_band_followups as BF      # noqa: E402  (upaths, boot, fills, paths)

CACHE = BF.cache_name("condor_delayed")
M_OUT, M_CLOSE, M_A = 15 * 60 + 55, 15 * 60 + 59, 9 * 60 + 35
LIVE0 = dt.date(2026, 10, 5)
SC = json.load(open("stage_clock_frozen.json"))["tickers"]


def times_for(tk):
    b = SC[tk]["bounds"]
    return {"shootout": b["shootout"], "settling": b["settling"], "12:00": 720, "13:00": 780, "midday": b["midday"]}


def condor(VT, bk, ex, kc, kp, W, m_in, mods, up):
    keys = [(ex, "call", kc), (ex, "put", kp), (ex, "call", kc + W), (ex, "put", kp - W)]
    qi = [VT.quote(bk, k, m_in, 3) for k in keys]
    if any(q is None for q in qi):
        return None
    mid = lambda q: (q[0] + q[1]) / 2                                          # noqa: E731
    cm = mid(qi[0]) + mid(qi[1]) - mid(qi[2]) - mid(qi[3])
    cu = (mid(qi[0]) - BF.SELL_C) + (mid(qi[1]) - BF.SELL_C) - (mid(qi[2]) + BF.BUY_C) - (mid(qi[3]) + BF.BUY_C)
    if cm <= 0 or cu <= 0:
        return None

    def exit_at(m):
        qo = [BF.xquote(VT, bk, k, m, up) for k in keys]
        if any(q is None for q in qo):
            return None
        d = (mid(qo[0]) + BF.BUY_C) + (mid(qo[1]) + BF.BUY_C) - max(mid(qo[2]) - BF.SELL_C, 0) - max(mid(qo[3]) - BF.SELL_C, 0)
        return (cu - d - BF.FEE) * 100

    hold = exit_at(M_OUT)
    if hold is None:
        return None
    l1 = hold
    for m in mods:
        if m <= m_in or m > M_OUT:
            continue
        q = [VT.quote(bk, k, m, 3) for k in keys]
        if all(x is not None for x in q) and (mid(q[0]) + mid(q[1]) - mid(q[2]) - mid(q[3])) - cm >= cm:
            v = exit_at(m)
            l1 = v if v is not None else hold
            break
    return dict(credit=cu * 100, risk=(W - cu) * 100, hold=hold, L1=l1)


def one_day(args):
    path, day, strads = args
    import check_ic_vol_trade as VT
    import implied_move as IM
    book = VT.day_book(path, day)
    U = BF.upaths(path, day)
    out = []
    for tk, (A, S) in strads.items():
        bk, up = book.get(tk), U.get(tk)
        if not bk or not up or not S or S <= 0:
            continue
        ex = BF.expiry_for(bk, day)
        if ex is None:
            continue
        mods = sorted(m for m in up if m >= 9 * 60 + 36)
        if not mods or mods[-1] < 15 * 60 + 50:
            continue
        strikes = sorted({k[2] for k in bk if k[0] == ex})
        u_, d_ = IM.RATIOS[tk]["am"][0.65]
        UP, DN = u_ * S, d_ * S
        hi, lo = A + UP, A - DN

        def at(m):                                     # last underlying close at or before m
            ms = [x for x in mods if x <= m]
            return up[ms[-1]] if ms else None

        def add(kind, when, m_in, spot, up_d, dn_d):
            q_strikes = [k for k in strikes if VT.quote(bk, (ex, "call", k), m_in, 3) is not None
                         or VT.quote(bk, (ex, "put", k), m_in, 3) is not None]
            kc = next((k for k in q_strikes if k >= spot + up_d), None)
            kp = next((k for k in reversed(q_strikes) if k <= spot - dn_d), None)
            if kc is None or kp is None:
                return
            for W in (2.0, 3.0):
                r = condor(VT, bk, ex, kc, kp, W, m_in, mods, up)
                if r:
                    out.append(dict(tk=tk, day=day, kind=kind, when=when, m=m_in, W=W, stretch=(spot - A) / S, **r))

        add("BASE", "09:36", 9 * 60 + 36, A, UP, DN)
        for when, m in times_for(tk).items():
            spot = at(m)
            if spot is None:
                continue
            f = math.sqrt((M_CLOSE - m) / (M_CLOSE - M_A))
            add("RECENTRE", when, m, spot, UP, DN)
            add("SCALED", when, m, spot, UP * f, DN * f)
        tm = next((m for m in mods if 9 * 60 + 37 <= m <= 15 * 60 and (up[m] > hi or up[m] < lo)), None)
        if tm is not None:
            add("TOUCH", "first 65% touch", tm, up[tm], UP, DN)
    return out


def build():
    import polars as pl
    st = pl.concat([pl.read_parquet(f) for f in glob.glob("_implied_move_cache/*.parquet")
                    if pl.read_parquet_schema(f).get("win") is not None], how="diagonal")
    st = st.filter((pl.col("win") == "am") & (pl.col("expiry") == pl.col("date")) & pl.col("root").is_in(["SPY", "QQQ", "IWM"]))
    by_day = {}
    for r in st.iter_rows(named=True):
        by_day.setdefault(r["date"], {})[r["root"]] = (float(r["spot"]), float(r["strad"]) if r["strad"] else None)
    paths = {dt.date.fromisoformat(os.path.basename(os.path.dirname(p)).split("=")[1]): p
             for p in glob.glob("lake/silver/option-contracts-1m/date=*/bars.parquet")}
    jobs = [(paths[d], d, s) for d, s in sorted(by_day.items()) if d in paths]
    print(f"building: {len(jobs)} days", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for i, r in enumerate(ex.map(one_day, jobs, chunksize=4), 1):
            rows += r
            if i % 150 == 0:
                print(f"  {i}/{len(jobs)}", flush=True)
    df = pd.DataFrame(rows)
    df.to_pickle(CACHE)
    return df


def line(lab, g, rng):
    m, lo, hi = BF.boot(g["hold"], g.day, rng)
    m1, _l, _h = BF.boot(g["L1"], g.day, rng)
    lv = g[g.day >= LIVE0]
    return (f"  {lab:24} n {len(g):5d} credit {g.credit.mean():5.1f} risk {g.risk.mean():4.0f} win {(g.hold > 0).mean() * 100:3.0f}% "
            f"hold {m:+6.2f} [{lo:+6.2f},{hi:+6.2f}] ROE {(g.hold / g.risk).mean() * 100:+5.1f}% worst {g.hold.min():5.0f} | "
            f"L1 {m1:+6.2f} | LIVE {lv.hold.mean() if len(lv) else float('nan'):+6.1f} (n {len(lv)})")


def main():
    df = build() if ("--rebuild" in sys.argv or not os.path.exists(CACHE)) else pd.read_pickle(CACHE)
    rng = np.random.default_rng(20261203)
    print(f"{df.day.nunique()} days {df.day.min()}..{df.day.max()}; condors {len(df):,} (user fills, $ per 1-lot, exit 15:55)")
    order = ["09:36", "shootout", "settling", "12:00", "13:00", "midday"]
    for W in (2.0, 3.0):
        print(f"\n===== wings ${W:.0f}, all tickers")
        g = df[(df.W == W) & (df.kind == "BASE")]
        print(line("BASE 09:36 at the band", g, rng))
        for kind in ("RECENTRE", "SCALED"):
            print(f" {kind} (shorts = spot +/- {'the day' if kind == 'RECENTRE' else 'time-scaled'} 65% distances)")
            for w in order[1:]:
                g = df[(df.W == W) & (df.kind == kind) & (df.when == w)]
                if len(g) > 30:
                    print(line(w, g, rng))
        g = df[(df.W == W) & (df.kind == "TOUCH")]
        print(" TOUCH (re-centred at the first 65% touch, day distances)")
        print(line("any time", g, rng))
        for lab, a, b in (("touch before 11:00", 0, 660), ("touch 11:00-13:00", 660, 780), ("touch 13:00-15:00", 780, 901)):
            h = g[(g.m >= a) & (g.m < b)]
            if len(h) > 30:
                print(line(lab, h, rng))
    print("\n===== RECENTRE $3 by how STRETCHED price already was at entry (|spot - A| / straddle)")
    for w in order[1:]:
        g = df[(df.W == 3.0) & (df.kind == "RECENTRE") & (df.when == w)].copy()
        g["ab"] = g.stretch.abs()
        for lab, a, b in (("|stretch| < 0.5", 0, 0.5), ("0.5-1.0", 0.5, 1.0), (">= 1.0", 1.0, 99)):
            h = g[(g.ab >= a) & (g.ab < b)]
            if len(h) > 30:
                print(line(f"{w} {lab}", h, rng))
    print("\n===== by ticker, $3 wings")
    for tk in ("SPY", "QQQ", "IWM"):
        for kind, w in (("BASE", "09:36"), ("RECENTRE", "settling"), ("RECENTRE", "13:00"), ("TOUCH", "first 65% touch")):
            g = df[(df.W == 3.0) & (df.tk == tk) & (df.kind == kind) & (df.when == w)]
            if len(g) > 30:
                print(line(f"{tk} {kind[:5]} {w}", g, rng))


if __name__ == "__main__":
    main()
