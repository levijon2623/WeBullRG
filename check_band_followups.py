"""
check_band_followups.py -- EXPLORATORY follow-ups to check_condor_band.py (user, 2026-12-03: "the stops and vol filter are
great starts. Also whether the IM band breaches / touches -- and when there are several in a day, when the last one is --
happen at a particular time of day; and economic data days"). Descriptive, seen data, nothing pre-registered.

EXIT QUOTES (fixed 2026-12-03): a leg with no quote in the last 10 minutes before an exit is priced at its intrinsic
value + a penny (check_band_followups.xquote). The first runs DROPPED those trades -- and a far 0DTE leg goes quiet
exactly when price has run AWAY from it, so big one-way days were silently removed and every result was flattered.
EXPIRY (12-03): CONDOR_DTE=0 (default) trades the same-day expiry; CONDOR_DTE=1 sells the NEXT listed expiry at the same
09:36 strikes and still closes everything at 15:55 the same day (prop-style intraday 1DTE). Caches get a _1dte suffix.
PATHS     per day and ticker from the silver option lake: the underlying's 1-minute close (median underlying_close over the
          ticker's contracts that minute) and every leg's bid / ask per minute (check_ic_vol_trade.day_book).
BAND      the live am band (implied_move.RATIOS) on the 09:35 same-day straddle / spot (_implied_move_cache).
(1) STOPS on the 65% band condor, wings $2 / $3, entry 09:36, user fills (as check_condor_band):
      none   hold to 15:55
      touch  close all four legs at the first minute the underlying closes AT / BEYOND a short strike
      L1     close when the condor's mid mark shows a loss >= 1 x the mid credit
      L2     ... >= 2 x the mid credit
    Exits priced at that minute's quotes with user fills. Reported: mean $, CI, win rate, worst, LIVE era.
(2) VOL FILTER: prior-day regime per ticker = mean over the PREVIOUS 10 sessions of |15:55 close - 09:35 anchor| / straddle
    ("how much it moved vs what was priced"; >= 5 prior days). Condor (no stop, $3) by tercile of that ratio and by a
    fixed cut at 1.0 (moved more than priced). Terciles use the whole sample (exploratory).
(3) TOUCH TIMING, 65% and 90% band: from 09:36, a minute is BEYOND when its close is above hi / below lo. Per day: first
    touch minute, LAST touch minute, number of separate excursions (outside -> back inside -> outside counts 2), closed
    beyond (15:59 close). Distribution by 30-minute bucket; last-touch timing when there were 2+ excursions.
(4) DATA DAYS (2024-08-01 on, where macro_calendar has CPI / PCE): CPI, NFP, FOMC, PCE vs other days -- touch / close-
    beyond rates and the condor (no stop, $3).

    python check_band_followups.py         (builds _ic_cache/band_followups.pkl once; --rebuild to force)
"""
from __future__ import annotations

import bisect
import datetime as dt
import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

DTE = int(os.environ.get("CONDOR_DTE", "0"))


def cache_name(base):
    return os.path.join("_ic_cache", f"{base}{'' if DTE == 0 else f'_{DTE}dte'}.pkl")


def expiry_for(bk, day):
    """The expiry to trade: the same day (DTE 0) or the DTE-th listed expiry after it."""
    exps = sorted({k[0] for k in bk})
    if DTE == 0:
        return day if day in exps else None
    later = [e for e in exps if e > day]
    return later[DTE - 1] if len(later) >= DTE else None


CACHE = cache_name("band_followups")
M_IN, M_OUT, M_CLOSE = 9 * 60 + 36, 15 * 60 + 55, 15 * 60 + 59
SELL_C, BUY_C, FEE = 0.0008, 0.0006, 0.0036
LIVE0 = dt.date(2026, 10, 5)
N_BOOT, SEED = 2000, 20261203


def xquote(VT, bk, key, m, up):
    """Exit quote for one leg at minute m. No quote in the last 10 minutes -> intrinsic value at m + a penny: a far
    0DTE leg stops quoting once price has run AWAY from it, and dropping the trade instead (the first runs, 12-03)
    removed big one-way days from every condor / spread result."""
    q = VT.quote(bk, key, m, 10)
    if q is not None:
        return q
    if not up:
        return None
    ms = [x for x in up if x <= m]
    if not ms:
        return None
    u = up[max(ms)]
    intr = max(0.0, u - key[2]) if key[1] == "call" else max(0.0, key[2] - u)
    return (intr, intr + 0.01)


def upaths(path, day):
    import polars as pl
    t = pl.col("minute_et").dt
    x = (pl.scan_parquet(path)
         .filter(pl.col("underlying_symbol").is_in(["SPY", "QQQ", "IWM"]) & pl.col("underlying_close").is_not_null())
         .with_columns((t.hour().cast(pl.Int32) * 60 + t.minute().cast(pl.Int32)).alias("mod"))
         .filter((pl.col("mod") >= 570) & (pl.col("mod") <= 959))
         .group_by("underlying_symbol", "mod").agg(pl.col("underlying_close").median().alias("u"))
         .sort("mod").collect())
    out = {}
    for (root,), g in x.group_by(["underlying_symbol"]):
        out[root] = dict(zip(g["mod"].to_list(), g["u"].to_list()))
    return out


def one_day(args):
    path, day, strads = args
    import check_ic_vol_trade as VT
    import implied_move as IM
    book = VT.day_book(path, day)
    U = upaths(path, day)
    out = []
    for tk, (A, S) in strads.items():
        bk, up = book.get(tk), U.get(tk)
        if not bk or not up or not S or S <= 0:
            continue
        ex = expiry_for(bk, day)
        if ex is None:
            continue
        mods = sorted(m for m in up if m >= M_IN)
        if not mods or mods[-1] < 15 * 60 + 50:
            continue
        close = up[mods[-1]]
        rec = dict(tk=tk, day=day, A=A, S=S, close=close, ratio=abs(up.get(M_OUT, close) - A) / S)
        # ---- touch timing
        for tau in (0.65, 0.90):
            u_, d_ = IM.RATIOS[tk]["am"][tau]
            hi, lo = A + u_ * S, A - d_ * S
            beyond = [(m, 1 if up[m] > hi else (-1 if up[m] < lo else 0)) for m in mods]
            touch = [m for m, b in beyond if b]
            exc, prev = 0, 0
            for _m, b in beyond:
                if b and not prev:
                    exc += 1
                prev = b
            k = int(tau * 100)
            rec[f"first{k}"] = touch[0] if touch else None
            rec[f"last{k}"] = touch[-1] if touch else None
            rec[f"exc{k}"] = exc
            rec[f"cb{k}"] = 1 if close > hi else (-1 if close < lo else 0)
        # ---- condor with stops (65% band)
        strikes = sorted({k[2] for k in bk if k[0] == ex and VT.quote(bk, k, M_IN, 3) is not None})
        u_, d_ = IM.RATIOS[tk]["am"][0.65]
        hi, lo = A + u_ * S, A - d_ * S
        kc = next((k for k in strikes if k >= hi), None)
        kp = next((k for k in reversed(strikes) if k <= lo), None)
        if kc is not None and kp is not None:
            for W in (2.0, 3.0):
                keys = [(ex, "call", kc), (ex, "put", kp), (ex, "call", kc + W), (ex, "put", kp - W)]
                qi = [VT.quote(bk, k, M_IN, 3) for k in keys]
                if any(q is None for q in qi):
                    continue
                mid = lambda q: (q[0] + q[1]) / 2                              # noqa: E731
                cred_mid = mid(qi[0]) + mid(qi[1]) - mid(qi[2]) - mid(qi[3])
                cred_user = (mid(qi[0]) - SELL_C) + (mid(qi[1]) - SELL_C) - (mid(qi[2]) + BUY_C) - (mid(qi[3]) + BUY_C)
                if cred_mid <= 0 or cred_user <= 0:
                    continue

                def exit_at(m):
                    qo = [xquote(VT, bk, k, m, up) for k in keys]
                    if any(q is None for q in qo):
                        return None
                    debit = (mid(qo[0]) + BUY_C) + (mid(qo[1]) + BUY_C) - max(mid(qo[2]) - SELL_C, 0) - max(mid(qo[3]) - SELL_C, 0)
                    return (cred_user - debit - FEE) * 100

                trig = {"touch": None, "L1": None, "L2": None}
                for m in mods:
                    if m > M_OUT:
                        break
                    if trig["touch"] is None and (up[m] >= kc or up[m] <= kp):
                        trig["touch"] = m
                    if trig["L1"] is None or trig["L2"] is None:
                        q = [VT.quote(bk, k, m, 3) for k in keys]
                        if all(x is not None for x in q):
                            loss = (mid(q[0]) + mid(q[1]) - mid(q[2]) - mid(q[3])) - cred_mid
                            if trig["L1"] is None and loss >= 1.0 * cred_mid:
                                trig["L1"] = m
                            if trig["L2"] is None and loss >= 2.0 * cred_mid:
                                trig["L2"] = m
                base = exit_at(M_OUT)
                if base is None:
                    continue
                r = dict(rec, W=W, kc=kc, kp=kp, credit=cred_user * 100, risk=(W - cred_user) * 100, none=base)
                for name, m in trig.items():
                    v = exit_at(m) if m is not None else base
                    r[name] = v if v is not None else base
                    r[name + "_m"] = m
                out.append(r)
        out.append(dict(rec, W=0.0))              # the band-only row (touch timing for every day)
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


def boot(x, days, rng):
    x = np.asarray(x, float)
    ud, inv = np.unique(np.asarray(days), return_inverse=True)
    a = np.bincount(inv, weights=x, minlength=len(ud)); k = np.bincount(inv, minlength=len(ud)).astype(float)
    bs = [a[j].sum() / k[j].sum() for j in (rng.integers(0, len(ud), len(ud)) for _ in range(N_BOOT))]
    return x.mean(), np.quantile(bs, 0.025), np.quantile(bs, 0.975)


def hhmm(m):
    return f"{int(m) // 60:02d}:{int(m) % 60:02d}"


def main():
    import macro_calendar as MC
    df = build() if ("--rebuild" in sys.argv or not os.path.exists(CACHE)) else pd.read_pickle(CACHE)
    rng = np.random.default_rng(SEED)
    band = df[df.W == 0].copy()
    cond = df[df.W > 0].copy()
    # prior-10-session moved/priced ratio per ticker
    band = band.sort_values(["tk", "day"])
    band["regime"] = band.groupby("tk")["ratio"].transform(lambda s: s.shift(1).rolling(10, min_periods=5).mean())
    cond = cond.merge(band[["tk", "day", "regime"]], on=["tk", "day"], how="left")
    cond["live"] = cond["day"] >= LIVE0
    print(f"{band.day.nunique()} days {band.day.min()}..{band.day.max()}; condor rows {len(cond):,}")

    print("\n(1) STOPS -- 65% band condor, user fills, $ per 1-lot (all tickers)")
    print(f"{'W':>3} {'stop':6} {'n':>5} {'mean $':>7} {'95% CI':>17} {'win%':>5} {'worst':>6} {'stopped%':>8} {'LIVE $':>7}")
    for W in (2.0, 3.0):
        g = cond[cond.W == W]
        for s in ("none", "touch", "L1", "L2"):
            m, lo, hi = boot(g[s], g.day, rng)
            st = (g[s + "_m"].notna().mean() * 100) if s != "none" else 0
            print(f"{W:3.0f} {s:6} {len(g):5d} {m:+7.2f} [{lo:+6.2f},{hi:+6.2f}] {(g[s] > 0).mean() * 100:5.0f} {g[s].min():6.0f} "
                  f"{st:7.0f}% {g[g.live][s].mean():+7.1f}")
        print()

    print("(2) VOL FILTER -- prior 10 sessions' |close - anchor| / straddle; condor $3, no stop, user fills")
    g = cond[(cond.W == 3.0) & cond.regime.notna()].copy()
    q1, q2 = g.regime.quantile([1 / 3, 2 / 3])
    g["terc"] = np.where(g.regime <= q1, "calm", np.where(g.regime <= q2, "mid", "wild"))
    for lab in ("calm", "mid", "wild"):
        h = g[g.terc == lab]
        m, lo, hi = boot(h["none"], h.day, rng)
        print(f"  {lab:5} (regime {h.regime.min():.2f}-{h.regime.max():.2f}) n {len(h):4d}: mean ${m:+6.2f} [{lo:+6.2f},{hi:+6.2f}] "
              f"win {(h['none'] > 0).mean() * 100:3.0f}%  worst {h['none'].min():5.0f}")
    for lab, h in (("regime < 1.0 (moved less than priced)", g[g.regime < 1.0]), ("regime >= 1.0", g[g.regime >= 1.0])):
        m, lo, hi = boot(h["none"], h.day, rng)
        print(f"  {lab:38} n {len(h):4d}: mean ${m:+6.2f} [{lo:+6.2f},{hi:+6.2f}]  (LIVE days in it: {h.live.sum()})")
    lv = band[band.day >= LIVE0]
    print(f"  LIVE era regime: median {lv.regime.median():.2f} (whole sample median {band.regime.median():.2f}); "
          f"share of LIVE days >= 1.0: {(lv.regime >= 1.0).mean() * 100:.0f}%")

    print("\n(3) TOUCH TIMING (underlying 1-minute closes from 09:36; all tickers)")
    edges = list(range(9 * 60 + 30, 16 * 60 + 1, 30))
    labs = [f"{hhmm(a)}-{hhmm(b)}" for a, b in zip(edges, edges[1:])]
    for k in (65, 90):
        t = band[band[f"first{k}"].notna()]
        n = len(band)
        print(f"  {k}% band: touched on {len(t)} of {n} ticker-days ({len(t) / n * 100:.0f}%); closed beyond {int((band[f'cb{k}'] != 0).sum())} "
              f"({(band[f'cb{k}'] != 0).mean() * 100:.0f}%); 2+ separate excursions on {(band[f'exc{k}'] >= 2).sum()} days")
        fc = pd.cut(t[f"first{k}"], edges, right=False, labels=labs).value_counts(sort=False)
        multi = t[t[f"exc{k}"] >= 2]
        lc = pd.cut(multi[f"last{k}"], edges, right=False, labels=labs).value_counts(sort=False)
        print(f"    {'bucket':13} {'FIRST touch':>12} {'LAST touch (2+ exc)':>20}")
        for b in labs:
            print(f"    {b:13} {fc[b] / max(len(t), 1) * 100:11.0f}% {lc[b] / max(len(multi), 1) * 100:19.0f}%")
        print(f"    median first touch {hhmm(t[f'first{k}'].median())}; median last touch (2+ exc) {hhmm(multi[f'last{k}'].median()) if len(multi) else '-'}; "
              f"touched days that CLOSED beyond: {(t[f'cb{k}'] != 0).mean() * 100:.0f}%")
        # does a late first touch mean it holds? close-beyond rate by first-touch bucket
        t2 = t.assign(b=pd.cut(t[f"first{k}"], [570, 660, 780, 900, 960], right=False, labels=["<11:00", "11-13", "13-15", "15+"]))
        print("    closed beyond, by when it FIRST touched: " + "  ".join(
            f"{b} {(t2[t2.b == b][f'cb{k}'] != 0).mean() * 100:.0f}% (n {int((t2.b == b).sum())})" for b in ["<11:00", "11-13", "13-15", "15+"]))

    print("\n(4) ECONOMIC DATA DAYS (2024-08-01 on)")
    b4 = band[band.day >= dt.date(2024, 8, 1)].copy()
    c4 = cond[(cond.W == 3.0) & (cond.day >= dt.date(2024, 8, 1))].copy()

    def kind(d):
        s = d.isoformat()
        if s in MC.CPI:
            return "CPI"
        if MC.is_nfp_day(d):
            return "NFP"
        if MC.is_fomc_day(d):
            return "FOMC"
        if s in MC.PCE:
            return "PCE"
        return "other"
    b4["kind"] = b4.day.map(kind); c4["kind"] = c4.day.map(kind)
    print(f"  {'day':6} {'ticker-days':>11} {'touch65':>8} {'close>65':>9} {'touch90':>8} {'close>90':>9} {'straddle %':>10} | condor $3 mean $ [CI]")
    for kd in ("CPI", "NFP", "FOMC", "PCE", "other"):
        h = b4[b4.kind == kd]; c = c4[c4.kind == kd]
        if not len(h):
            continue
        m, lo, hi = boot(c["none"], c.day, rng) if len(c) else (np.nan, np.nan, np.nan)
        print(f"  {kd:6} {len(h):11d} {h.first65.notna().mean() * 100:7.0f}% {(h.cb65 != 0).mean() * 100:8.0f}% "
              f"{h.first90.notna().mean() * 100:7.0f}% {(h.cb90 != 0).mean() * 100:8.0f}% {(h.S / h.A * 100).mean():9.2f}% | "
              f"{m:+6.2f} [{lo:+6.2f},{hi:+6.2f}] (n {len(c)})")
    fomc = b4[b4.kind == "FOMC"]
    if len(fomc):
        print(f"  FOMC first touch 65%: median {hhmm(fomc.first65.dropna().median())}; share of FOMC touches at/after 14:00: "
              f"{(fomc.first65.dropna() >= 840).mean() * 100:.0f}%")


if __name__ == "__main__":
    main()
