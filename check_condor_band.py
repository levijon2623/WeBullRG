"""
check_condor_band.py -- EXPLORATORY: a 0DTE IRON CONDOR with its short strikes at the live implied-move band
(user, 2026-12-03, eyeing Vanquish's Advanced Options plan = level-4 premium selling: "run the iron condor test, but keep in
mind spread width"). Descriptive, not pre-registered: it says whether there is anything worth a forward test.

EXIT QUOTES (fixed 2026-12-03): a leg with no quote in the last 10 minutes before an exit is priced at its intrinsic
value + a penny (check_band_followups.xquote). The first runs DROPPED those trades -- and a far 0DTE leg goes quiet
exactly when price has run AWAY from it, so big one-way days were silently removed and every result was flattered.
EXPIRY (12-03): CONDOR_DTE=0 (default) trades the same-day expiry; CONDOR_DTE=1 sells the NEXT listed expiry at the same
09:36 strikes and still closes everything at 15:55 the same day (prop-style intraday 1DTE). Caches get a _1dte suffix.
BAND      the live am band (implied_move.RATIOS, family "am") on the 09:35 same-day ATM straddle and the 09:35 spot
          (_implied_move_cache, rebuilt from the lake by build_implied_move.py): hi = A + up x S, lo = A - dn x S,
          at the 65% and the 90% band.
CONDOR    same-day expiry only. Short call = the first listed strike AT OR ABOVE hi, short put = the first AT OR BELOW
          lo (quoted at entry). Long wings W = $1, $2, $3, $5 beyond each short (exact strikes, all four quoted).
ENTRY     09:36 quotes (last bar in 09:33-09:36). EXIT 15:55 quotes (last bar in 15:45-15:55) -- all legs bought /
          sold back (Vanquish: flat by 15:59; no expiry settlement assumed).
FILLS     user  = each leg at mid, selling -$0.0008 / buying +$0.0006 per share (the user's 448 real 0DTE single-leg fills,
                  cleanbot-real-fills), fees $0.045 per contract per order = $0.36 per condor round trip
          cross = sell at the bid, buy at the ask, no fees (a bracket: legging in at the touch)
          mid   = mid, no fees
          Real 4-leg combo fills are untested (the user's fills are single legs).
METRICS   $ per condor (100 shares), credit, max risk (W - credit), return on max risk, win rate, worst trade; by period
          (P1 2023-10..2025-08-20, P2 2025-08-21..2026-10-02, LIVE 2026-10-05.. the live band's own era) and ticker;
          day-block bootstrap CIs (2,000). Three-ticker DAILY P&L (one condor each) for clustering.

    python check_condor_band.py            (rebuilds _ic_cache/condor_band.pkl if missing; --rebuild to force)
"""
from __future__ import annotations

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

import check_band_followups as BF0                         # noqa: E402
CACHE = BF0.cache_name("condor_band")
WINGS = (1.0, 2.0, 3.0, 5.0)
BANDS = (0.65, 0.90)
M_IN, M_OUT = 9 * 60 + 36, 15 * 60 + 55
SELL_C, BUY_C, FEE = 0.0008, 0.0006, 0.0036          # $ per share; fee = 8 contract-orders x $0.045 / 100
P1_END, P2_END, LIVE0 = dt.date(2025, 8, 20), dt.date(2026, 10, 2), dt.date(2026, 10, 5)
N_BOOT, SEED = 2000, 20261203


def period(d):
    return "P1" if d <= P1_END else ("P2" if d <= P2_END else "LIVE")


def one_day(args):
    path, day, strads = args
    import check_ic_vol_trade as VT
    import implied_move as IM
    import check_band_followups as BF
    book = VT.day_book(path, day)
    U = BF.upaths(path, day)
    rows = []
    for tk, (A, S) in strads.items():
        bk = book.get(tk)
        ex = BF.expiry_for(bk, day) if bk else None
        if ex is None:
            continue
        if not bk or not S or S <= 0:
            continue
        strikes = sorted({k[2] for k in bk if k[0] == ex and VT.quote(bk, k, M_IN, 3) is not None})
        if not strikes:
            continue
        for tau in BANDS:
            up, dn = IM.RATIOS[tk]["am"][tau]
            hi, lo = A + up * S, A - dn * S
            kc = next((k for k in strikes if k >= hi), None)
            kp = next((k for k in reversed(strikes) if k <= lo), None)
            if kc is None or kp is None:
                continue
            for W in WINGS:
                keys = [(ex, "call", kc), (ex, "put", kp), (ex, "call", kc + W), (ex, "put", kp - W)]
                qi = [VT.quote(bk, k, M_IN, 3) for k in keys]
                qo = [BF.xquote(VT, bk, k, M_OUT, U.get(tk)) for k in keys]
                if any(q is None for q in qi + qo):
                    continue
                for fill in ("user", "cross", "mid"):
                    if fill == "user":
                        sell = lambda q: (q[0] + q[1]) / 2 - SELL_C          # noqa: E731
                        buy = lambda q: (q[0] + q[1]) / 2 + BUY_C            # noqa: E731
                        fee = FEE
                    elif fill == "cross":
                        sell, buy, fee = (lambda q: q[0]), (lambda q: q[1]), 0.0
                    else:
                        sell = buy = (lambda q: (q[0] + q[1]) / 2)           # noqa: E731
                        fee = 0.0
                    credit = sell(qi[0]) + sell(qi[1]) - buy(qi[2]) - buy(qi[3])
                    risk = W - credit
                    if credit <= 0 or risk <= 0:
                        continue
                    debit = buy(qo[0]) + buy(qo[1]) - max(sell(qo[2]), 0.0) - max(sell(qo[3]), 0.0)
                    pnl = credit - debit - fee
                    rows.append(dict(tk=tk, day=day, tau=tau, W=W, fill=fill, A=A, S=S, kc=kc, kp=kp,
                                     credit=credit * 100, risk=risk * 100, pnl=pnl * 100, roe=pnl / risk))
    return rows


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
    print(f"building: {len(jobs)} lake days with a same-day am straddle", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for i, r in enumerate(ex.map(one_day, jobs, chunksize=4), 1):
            rows += r
            if i % 100 == 0:
                print(f"  {i}/{len(jobs)} days, {len(rows)} rows", flush=True)
    df = pd.DataFrame(rows)
    os.makedirs("_ic_cache", exist_ok=True)
    df.to_pickle(CACHE)
    return df


def dboot(d, col, rng):
    x = d[col].to_numpy(float)
    ud, inv = np.unique(d["day"].to_numpy(), return_inverse=True)
    a = np.bincount(inv, weights=x, minlength=len(ud))
    k = np.bincount(inv, minlength=len(ud)).astype(float)
    bs = np.array([a[j].sum() / k[j].sum() for j in (rng.integers(0, len(ud), len(ud)) for _ in range(N_BOOT))])
    return a.sum() / k.sum(), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))


def main():
    df = build() if ("--rebuild" in sys.argv or not os.path.exists(CACHE)) else pd.read_pickle(CACHE)
    df["per"] = df["day"].map(period)
    rng = np.random.default_rng(SEED)
    u = df[df.fill == "user"]
    print(f"\n{u.day.nunique()} days {u.day.min()}..{u.day.max()}; condors priced (user fills): {len(u):,}")
    for tau in BANDS:
        print(f"\n===== short strikes at the {int(tau * 100)}% band, held 09:36 -> 15:55, USER fills ($ per 1-lot condor)")
        print(f"{'':4}{'W':>3} {'n':>5} {'credit':>7} {'risk':>6} {'win%':>5} {'mean $':>7} {'95% CI':>17} {'ROE':>6} "
              f"{'worst':>7} | {'P1 $':>6} {'P2 $':>6} {'LIVE $':>7} (n) | {'mid $':>6} {'cross $':>7}")
        for tk in ("SPY", "QQQ", "IWM", "ALL"):
            for W in WINGS:
                g = u[(u.tau == tau) & (u.W == W) & ((u.tk == tk) if tk != "ALL" else True)]
                if len(g) < 30:
                    continue
                m, lo, hi = dboot(g, "pnl", rng)
                per = {p: g[g.per == p]["pnl"].mean() for p in ("P1", "P2", "LIVE")}
                nl = (g.per == "LIVE").sum()
                mid = df[(df.fill == "mid") & (df.tau == tau) & (df.W == W) & ((df.tk == tk) if tk != "ALL" else True)]["pnl"].mean()
                crs = df[(df.fill == "cross") & (df.tau == tau) & (df.W == W) & ((df.tk == tk) if tk != "ALL" else True)]["pnl"].mean()
                print(f"{tk:4}{W:3.0f} {len(g):5d} {g.credit.mean():7.1f} {g.risk.mean():6.0f} {(g.pnl > 0).mean() * 100:5.0f} "
                      f"{m:+7.2f} [{lo:+6.2f},{hi:+6.2f}] {g.roe.mean() * 100:+5.1f}% {g.pnl.min():7.0f} | "
                      f"{per['P1']:+6.1f} {per['P2']:+6.1f} {per['LIVE']:+7.1f} ({nl:2d}) | {mid:+6.1f} {crs:+7.1f}")
            print()
    # clustering: one condor per ticker per day, 90% band, $2 wings, user fills
    for tau, W in ((0.90, 2.0), (0.65, 2.0)):
        g = u[(u.tau == tau) & (u.W == W)]
        d = g.groupby("day").agg(pnl=("pnl", "sum"), n=("tk", "count"))
        d = d[d.n == 3]
        print(f"3-ticker book ({int(tau * 100)}% band, ${W:.0f} wings, 1 condor each, user fills): {len(d)} days, "
              f"mean ${d.pnl.mean():+.1f}/day, worst ${d.pnl.min():.0f}, days below -$300: {(d.pnl < -300).sum()}, "
              f"days where all 3 lost > half their risk: {sum((g[g.day == x].pnl < -0.5 * g[g.day == x].risk).sum() == 3 for x in d.index)}")
        w = d.sort_values("pnl").head(6)
        print("   worst days:", ", ".join(f"{i} ${v:.0f}" for i, v in w.pnl.items()))


if __name__ == "__main__":
    main()
