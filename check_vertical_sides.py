"""
check_vertical_sides.py -- DESCRIPTIVE baseline for credit spreads (user, 2026-12-03: "credit spreads, though technically
directional, profit from price action that the bare longs don't"). The band condor split into its two credit spreads:
how much does each SIDE earn on its own, and what does picking a side at random earn? This is the bar a directional
signal (the IC + Lasso screen that follows) has to clear.

EXIT QUOTES (fixed 2026-12-03): a leg with no quote in the last 10 minutes before an exit is priced at its intrinsic
value + a penny (check_band_followups.xquote). The first runs DROPPED those trades -- and a far 0DTE leg goes quiet
exactly when price has run AWAY from it, so big one-way days were silently removed and every result was flattered.
SPREADS  09:36, same-day expiry; PUT credit spread = short the first listed put at / below the am 65% low, long $W lower;
         CALL credit spread = short the first call at / above the 65% high, long $W higher (check_condor_band's legs).
         Also at the 50% "band" (half-way between the anchor and the 65% edge, i.e. closer, richer) as a second distance.
         W = $2 / $3. Held to 15:55. User fills: sell -$0.08 / buy +$0.06 per contract, fees $0.18 per spread round trip.
RANDOM   a coin flip per ticker-day between the two spreads (expectation = their average; reported with its spread of
         outcomes over 2,000 flips).
SKEW     the put spread's credit vs the call spread's at the same band (the band's down side is already wider).
EXPIRY (12-03): CONDOR_DTE=0 (default) trades the same-day expiry; CONDOR_DTE=1 sells the NEXT listed expiry at the same
09:36 strikes and still closes everything at 15:55 the same day (prop-style intraday 1DTE). Caches get a _1dte suffix.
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
import check_band_followups as BF      # noqa: E402

CACHE = BF.cache_name("vertical_sides")
M_IN, M_OUT = 9 * 60 + 36, 15 * 60 + 55
SELL, BUY, FEE_V = 0.0008, 0.0006, 0.0018
LIVE0 = dt.date(2026, 10, 5)


def one_day(args):
    path, day, strads = args
    import check_ic_vol_trade as VT
    import implied_move as IM
    book = VT.day_book(path, day)
    U = BF.upaths(path, day)
    mid = lambda q: (q[0] + q[1]) / 2                                     # noqa: E731
    out = []
    for tk, (A, S) in strads.items():
        bk, up = book.get(tk), U.get(tk)
        if not bk or not up or not S or S <= 0:
            continue
        ex = BF.expiry_for(bk, day)
        if ex is None:
            continue
        mods = sorted(m for m in up if m >= M_IN)
        if not mods or mods[-1] < 15 * 60 + 50:
            continue
        close = up[mods[-1]]
        u_, d_ = IM.RATIOS[tk]["am"][0.65]
        calls = sorted({k[2] for k in bk if k[0] == ex and k[1] == "call" and VT.quote(bk, k, M_IN, 3)})
        puts = sorted({k[2] for k in bk if k[0] == ex and k[1] == "put" and VT.quote(bk, k, M_IN, 3)})
        for lab, f in (("65", 1.0), ("50", 0.5)):
            hi, lo = A + f * u_ * S, A - f * d_ * S
            kc = next((k for k in calls if k >= hi), None)
            kp = next((k for k in reversed(puts) if k <= lo), None)
            for W in (2.0, 3.0):
                for side, ks in (("C", kc), ("P", kp)):
                    if ks is None:
                        continue
                    typ = "call" if side == "C" else "put"
                    kl = ks + W if side == "C" else ks - W
                    qa, qb = VT.quote(bk, (ex, typ, ks), M_IN, 3), VT.quote(bk, (ex, typ, kl), M_IN, 3)
                    ca, cb = BF.xquote(VT, bk, (ex, typ, ks), M_OUT, up), BF.xquote(VT, bk, (ex, typ, kl), M_OUT, up)
                    if None in (qa, qb, ca, cb):
                        continue
                    credit = (mid(qa) - SELL) - (mid(qb) + BUY)
                    if credit <= 0:
                        continue
                    debit = (mid(ca) + BUY) - max(mid(cb) - SELL, 0.0)
                    pnl = (credit - debit - FEE_V) * 100
                    beyond = (close > ks) if side == "C" else (close < ks)
                    out.append(dict(tk=tk, day=day, band=lab, W=W, side=side, credit=credit * 100, risk=(W - credit) * 100,
                                    pnl=pnl, beyond=beyond, dist=abs(ks - A) / S))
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
        for r in ex.map(one_day, jobs, chunksize=4):
            rows += r
    df = pd.DataFrame(rows)
    df.to_pickle(CACHE)
    return df


def main():
    df = build() if ("--rebuild" in sys.argv or not os.path.exists(CACHE)) else pd.read_pickle(CACHE)
    rng = np.random.default_rng(20261203)
    print(f"{df.day.nunique()} days {df.day.min()}..{df.day.max()}; {len(df):,} spreads (user fills, $ per 1-lot, 09:36 -> 15:55)")
    for band in ("65", "50"):
        for W in (2.0, 3.0):
            g = df[(df.band == band) & (df.W == W)]
            print(f"\n== short at the {band}% band, ${W:.0f} wide")
            for side, lab in (("P", "PUT credit spread"), ("C", "CALL credit spread")):
                h = g[g.side == side]
                m, lo, hi = BF.boot(h.pnl, h.day, rng)
                lv = h[h.day >= LIVE0]
                yrs = ", ".join(f"{y} {h[pd.to_datetime(h.day).dt.year == y].pnl.mean():+.1f}" for y in (2024, 2025, 2026))
                print(f"  {lab:19} n {len(h):4d} credit {h.credit.mean():5.1f} risk {h.risk.mean():4.0f} win {(h.pnl > 0).mean() * 100:3.0f}% "
                      f"beyond {h.beyond.mean() * 100:3.0f}% | mean {m:+6.2f} [{lo:+6.2f},{hi:+6.2f}] ROE {(h.pnl / h.risk).mean() * 100:+5.1f}% "
                      f"worst {h.pnl.min():5.0f} | {yrs} | LIVE {lv.pnl.mean():+6.1f} (n {len(lv)})")
            # random side: one spread per ticker-day, coin flip
            piv = g.pivot_table(index=["tk", "day"], columns="side", values="pnl").dropna()
            flips = [np.where(rng.random(len(piv)) < 0.5, piv["P"], piv["C"]).mean() for _ in range(2000)]
            print(f"  RANDOM side         n {len(piv):4d} mean {np.mean(flips):+6.2f} (2,000 flips: 95% of runs "
                  f"{np.quantile(flips, .025):+.2f} .. {np.quantile(flips, .975):+.2f})")
            for tk in ("SPY", "QQQ", "IWM"):
                p_, c_ = g[(g.tk == tk) & (g.side == "P")], g[(g.tk == tk) & (g.side == "C")]
                print(f"    {tk}: put {p_.pnl.mean():+6.2f} (credit {p_.credit.mean():4.1f}, n {len(p_)}) | "
                      f"call {c_.pnl.mean():+6.2f} (credit {c_.credit.mean():4.1f}, n {len(c_)})")


if __name__ == "__main__":
    main()
