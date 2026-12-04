"""
check_condor_overnight.py -- EXPLORATORY: the band condor / credit spreads on 1DTE options HELD OVERNIGHT (user, 2026-12-03:
"run it all again with 1DTE"). Not allowed on Vanquish (flat by 15:59) -- this is the Webull-account version; the
prop-style intraday 1DTE is CONDOR_DTE=1 on the 0DTE scripts. Descriptive, seen data.

BAND      the PRE-OPEN ("pm") implied-move band: implied_move.RATIOS[tk]["pm"] on the next-expiry ATM straddle quoted
          15:53-15:55 of session D (_implied_move_cache, win "pm"), anchored at that 15:55 spot; it prices the overnight
          gap plus session E (the next trading day) and passed its own calibration (check_implied_move).
TRADE     entry 15:55 on D (quotes 15:52-15:55), expiry E = the next trading day; short strikes = first listed beyond the
          65% / 90% pm band; wings $2 / $3 / $5; CONDOR and each credit SPREAD alone; exit 15:55 on E (xquote: a quiet
          leg = intrinsic + $0.01). User fills (sell -$0.08 / buy +$0.06 per contract), fees $0.18 per spread round trip.
GAP       the overnight move (E's 09:31 close vs D's 15:55 spot) in straddles -- how much of the loss arrives at the open.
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

CACHE = os.path.join("_ic_cache", "condor_overnight.pkl")
M = 15 * 60 + 55
SELL, BUY, FEE_V = 0.0008, 0.0006, 0.0018
LIVE0 = dt.date(2026, 10, 5)


def one(args):
    pD, pE, D, E, strads = args
    import check_ic_vol_trade as VT
    import implied_move as IM
    bD, bE = VT.day_book(pD, D), VT.day_book(pE, E)
    uE = BF.upaths(pE, E)
    mid = lambda q: (q[0] + q[1]) / 2                                     # noqa: E731
    out = []
    for tk, (A, S) in strads.items():
        kD, kE, up = bD.get(tk), bE.get(tk), uE.get(tk)
        if not kD or not kE or not up or not S or S <= 0:
            continue
        mods = sorted(up)
        if not mods or mods[-1] < 15 * 60 + 50:
            continue
        gap = (up[min(m for m in mods if m >= 9 * 60 + 31)] - A) / S if any(m >= 9 * 60 + 31 for m in mods) else None
        calls = sorted({k[2] for k in kD if k[0] == E and k[1] == "call" and VT.quote(kD, k, M, 3)})
        puts = sorted({k[2] for k in kD if k[0] == E and k[1] == "put" and VT.quote(kD, k, M, 3)})
        for tau in (0.65, 0.90):
            u_, d_ = IM.RATIOS[tk]["pm"][tau]
            hi, lo = A + u_ * S, A - d_ * S
            kc = next((k for k in calls if k >= hi), None)
            kp = next((k for k in reversed(puts) if k <= lo), None)
            for W in (2.0, 3.0, 5.0):
                legs = {}
                for side, ks in (("C", kc), ("P", kp)):
                    if ks is None:
                        continue
                    typ = "call" if side == "C" else "put"
                    kl = ks + W if side == "C" else ks - W
                    qa, qb = VT.quote(kD, (E, typ, ks), M, 3), VT.quote(kD, (E, typ, kl), M, 3)
                    ca, cb = BF.xquote(VT, kE, (E, typ, ks), M, up), BF.xquote(VT, kE, (E, typ, kl), M, up)
                    if None in (qa, qb, ca, cb):
                        continue
                    credit = (mid(qa) - SELL) - (mid(qb) + BUY)
                    if credit <= 0:
                        continue
                    debit = (mid(ca) + BUY) - max(mid(cb) - SELL, 0.0)
                    legs[side] = (credit, (credit - debit - FEE_V) * 100)
                    out.append(dict(kind="spread", side=side, tk=tk, day=D, tau=tau, W=W, credit=credit * 100,
                                    risk=(W - credit) * 100, pnl=legs[side][1], gap=gap))
                if len(legs) == 2:
                    cr = legs["C"][0] + legs["P"][0]
                    out.append(dict(kind="condor", side="", tk=tk, day=D, tau=tau, W=W, credit=cr * 100, risk=(W - cr) * 100,
                                    pnl=legs["C"][1] + legs["P"][1], gap=gap))
    return out


def build():
    import polars as pl
    st = pl.concat([pl.read_parquet(f) for f in glob.glob("_implied_move_cache/*.parquet")
                    if pl.read_parquet_schema(f).get("win") is not None], how="diagonal")
    st = st.filter((pl.col("win") == "pm") & pl.col("root").is_in(["SPY", "QQQ", "IWM"]))
    paths = {dt.date.fromisoformat(os.path.basename(os.path.dirname(p)).split("=")[1]): p
             for p in glob.glob("lake/silver/option-contracts-1m/date=*/bars.parquet")}
    days = sorted(paths)
    nxt = {a: b for a, b in zip(days, days[1:])}
    by = {}
    for r in st.iter_rows(named=True):
        D, E = r["date"], r["expiry"]
        if nxt.get(D) != E or not r["strad"]:           # the next lake session must BE the expiry
            continue
        by.setdefault((D, E), {})[r["root"]] = (float(r["spot"]), float(r["strad"]))
    jobs = [(paths[D], paths[E], D, E, s) for (D, E), s in sorted(by.items())]
    print(f"building: {len(jobs)} overnight pairs", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for r in ex.map(one, jobs, chunksize=4):
            rows += r
    df = pd.DataFrame(rows)
    df.to_pickle(CACHE)
    return df


def main():
    df = build() if ("--rebuild" in sys.argv or not os.path.exists(CACHE)) else pd.read_pickle(CACHE)
    rng = np.random.default_rng(20261203)
    print(f"{df.day.nunique()} nights {df.day.min()}..{df.day.max()} (user fills, $ per 1-lot, 15:55 -> next day 15:55)")
    for tau in (0.65, 0.90):
        print(f"\n== short strikes at the {int(tau * 100)}% PRE-OPEN band")
        for kind, side, lab in (("condor", "", "CONDOR"), ("spread", "P", "PUT spread"), ("spread", "C", "CALL spread")):
            for W in (2.0, 3.0, 5.0):
                g = df[(df.kind == kind) & (df.side == side) & (df.tau == tau) & (df.W == W)]
                if len(g) < 50:
                    continue
                m, lo, hi = BF.boot(g.pnl, g.day, rng)
                lv = g[g.day >= LIVE0]
                print(f"  {lab:11} ${W:.0f} n {len(g):4d} credit {g.credit.mean():6.1f} risk {g.risk.mean():4.0f} win {(g.pnl > 0).mean() * 100:3.0f}% "
                      f"mean {m:+7.2f} [{lo:+6.2f},{hi:+6.2f}] ROE {(g.pnl / g.risk).mean() * 100:+5.1f}% worst {g.pnl.min():5.0f} | "
                      f"LIVE {lv.pnl.mean():+6.1f} (n {len(lv)})")
    g = df[(df.kind == "condor") & (df.tau == 0.65) & (df.W == 3.0)]
    print("\n== 65% condor $3 by ticker: " + "  ".join(f"{tk} {g[g.tk == tk].pnl.mean():+.1f} (n {(g.tk == tk).sum()})" for tk in ("SPY", "QQQ", "IWM")))
    big = g[g.gap.abs() >= 0.75]
    print(f"   nights with an opening gap >= 0.75 straddle: {len(big) / max(len(g), 1) * 100:.0f}%, condor there {big.pnl.mean():+.1f}; "
          f"other nights {g[g.gap.abs() < 0.75].pnl.mean():+.1f}")


if __name__ == "__main__":
    main()
