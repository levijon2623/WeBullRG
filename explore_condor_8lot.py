"""
explore_condor_8lot.py -- 8 condors a day opened at 13:00 vs 14:00: intraday and end-of-day drawdowns, credit, max risk,
capital (user, 2026-12-11). EXPLORATORY on seen data (the delayed-entry study already read these days).

ENTRY   check_condor_delayed's SCALED entry: shorts = first quoted strikes beyond spot +/- the day's 65% am-band distances x
        sqrt((15:59 - t) / (15:59 - 09:35)); $3 wings; same-day expiry; t = 13:00 or 14:00 exactly (the study's "midday"
        was the stage boundary, SPY 14:00 / QQQ 14:15); entry quotes = last bar in the 3 minutes to t.
FILLS   the user's: sell at mid - $0.0008, buy at mid + $0.0006, $0.36 fees per condor; exit 15:55 (xquote: intrinsic +
        $0.01 for a quiet leg). EXIT CAPPED: each side's closing cost is limited to the wing width -- separate 15:55 mids on
        deep-ITM legs let a $3 spread "cost" more than $3 (11-05 artifact, cleanbot-condor-band TODO).
MARKS   every minute from entry to 15:55: what closing would cost at MID (no fill haircut), same width cap, a quiet leg
        holds its last mark -> intraday P&L path per condor.
BOOKS   8 SPY, 8 QQQ, 4 SPY + 4 QQQ (the pm track's mix). Days where a book cannot open its condors are skipped (book
        counted only when every leg exists).
REPORT  per book and entry time: days, credit / day, max risk / day (8 x (width - credit)), margin (8 x width), daily P&L
        mean / sd / win / best / worst, INTRADAY drawdown (the day's lowest mark P&L: mean, 5th pct, worst), END-OF-DAY
        drawdown (peak-to-trough of the cumulative daily P&L, and its length), worst 5-day stretch; full sample and the
        live-band era (from 2026-10-05).

    python -X utf8 explore_condor_8lot.py           (builds _ic_cache/condor_8lot.pkl)
"""
from __future__ import annotations

import datetime as dt
import glob
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
import check_band_followups as BF      # noqa: E402

CACHE = os.path.join("_ic_cache", "condor_8lot.pkl")
W = 3.0
M_OUT, M_CLOSE, M_A = 15 * 60 + 55, 15 * 60 + 59, 9 * 60 + 35
ENTRIES = {"13:00": 13 * 60, "14:00": 14 * 60}
LIVE0 = dt.date(2026, 10, 5)
LOTS = 8


def one_day(args):
    path, day, strads = args
    import check_ic_vol_trade as VT
    import implied_move as IM
    book = VT.day_book(path, day)
    U = BF.upaths(path, day)
    out = []
    mid = lambda q: (q[0] + q[1]) / 2                                          # noqa: E731
    for tk, (A, S) in strads.items():
        if tk not in ("SPY", "QQQ"):
            continue
        bk, up = book.get(tk), U.get(tk)
        if not bk or not up or not S or S <= 0 or day not in {k[0] for k in bk}:
            continue
        ex = day
        mods = sorted(m for m in up if m >= 9 * 60 + 36)
        if not mods or mods[-1] < 15 * 60 + 50:
            continue
        strikes = sorted({k[2] for k in bk if k[0] == ex})
        u_, d_ = IM.RATIOS[tk]["am"][0.65]
        for name, m_in in ENTRIES.items():
            ms = [x for x in mods if x <= m_in]
            if not ms:
                continue
            spot = up[ms[-1]]
            f = math.sqrt((M_CLOSE - m_in) / (M_CLOSE - M_A))
            qs = [k for k in strikes if VT.quote(bk, (ex, "call", k), m_in, 3) is not None
                  or VT.quote(bk, (ex, "put", k), m_in, 3) is not None]
            kc = next((k for k in qs if k >= spot + u_ * S * f), None)
            kp = next((k for k in reversed(qs) if k <= spot - d_ * S * f), None)
            if kc is None or kp is None:
                continue
            keys = [(ex, "call", kc), (ex, "put", kp), (ex, "call", kc + W), (ex, "put", kp - W)]
            qi = [VT.quote(bk, k, m_in, 3) for k in keys]
            if any(q is None for q in qi):
                continue
            cm = mid(qi[0]) + mid(qi[1]) - mid(qi[2]) - mid(qi[3])
            cu = (mid(qi[0]) - BF.SELL_C) + (mid(qi[1]) - BF.SELL_C) - (mid(qi[2]) + BF.BUY_C) - (mid(qi[3]) + BF.BUY_C)
            if cm <= 0 or cu <= 0:
                continue
            qo = [BF.xquote(VT, bk, k, M_OUT, up) for k in keys]
            if any(q is None for q in qo):
                continue
            c_call = min(W, max(0.0, (mid(qo[0]) + BF.BUY_C) - max(mid(qo[2]) - BF.SELL_C, 0.0)))
            c_put = min(W, max(0.0, (mid(qo[1]) + BF.BUY_C) - max(mid(qo[3]) - BF.SELL_C, 0.0)))
            pnl = (cu - c_call - c_put - BF.FEE) * 100
            # intraday mid marks
            last = [mid(q) for q in qi]
            lo_mark, lo_m = 0.0, m_in
            for m in range(m_in + 1, M_OUT + 1):
                for i, k in enumerate(keys):
                    q = VT.quote(bk, k, m, 3)
                    if q is not None:
                        last[i] = mid(q)
                sc = min(W, max(0.0, last[0] - last[2]))
                sp = min(W, max(0.0, last[1] - last[3]))
                mk = (cu - sc - sp - BF.FEE) * 100
                if mk < lo_mark:
                    lo_mark, lo_m = mk, m
            out.append(dict(tk=tk, day=day, entry=name, kc=kc, kp=kp, spot=spot, credit=cu * 100, risk=(W - cu) * 100,
                            pnl=pnl, low=min(lo_mark, pnl), low_m=lo_m))
    return out


def build():
    import polars as pl
    st = pl.concat([pl.read_parquet(f) for f in glob.glob("_implied_move_cache/*.parquet")
                    if pl.read_parquet_schema(f).get("win") is not None], how="diagonal")
    st = st.filter((pl.col("win") == "am") & (pl.col("expiry") == pl.col("date")) & pl.col("root").is_in(["SPY", "QQQ"]))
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


def book_days(D, entry, mix):
    """daily book rows: mix = {ticker: lots}; a day counts only if every ticker in the mix opened."""
    g = D[D.entry == entry]
    parts = []
    for tk, n in mix.items():
        x = g[g.tk == tk].set_index("day")[["credit", "risk", "pnl", "low"]] * n
        parts.append(x)
    days = sorted(set.intersection(*[set(p.index) for p in parts]))
    tot = sum(p.loc[days] for p in parts)
    # intraday low of the BOOK: sum of per-condor lows is a conservative bound (lows can come at different minutes)
    return tot


def report(D, entry, label, mix, sub=None):
    B = book_days(D, entry, mix)
    if sub is not None:
        B = B[B.index >= sub]
    if len(B) < 10:
        return
    p = B.pnl
    cum = p.cumsum()
    dd = cum - cum.cummax()
    trough = dd.idxmin()
    peak = cum.loc[:trough].idxmax() if len(cum.loc[:trough]) else trough
    # longest stretch below a prior peak
    under, longest = 0, 0
    for v in dd.values:
        under = under + 1 if v < 0 else 0
        longest = max(longest, under)
    w5 = p.rolling(5).sum().min()
    print(f"  {label:16s} {entry}  days {len(B):4d} | credit/day ${B.credit.mean():6.0f} | max risk/day ${B.risk.mean():6.0f} "
          f"(margin ${LOTS * W * 100:,.0f}) | P&L/day mean {p.mean():+6.1f} sd {p.std():5.0f} win {(p > 0).mean() * 100:3.0f}% "
          f"best {p.max():+5.0f} worst {p.min():+5.0f}")
    print(f"  {'':16s}        INTRADAY low (sum of condor lows): mean {B.low.mean():+6.0f}, 5th pct {np.percentile(B.low, 5):+6.0f}, "
          f"worst {B.low.min():+6.0f} | days with an intraday dip below -$500 {(B.low < -500).mean() * 100:4.1f}%, "
          f"-$1,000 {(B.low < -1000).mean() * 100:4.1f}%")
    print(f"  {'':16s}        EOD drawdown: max {dd.min():+6.0f} ({peak} -> {trough}), longest under water {longest} days, "
          f"worst 5-day stretch {w5:+6.0f}, total {p.sum():+7.0f}")


def main():
    D = pd.read_pickle(CACHE) if os.path.exists(CACHE) and "--rebuild" not in sys.argv else build()
    print(f"{D.day.nunique()} days {D.day.min()}..{D.day.max()}; condors {len(D):,}")
    books = {"8 SPY": {"SPY": 8}, "8 QQQ": {"QQQ": 8}, "4 SPY + 4 QQQ": {"SPY": 4, "QQQ": 4}}
    for sub, lab in ((None, "FULL SAMPLE"), (LIVE0, "LIVE-BAND ERA (from 2026-10-05)")):
        print(f"\n===== {lab}")
        for name, mix in books.items():
            for e in ENTRIES:
                report(D, e, name, mix, sub)
            print()
    print("worst intraday low time (ET, per condor):",
          D.groupby("entry").low_m.apply(lambda s: f"median {int(s.median()) // 60}:{int(s.median()) % 60:02d}").to_dict())


if __name__ == "__main__":
    main()
