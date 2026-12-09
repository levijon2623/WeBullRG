"""
explore_strangle_intraminute.py -- inside the minute: did the BID really reach +5%? (user, 2026-12-09). Follows
explore_open_strangle.py (minute-close quotes): the Shootout swings further inside the minute than closes show, but a
sale needs a bid there. lake/silver/trades-core carries the NBBO at every SPY / QQQ / IWM option print (2023-10-26 on).
DESCRIPTIVE, spent data.

For every strangle leg of explore_open_strangle (_ic_cache/open_strangle.pkl: same day, ticker, entry, band, strike,
cost at the user's fills), every print of that contract in the 10 minutes after entry (from the end of the entry minute):
  BID GAIN  = (nbbo_bid - fee) / cost - 1 at each print  -> HIT_BID if >= +5% (selling AT the bid, no cushion)
  MID GAIN  = (mid - $0.0008 - fee) / cost - 1          -> HIT_MID (the minute-close rule, now at every print)
  PRINT     = (trade price - fee) / cost - 1             -> the optimistic "it traded there" bound
Compared with the minute-close HIT of explore_open_strangle. SCALP (bid): a hit sells at that bid; a miss sells at the
window-end minute close (as before). The NBBO is seen only at the contract's own prints (quotes between prints unseen).

RESULT (2026-12-09, 17,395 legs / 758 days; median 106 prints per leg-window): the intra-minute swings are the SPREAD.
  65% band, 09:36: a trade printed +5% above cost in 88% (calls) / 81% (puts) of legs, but the BID reached +5% in only
  49% / 60% -- about the minute-close rate (48% / 56%). 90% band: prints 93% / 81%, bid 27% / 41%. The "pops" inside
  the minute are buyers lifting the ask, not bids a seller can hit. Scalp sold AT the bid: -$0.61 per leg (vs -$0.39 on
  minute closes); BELL entries -$0.88. Bid-only hits the minute closes missed: 4.1% of legs (and 3.0% the reverse).

    python -X utf8 explore_strangle_intraminute.py
"""
from __future__ import annotations

import datetime as dt
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
SELL, FEE = 0.0008, 0.00045
M_IN = {"BELL": 9 * 60 + 31, "0936": 9 * 60 + 36}
OUT = os.path.join(ROOT, "_ic_cache", "strangle_intraminute.pkl")


def one_day(args):
    day, legs = args
    import polars as pl
    f = os.path.join(ROOT, "lake", "silver", "trades-core", f"date={day}", "trades.parquet")
    if not os.path.exists(f):
        return []
    want = {(r["tk"], r["right"], float(r["kl"])) for r in legs}
    x = (pl.scan_parquet(f)
         .filter(pl.col("underlying_symbol").is_in(["SPY", "QQQ", "IWM"]) & (pl.col("expiry") == day)
                 & (pl.col("canceled") != "t"))
         .select("underlying_symbol", "option_type", "strike", "executed_at", "price", "nbbo_bid", "nbbo_ask").collect())
    if x.is_empty():
        return []
    et = x["executed_at"].dt.convert_time_zone("America/New_York")
    x = x.with_columns(sec=(et.dt.hour().cast(pl.Int64) * 3600 + et.dt.minute().cast(pl.Int64) * 60
                            + et.dt.second().cast(pl.Int64)))
    x = x.filter((pl.col("sec") >= 9 * 3600 + 30 * 60) & (pl.col("sec") < 10 * 3600 + 5 * 60))
    groups = {}
    for (tk, ot, k), g in x.group_by(["underlying_symbol", "option_type", "strike"]):
        key = (tk, ot, float(k))
        if key in want:
            groups[key] = g.sort("sec")
    out = []
    for r in legs:
        g = groups.get((r["tk"], r["right"], float(r["kl"])))
        lo, hi = (M_IN[r["entry"]] + 1) * 60, (M_IN[r["entry"]] + 11) * 60
        rec = dict(r)
        if g is None:
            rec.update(n_prints=0, bid_max=np.nan, mid_max=np.nan, prt_max=np.nan, hit_bid=False, hit_mid=False,
                       hit_prt=False, t_bid=np.nan)
            out.append(rec)
            continue
        w = g.filter((pl.col("sec") >= lo) & (pl.col("sec") < hi))
        cost = r["cost"]
        if w.is_empty():
            rec.update(n_prints=0, bid_max=np.nan, mid_max=np.nan, prt_max=np.nan, hit_bid=False, hit_mid=False,
                       hit_prt=False, t_bid=np.nan)
            out.append(rec)
            continue
        b = w["nbbo_bid"].to_numpy().astype(float)
        a = w["nbbo_ask"].to_numpy().astype(float)
        p = w["price"].to_numpy().astype(float)
        s = w["sec"].to_numpy()
        ok = np.isfinite(b) & np.isfinite(a) & (a > 0) & (b >= 0) & (a >= b)
        bg = np.where(ok, (b - FEE) / cost - 1, np.nan)
        mg = np.where(ok, ((a + b) / 2 - SELL - FEE) / cost - 1, np.nan)
        pg = (p - FEE) / cost - 1
        hb = np.flatnonzero(bg >= 0.05)
        rec.update(n_prints=len(w), bid_max=np.nanmax(bg) if ok.any() else np.nan,
                   mid_max=np.nanmax(mg) if ok.any() else np.nan, prt_max=np.nanmax(pg),
                   hit_bid=len(hb) > 0, hit_mid=bool((mg >= 0.05).any()), hit_prt=bool((pg >= 0.05).any()),
                   t_bid=(s[hb[0]] - lo) if len(hb) else np.nan,
                   scalp_bid=(((b[hb[0]] - FEE) - cost) * 100) if len(hb) else np.nan,
                   end_val=((((a[ok][-1] + b[ok][-1]) / 2 - SELL - FEE) - cost) * 100) if ok.any() else np.nan)
        out.append(rec)
    return out


def main():
    L = pd.read_pickle(os.path.join(ROOT, "_ic_cache", "open_strangle.pkl"))
    if os.path.exists(OUT) and "--rebuild" not in sys.argv:
        R = pd.read_pickle(OUT)
    else:
        jobs = [(d, g.to_dict("records")) for d, g in L.groupby("day")]
        rows = []
        with ProcessPoolExecutor(6) as ex:
            for i, r in enumerate(ex.map(one_day, jobs, chunksize=4), 1):
                rows += r
                if i % 100 == 0:
                    print(f"  {i}/{len(jobs)} days", flush=True)
        R = pd.DataFrame(rows)
        R.to_pickle(OUT)
    R = R[R.day >= dt.date(2023, 10, 26)]
    # bid-based scalp: hit -> sell at the bid; miss -> the minute-close window-end exit of explore_open_strangle
    # a miss exits at the window end: the last NBBO mid seen in the window (no print -> the minute-close exit)
    end = R.end_val.where(R.end_val.notna(), np.where(R.hit, np.nan, R.scalp * 100)) if "end_val" in R else R.scalp * 100
    R["scalp_bid_all"] = np.where(R.hit_bid, R.scalp_bid, end)
    print(f"{len(R)} legs on {R.day.nunique()} days with the tape; prints in the window: median {R.n_prints.median():.0f}, "
          f"no print {100 * (R.n_prints == 0).mean():.1f}%")
    g = R.groupby(["entry", "tau", "right"]).agg(
        legs=("hit", "size"), hit_minute_close=("hit", "mean"), hit_mid_any_print=("hit_mid", "mean"),
        hit_BID=("hit_bid", "mean"), hit_trade_print=("hit_prt", "mean"), bid_max_med=("bid_max", "median"),
        secs_to_bid_hit=("t_bid", "median"))
    for c in ("hit_minute_close", "hit_mid_any_print", "hit_BID", "hit_trade_print", "bid_max_med"):
        g[c] = 100 * g[c]
    print("\n== HIT +5% within 10 min (%): minute-close mid (before) | mid at any print | the BID at any print | any trade "
          "print (optimistic) ==")
    print(g.round(1).to_string())
    s = R.groupby(["day", "tk", "entry", "tau"]).hit_bid.agg(["any", "all", "size"])
    s = s[s["size"] == 2]
    print("\n  per strangle, BID hits: " + " | ".join(
        f"{e} {t}: one leg {100 * v['any'].mean():.0f}%, both {100 * v['all'].mean():.0f}%"
        for (e, t), v in s.groupby(level=[2, 3])))
    print("\n== SCALP at the BID ($/contract): hit -> sold at the first +5% bid; miss -> window-end close ==")
    print(R.groupby(["entry", "tau"]).agg(legs=("hit", "size"), scalp_minute_close=("scalp", lambda x: 100 * x.mean()),
                                          hits_both_ways=("hit_bid", "mean"),
                                          scalp_bid=("scalp_bid_all", "mean")).round(2).to_string())
    print("   (legs that hit at the bid but never at the minute close: "
          f"{100 * ((R.hit_bid) & (~R.hit)).mean():.1f}%; hit at the close but never at the bid: "
          f"{100 * ((~R.hit_bid) & (R.hit)).mean():.1f}%)")


if __name__ == "__main__":
    main()
