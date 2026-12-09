"""
build_bb_options.py -- per-minute 0DTE flow / delta and daily GEX walls from the lake, for the Bollinger tier-2 screen
(explore_bbands_screen.py; user 2026-12-09). Nothing here is a test.

Per lake day, SPY and SPXW (SPX dailies):
  FLOW   per minute, 0DTE contracts: net aggressor premium = sum over contracts of sign(call +, put -) x (ask_volume -
         bid_volume) x vwap x 100  (+ = bullish buying)
  DELTA  per minute, 0DTE: net aggressor delta = sum (ask_volume - bid_volume) x delta_close x 100 (puts carry negative
         delta, so put buying is negative)
  WALLS  at the open (first minute >= 09:31 with greeks): per strike, expiries <= 7 calendar days, GEX = gamma x OI x 100
         x spot^2 x 0.01 (calls +, puts -); walls = strikes within +-4% of spot holding >= 4% of the total |GEX| there,
         with their |GEX| share. SPXW spot from the lake is rounded to 5 points 2024-02..2025-02 and missing before
         (cleanbot-lake-iv-units) -> SPXW walls only from 2025-03-01.
  SPOT   the open spot used (SPY median underlying_close 09:31-09:35; SPXW the same).
-> _bb_opt_cache/{day}.pkl  {"SPY": {...}, "SPX": {...}}  (resumable)

    python -X utf8 build_bb_options.py
"""
from __future__ import annotations

import datetime as dt
import glob
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "_bb_opt_cache")
LAKE = os.path.join(ROOT, "lake", "silver", "option-contracts-1m")
SPX_OK = dt.date(2025, 3, 1)


def one(d):
    import polars as pl
    f = os.path.join(LAKE, f"date={d}", "bars.parquet")
    day = dt.date.fromisoformat(d)
    x = (pl.scan_parquet(f).filter(pl.col("underlying_symbol").is_in(["SPY", "SPXW"]))
         .select("underlying_symbol", "option_type", "strike", "expiry", "minute_et", "ask_volume", "bid_volume", "vwap",
                 "delta_close", "gamma_close", "open_interest", "underlying_close").collect())
    x = x.with_columns(mod=pl.col("minute_et").dt.hour().cast(pl.Int32) * 60 + pl.col("minute_et").dt.minute().cast(pl.Int32),
                       call=pl.col("option_type").str.to_lowercase().str.starts_with("c"))
    res = {}
    for tk, root in (("SPY", "SPY"), ("SPX", "SPXW")):
        t = x.filter(pl.col("underlying_symbol") == root)
        if t.is_empty():
            continue
        z = t.filter(pl.col("expiry") == day)
        z = z.with_columns(sgn=pl.when(pl.col("call")).then(1.0).otherwise(-1.0),
                           dv=(pl.col("ask_volume").fill_null(0) - pl.col("bid_volume").fill_null(0)).cast(pl.Float64))
        agg = (z.group_by("mod").agg((pl.col("sgn") * pl.col("dv") * pl.col("vwap").fill_null(0) * 100).sum().alias("flow"),
                                     (pl.col("dv") * pl.col("delta_close").fill_null(0) * 100).sum().alias("delta"))
               .sort("mod"))
        flow = np.zeros(390)
        delta = np.zeros(390)
        for m, fl, de in agg.iter_rows():
            if 570 <= m < 960:
                flow[m - 570] = fl
                delta[m - 570] = de
        rec = dict(flow=flow, delta=delta, walls=None, spot=None)
        sp = t.filter((pl.col("mod") >= 571) & (pl.col("mod") <= 575) & pl.col("underlying_close").is_not_null())["underlying_close"]
        spot = float(sp.median()) if len(sp) else None
        if spot and (tk == "SPY" or day >= SPX_OK):
            w = t.filter((pl.col("expiry") >= day) & (pl.col("expiry") <= day + dt.timedelta(days=7))
                         & pl.col("gamma_close").is_not_null() & (pl.col("mod") >= 571) & (pl.col("mod") <= 600))
            w = (w.sort("mod").group_by("option_type", "strike", "expiry")
                 .agg(pl.col("gamma_close").first(), pl.col("open_interest").first(), pl.col("call").first()))
            w = w.with_columns(gex=(pl.col("gamma_close") * pl.col("open_interest").cast(pl.Float64) * 100 * spot * spot * 0.01)
                               * pl.when(pl.col("call")).then(1.0).otherwise(-1.0))
            per = (w.filter((pl.col("strike") - spot).abs() <= 0.04 * spot)
                   .group_by("strike").agg(pl.col("gex").abs().sum().alias("ag")).sort("strike"))
            tot = float(per["ag"].sum()) if len(per) else 0.0
            if tot > 0:
                walls = [(float(k), float(a) / tot) for k, a in per.iter_rows() if a / tot >= 0.04]
                rec["walls"] = walls
            rec["spot"] = spot
        res[tk] = rec
    return d, res


def main():
    os.makedirs(OUT, exist_ok=True)
    days = sorted(os.path.basename(p)[5:] for p in glob.glob(os.path.join(LAKE, "date=*")))
    todo = [d for d in days if not os.path.exists(os.path.join(OUT, f"{d}.pkl"))]
    print(f"{len(todo)} lake days to build", flush=True)
    with ProcessPoolExecutor(6) as ex:
        for i, (d, res) in enumerate(ex.map(one, todo, chunksize=4), 1):
            with open(os.path.join(OUT, f"{d}.pkl"), "wb") as fh:
                pickle.dump(res, fh)
            if i % 100 == 0:
                print(f"  {i}/{len(todo)}", flush=True)
    print("done")


if __name__ == "__main__":
    sys.exit(main())
