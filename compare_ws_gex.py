"""
compare_ws_gex.py -- does UW's WEBSOCKET strike-expiry GEX equal the REST GEX heat the viewer draws? (user, 2026-12-11:
"would the websockets better serve the live SPX/SPY GEX levels on the viewer" -> check WS = REST before switching).

REST  live/replay/DATE/gex.jsonl(.gz): every 5 minutes the viewer's 0-1DTE heat per ticker = [strike, call_gamma_oi +
      put_gamma_oi] within +-3% of spot, from /spot-exposures/expiry-strike (live_state), stamped with UW's uw_time.
      SPX: the "blend" heat (SPX gamma mapped onto SPY strikes) when present.
WS    lake/bronze/uw-ws-greeks/date=DATE/strike_expiry/*.parquet: minute snapshots of the latest gex_strike_expiry row
      per (ticker, expiry, strike) (uw_ws_greeks.py). Rebuilt the same way: expiries = the day + the next listed one,
      sum call_gamma_oi + put_gamma_oi per strike, at the WS snapshot minute = the REST record's ET minute.
PER RECORD  strikes in both, correlation, sum WS / sum REST, the |largest| strike in each, median |WS - REST| as % of
      the REST row's max |gamma|; then per ticker over the day.

    python compare_ws_gex.py [--day 2026-12-10]          (on the box, after the close)
"""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import gzip
import json
import os
import statistics as st
from zoneinfo import ZoneInfo

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
NY = ZoneInfo("America/New_York")


def rest_records(day):
    base = os.path.join(ROOT, "live", "replay", day)
    p = os.path.join(base, "gex.jsonl")
    fh = gzip.open(p + ".gz", "rt") if not os.path.exists(p) and os.path.exists(p + ".gz") else open(p)
    out = []
    for line in fh:
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


def ws_frame(day):
    import polars as pl
    fs = sorted(glob.glob(os.path.join(ROOT, "lake", "bronze", "uw-ws-greeks", f"date={day}", "strike_expiry", "*.parquet")))
    if not fs:
        return None
    return pl.concat([pl.read_parquet(f, columns=["ticker", "expiry", "strike", "minute", "ts_ms", "price",
                                                   "call_gamma_oi", "put_gamma_oi"]) for f in fs])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", default=dt.datetime.now(NY).date().isoformat())
    a = ap.parse_args()
    import polars as pl
    W = ws_frame(a.day)
    R = rest_records(a.day)
    if W is None or not R:
        print(f"{a.day}: WS parts {W is not None}, REST records {len(R)} -- nothing to compare")
        return
    exps = sorted(set(W["expiry"].to_list()))
    want = {a.day} | ({min(e for e in exps if e > a.day)} if any(e > a.day for e in exps) else set())
    W = W.filter(pl.col("expiry").is_in(list(want)))
    agg = (W.group_by("ticker", "minute", "strike").agg((pl.col("call_gamma_oi") + pl.col("put_gamma_oi")).sum().alias("g"),
                                                       pl.col("price").max().alias("px")))
    by = {}
    for (tk, m), g in agg.group_by(["ticker", "minute"]):
        by[(tk, m)] = dict(zip(g["strike"].to_list(), g["g"].to_list()))
    res = {}
    for rec in R:
        for tk, gx in (rec.get("tk") or {}).items():
            if not gx or not gx.get("heat"):
                continue
            ut = gx.get("uw_time")
            try:
                t = dt.datetime.fromisoformat(str(ut).replace("Z", "+00:00")).astimezone(NY)
            except ValueError:
                continue
            m = t.hour * 60 + t.minute
            for name, heat, wtk in ((tk, gx["heat"], tk),) + ((("SPX(blend)", (gx.get("blend") or {}).get("heat"), "SPX"),)
                                                          if tk == "SPY" and (gx.get("blend") or {}).get("heat") else ()):
                ws = by.get((wtk, m)) or by.get((wtk, m - 1))
                if not ws or not heat:
                    continue
                if name.startswith("SPX"):
                    # blend rows: [spy_strike, gamma, "SPX k"] -> compare on the SPX strike
                    rest = {}
                    for row in heat:
                        try:
                            rest[float(str(row[2]).split()[-1])] = rest.get(float(str(row[2]).split()[-1]), 0) + row[1]
                        except (IndexError, ValueError):
                            pass
                else:
                    rest = {float(k): float(g) for k, g in heat}
                common = sorted(set(rest) & set(ws))
                if len(common) < 5:
                    continue
                x = np.array([rest[k] for k in common]); y = np.array([ws[k] for k in common])
                mx = max(np.abs(x).max(), 1.0)
                r = res.setdefault(name, dict(n=0, corr=[], ratio=[], top_same=0, mad_pct=[], strikes=[]))
                r["n"] += 1
                if x.std() > 0 and y.std() > 0:
                    r["corr"].append(float(np.corrcoef(x, y)[0, 1]))
                r["ratio"].append(float(y.sum() / x.sum()) if x.sum() else np.nan)
                r["top_same"] += int(common[int(np.argmax(np.abs(x)))] == common[int(np.argmax(np.abs(y)))])
                r["mad_pct"].append(float(np.median(np.abs(y - x)) / mx * 100))
                r["strikes"].append(len(common))
    out = {}
    for name, r in res.items():
        q = lambda v: round(st.median([z for z in v if z == z]), 4) if v else None   # noqa: E731
        out[name] = dict(records=r["n"], corr_median=q(r["corr"]), corr_min=round(min(r["corr"]), 4) if r["corr"] else None,
                         ratio_median=q(r["ratio"]), top_strike_same=f"{r['top_same']}/{r['n']}",
                         median_abs_diff_pct_of_max=q(r["mad_pct"]), strikes_median=q(r["strikes"]))
    print(json.dumps({"day": a.day, "ws_expiries_used": sorted(want), "tickers": out}, indent=1))


if __name__ == "__main__":
    main()
