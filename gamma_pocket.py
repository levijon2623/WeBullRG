"""
gamma_pocket.py -- the SPX DEALER SHORT-GAMMA POCKET for the flow viewer (user, 2026-11-29: build the gamma-pocket display;
the Risk-Pivot idea -- a level below which volatility is expected to be much greater, not the gamma flip). DISPLAY ONLY,
untested as a signal: periscope history starts 2026-11-20 (cleanbot-wsgreeks); a regime check is planned at ~60 sessions.

SOURCE UW's periscope websocket channel (uw_ws_greeks.py -> lake/bronze/uw-ws-greeks/date=D/periscope/part-HHMM.parquet,
written every 10 minutes): SPX NET DEALER gamma by strike x expiry, a full snapshot every 60 s, derived by UW from positions.
BUILD (every 5 minutes, 09:35-16:00 ET -- cleanbot-gpocket.timer):
  the latest complete SPX snapshot; expiries AFTER today (ex-0DTE: the December-type positions behind a Risk-Pivot style
  level; 4 sessions showed this node steady all day while the all-expiry node jumps late in the day); per strike summed;
  SMOOTHED = the sum over strikes within +-25 points (single strikes flip sign noisily);
  NODE = the most negative smoothed strike within +-3% of SPX (SPY spot x live/index_ratio.json); POCKET = the contiguous run
  of negative smoothed strikes around it (edges = its first / last strike). Also the all-expiry node (tooltip only).
  Mapped to SPY / the ratio -> live/gamma_pocket.json. Snapshots stamped before 09:35 are ignored (9:24 ones were broken).

    python gamma_pocket.py                                   (live)
    python gamma_pocket.py --day 2026-11-27 --at 12:00       (offline check on a past session; prints, writes nothing)
"""
from __future__ import annotations

import datetime as dt
import glob
import json
import os
import sys
from zoneinfo import ZoneInfo

import polars as pl

ROOT = os.environ.get("CLEANBOT_ROOT") or os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
NY = ZoneInfo("America/New_York")
OUT = os.path.join(ROOT, "live", "gamma_pocket.json")


def snapshot(day, at=None):
    parts = sorted(glob.glob(f"lake/bronze/uw-ws-greeks/date={day}/periscope/part-*.parquet"))
    if at:
        parts = [p for p in parts if os.path.basename(p)[5:9] <= at.replace(":", "")]
    if not parts:
        return None, None
    x = pl.concat([pl.read_parquet(p) for p in parts[-2:]]).filter((pl.col("ticker") == "SPX") & pl.col("complete"))
    ok0 = int(dt.datetime.combine(dt.date.fromisoformat(day), dt.time(9, 35), NY).timestamp() * 1000)
    x = x.filter(pl.col("ts_ms") >= ok0)
    if at:
        cut = int(dt.datetime.combine(dt.date.fromisoformat(day), dt.time.fromisoformat(at), NY).timestamp() * 1000)
        x = x.filter(pl.col("ts_ms") <= cut)
    if not x.height:
        return None, None
    ts = x["ts_ms"].max()
    return x.filter(pl.col("ts_ms") == ts), ts


def pocket(s, spx):
    g = s.group_by("strike").agg(pl.col("gamma").sum().alias("g")).sort("strike")
    ks, vs = g["strike"].to_list(), g["g"].to_list()
    sm = [sum(v for k2, v in zip(ks, vs) if abs(k2 - k) <= 25) for k in ks]
    near = [i for i, k in enumerate(ks) if abs(k - spx) <= 0.03 * spx]
    if not near:
        return None
    i = min(near, key=lambda j: sm[j])
    if sm[i] >= 0:
        return dict(node=None)
    a = b = i
    while a > 0 and sm[a - 1] < 0:
        a -= 1
    while b < len(ks) - 1 and sm[b + 1] < 0:
        b += 1
    return dict(node=ks[i], lo=ks[a], hi=ks[b], depth=sm[i])


def build(day, at=None):
    s, ts = snapshot(day, at)
    if s is None:
        return None
    try:
        ratio = json.load(open("live/index_ratio.json"))["SPY"]["ratio"]
    except (OSError, ValueError, KeyError):
        ratio = 10.0
    try:
        spy = json.load(open("live/state.json"))["tickers"]["SPY"]["spot"]
    except (OSError, ValueError, KeyError, TypeError):
        spy = None
    if at or not spy:                                         # offline / no live spot: the strike with the most rows' centre
        ks = s["strike"].to_list()
        spx = sorted(ks)[len(ks) // 2]
    else:
        spx = spy * ratio
    ex0 = pocket(s.filter(pl.col("expiry") > day), spx)
    allx = pocket(s, spx)
    t = dt.datetime.fromtimestamp(ts / 1000, NY)
    doc = dict(day=day, snapshot=t.strftime("%H:%M"), built=dt.datetime.now(NY).strftime("%H:%M:%S"), ratio=ratio,
               spx_ref=round(spx, 1), ex0=ex0, all_node=(allx or {}).get("node"))
    if ex0 and ex0.get("node"):
        doc["spy"] = {k: round(ex0[k] / ratio, 2) for k in ("node", "lo", "hi")}
    return doc


def main():
    if "--day" in sys.argv:
        d = sys.argv[sys.argv.index("--day") + 1]
        at = sys.argv[sys.argv.index("--at") + 1] if "--at" in sys.argv else None
        print(json.dumps(build(d, at), indent=1))
        return
    now = dt.datetime.now(NY)
    from market_calendar import is_trading_day
    if not is_trading_day(now.date()) or not (dt.time(9, 35) <= now.time() <= dt.time(16, 5)):
        return
    doc = build(now.date().isoformat())
    if doc:
        json.dump(doc, open(OUT + ".tmp", "w"))
        os.replace(OUT + ".tmp", OUT)
        print(f"gamma pocket {doc['snapshot']}: {doc.get('spy')}")


if __name__ == "__main__":
    main()
