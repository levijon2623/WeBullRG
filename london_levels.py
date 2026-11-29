"""
london_levels.py -- LONDON SESSION LEVELS for the flow viewer (user, 2026-11-28: "adding the London Extremes wouldn't hurt
as context", like the implied-move bands). DISPLAY ONLY, no odds: check_london_extreme PASSED + replicated (London's
02:00-04:59 extreme holds as the session's extreme ~1 day in 6-7 vs ~1 in 9 by chance), but the hold-odds-by-distance
table FAILED calibration out of sample (calibrate_london_odds, 11-28) -- so the viewer shows the levels, not odds.

HOW. Run at ~09:26 and ~09:32 ET on trading days (cleanbot-london.timer). Pulls Webull's 1-minute FUTURES FOOTPRINT for the
ES / NQ / RTY front month (the same REST call collect_footprint.py makes after the close; the footprint equals the CME
tape, compare_es_spy_flow 11-28) -- 1,200 minutes reach back past 18:00. A footprint bar has volume at every traded price
but no OHLC: a minute's high / low = its highest / lowest traded price, its level = the volume-weighted price.
  per product: LONDON high / low 02:00-04:59 ET (+ the minute), ASIA 18:00-01:59, NY PRE 05:00-now, OVERNIGHT high / low,
  and whether London's level is still the overnight extreme.
  ETF mapping (SPY <- ES, QQQ <- NQ, IWM <- RTY): ratio = the ETF's 1-minute close / the future's volume-weighted price in
  the same minute (the latest minute both have; UW /stock/T/ohlc/1m, pre-market rows included) -> levels x ratio.
  -> live/london_levels.json {day, built, products: {ES: {...}}, etf: {SPY: {fut, ratio, at, london_high, london_low,
     onh, onl, london_is_onh, london_is_onl}}}
REST only, read-only token (never a streaming connection; never init_token).

    python london_levels.py                       (live: writes live/london_levels.json)
    python london_levels.py --file FUT.json --spy-day 2026-11-25    (offline check from a collected FUT-M1 file)
"""
from __future__ import annotations

import datetime as dt
import json
import os
import sys
from zoneinfo import ZoneInfo

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
NY = ZoneInfo("America/New_York")
OUT = os.path.join(ROOT, "live", "london_levels.json")
MAP = {"SPY": "ES", "QQQ": "NQ", "IWM": "RTY"}


def et(t):
    return dt.datetime.fromisoformat(str(t).replace("+0000", "+00:00").replace("Z", "+00:00")).astimezone(NY)


def minute_stats(bar):
    """(high, low, vwap) of one footprint bar from its per-price buy / sell detail."""
    vol = {}
    for k in ("buy_detail", "sell_detail"):
        for p, v in (bar.get(k) or {}).items():
            try:
                vol[float(p)] = vol.get(float(p), 0.0) + float(v)
            except (TypeError, ValueError):
                pass
    if not vol:
        return None
    tot = sum(vol.values())
    return max(vol), min(vol), (sum(p * v for p, v in vol.items()) / tot if tot else None)


def levels(bars, day):
    """bars: [(ET datetime, bar)] for one contract -> London / Asia / NY pre / overnight levels for session `day`."""
    start = dt.datetime.combine(day - dt.timedelta(days=1), dt.time(18, 0), NY)
    win = {"asia": (start, dt.datetime.combine(day, dt.time(2, 0), NY)),
           "london": (dt.datetime.combine(day, dt.time(2, 0), NY), dt.datetime.combine(day, dt.time(5, 0), NY)),
           "nypre": (dt.datetime.combine(day, dt.time(5, 0), NY), dt.datetime.combine(day, dt.time(9, 30), NY))}
    out, vw = {}, {}
    for name, (a, b) in win.items():
        hi = lo = hi_t = lo_t = None
        for t, bar in bars:
            if not (a <= t < b):
                continue
            st = minute_stats(bar)
            if not st:
                continue
            vw[t] = st[2]
            if hi is None or st[0] > hi:
                hi, hi_t = st[0], t
            if lo is None or st[1] < lo:
                lo, lo_t = st[1], t
        out[name] = dict(high=hi, low=lo, high_t=hi_t.strftime("%H:%M") if hi_t else None, low_t=lo_t.strftime("%H:%M") if lo_t else None)
    highs = [v["high"] for v in out.values() if v["high"] is not None]
    lows = [v["low"] for v in out.values() if v["low"] is not None]
    L = out["london"]
    out["onh"], out["onl"] = (max(highs) if highs else None), (min(lows) if lows else None)
    out["london_is_onh"] = L["high"] is not None and L["high"] >= out["onh"]
    out["london_is_onl"] = L["low"] is not None and L["low"] <= out["onl"]
    return out, vw


def etf_closes(tk, day):
    import positioning_map as P
    rows = P.UW().get(f"/stock/{tk}/ohlc/1m", date=day.isoformat(), limit=2000).get("data") or []
    out = {}
    for r in rows:
        try:
            out[et(r["start_time"]).replace(second=0, microsecond=0)] = float(r["close"])
        except (KeyError, TypeError, ValueError):
            pass
    return out


def build(by_sym, day, etf_px):
    doc = {"day": day.isoformat(), "built": dt.datetime.now(NY).strftime("%H:%M:%S"), "products": {}, "etf": {}}
    for sym, bars in by_sym.items():
        root = sym.rstrip("0123456789")[:-1] if sym[-1].isdigit() else sym
        lv, vw = levels(sorted(bars), day)
        doc["products"][root] = dict(sym=sym, **{k: v for k, v in lv.items()})
        tk = next((t for t, f in MAP.items() if f == root), None)
        px = etf_px.get(tk) if tk else None
        if not px:
            continue
        common = sorted(set(px) & set(vw))
        if not common or lv["london"]["high"] is None:
            continue
        m = common[-1]
        ratio = px[m] / vw[m]
        doc["etf"][tk] = dict(fut=root, sym=sym, ratio=round(ratio, 8), at=m.strftime("%H:%M"),
                              london_high=round(lv["london"]["high"] * ratio, 2), london_low=round(lv["london"]["low"] * ratio, 2),
                              london_high_t=lv["london"]["high_t"], london_low_t=lv["london"]["low_t"],
                              onh=round(lv["onh"] * ratio, 2), onl=round(lv["onl"] * ratio, 2),
                              london_is_onh=lv["london_is_onh"], london_is_onl=lv["london_is_onl"])
    return doc


def main():
    if "--file" in sys.argv:                                       # offline check from a collected FUT-M1 file
        f = json.load(open(sys.argv[sys.argv.index("--file") + 1]))
        day = dt.date.fromisoformat(sys.argv[sys.argv.index("--spy-day") + 1])
        by_sym = {s: [(et(k), b) for k, b in bars.items()] for s, bars in f.items()}
        from dotenv import load_dotenv
        load_dotenv(os.path.join(ROOT, ".env"))
        doc = build(by_sym, day, {t: etf_closes(t, day) for t in MAP})
        print(json.dumps(doc, indent=1, default=str)[:3000])
        return
    from market_calendar import is_trading_day
    day = dt.datetime.now(NY).date()
    if not is_trading_day(day):
        print(f"{day}: not a trading day")
        return
    from dotenv import load_dotenv
    load_dotenv(os.path.join(ROOT, ".env"))
    import collect_footprint as CF
    body = CF.pull_futures("M1", day)
    by_sym = {}
    for x in body or []:
        for b in x.get("result") or []:
            by_sym.setdefault(x.get("symbol"), []).append((et(b["time"]), b))
    doc = build(by_sym, day, {t: etf_closes(t, day) for t in MAP})
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(doc, open(OUT + ".tmp", "w"), default=str)
    os.replace(OUT + ".tmp", OUT)
    print(f"london levels {day}: " + ", ".join(f"{t} H {v['london_high']} L {v['london_low']}" for t, v in doc["etf"].items()))


if __name__ == "__main__":
    main()
