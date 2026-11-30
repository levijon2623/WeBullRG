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
WEEK FILE (user, 2026-11-29: the pocket on the weekly GEX page + a morning record) -> live/gamma_pocket/week-MONDAY.json:
  days[D].first / .last = that day's first and latest pocket (weekly_gex.html draws them on the SPY columns).
  days[D].record = ONCE a day, at the first build after 09:36 once that morning's 09:31 weekly SPY map exists: for every
  remaining expiry E of the week, the map's peak zone (the "+ index" blend when it has E, else ETF only; zone per
  check_peak_zone: [min(P, A), max(P, A)] if the alt A is within $3, else [P - 1, P + 1]), the map's net gamma over the
  zone, and periscope's SPX dealer gamma for E (and all expiries) over the zone mapped by the ratio (+-2.5 points so the
  nearest 5-point strikes count), plus E's raw periscope strikes within +-3% of spot. RECORDED FOR A LATER, SEPARATELY
  PRE-REGISTERED TEST (does periscope's sign sort peak-zone outcomes better than the map's calls+/puts- sign?) at
  ~60 sessions; it changes nothing in the locked peak-zone forward test or the weekly map.

    python gamma_pocket.py                                   (live)
    python gamma_pocket.py --day 2026-11-27 --at 12:00       (offline check on a past session; prints, writes nothing)
    python gamma_pocket.py --day 2026-11-27 --at 09:45 --record   (also print the morning record; writes nothing)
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
WEEK_DIR = os.path.join(ROOT, "live", "gamma_pocket")
WEEKLY_GEX = os.path.join(ROOT, "live", "weekly_gex", "latest.json")
REC_AT = dt.time(9, 36)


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
    return doc, s


def _monday(day):
    d = dt.date.fromisoformat(day)
    return (d - dt.timedelta(days=d.weekday())).isoformat()


def morning_record(day, s, doc):
    """periscope at the 09:31 weekly SPY map's peak zone, per remaining expiry (see WEEK FILE). None until the map exists."""
    try:
        wk = json.load(open(WEEKLY_GEX))
    except (OSError, ValueError):
        return None
    S = ((wk.get("tickers") or {}).get("SPY") or {}).get("snapshots", {}).get(day)
    if wk.get("week") != _monday(day) or not S or not S.get("exp"):
        return None
    b = S.get("blend") or {}
    bx = b.get("exp") or {}
    R = b.get("ratio") or doc["ratio"]
    spx0 = S["spot"] * R
    g_all = s.group_by("strike").agg(pl.col("gamma").sum().alias("g"))
    rec = dict(peri_snapshot=doc["snapshot"], map_taken=S.get("taken_et"), map_spot=S["spot"], ratio=R, exp={})
    for E in sorted(S["exp"]):
        m = bx.get(E) or S["exp"][E]
        P, A = m.get("peak"), m.get("peak_alt")
        if P is None:
            continue
        lo, hi = (min(P, A), max(P, A)) if A is not None and abs(A - P) <= 3 else (P - 1, P + 1)
        map_net = sum(h[1] for h in m.get("heat") or [] if lo <= h[0] <= hi)
        zlo, zhi = lo * R - 2.5, hi * R + 2.5
        gE = s.filter(pl.col("expiry") == E).group_by("strike").agg(pl.col("gamma").sum().alias("g")).sort("strike")
        inz = lambda t: float(t.filter((pl.col("strike") >= zlo) & (pl.col("strike") <= zhi))["g"].sum())   # noqa: E731
        raw = gE.filter((pl.col("strike") - spx0).abs() <= 0.03 * spx0)
        rec["exp"][E] = dict(blended=E in bx, peak=P, peak_alt=A, zone=[lo, hi], map_net=round(map_net),
                             zone_spx=[round(zlo, 1), round(zhi, 1)], peri_zone=round(inz(gE), 2),
                             peri_all_zone=round(inz(g_all), 2), peri_n=gE.height,
                             strikes=[[float(k), round(float(v), 2)] for k, v in raw.iter_rows()])
    return rec


def week_update(day, doc, s, now):
    os.makedirs(WEEK_DIR, exist_ok=True)
    path = os.path.join(WEEK_DIR, f"week-{_monday(day)}.json")
    try:
        w = json.load(open(path))
    except (OSError, ValueError):
        w = dict(week=_monday(day), days={})
    e = w["days"].setdefault(day, {})
    keep = {k: doc.get(k) for k in ("snapshot", "built", "ratio", "spx_ref", "ex0", "all_node", "spy")}
    e.setdefault("first", keep)
    e["last"] = keep
    if "record" not in e and now.time() >= REC_AT:
        rec = morning_record(day, s, doc)
        if rec:
            e["record"] = rec
            print(f"morning record {day}: {len(rec['exp'])} expiries (map {rec['map_taken']}, periscope {rec['peri_snapshot']})")
    w["updated"] = now.strftime("%Y-%m-%d %H:%M:%S")
    json.dump(w, open(path + ".tmp", "w"))
    os.replace(path + ".tmp", path)


def main():
    if "--day" in sys.argv:
        d = sys.argv[sys.argv.index("--day") + 1]
        at = sys.argv[sys.argv.index("--at") + 1] if "--at" in sys.argv else None
        r = build(d, at)
        print(json.dumps(r and r[0], indent=1))
        if r and "--record" in sys.argv:
            rec = morning_record(d, r[1], r[0])
            for E, x in ((rec or {}).get("exp") or {}).items():
                x = dict(x, strikes=f"{len(x['strikes'])} strikes")
                print(E, json.dumps(x))
            if not rec:
                print("no record: no weekly SPY map for", d, "in", WEEKLY_GEX)
        return
    now = dt.datetime.now(NY)
    from market_calendar import is_trading_day
    if not is_trading_day(now.date()) or not (dt.time(9, 35) <= now.time() <= dt.time(16, 5)):
        return
    r = build(now.date().isoformat())
    if r:
        doc, s = r
        json.dump(doc, open(OUT + ".tmp", "w"))
        os.replace(OUT + ".tmp", OUT)
        print(f"gamma pocket {doc['snapshot']}: {doc.get('spy')}")
        week_update(doc["day"], doc, s, now)


if __name__ == "__main__":
    main()
