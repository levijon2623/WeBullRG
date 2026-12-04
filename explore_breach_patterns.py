"""
explore_breach_patterns.py -- EXPLORATORY (user, 2026-12-03): do strike-breach PATTERNS mean more than single breaches?
  A1 a STAIRCASE -- consecutive same-direction breaches of successive strikes with no pullback in between -- vs A2 the same
     with a pullback to the previous strike in between: more likely to run to the next strike, or to fail?
  B1 repeated breaches of the SAME strike (chop): after the 3rd / 4th cross, run away or keep chopping?
  B2 the same split by where VWAP sits (behind the breach = on the side price came from / ahead / at the strike)
  B3 every pattern on PLACEBO grids (half-dollars; a 27-cent offset) and on random walks with the day's real volatility:
     does the STRIKE matter, and does the PATTERN beat chance?
ODD calendar months only (2023-11 .. 2026-11); even months stay unread for any pre-registration. Descriptive.

PATH     per ticker-day, the underlying_price on option prints (lake trades-core) as 15-second bars, last price per bar,
         gaps carried; smoothed with a TRAILING median of the last three bars (no look-ahead). 09:30-16:00.
BREACH   (THRU's rule on this path) of level L upward: the smoothed path reaches L + $0.10 after having been at least 5 bp
         below L since its last upward breach of L (re-armed); downward mirrored. Counted 09:45-15:30.
OUTCOME  within 30 minutes of the breach: NEXT = the path reaches the next level in the breach direction (L +/- $1) first;
         BACK = it falls back to L -/+ $0.30 first; else NEITHER.
PATTERN  FIRST    no breach of the previous level (L - side) in the same direction within the prior 30 min
         RUN2     the previous level was breached the same way within 30 min and the path never came back within $0.10 of it
         RUN3+    two or more such steps in a row
         PB2      the previous level was breached the same way within 30 min BUT the path came back within $0.10 of it
         CROSS k  this is the k-th breach (either way) of the SAME level within 30 min (k = 1, 2, 3, 4+)
         VWAP     session VWAP (minute bars, historical/{T}) vs L (all three grids): BEHIND (on the side price came from, beyond $0.10),
                  AHEAD (on the breach side, beyond $0.10), AT (within $0.10)
GRIDS    STRIKE (whole dollars), HALF (x.50), OFF27 (x.27); NULL = 8 random walks per ticker-day: the raw 15-second steps
         with their signs flipped at random (the day's volatility clock, no direction), smoothed and scored the same way
         on the strike grid.
RESULT 2026-12-03 (odd months, 379 sessions, 22.5k strike breaches; NEXT% = next level first within 30 min):
  A  FIRST 28.2 / RUN2 41.6 / RUN3+ 46.3 / PB2 40.5 -- the SAME on the half-dollar (29.3 / 40.6 / 44.6 / 41.6) and 27-cent
     (29.2 / 41.0 / 44.7 / 43.1) grids and slightly BELOW a random walk (30.3 / 42.2 / 48.0 / 42.7): runs "continue" more
     than first breaches only because runs happen in fast tape (the random walk shows it too); no pullback effect;
     strikes are not special. B1 the k-th cross of one level: 31.3 / 32.9 / 37.2 / 40.4% NEXT, placebo grids the same,
     random walk 1-3 pts higher. B2 VWAP behind / at / ahead: identical on the placebo grids (a VWAP / volatility
     context, not a strike effect) -- ONE cell differs: the 3rd+ cross with VWAP AT the strike continues 29.1% vs 36.2 /
     35.0% at the placebo levels (n ~500 each; a lead only, many cells compared). Even months unread.
"""
from __future__ import annotations

import datetime as dt
import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
NY = ZoneInfo("America/New_York")
TICKERS = ("SPY", "QQQ", "IWM")
CACHE = os.path.join("_cue_cache", "breach_patterns.pkl")
BAR = 15
T0, T1, T_END = 34200 + 15 * 60, 34200 + 6 * 3600, 57600          # 09:45, 15:30, 16:00 in seconds
WIN = 30 * 60 // BAR                                              # 30 minutes in bars
N_NULL = 8
GRIDS = {"STRIKE": 0.0, "HALF": 0.5, "OFF27": 0.27}


def path(day):
    import polars as pl
    p = f"lake/silver/trades-core/date={day}/trades.parquet"
    if not os.path.exists(p):
        return {}
    x = (pl.scan_parquet(p).filter(pl.col("underlying_symbol").is_in(list(TICKERS)) & (pl.col("underlying_price") > 0))
         .select("underlying_symbol", "executed_at", pl.col("underlying_price").cast(pl.Float64)).collect())
    et = x["executed_at"].dt.convert_time_zone("America/New_York")
    x = x.with_columns(sec=et.dt.hour().cast(pl.Int64) * 3600 + et.dt.minute().cast(pl.Int64) * 60 + et.dt.second().cast(pl.Int64))
    x = x.filter((pl.col("sec") >= 34200) & (pl.col("sec") < T_END)).sort("executed_at").with_columns(b=pl.col("sec") // BAR)
    g = x.group_by("underlying_symbol", "b").agg(pl.col("underlying_price").last().alias("c")).sort("b")
    out = {}
    nb = (T_END - 34200) // BAR
    for tk in TICKERS:
        z = g.filter(pl.col("underlying_symbol") == tk)
        if z.height < nb * 0.8:
            continue
        c = np.full(nb, np.nan)
        c[(z["b"].to_numpy() - 34200 // BAR).astype(int)] = z["c"].to_numpy()
        for i in range(nb):                                      # carry gaps
            if not np.isfinite(c[i]):
                c[i] = c[i - 1] if i else np.nan
        if not np.isfinite(c[0]):
            first = np.flatnonzero(np.isfinite(c))
            if not len(first):
                continue
            c[:first[0]] = c[first[0]]
        out[tk] = c
    return out


def smooth(c):
    s = c.copy()
    s[2:] = np.median(np.stack([c[:-2], c[1:-1], c[2:]]), axis=0)
    return s


def detect(s, off, px):
    """breach events [(bar, L, side)] on the grid off + integers; only levels within $1.50 of price are checked each bar
    (a 15-second step never jumps a level), a level is initialised from the path's running min / max when first seen."""
    arm = 0.0005 * px
    ev, up, dn = [], {}, {}
    rmin, rmax = np.minimum.accumulate(s), np.maximum.accumulate(s)
    for i in range(1, len(s)):
        v = s[i]
        base = int(np.floor(v - off))
        for k in range(base - 1, base + 3):
            L = k + off
            if L not in up:
                up[L], dn[L] = bool(rmin[i - 1] <= L - arm), bool(rmax[i - 1] >= L + arm)
            if v <= L - arm:
                up[L] = True
            if v >= L + arm:
                dn[L] = True
            if up[L] and v >= L + 0.10:
                ev.append((i, L, 1)); up[L] = False
            if dn[L] and v <= L - 0.10:
                ev.append((i, L, -1)); dn[L] = False
    return ev


def outcome(s, i, L, side):
    nxt, back = L + side * 1.0, L - side * 0.30
    for j in range(i + 1, min(i + 1 + WIN, len(s))):
        if (s[j] - nxt) * side >= 0:
            return "NEXT"
        if (s[j] - back) * side <= 0:
            return "BACK"
    return "NEITHER"


def first_hit(s, i0, up_lvl, dn_lvl, n=WIN):
    """the first of: the path reaches up_lvl ("UP") or dn_lvl ("DN") within n bars after i0; (label, bar) or (None, None)."""
    for j in range(i0 + 1, min(i0 + 1 + n, len(s))):
        if s[j] >= up_lvl:
            return "UP", j
        if s[j] <= dn_lvl:
            return "DN", j
    return None, None


def follow(s, i, L, side):
    """what happens AFTER the first outcome (user 12-03: after the stall, after carrying through, after failing):
    NEXT    -> within 30 more min: RUN ON (next level after that, L + 2 side) vs FAIL BACK (back to L) vs neither
    BACK    -> within 30 more min: FULL REVERSAL (the previous level, L - side) vs RECLAIM (L + side x 0.10 again) vs neither
    NEITHER -> minutes 30-60: LATE NEXT vs LATE BACK vs STILL STUCK."""
    nxt, back = L + side * 1.0, L - side * 0.30
    lab, j = (first_hit(s, i, nxt, back) if side > 0 else first_hit(s, i, back, nxt))
    first = None if lab is None else ("NEXT" if (lab == "UP") == (side > 0) else "BACK")
    if first == "NEXT":
        a, b = L + 2 * side, L
        l2, _ = first_hit(s, j, max(a, b), min(a, b))
        return first, (None if l2 is None else ("RUN ON" if (l2 == "UP") == (side > 0) else "FAIL BACK"))
    if first == "BACK":
        a, b = L - side * 1.0, L + side * 0.10
        l2, _ = first_hit(s, j, max(a, b), min(a, b))
        return first, (None if l2 is None else ("FULL REVERSAL" if (l2 == "UP") == (side < 0) else "RECLAIM"))
    l2, _ = (first_hit(s, i + WIN, nxt, back) if side > 0 else first_hit(s, i + WIN, back, nxt)) if i + WIN < len(s) else (None, None)
    return "NEITHER", (None if l2 is None else ("LATE NEXT" if (l2 == "UP") == (side > 0) else "LATE BACK"))


def classify(s, ev, vwap):
    """pattern of each breach: FIRST / RUN2 / RUN3+ / PB2, its repeat count at the level, VWAP position, outcome."""
    by_key = {}
    for idx, (i, L, side) in enumerate(ev):
        by_key.setdefault((round(L, 2), side), []).append(i)

    def prev_same(i, L, side):
        """latest same-direction breach of the previous level (L - side) within 30 min before bar i."""
        js = [j for j in by_key.get((round(L - side, 2), side), []) if i - WIN <= j < i]
        return js[-1] if js else None

    def pulled(j, i, Lp, side):
        seg = s[j + 1:i] if i > j + 1 else s[j:j + 1]
        return bool(seg.min() <= Lp + 0.10) if side > 0 else bool(seg.max() >= Lp - 0.10)

    rows = []
    for idx, (i, L, side) in enumerate(ev):
        sec = 34200 + i * BAR
        if not (T0 <= sec <= T1):
            continue
        j = prev_same(i, L, side)
        if j is None:
            pat = "FIRST"
        elif pulled(j, i, L - side, side):
            pat = "PB2"
        else:
            j2 = prev_same(j, L - side, side)
            pat = "RUN3+" if (j2 is not None and not pulled(j2, j, L - 2 * side, side)) else "RUN2"
        k = 1 + sum(1 for (j3, L3, _sd) in ev[:idx] if i - j3 <= WIN and abs(L3 - L) < 1e-9)
        vw = vwap.get(sec // 60 * 60) if vwap else None
        if vw is None:
            vpos = None
        elif abs(vw - L) <= 0.10:
            vpos = "AT"
        else:
            vpos = "AHEAD" if (vw - L) * side > 0 else "BEHIND"
        f1, f2 = follow(s, i, L, side)
        near30 = bool(abs(s[min(i + WIN, len(s) - 1)] - L) <= 0.30)          # within 30c of the level 30 min later
        rows.append(dict(pat=pat, cross=min(k, 4), vpos=vpos, out=outcome(s, i, L, side), f1=f1, f2=f2 or "neither/stuck",
                         near30=near30, sec=sec, L=L, side=side))
    return rows


def one_day(day):
    import polars as pl
    P = path(day)
    rng = np.random.default_rng(int(day.strftime("%Y%m%d")))
    out = []
    for tk, c in P.items():
        h = (pl.scan_parquet(f"historical/{tk}.parquet").filter(pl.col("date").cast(pl.Utf8).str.slice(0, 10) == day.isoformat())
             .with_columns(sec=pl.col("minute_et").dt.hour().cast(pl.Int64) * 3600 + pl.col("minute_et").dt.minute().cast(pl.Int64) * 60)
             .filter((pl.col("sec") >= 34200) & (pl.col("sec") < T_END)).sort("sec").select("sec", "close", "volume").collect())
        vwap = {}
        if h.height:
            pv = np.cumsum(h["close"].to_numpy() * h["volume"].to_numpy()); vv = np.cumsum(h["volume"].to_numpy())
            # VWAP known at the START of a minute = through the previous minute
            for sec, a, b in zip(h["sec"].to_list(), np.r_[np.nan, pv[:-1]], np.r_[np.nan, vv[:-1]]):
                if b and b > 0:
                    vwap[sec] = a / b
        s = smooth(c)
        px = float(np.nanmedian(c))
        for grid, off in GRIDS.items():
            for r in classify(s, detect(s, off, px), vwap):
                out.append(dict(tk=tk, day=day, grid=grid, **r))
        steps = np.diff(c)
        for k in range(N_NULL):
            w = np.r_[c[0], c[0] + np.cumsum(steps * rng.choice([-1.0, 1.0], len(steps)))]
            sw = smooth(w)
            for r in classify(sw, detect(sw, 0.0, px), None):
                out.append(dict(tk=tk, day=day, grid="NULL", **r))
    return out


def build():
    days = sorted(dt.date.fromisoformat(p.split("date=")[1][:10]) for p in glob.glob("lake/silver/trades-core/date=*"))
    days = [d for d in days if d.month % 2 == 1 and d <= dt.date(2026, 11, 13)]          # ODD months only
    print(f"building: {len(days)} odd-month sessions {days[0]}..{days[-1]}", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for i, r in enumerate(ex.map(one_day, days, chunksize=2), 1):
            rows += r
            if i % 50 == 0:
                print(f"  {i}/{len(days)}", flush=True)
    df = pd.DataFrame(rows)
    os.makedirs("_cue_cache", exist_ok=True)
    df.to_pickle(CACHE)
    return df


def share(g):
    n = len(g)
    return n, (g.out == "NEXT").mean() * 100 if n else np.nan, (g.out == "BACK").mean() * 100 if n else np.nan


def follow_report(df):
    print("\n== FOLLOW-UP for the lead cell: 3rd+ cross of a level with VWAP AT it (vs the same at placebo levels, and all 3rd+)")
    cells = [("STRIKE, VWAP at", (df.grid == "STRIKE") & (df.vpos == "AT") & (df.cross >= 3)),
             ("HALF,   VWAP at", (df.grid == "HALF") & (df.vpos == "AT") & (df.cross >= 3)),
             ("OFF27,  VWAP at", (df.grid == "OFF27") & (df.vpos == "AT") & (df.cross >= 3)),
             ("STRIKE, all 3rd+", (df.grid == "STRIKE") & (df.cross >= 3))]
    for lab, k in cells:
        g = df[k]
        n = len(g)
        line = f"  {lab:17} n {n:5,d} | "
        for f1, subs in (("NEXT", ("RUN ON", "FAIL BACK")), ("BACK", ("FULL REVERSAL", "RECLAIM")), ("NEITHER", ("LATE NEXT", "LATE BACK"))):
            h = g[g.f1 == f1]
            line += f"{f1} {len(h) / n * 100:4.1f}% [" + " / ".join(f"{sname} {(h.f2 == sname).mean() * 100:3.0f}%" for sname in subs) \
                    + f" / neither {(h.f2 == 'neither/stuck').mean() * 100:3.0f}%]   "
        print(line)


def main():
    df = build() if ("--rebuild" in sys.argv or not os.path.exists(CACHE)) else pd.read_pickle(CACHE)
    print(f"{df.day.nunique()} sessions; breaches: " + ", ".join(f"{g} {(df.grid == g).sum():,}" for g in ("STRIKE", "HALF", "OFF27", "NULL")))
    print("cells: n | NEXT% (next level first) | BACK% (30c back through first); NULL = 8 random walks per day (strike grid)")
    print("\n== A: runs vs pullbacks")
    print(f"  {'pattern':7} " + "".join(f"{g:>26}" for g in ("STRIKE", "HALF", "OFF27", "NULL")))
    for pat in ("FIRST", "RUN2", "RUN3+", "PB2"):
        row = f"  {pat:7} "
        for g in ("STRIKE", "HALF", "OFF27", "NULL"):
            n, nx, bk = share(df[(df.grid == g) & (df.pat == pat)])
            row += f"{n:7,d} {nx:5.1f}% {bk:5.1f}%      "
        print(row)
    print("\n== B1: k-th breach of the SAME level within 30 min")
    for k in (1, 2, 3, 4):
        row = f"  cross {k}{'+' if k == 4 else ' '} "
        for g in ("STRIKE", "HALF", "OFF27", "NULL"):
            n, nx, bk = share(df[(df.grid == g) & (df.cross == k)])
            row += f"{n:7,d} {nx:5.1f}% {bk:5.1f}%      "
        print(row)
    print("\n== B2: by where VWAP sits vs the breached level (and by repeat count) -- strike grid vs the placebo grids")
    for vp in ("BEHIND", "AT", "AHEAD"):
        for kk, lab in ((lambda k: k == 1, "1st"), (lambda k: k >= 3, "3rd+")):
            row = f"  VWAP {vp:6} {lab:4} "
            for gname in ("STRIKE", "HALF", "OFF27"):
                n, nx, bk = share(df[(df.grid == gname) & (df.vpos == vp) & df.cross.map(kk)])
                row += f"{gname} n {n:6,d} NEXT {nx:5.1f}% BACK {bk:5.1f}%   "
            print(row)
    if "f1" in df:
        follow_report(df)
    print("\n== by ticker, strike grid vs null: FIRST and RUN3+ NEXT%")
    for tk in TICKERS:
        print(f"  {tk}: " + "  ".join(f"{pat} {share(df[(df.grid == 'STRIKE') & (df.tk == tk) & (df.pat == pat)])[1]:.1f}% "
                                      f"(null {share(df[(df.grid == 'NULL') & (df.tk == tk) & (df.pat == pat)])[1]:.1f}%)"
                                      for pat in ("FIRST", "RUN3+")))


if __name__ == "__main__":
    main()
