"""
explore_vwap_gamma.py -- EXPLORATORY (user, 2026-12-03): "is the VWAP interaction any different in negative GEX vs positive?"
ODD calendar months only (the even months are spent for strike-breach questions by check_vwap_pin). Descriptive: anything
that shows here can only be checked FORWARD.

REGIME  two ways, per ticker:
  DAILY     sign of the PRIOR session's net GEX (historical/GEX{T}, refreshed 2026-12-03)     -- 2023-11 .. 2026-11
  INTRADAY  sign of UW dealer gamma (lake spot-exposures-1m gamma_per_one_percent_move_oi) at the event's minute
                                                                                                 -- 2024-08-20 .. 2026-11-13
(1) BREACH x VWAP  the breach-pattern events of explore_breach_patterns (strike grid + the two placebo grids; THRU's rule on
    the 15-second tape path), by VWAP BEHIND / AT / AHEAD of the level, split by regime; NEXT% = next level first in 30 min.
(2) VWAP TOUCH  per ticker-day on the same smoothed path: price comes back to VWAP (within 2 bp) after having been at least
    15 bp away on one side since its last touch (VWAP = minute bars through the previous minute); 09:45-15:30.
      BOUNCE = it gets back 15 bp away on the side it came from first, BREAK = 15 bp through to the other side first,
      within 30 min (else NEITHER). PLACEBO: the same rule against a FAKE VWAP shifted +0.25% and -0.25% (moves with VWAP,
      is not VWAP). Positive gamma = dealers lean against moves -> the hypothesis is more BOUNCE there.
RESULT 2026-12-03 (odd months, 379 sessions; prior-day GEX negative on 71% of ticker-days):
  (1) breaches continue far more in NEGATIVE gamma (NEXT ~36-39% vs ~26-31% positive) -- equally at strikes and placebo
      levels, by VWAP position alike: a volatility-regime effect, not a level effect.
  (2) VWAP touches: the REAL VWAP BOUNCES LESS than a fake VWAP +-0.25% in both regimes -- prior-day GEX+ -9.6 pts
      [-13.7,-5.6], GEX- -4.8 [-7.3,-2.4]; intraday gamma + -9.1 [-14.6,-3.6], - -4.8 [-7.9,-2.1] -- all three tickers.
      What replaces the bounce differs by measure: prior-day GEX+ -> more STALLS (+8.2 [+3.8,+12.4]; GEX+ minus GEX-
      +7.3 [+2.7,+11.8]); intraday gamma+ -> more BREAKS through (+6.9 [+2.3,+11.4]). "VWAP holds in positive gamma" is NOT
      what shows: VWAP is not a bounce level; price lingers at or passes through it. Caveat: a fake level 0.25% from VWAP
      is itself under VWAP's pull, so the comparison is not perfectly clean (a farther fake would be cleaner).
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
import explore_breach_patterns as E      # noqa: E402

CACHE = os.path.join("_cue_cache", "vwap_gamma.pkl")
TOUCH, AWAY = 0.0002, 0.0015
SHIFTS = {"VWAP": 0.0, "FAKE+": 0.0025, "FAKE-": -0.0025}


def one_day(day):
    import polars as pl
    P = E.path(day)
    out = []
    for tk, c in P.items():
        h = (pl.scan_parquet(f"historical/{tk}.parquet").filter(pl.col("date").cast(pl.Utf8).str.slice(0, 10) == day.isoformat())
             .with_columns(sec=pl.col("minute_et").dt.hour().cast(pl.Int64) * 3600 + pl.col("minute_et").dt.minute().cast(pl.Int64) * 60)
             .filter((pl.col("sec") >= 34200) & (pl.col("sec") < E.T_END)).sort("sec").select("sec", "close", "volume").collect())
        if not h.height:
            continue
        pv = np.cumsum(h["close"].to_numpy() * h["volume"].to_numpy()); vv = np.cumsum(h["volume"].to_numpy())
        vwap = {}
        for sec, a, b in zip(h["sec"].to_list(), np.r_[np.nan, pv[:-1]], np.r_[np.nan, vv[:-1]]):
            if b and b > 0:
                vwap[sec] = a / b
        gam = {}
        sp = f"lake/silver/spot-exposures-1m/date={day}/{tk}.parquet"
        if os.path.exists(sp):
            g = (pl.read_parquet(sp).with_columns(sec=pl.col("minute_et").dt.hour().cast(pl.Int64) * 3600
                                                  + pl.col("minute_et").dt.minute().cast(pl.Int64) * 60)
                 .select("sec", "gamma_per_one_percent_move_oi"))
            gam = dict(zip(g["sec"].to_list(), g["gamma_per_one_percent_move_oi"].to_list()))
        s = E.smooth(c)
        px = float(np.nanmedian(c))
        # (1) breaches with VWAP position, all three grids
        for grid, off in E.GRIDS.items():
            for r in E.classify(s, E.detect(s, off, px), vwap):
                m = r["sec"] // 60 * 60
                out.append(dict(kind="breach", tk=tk, day=day, grid=grid, vpos=r["vpos"], cross=r["cross"], out=r["out"],
                                igam=gam.get(m)))
        # (2) VWAP touches vs fake VWAPs
        vw_bar = np.array([vwap.get((34200 + i * E.BAR) // 60 * 60, np.nan) for i in range(len(s))])
        for lab, shift in SHIFTS.items():
            ref = vw_bar * (1 + shift)
            side, last_touch = 0, -10 ** 9
            for i in range(len(s)):
                if not np.isfinite(ref[i]):
                    continue
                dv = (s[i] - ref[i]) / ref[i]
                if dv >= AWAY:                         # armed: 15 bp away on one side since the last touch
                    side = 1
                elif dv <= -AWAY:
                    side = -1
                sec = 34200 + i * E.BAR
                if side and abs(dv) <= TOUCH and E.T0 <= sec <= E.T1:
                    res = "NEITHER"
                    for j in range(i + 1, min(i + 1 + E.WIN, len(s))):
                        if not np.isfinite(ref[j]):
                            continue
                        dj = (s[j] - ref[j]) / ref[j]
                        if dj * side >= AWAY:
                            res = "BOUNCE"; break
                        if dj * side <= -AWAY:
                            res = "BREAK"; break
                    out.append(dict(kind="touch", tk=tk, day=day, grid=lab, side=side, out=res, igam=gam.get(sec // 60 * 60)))
                    side, last_touch = 0, i
    return out


def build():
    days = sorted(dt.date.fromisoformat(p.split("date=")[1][:10]) for p in glob.glob("lake/silver/trades-core/date=*"))
    days = [d for d in days if d.month % 2 == 1 and d <= dt.date(2026, 11, 13)]
    print(f"building: {len(days)} odd-month sessions", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for r in ex.map(one_day, days, chunksize=2):
            rows += r
    df = pd.DataFrame(rows)
    df.to_pickle(CACHE)
    return df


def main():
    import polars as pl
    df = build() if ("--rebuild" in sys.argv or not os.path.exists(CACHE)) else pd.read_pickle(CACHE)
    gex = {}
    for tk in ("SPY", "QQQ", "IWM"):
        g = pl.read_parquet(f"historical/GEX{tk}.parquet").select("date", "net_gex").drop_nulls().sort("date")
        ds = [dt.date.fromisoformat(str(x)[:10]) for x in g["date"].to_list()]
        vs = g["net_gex"].to_list()
        gex[tk] = (ds, vs)

    def prior_sign(tk, d):
        ds, vs = gex[tk]
        i = int(np.searchsorted(ds, d)) - 1
        return (1 if vs[i] > 0 else -1) if i >= 0 else None
    df["dgam"] = [prior_sign(tk, d) for tk, d in zip(df.tk, df.day)]
    df["igs"] = np.where(df.igam.isna(), np.nan, np.sign(df.igam.astype(float)))
    print(f"{df.day.nunique()} odd-month sessions; prior-day GEX negative on {(df.drop_duplicates(['tk', 'day']).dgam == -1).mean() * 100:.0f}% of ticker-days")

    def pct(g, lab):
        return (g.out == lab).mean() * 100 if len(g) else np.nan

    for regime, col in (("PRIOR-DAY GEX sign", "dgam"), ("INTRADAY dealer gamma sign (2024-08+)", "igs")):
        print(f"\n######## regime = {regime}")
        b = df[df.kind == "breach"]
        print("(1) breaches: NEXT% (next level first) by VWAP position -- strike grid | placebo grids pooled")
        for vp in ("BEHIND", "AT", "AHEAD"):
            row = f"  VWAP {vp:6} "
            for sg, lab in ((1, "GEX+"), (-1, "GEX-")):
                st = b[(b.grid == "STRIKE") & (b.vpos == vp) & (b[col] == sg)]
                pl_ = b[(b.grid != "STRIKE") & (b.vpos == vp) & (b[col] == sg)]
                row += f"{lab}: strike {pct(st, 'NEXT'):4.1f}% (n {len(st):5,d}) placebo {pct(pl_, 'NEXT'):4.1f}%   "
            print(row)
        t = df[df.kind == "touch"]
        print("(2) VWAP touches: BOUNCE% / BREAK% -- real VWAP vs the fake VWAPs (+-0.25%)")
        for sg, lab in ((1, "GEX+"), (-1, "GEX-")):
            r = t[(t.grid == "VWAP") & (t[col] == sg)]
            f = t[(t.grid != "VWAP") & (t[col] == sg)]
            print(f"  {lab}: VWAP n {len(r):5,d} bounce {pct(r, 'BOUNCE'):4.1f}% break {pct(r, 'BREAK'):4.1f}% | "
                  f"fake n {len(f):5,d} bounce {pct(f, 'BOUNCE'):4.1f}% break {pct(f, 'BREAK'):4.1f}%  "
                  f"-> VWAP minus fake bounce {pct(r, 'BOUNCE') - pct(f, 'BOUNCE'):+.1f} pts")
        for tk in ("SPY", "QQQ", "IWM"):
            line = f"     {tk}: "
            for sg, lab in ((1, "GEX+"), (-1, "GEX-")):
                r = t[(t.grid == "VWAP") & (t[col] == sg) & (t.tk == tk)]
                f = t[(t.grid != "VWAP") & (t[col] == sg) & (t.tk == tk)]
                line += f"{lab} VWAP bounce {pct(r, 'BOUNCE'):4.1f}% vs fake {pct(f, 'BOUNCE'):4.1f}% (n {len(r)})   "
            print(line)


if __name__ == "__main__":
    main()
