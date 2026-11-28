"""
freeze_stage_clock.py -> stage_clock_frozen.json: the CLOCK-STAGE pill's tables (user, 2026-11-28: "Go with option 1" --
clock-based stages per ticker with a hot / normal / calm tag, replacing the per-day Shootout end, which marks no regime:
explore_stage2 + explore_shootout_redef confirmation FAIL). DESCRIPTIVE; DISCOVERY (odd) months only.

THE CURVE. Per ticker, per minute: pooled bounce-corrected 1-minute realized variance (r^2 + 2 r_t r_(t-1), as
explore_shootout_redef) / what the ATM 0DTE IV of the previous minute priced for that minute (iv^2 / 1440, daily units),
summed over sessions, smoothed over a centred 15 minutes = NORM(m): how fast the tape usually moves at that minute vs the
options' flat rate.
STAGES (rules fixed here, then read off the curve):
  SHOOTOUT   09:30 -> the first minute >= 09:40 where NORM <= 1 + half the opening excess (NORM over 09:31 - 09:45 - 1)
  SETTLING   -> the first later minute where NORM <= 1 (the user's "stage 2")
  MIDDAY     -> the first 15-minute window whose median ATM straddle theta is >= 6% of the straddle per 15 minutes
              (explore_stage2's Black-Scholes theta; ~2x the midday rate)
  CLIFF      -> 15:30;   LAST 30   15:30 -> 16:00
  Per 15-minute window the pill also shows the typical tape-vs-priced ratio, ATM theta %/15 min and the median 15-minute
  STALL cost (explore_stage2: ATM straddle mid change when the underlying moved <= 0.05%).
TODAY'S HEAT. HEAT(M) = today's corrected realized 09:31 .. M / sum over those minutes of iv(m-1)^2 / 1440 x NORM(m):
1.0 = a typical session to this point. Tag by the discovery terciles at the last checkpoint (every 15 minutes from
09:45): HOT above the upper tercile, CALM below the lower, else NORMAL. Printed: how well HEAT at 10:00 / 11:15 ranks
the rest of the day (Spearman) -- descriptive, not a test.

    python freeze_stage_clock.py        (series cache _stage2_cache/minute_series.parquet)
"""
from __future__ import annotations

import glob
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import polars as pl

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
LAKE = os.path.join(ROOT, "lake", "silver")
SERIES = os.path.join(ROOT, "_stage2_cache", "minute_series.parquet")
WINDOWS = os.path.join(ROOT, "_stage2_cache", "windows.parquet")
OUT = os.path.join(ROOT, "stage_clock_frozen.json")
TKS = ("SPY", "QQQ", "IWM")
M0, CLOSE = 570, 959                    # 09:30 bar .. 15:59 bar
CHECKS = list(range(585, 960, 15))      # 09:45 .. 15:45


def series_one(d):
    import explore_shootout_redef as ER
    ER.LAST = CLOSE
    return ER.one(d)


def spearman(a, b):
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    import explore_shootout_redef as ER
    if os.path.exists(SERIES):
        R = pl.read_parquet(SERIES)
    else:
        days = sorted(os.path.basename(os.path.dirname(p))[5:]
                      for p in glob.glob(os.path.join(LAKE, "option-contracts-1m", "date=*", "bars.parquet")))
        days = [d for d in days if int(d[5:7]) % 2 == 1]
        with ProcessPoolExecutor(6) as ex:
            rows = [r for rs in ex.map(series_one, days) for r in rs]
        os.makedirs(os.path.dirname(SERIES), exist_ok=True)
        R = pl.DataFrame(rows)
        R.write_parquet(SERIES)
    W = pl.read_parquet(WINDOWS).filter(pl.col("kind") == "clock")
    hm = lambda x: f"{int(x) // 60}:{int(x) % 60:02d}"          # noqa: E731
    out = dict(built="2026-11-28", source="freeze_stage_clock.py (odd months 2023-11 .. 2026-11)", checks=CHECKS, tickers={})
    for tk in TKS:
        X = R.filter(pl.col("tk") == tk)
        TM = np.array([ER.corrected_terms(np.array(c, dtype=float)) for c in X["c"].to_list()])      # sessions x minutes
        IV = np.array([ER.ffill(v) for v in X["iv"].to_list()])
        DEN = np.full_like(TM, np.nan)
        DEN[:, 1:] = IV[:, :-1] ** 2 / 1440                                   # minute i priced by the previous minute's IV
        ok = np.isfinite(TM) & np.isfinite(DEN)
        num = np.where(ok, TM, 0).sum(0)
        den = np.where(ok, DEN, 0).sum(0)
        n = len(num)
        norm = np.full(n, np.nan)
        for i in range(1, n):
            lo, hi = max(1, i - 7), min(n - 1, i + 7)
            norm[i] = num[lo:hi + 1].sum() / den[lo:hi + 1].sum()
        vr_open = num[1:16].sum() / den[1:16].sum()
        half = 1 + (vr_open - 1) / 2
        s1 = next(M0 + i for i in range(10, n) if norm[i] <= half)
        s2 = next(M0 + i for i in range(s1 - M0 + 1, n) if norm[i] <= 1)
        C = W.filter(pl.col("tk") == tk).with_columns(thp=-pl.col("th_atm") * 15 / (pl.col("str0") * 100) * 100,
                                                     stall=pl.when(pl.col("ret").abs() <= 0.0005)
                                                     .then((pl.col("str1") / pl.col("str0") - 1) * 100))
        wins = []
        for (ws,), g in sorted(C.group_by("ws"), key=lambda kv: kv[0][0]):
            i0, i1 = ws - M0 + 1, min(ws - M0 + 15, n - 1)
            wins.append(dict(ws=int(ws), vr=round(float(num[i0:i1 + 1].sum() / den[i0:i1 + 1].sum()), 2),
                             theta_pct=round(float(g["thp"].drop_nulls().median()), 1),
                             stall_pct=round(float(g["stall"].drop_nulls().median()), 1) if g["stall"].drop_nulls().len() >= 10 else None))
        cliff = next((w["ws"] for w in wins if w["ws"] > s2 and w["theta_pct"] >= 6), 840)
        # today's heat at each checkpoint, per session
        H = {}
        for c in CHECKS:
            i = c - M0
            nm = np.where(ok[:, 1:i + 1], TM[:, 1:i + 1], 0).sum(1)
            dn = np.where(ok[:, 1:i + 1], DEN[:, 1:i + 1] * norm[1:i + 1], 0).sum(1)
            H[c] = np.where(dn > 0, nm / dn, np.nan)
        terc = {str(c): [round(float(np.nanpercentile(H[c], 33.3)), 3), round(float(np.nanpercentile(H[c], 66.7)), 3)] for c in CHECKS}
        pers = {}
        for c in (600, 675):
            i = c - M0
            rn = np.where(ok[:, i + 1:], TM[:, i + 1:], 0).sum(1)
            rd = np.where(ok[:, i + 1:], DEN[:, i + 1:] * norm[i + 1:], 0).sum(1)
            rest = np.where(rd > 0, rn / rd, np.nan)
            g = np.isfinite(H[c]) & np.isfinite(rest)
            top, bot = H[c][g] > np.nanpercentile(H[c], 66.7), H[c][g] < np.nanpercentile(H[c], 33.3)
            pers[hm(c)] = dict(spearman=round(spearman(H[c][g], rest[g]), 3),
                               rest_hot=round(float(np.median(rest[g][top])), 2), rest_calm=round(float(np.median(rest[g][bot])), 2))
        out["tickers"][tk] = dict(n=int(TM.shape[0]), vr_open=round(float(vr_open), 2),
                                  bounds=dict(shootout=s1, settling=s2, midday=cliff, cliff=930),
                                  norm=[None if not np.isfinite(v) else round(float(v), 4) for v in norm],
                                  windows=wins, heat_terciles=terc, persistence=pers)
        print(f"{tk} ({TM.shape[0]} sessions): opening pace {vr_open:.2f}x | SHOOTOUT to {hm(s1)} | SETTLING to {hm(s2)} | "
              f"MIDDAY to {hm(cliff)} | CLIFF to 15:30 | LAST 30")
        for k, v in pers.items():
            print(f"   heat at {k} vs the rest of the day: Spearman {v['spearman']:+.2f}; rest-of-day pace, hot third "
                  f"{v['rest_hot']}x vs calm third {v['rest_calm']}x of typical")
        print("   terciles 10:00", terc["600"], " 11:15", terc["675"], " 13:00", terc["780"])
    json.dump(out, open(OUT, "w"), separators=(",", ":"))
    print(f"-> {OUT} ({os.path.getsize(OUT) // 1024} KB)")


if __name__ == "__main__":
    main()
