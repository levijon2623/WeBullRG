"""
explore_bbands_gexnow.py -- the SAME-DAY GEX regime at the moment of a Bollinger stretch (user, 2026-12-09: "was the
day's current GEX regime an input?" -- it was not; only the prior day's sign). EXPLORATORY, odd months only.

DATA   lake/silver/spot-exposures-1m SPY (UW, per minute, 2024-08-20..2026-11-13): gamma per 1% move, OI-based (_oi),
       volume-based (_vol), directional (_dir). ES rows use SPY's value at the same minute. Rows = explore_bbands_screen's
       cached odd-month rows (_ema_stack_cache/bb_screen_odd.pkl) on those days.
NEW INPUTS (known at that minute)
  GEXC_SIGN   sign of the OI-based gamma now          (+ = dealers long gamma -> expect snap-back)
  GEXC_Z      OI-based gamma now / median |gamma| over the prior 20 sessions (signed size)
  GEXC_FLIP   1 if the OI-based sign now differs from the first minute of the session
  GEXV_SIGN   sign of the volume-based gamma now;  GEXD_SIGN  sign of the directional gamma now
  Screen B adds AZ x GEXC_SIGN and AZ x GEXC_Z.
RUNS   Screen A (first close beyond 2 sigma) and Screen B (|z| >= 1.5 + interactions), tier-1 price inputs + prior-day
       GEX + the new five, ES / SPY 1-min; then HEAD TO HEAD on the same rows: HOLD (bp) by |z| bucket x prior-day sign
       vs x current sign, and the split GEX- minus GEX+ at |z| >= 2 with a day-bootstrap interval for each.

RESULT (2026-12-09, odd months 2024-08..2026-11, ~59k rows, ES / SPY 1-min): the CURRENT regime does NOT beat yesterday's.
  Current OI sign agrees with the prior-day sign on 71% of rows; flipped since the open on 29%.
  GEX- minus GEX+ HOLD at |z| >= 2 (bp, same rows):   ES                      SPY
    prior-day sign                                    +0.67 [+0.07, +1.30]    +0.69 [+0.11, +1.29]
    current OI sign                                   +0.32 [-0.25, +0.85]    +0.29 [-0.25, +0.84]
    current volume sign / directional sign            +0.12 / +0.04           +0.06 / +0.08
  When the two disagree the outcome follows YESTERDAY: prior + / now - -0.59 / -0.72 bp (snaps back) vs prior - / now +
  -0.06 / -0.12. Flipped-since-open stretches snap back LESS (-0.02 / -0.13 vs -0.33 / -0.49). Screens: nothing passes
  BH, Lasso FAILS (AZ x current sign IC -0.015, 4 of 6 slices). Prior-day GEX stays the regime candidate.

    python -X utf8 explore_bbands_gexnow.py
"""
from __future__ import annotations

import glob
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import explore_bbands_screen as B                                  # noqa: E402

NEW = ["GEXC_SIGN", "GEXC_Z", "GEXC_FLIP", "GEXV_SIGN", "GEXD_SIGN"]
rng = np.random.default_rng(20261215)


def exposures():
    import polars as pl
    out = {}
    files = sorted(glob.glob("lake/silver/spot-exposures-1m/date=*/SPY.parquet"))
    daily_med = []
    for f in files:
        day = pd.Timestamp(os.path.basename(os.path.dirname(f))[5:]).date()
        x = pl.read_parquet(f, columns=["minute_et", "gamma_per_one_percent_move_oi", "gamma_per_one_percent_move_vol",
                                        "gamma_per_one_percent_move_dir"]).to_pandas()
        et = pd.to_datetime(x.minute_et)
        x["mod"] = et.dt.hour * 60 + et.dt.minute
        x = x[(x["mod"] >= 570) & (x["mod"] < 960)].sort_values("mod")
        if x.empty:
            continue
        oi = x.gamma_per_one_percent_move_oi.to_numpy(float)
        med = np.median([m for _d, m in daily_med[-20:]]) if len(daily_med) >= 10 else np.nan
        first = np.sign(oi[np.isfinite(oi)][0]) if np.isfinite(oi).any() else np.nan
        out[day] = dict(mod=x["mod"].to_numpy(), oi=oi, vol=x.gamma_per_one_percent_move_vol.to_numpy(float),
                        dir=x.gamma_per_one_percent_move_dir.to_numpy(float), med=med, first=first)
        daily_med.append((day, float(np.nanmedian(np.abs(oi)))))
    return out


def attach(D, EX):
    vals = {k: np.full(len(D), np.nan) for k in NEW}
    for day, idx in D.groupby("day").indices.items():
        e = EX.get(day)
        if e is None:
            continue
        mods = D["mod"].to_numpy()[idx]
        j = np.searchsorted(e["mod"], mods, side="right") - 1
        ok = j >= 0
        jj = np.clip(j, 0, len(e["mod"]) - 1)
        oi, vo, di = e["oi"][jj], e["vol"][jj], e["dir"][jj]
        vals["GEXC_SIGN"][idx] = np.where(ok, np.sign(oi), np.nan)
        vals["GEXC_Z"][idx] = np.where(ok, oi / e["med"], np.nan) if np.isfinite(e["med"]) else np.nan
        vals["GEXC_FLIP"][idx] = np.where(ok, (np.sign(oi) != e["first"]).astype(float), np.nan)
        vals["GEXV_SIGN"][idx] = np.where(ok, np.sign(vo), np.nan)
        vals["GEXD_SIGN"][idx] = np.where(ok, np.sign(di), np.nan)
    for k, v in vals.items():
        D[k] = v
    return D


def split_stat(T, col):
    """HOLD at |z| >= 2: mean on GEX- rows minus GEX+ rows (bp), day bootstrap."""
    X = T[(T.AZ >= 2) & T[col].isin([1.0, -1.0])]
    g = X.groupby(["day", col]).hold.agg(["sum", "size"]).unstack(col).fillna(0)
    a = g.to_numpy(float)
    cols = list(g.columns)
    sn, cn = cols.index(("sum", -1.0)), cols.index(("size", -1.0))
    sp, cp = cols.index(("sum", 1.0)), cols.index(("size", 1.0))
    f = lambda s: s[..., sn] / s[..., cn] - s[..., sp] / s[..., cp]    # noqa: E731
    est = f(a.sum(0))
    idx = rng.integers(0, len(a), (1000, len(a)))
    bs = f(a[idx].sum(1))
    return est, np.percentile(bs, 2.5), np.percentile(bs, 97.5), int(a[:, cn].sum()), int(a[:, cp].sum())


def table(T, col):
    t = T[T[col].isin([1.0, -1.0])].assign(azb=pd.cut(T.AZ, [1.5, 2, 2.5, 3, 99], right=False,
                                                       labels=["1.5-2", "2-2.5", "2.5-3", "3+"]))
    g = t.groupby([col, "azb"], observed=True).hold.agg(["mean", "size"])
    return " | ".join(f"{'GEX+' if a > 0 else 'GEX-'} {b}: {r['mean']:+.2f} (n{int(r['size'])})" for (a, b), r in g.iterrows())


def main():
    D = pd.read_pickle(os.path.join(B.CACHE, "bb_screen_odd.pkl"))
    EX = exposures()
    lo, hi = min(EX), max(EX)
    D = D[(D.day >= lo) & (D.day <= hi) & (D.tf == 1)].reset_index(drop=True)
    D = attach(D, EX)
    print(f"rows on intraday-GEX days ({lo}..{hi}, odd months): {len(D)}; coverage "
          + ", ".join(f"{k} {100 * D[k].notna().mean():.0f}%" for k in NEW))
    print("current OI-based sign vs prior-day sign agree on "
          f"{100 * (np.sign(D.GEXC_SIGN) == D.GEX).mean():.0f}% of rows; GEX+ share now {100 * (D.GEXC_SIGN > 0).mean():.0f}% "
          f"vs prior-day {100 * (D.GEX > 0).mean():.0f}%; flipped since the open {100 * D.GEXC_FLIP.mean():.0f}%")
    B.INTER = B.INTER + [("AZxGEXC", "GEXC_SIGN"), ("AZxGEXCZ", "GEXC_Z")]
    for inst in ("ES", "SPY"):
        A = D[D.inst == inst]
        print(f"\n######## {inst} 1-min, intraday-GEX days ########")
        B.screen(A[A.cross2], B.T1 + NEW, f"A  {inst} 1m  first close beyond 2 sigma  + current GEX", placebos=10)
        B.screen(A, B.T1 + NEW, f"B  {inst} 1m  |z| >= 1.5  + current GEX + AZ x GEX(now)", inter=True, placebos=10)
        print(f"\n  HEAD TO HEAD, same rows -- HOLD (bp) by |z| x regime")
        for col, lab in (("GEX", "prior-day sign"), ("GEXC_SIGN", "CURRENT OI sign"), ("GEXV_SIGN", "current volume sign"),
                         ("GEXD_SIGN", "current directional sign")):
            e, l, u, nn, np_ = split_stat(A, col)
            print(f"   {lab:26} GEX- minus GEX+ at |z|>=2: {e:+.2f} bp [{l:+.2f}, {u:+.2f}] (n- {nn}, n+ {np_})")
            print(f"      {table(A, col)}")
        t = A[A.AZ >= 2].copy()
        t["agree"] = np.where(t.GEXC_SIGN == t.GEX, "now = prior", "now != prior")
        print("   when the two disagree (|z| >= 2): " + " | ".join(
            f"{a} / now {'+' if s > 0 else '-'}: {g.hold.mean():+.2f} bp (n{len(g)})"
            for (a, s), g in t[t.GEXC_SIGN.isin([1.0, -1.0])].groupby(["agree", "GEXC_SIGN"])))
        t["flip"] = np.where(t.GEXC_FLIP == 1, "flipped since open", "same as open")
        print("   flip since the open (|z| >= 2): " + " | ".join(
            f"{a}: {g.hold.mean():+.2f} bp (n{len(g)})" for a, g in t.groupby("flip")))


if __name__ == "__main__":
    main()
