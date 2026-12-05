"""
explore_obv_trendday.py
=======================
CAN THE OBV FAMILY, KNOWN BY 11:00, RECOGNISE A TREND DAY? (user, 2026-12-05: "let's do both [intraday trend-day
recognition and multi-day divergence], starting with intraday trend-day recognition. There could be an options delta
version too, which we have the data for. Net premium too.")

EXPLORATORY SCREEN, ETF ODD months (SPY / QQQ / IWM, 2023-11 .. 2026-11). Holdout for anything found: the ETF EVEN months
(never read for trend-day recognition or volume-bucket questions; they are spent only for VWAP-touch and strike-breach
questions, a different target) -- pre-registered first. The futures 2019-2023 can add a second holdout for the bar-only
inputs (no options history there).

DECISION TIME 11:00 ET: every input uses 09:30-10:59 only.
TARGETS (11:00 -> 15:55, 1-minute closes, historical/{T} RTH)
  DIR   rest-of-day return / ATR20 (signed)                                          -- does it say WHICH WAY?
  CONT  sign(morning move) x rest-of-day return / ATR20                              -- does the morning move KEEP GOING?
  ER    efficiency ratio |net move| / sum |1-min moves| from 11:00 to 15:55 (0..1)   -- trend day vs rotation day
INPUTS (09:30-10:59)
  bar-based (price x volume transforms)
    OBV      sum(sign(close - prev close) x volume) / total volume                   classic OBV, -1..+1
    RWOBV    sum(((C-L) - (H-C)) / (H-L) x volume) / total volume                    range-weighted (Accumulation/Distribution)
    VWOBV    (volume above VWAP+5bp - volume below VWAP-5bp) / total volume           the user's VWAP-bucketed OBV
    ATVWAP   volume within +-5 bp of VWAP / total volume (unsigned)                   rotation share
  options (UW net-prem-ticks, historical/NETPREM{T}; information NOT derived from the bars)
    NDELTA   cumulative net_delta          (options "delta-volume OBV")
    NPREM    cumulative net_premium        (the bot's flow)
    NVOL     cumulative net_volume
    each divided by the median |value at 11:00| of the 20 prior sessions (ex-ante scale)
  baselines (price alone, so the increment of the volume measures can be read)
    MOVE     (10:59 close - 09:30 close) / ATR20
    MER      morning efficiency ratio 09:30-10:59
  Per target the inputs enter in the form that can matter: DIR the signed values; CONT the values x sign(MOVE)
  ("agrees with the morning move"); ER the absolute values plus ATVWAP and MER.
STATS  pooled within-ticker rank correlation (rank within ticker, centre on the ticker's mean rank, Pearson pooled),
       95% day-block bootstrap; BH q = 0.10 over every input x target; PARTIAL correlation with the baselines'
       ranks regressed out of both input and target; LassoCV on the ranks with GroupKFold by ISO week (explicit
       folds); machinery = the same correlations against a shuffled target (mean should be ~0).

RESULT 2026-12-05 (odd months, 1,124 ticker-sessions on 376 sessions, options inputs on all): NOTHING.
  0 of 24 input x target tests pass BH q .10; every Lasso keeps 0 inputs; every |IC| <= 0.05 with day-block intervals
  straddling 0 (largest: VWOBV x sign(move) vs CONT +0.050 [-0.031, +0.126]; |NDELTA| vs ER -0.047 [-0.107, +0.020]);
  partials net of the price baselines no better (<= 0.07). The shuffled-target machinery gives |IC| 0.009-0.027 --
  the real correlations are the same size as noise. Not even the price baselines (morning move, morning efficiency)
  say anything about the rest of the day: at 11:00, neither direction, continuation nor trendiness (efficiency ratio)
  of 11:00-15:55 is recognisable from the OBV family -- classic, range-weighted, VWAP-bucketed -- or from options net
  delta / net premium / net volume. Holdout (ETF even months) not spent.
  NOTE vs explore_bot_vs_random: the bot's DAY effect lives in regime-gated, high-percentile flow CROSSOVERS at their own
  minute; a linear read of cumulative net premium at a fixed 11:00 on every day does not see it.

ADDENDUM 2026-12-05 -- ROLLING Z (user: "cumulative premium doesn't mean much without something to measure it by -- a
  rolling z-score?"). Options cumulatives at 11:00 as z vs the same window's mean / sd over the prior 60 sessions
  (_exit_lab_cache/obv_trendday_z.out; inline run, odd months, 1,082 ticker-sessions):
  LINEAR still nothing (|IC| <= 0.06, intervals straddle 0).
  TAILS, rest-of-day return in the z's direction (ATR20; typical |rest-of-day| 0.37):
    net delta   z>=+2 +0.18 [+0.01, +0.36] n36   z<=-2 +0.05 n56   |z|>=2 +0.10 [+0.01, +0.20] n92
    net premium z>=+2 +0.08 n52                  z<=-2 +0.02 n31   |z|>=2 +0.06 n83
    net volume  z>=+2 +0.04 n40                  z<=-2 -0.22 [-0.48, +0.03] n26
  efficiency ratio on tail days = other days. A WEAK lead (one series of three, overlapping rows, intervals barely
  clear 0): options NET DELTA extremes, direction only. Holdout candidate: ETF even months, |z| >= 2 at 11:00.

Usage: python explore_obv_trendday.py [--rebuild]
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import pickle
from collections import defaultdict

import numpy as np
import pandas as pd

import check_reentry as RE

CACHE = os.path.join("_exit_lab_cache", "obv_trendday.pkl")
TICKERS = ("SPY", "QQQ", "IWM")
DEC, END = 11 * 60, 15 * 60 + 55
BAND = 0.0005
SEED = 20261204


def netprem(tk):
    x = pd.read_parquet(f"historical/NETPREM{tk}.parquet", columns=["date", "minute_et", "net_delta", "net_premium", "net_volume"])
    t = pd.to_datetime(x["minute_et"])
    x["mod"] = t.dt.hour * 60 + t.dt.minute
    x["d"] = pd.to_datetime(x["date"]).dt.date
    x = x[(x["mod"] >= 570) & (x["mod"] < DEC)]
    return x.groupby("d")[["net_delta", "net_premium", "net_volume"]].sum()


def er(c):
    p = np.abs(np.diff(c)).sum()
    return abs(c[-1] - c[0]) / p if p > 0 else np.nan


def build():
    rows = []
    for tk in TICKERS:
        B = RE.bars(tk)
        NP = netprem(tk)
        days = sorted(B)
        rng_ = {d: float(g["high"].max() - g["low"].min()) for d, g in B.items()}
        hist = defaultdict(list)
        for i, d in enumerate(days):
            g = B[d]
            m = g.index.to_numpy(int)
            if i < 20 or len(g) < 300 or m[0] > 571 or DEC not in g.index or END not in g.index:
                for k in ("net_delta", "net_premium", "net_volume"):
                    if d in NP.index:
                        hist[k].append(abs(float(NP.loc[d, k])))
                continue
            atr = np.mean([rng_[x] for x in days[i - 20:i]])
            mo = g[g.index < DEC]
            c, h, lo, v = (mo[k].to_numpy(float) for k in ("close", "high", "low", "volume"))
            vt = v.sum()
            if vt <= 0:
                continue
            obv = np.sum(np.sign(np.diff(c)) * v[1:]) / vt
            rgn = np.where(h > lo, ((c - lo) - (h - c)) / np.maximum(h - lo, 1e-12), 0.0)
            rwobv = np.sum(rgn * v) / vt
            vw = np.cumsum(c * v) / np.cumsum(v)
            vwp = np.r_[c[0], vw[:-1]]                      # VWAP through the previous minute
            dv = (c - vwp) / vwp
            vwobv = (v[dv > BAND].sum() - v[dv < -BAND].sum()) / vt
            atv = v[np.abs(dv) <= BAND].sum() / vt
            move = (c[-1] - c[0]) / atr
            mer = er(c)
            rest = g[(g.index >= DEC - 1) & (g.index <= END)]["close"].to_numpy(float)
            p0 = float(g.loc[DEC - 1, "close"]) if (DEC - 1) in g.index else c[-1]
            tdir = (rest[-1] - p0) / atr
            ter = er(rest)
            r = dict(tk=tk, day=d, OBV=obv, RWOBV=rwobv, VWOBV=vwobv, ATVWAP=atv, MOVE=move, MER=mer,
                     DIR=tdir, CONT=np.sign(move) * tdir, ER=ter)
            for k, lab in (("net_delta", "NDELTA"), ("net_premium", "NPREM"), ("net_volume", "NVOL")):
                if d in NP.index and len(hist[k]) >= 20:
                    sc = np.median(hist[k][-20:])
                    r[lab] = float(NP.loc[d, k]) / sc if sc > 0 else np.nan
                else:
                    r[lab] = np.nan
                if d in NP.index:
                    hist[k].append(abs(float(NP.loc[d, k])))
            rows.append(r)
    df = pd.DataFrame(rows)
    os.makedirs("_exit_lab_cache", exist_ok=True)
    df.to_pickle(CACHE)
    return df


SIGNED = ["OBV", "RWOBV", "VWOBV", "NDELTA", "NPREM", "NVOL"]


def design(df):
    """{target: (frame of inputs, baseline names)} in the form each target can use."""
    out = {}
    X = df[SIGNED + ["MOVE"]].copy()
    out["DIR"] = (X, ["MOVE"])
    s = np.sign(df["MOVE"])
    X = pd.DataFrame({f"{k}*sgn": df[k] * s for k in SIGNED})
    X["|MOVE|"], X["MER"] = df["MOVE"].abs(), df["MER"]
    out["CONT"] = (X, ["|MOVE|", "MER"])
    X = pd.DataFrame({f"|{k}|": df[k].abs() for k in SIGNED})
    X["ATVWAP"], X["|MOVE|"], X["MER"] = df["ATVWAP"], df["MOVE"].abs(), df["MER"]
    out["ER"] = (X, ["|MOVE|", "MER"])
    return out


def wrank(s, tk):
    r = s.groupby(tk).rank(pct=True)
    return r - r.groupby(tk).transform("mean")


def pic(x, y):
    ok = x.notna() & y.notna()
    if ok.sum() < 30:
        return np.nan
    return float(np.corrcoef(x[ok], y[ok])[0, 1])


def residual(y, Z):
    ok = y.notna() & Z.notna().all(axis=1)
    out = pd.Series(np.nan, index=y.index)
    A = np.c_[np.ones(ok.sum()), Z[ok].to_numpy()]
    b = np.linalg.lstsq(A, y[ok].to_numpy(), rcond=None)[0]
    out[ok] = y[ok].to_numpy() - A @ b
    return out


def bh(p, q=0.10):
    p = np.asarray(p); n = len(p); o = np.argsort(p)
    thr = q * np.arange(1, n + 1) / n
    passed = p[o] <= thr
    k = np.max(np.where(passed)[0]) + 1 if passed.any() else 0
    res = np.zeros(n, bool); res[o[:k]] = True
    return res


def report(df):
    from sklearn.linear_model import LassoCV
    from sklearn.model_selection import GroupKFold
    df = df[(df["day"].map(lambda d: d.month % 2 == 1))].reset_index(drop=True)
    print(f"ODD-month ticker-sessions: {len(df)} ({df.day.nunique()} sessions); options inputs on {df['NDELTA'].notna().sum()}")
    rng = np.random.default_rng(SEED)
    days = np.array(sorted(df.day.unique())); di = df.day.map({d: i for i, d in enumerate(days)}).to_numpy()
    week = df.day.map(lambda d: d.isocalendar()[0] * 100 + d.isocalendar()[1]).to_numpy()
    res = []
    for tgt, (X, base) in design(df).items():
        y = wrank(df[tgt], df.tk)
        R = pd.DataFrame({c: wrank(X[c], df.tk) for c in X})
        Zb = R[base]
        yres = residual(y, Zb)
        shuf = []
        for c in R:
            ic = pic(R[c], y)
            # day-block bootstrap of the pooled IC
            ok = (R[c].notna() & y.notna()).to_numpy()
            xs, ys, dd = R[c].to_numpy()[ok], y.to_numpy()[ok], di[ok]
            groups = [np.flatnonzero(dd == k) for k in range(len(days))]
            groups = [g for g in groups if len(g)]
            bs = []
            for _ in range(1000):
                pick = np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])
                bs.append(np.corrcoef(xs[pick], ys[pick])[0, 1])
            lo, hi = np.percentile(bs, [2.5, 97.5])
            se = np.std(bs)
            from math import erf, sqrt
            p = 2 * (1 - 0.5 * (1 + erf(abs(ic) / max(se, 1e-9) / sqrt(2))))
            partial = np.nan if c in base else pic(residual(R[c], Zb), yres)
            ys_ = y.to_numpy().copy(); rng.shuffle(ys_)
            shuf.append(pic(R[c], pd.Series(ys_)))
            res.append(dict(target=tgt, input=c, ic=ic, lo=lo, hi=hi, p=p, partial=partial, base=c in base))
        print(f"\n   machinery {tgt}: mean |IC| vs a shuffled target {np.nanmean(np.abs(shuf)):.3f} (expect ~0.01-0.02)")
        # Lasso on ranks
        ok = R.notna().all(axis=1) & y.notna()
        if ok.sum() > 200:
            Xl, yl, gl = R[ok].to_numpy(), y[ok].to_numpy(), week[ok.to_numpy()]
            folds = list(GroupKFold(5).split(Xl, yl, gl))
            L = LassoCV(cv=folds, random_state=0, max_iter=20000).fit(Xl, yl)
            kept = [f"{c} {w:+.3f}" for c, w in zip(R.columns, L.coef_) if abs(w) > 1e-6]
            print(f"   Lasso {tgt} (n {ok.sum()}): kept {len(kept)}: " + (", ".join(kept) if kept else "none"))
    R = pd.DataFrame(res)
    R["bh"] = bh(R["p"].to_numpy())
    for tgt in ("DIR", "CONT", "ER"):
        print(f"\n== {tgt}: pooled within-ticker rank IC, 95% day-block, BH q .10 over all {len(R)} tests; partial = net of "
              f"the price baselines")
        for r in R[R.target == tgt].itertuples():
            tag = "  baseline" if r.base else ""
            print(f"   {r.input:12} IC {r.ic:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]  p {r.p:.3f}{'  BH PASS' if r.bh else '         '}"
                  f"  partial {r.partial:+.3f}{tag}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    a = ap.parse_args()
    df = build() if (a.rebuild or not os.path.exists(CACHE)) else pd.read_pickle(CACHE)
    report(df)
