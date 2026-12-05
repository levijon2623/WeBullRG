"""
explore_obv_divergence.py
=========================
MULTI-DAY OBV DIVERGENCE (user, 2026-12-05: "...then divergence. Keep the new extremes without OBV confirmation as the
primary, and the slope as the second and a comparison.")

EXPLORATORY, event dates in ODD calendar months only (even months = the holdout, pre-registered first).
DAILY SERIES (regular hours)
  ETF      SPY / QQQ / IWM from historical/{T} 1-minute RTH bars (2023-10 .. 2026-11): close = 15:55 close, high / low,
           volume = RTH volume.
  FUTURES  ES / NQ / RTY from lake/silver/futures-ohlcv-1m (front month `.v.0`, 2019-01 .. 2026-11), RTH 09:30-16:00.
           ROLLS: on a session whose contract differs from the previous one, the close-to-close return is replaced by
           that session's open-to-close return (the contract gap is not a move), and the price series is rebuilt from
           returns -- an adjusted continuous close.
OBV VARIANTS (cumulative across sessions, each session's contribution)
  OBV     sign(close - previous close) x volume                         classic
  RWOBV   ((C - L) - (H - C)) / (H - L) x volume                          range-weighted (Accumulation / Distribution)
  VWOBV   (volume above VWAP + 5 bp - volume below VWAP - 5 bp) within the session, 1-minute bars vs the developing VWAP
  NDELTA  the session's total options net_delta (UW net-prem-ticks) -- ETFs only, options "delta OBV"
OUTCOMES  forward log return over 1 / 5 / 10 sessions, divided by (20-session daily return sd x sqrt(k)) so tickers and
          years pool ("z-return").
PRIMARY -- NEW EXTREMES. Session t closes at a new 20-session closing HIGH (close >= the prior 19 closes, strictly above
          their max). CONFIRMED if OBV_t >= the max of OBV over the prior 19 sessions, else DIVERGENT. Mirror for LOWS.
          Effect = mean z-return(divergent) - mean z-return(confirmed): the classic reading predicts < 0 at highs, > 0
          at lows; "signed" pools both as (confirmed - divergent at highs) and (divergent - confirmed at lows), > 0 =
          the classic reading holds.
SECONDARY -- SLOPE. Over the last 20 sessions, price direction = sign(close_t - close_t-20), OBV direction = sign(OBV_t -
          OBV_t-20). On DIVERGING sessions (opposite signs): mean forward z-return in OBV's direction (> 0 = price follows
          OBV). Plus, on every session, the partial rank correlation of the 20-session OBV change (scaled by the 20-session
          volume) with the forward return, net of the 20-session price change.
STATS   intervals by resampling calendar MONTHS (2,000) -- forward windows and runs of new highs overlap within weeks.

RESULT 2026-12-05 (odd months; ETF 2023-11 .. 2026-11, futures 2019-01 .. 2026-11): THE CLASSIC READING DOES NOT HOLD --
  if anything the reverse. SIGNED effect (> 0 = classic) mostly NEGATIVE:
    ETF  1d: OBV -0.20, RWOBV -0.32 [-0.61, -0.10], VWOBV -0.30 [-0.50, -0.10], NDELTA -0.23; 5d RWOBV -0.40, VWOBV -0.25
    FUT  1d: OBV -0.27 [-0.41, -0.11], RWOBV -0.22 [-0.44, -0.01]; 5d RWOBV -0.29 [-0.56, -0.01]; VWOBV ~0
  Mostly the LOWS: new 20-session lows that OBV CONFIRMS bounce (+0.3..+0.8 z over 1-5 days) more than divergent lows
  (+0.0..+0.4) -- a heavy-volume new low reads like capitulation (a short-term volume-climax reversal), not OBV's "no
  confirmation = turn". Highs: divergent slightly up, confirmed flat.
  SLOPE: price does not follow OBV on diverging sessions (OBV-direction returns mostly < 0: OBV 10d ETF -0.19, FUT -0.20);
  partial ICs small and negative. NDELTA's cumulative slope "diverges" 74% of sessions (structural drift) -- not a usable
  slope signal.
  ~40 cells, odd months only, confirmed-low cells of 44-200 events: a LEAD for the even-month holdout, not a finding.

Usage: python explore_obv_divergence.py [--rebuild]
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import pickle
from collections import defaultdict

import numpy as np
import pandas as pd
import polars as pl

import check_reentry as RE

CACHE = os.path.join("_exit_lab_cache", "obv_divergence.pkl")
BAND, LB, KS = 0.0005, 20, (1, 5, 10)
VARS = ("OBV", "RWOBV", "VWOBV", "NDELTA")


def session_stats(c, h, lo, v):
    vt = v.sum()
    vw = np.cumsum(c * v) / np.maximum(np.cumsum(v), 1e-9)
    vwp = np.r_[c[0], vw[:-1]]
    dv = (c - vwp) / vwp
    return dict(C=c[-1], H=h.max(), L=lo.min(), V=vt, VWNET=v[dv > BAND].sum() - v[dv < -BAND].sum())


def etf_daily(tk):
    B = RE.bars(tk)
    rows = []
    for d, g in sorted(B.items()):
        if len(g) < 300:
            continue
        s = session_stats(*(g[k].to_numpy(float) for k in ("close", "high", "low", "volume")))
        s.update(day=d, O=float(g["close"].iloc[0]), ctr=0)
        rows.append(s)
    df = pd.DataFrame(rows)
    x = pd.read_parquet(f"historical/NETPREM{tk}.parquet", columns=["date", "minute_et", "net_delta"])
    t = pd.to_datetime(x["minute_et"]); m = t.dt.hour * 60 + t.dt.minute
    x = x[(m >= 570) & (m < 960)]
    nd = x.groupby(pd.to_datetime(x["date"]).dt.date)["net_delta"].sum()
    df["ND"] = df["day"].map(nd)
    return df


def fut_daily(prod):
    f = (pl.scan_parquet(f"lake/silver/futures-ohlcv-1m/{prod}.parquet")
         .with_columns(m=pl.col("ts_et").dt.hour().cast(pl.Int32) * 60 + pl.col("ts_et").dt.minute().cast(pl.Int32),
                       d=pl.col("ts_et").dt.date())
         .filter((pl.col("m") >= 570) & (pl.col("m") < 960)).sort("d", "m")
         .select("d", "open", "high", "low", "close", "volume", "instrument_id").collect())
    rows = []
    for (d,), g in f.group_by(["d"], maintain_order=True):
        if g.height < 300:
            continue
        s = session_stats(g["close"].to_numpy().astype(float), g["high"].to_numpy().astype(float),
                          g["low"].to_numpy().astype(float), g["volume"].to_numpy().astype(float))
        s.update(day=d, O=float(g["open"][0]), ctr=int(g["instrument_id"][0]), ND=np.nan)
        rows.append(s)
    return pd.DataFrame(rows)


def enrich(df, name, asset):
    df = df.sort_values("day").reset_index(drop=True)
    raw_ret = df["C"] / df["C"].shift(1) - 1
    roll = df["ctr"] != df["ctr"].shift(1)
    roll.iloc[0] = False
    ret = np.where(roll, df["C"] / df["O"] - 1, raw_ret)
    ret[0] = 0.0
    df["ret"] = ret
    df["P"] = np.cumprod(1 + df["ret"])                             # adjusted continuous close
    sgn = np.sign(df["ret"]); sgn.iloc[0] = 0
    clv = np.where(df["H"] > df["L"], ((df["C"] - df["L"]) - (df["H"] - df["C"])) / (df["H"] - df["L"]), 0.0)
    df["OBV"] = np.cumsum(sgn * df["V"])
    df["RWOBV"] = np.cumsum(clv * df["V"])
    df["VWOBV"] = np.cumsum(df["VWNET"])
    df["NDELTA"] = np.cumsum(df["ND"]) if df["ND"].notna().any() else np.nan
    lr = np.log(df["P"]).diff()
    sd = lr.rolling(LB).std()
    for k in KS:
        df[f"f{k}"] = (np.log(df["P"]).shift(-k) - np.log(df["P"])) / (sd * np.sqrt(k))
    df["name"], df["asset"] = name, asset
    return df


def build():
    out = [enrich(etf_daily(tk), tk, "ETF") for tk in ("SPY", "QQQ", "IWM")]
    out += [enrich(fut_daily(p), p, "FUT") for p in ("ES", "NQ", "RTY")]
    df = pd.concat(out, ignore_index=True)
    df.to_pickle(CACHE)
    return df


def signals(df):
    ev = []
    for name, g in df.groupby("name"):
        g = g.sort_values("day").reset_index(drop=True)
        P = g["P"].to_numpy()
        for i in range(LB, len(g) - 1):
            prior = P[i - LB + 1:i]
            hi_, lo_ = P[i] > prior.max(), P[i] < prior.min()
            for var in VARS:
                o = g[var].to_numpy()
                if not np.isfinite(o[i - LB + 1:i + 1]).all():
                    continue
                op = o[i - LB + 1:i]
                base = dict(name=name, asset=g["asset"][0], day=g["day"][i], var=var,
                            **{f"f{k}": g[f"f{k}"][i] for k in KS})
                if hi_:
                    ev.append(dict(base, kind="HIGH", div=bool(o[i] < op.max())))
                if lo_:
                    ev.append(dict(base, kind="LOW", div=bool(o[i] > op.min())))
                if i >= LB:
                    ps, os_ = np.sign(P[i] - P[i - LB]), np.sign(o[i] - o[i - LB])
                    vol = g["V"].to_numpy()[i - LB + 1:i + 1].sum()
                    ev.append(dict(base, kind="SLOPE", div=bool(ps != 0 and os_ != 0 and ps != os_), osign=os_,
                                   oz=(o[i] - o[i - LB]) / vol if vol > 0 else np.nan,
                                   pz=np.log(P[i] / P[i - LB])))
    return pd.DataFrame(ev)


def mboot(vals, months, rng, n=2000):
    um = np.unique(months)
    idx = {m: np.flatnonzero(months == m) for m in um}
    arr = [idx[m] for m in um]
    bs = []
    for _ in range(n):
        p = np.concatenate([arr[j] for j in rng.integers(0, len(arr), len(arr))])
        bs.append(np.nanmean(vals[p]))
    return np.nanpercentile(bs, [2.5, 97.5])


def report(ev):
    rng = np.random.default_rng(7)
    ev = ev[ev["day"].map(lambda d: d.month % 2 == 1)].copy()
    ev["month"] = ev["day"].map(lambda d: d.year * 100 + d.month)
    for asset in ("ETF", "FUT"):
        A = ev[ev.asset == asset]
        span = f"{A.day.min()} .. {A.day.max()}" if len(A) else ""
        print(f"\n{'#' * 108}\n{asset} (odd months, {span})")
        print("PRIMARY -- new 20-session extremes, divergent vs confirmed; forward z-return (+ = up)")
        for var in VARS:
            V = A[(A["var"] == var) & A.kind.isin(["HIGH", "LOW"])]
            if V.empty:
                continue
            print(f"\n   {var}")
            for k in KS:
                f = f"f{k}"
                parts = []
                for kind in ("HIGH", "LOW"):
                    d_, c_ = V[(V.kind == kind) & V["div"]], V[(V.kind == kind) & ~V["div"]]
                    parts.append(f"{kind} div {d_[f].mean():+.2f} (n{len(d_)}) conf {c_[f].mean():+.2f} (n{len(c_)})")
                # signed pooled effect, month-block bootstrap of (classic-sign x (div - conf)) via per-event contrasts
                S = V.dropna(subset=[f]).copy()
                S["w"] = np.where(S.kind == "HIGH", -1.0, 1.0) * np.where(S["div"], 1.0, -1.0)
                # effect = mean over the 4 cells: combine as difference of means per kind, then average the two kinds
                def eff(sub):
                    out = []
                    for kind, sgn in (("HIGH", -1), ("LOW", 1)):
                        a = sub[(sub.kind == kind) & sub["div"]][f]; b = sub[(sub.kind == kind) & ~sub["div"]][f]
                        if len(a) and len(b):
                            out.append(sgn * (a.mean() - b.mean()))
                    return np.mean(out) if out else np.nan
                e = eff(S)
                um = np.unique(S.month)
                grp = {m: S[S.month == m] for m in um}
                bs = []
                for _ in range(1000):
                    pick = pd.concat([grp[um[j]] for j in rng.integers(0, len(um), len(um))])
                    bs.append(eff(pick))
                lo, hi = np.nanpercentile(bs, [2.5, 97.5])
                print(f"     {k:>2}d  " + "   ".join(parts) + f"   SIGNED {e:+.3f} [{lo:+.3f}, {hi:+.3f}]"
                      + ("  <--" if lo > 0 or hi < 0 else ""))
        print("\nSECONDARY -- 20-session slope divergence: forward z-return in OBV's direction on diverging sessions; "
              "partial rank IC of OBV change vs forward return net of the price change (all sessions)")
        for var in VARS:
            V = A[(A["var"] == var) & (A.kind == "SLOPE")]
            if V.empty:
                continue
            line = f"   {var:7} diverging {V['div'].mean() * 100:.0f}% of sessions:"
            for k in KS:
                f = f"f{k}"
                D = V[V["div"]].dropna(subset=[f])
                x = (D["osign"] * D[f]).to_numpy()
                lo, hi = mboot(x, D.month.to_numpy(), rng)
                W = V.dropna(subset=[f, "oz", "pz"])
                r = lambda s: s.groupby(W.name).rank(pct=True) - s.groupby(W.name).rank(pct=True).groupby(W.name).transform("mean")  # noqa
                ro, rp, rf = r(W["oz"]), r(W["pz"]), r(W[f])
                A_ = np.c_[np.ones(len(W)), rp]
                res_o = ro - A_ @ np.linalg.lstsq(A_, ro, rcond=None)[0]
                res_f = rf - A_ @ np.linalg.lstsq(A_, rf, rcond=None)[0]
                pc = np.corrcoef(res_o, res_f)[0, 1]
                line += f"  {k}d OBV-dir {x.mean():+.3f} [{lo:+.3f},{hi:+.3f}] pIC {pc:+.3f}"
            print(line)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    a = ap.parse_args()
    df = build() if (a.rebuild or not os.path.exists(CACHE)) else pd.read_pickle(CACHE)
    report(signals(df))
