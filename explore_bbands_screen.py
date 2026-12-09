"""
explore_bbands_screen.py -- the standard IC + BH + Lasso screen on Bollinger stretches (user, 2026-12-09), after
explore_bbands.py. EXPLORATORY, ODD calendar months only (even months unread).

SCREEN A  band EVENTS: the first close beyond k sigma (k = 2 primary; 1.5 / 2.5 / 3 reported). What says it walks?
SCREEN B  MULTIPLIER CALIBRATION: every bar with |z| >= 1.5, with the stretch distance AZ as an input and AZ x regime
          interaction terms -- an interaction Lasso keeps IS a dynamic multiplier (the walk / snap turn point moving with
          that regime); the chained predictions by AZ bucket x regime show where it sits.
TARGET    HOLD = the stretch-direction outcome of 15 min from the bar close, bp (+barrier walk / -barrier snap / the
          15-min move), 1-min path; WALK (1/0, decided) beside it.
TIERS     1 = price inputs, ES (2019-) + SPY (2023-10-); 2 = + options inputs, days 2023-10-12 on (lake). Tier 2 must beat
          tier 1 refit on the SAME rows (chained IC) for the options inputs to count.
INPUTS (signed so + = supports a WALK in the stretch direction s = sign(z))
  band      AZ |z|; DZ |z| change 3 bars; BW_PCT bandwidth percentile (60 bars); SQ10 squeeze in last 10; BW_EXP bandwidth
            change 5 bars; BARS_OUT consecutive closes beyond 2 sigma
  momentum  RSI7 RSI14 RSI21 (s x (RSI - 50)); DRSI14; MACD (12-26)/sd; MACDH histogram/sd; DMACDH histogram change 3 bars
  trend     STACK 5/9/21 aligned with s; PX_E5 / PX_E21 close vs the 5 / 21 EMA in sd; HTF 5-min EMA21 slope
  context   VWAP s x (close - VWAP) / sigma; VW_DIR +1 stretch carries price away from VWAP, -1 toward it; EXT distance to the
            day's extreme on the stretch side; RANGE day range so far / ATR20; RVOL30 bar volume / mean of the last 30 bars;
            RV20 prior-20-session sigma; TOD minutes since 09:30; GEX prior-day SPY net GEX sign (2022-03 on)
  options   SPY / SPX 0DTE net aggressor premium (FLOW5 last 5 min vs the day's scale, FLOWCUM since the open) and net
  (tier 2)  aggressor delta (DELTA5, DELTACUM); WALL_D / WALL_M nearest SPY GEX wall on the stretch side (sigma, |GEX|
            share), WALLX_D / WALLX_M the SPXW one (2025-03 on); IMB position vs the am implied-move band (1 = at the 65% edge)
  B only    AZxGEX AZxRSI14 AZxSQ10 AZxOPEN (first hour) AZxRV20 -- products of centred memberships
RULES     explore_cross9_ic: memberships vs the prior 250 sessions; PASS = BH q < 0.10 AND sign in >= 5 of 6 slices;
          Lasso walk-forward L1 chained IC CI > 0, L2 > p95 of 20 placebos, L3 > 0 in >= 4 of 5 slices.

RESULT (2026-12-09, odd months; printout _bbands_screen_odd.txt; GEX keys fixed -- a first run had GEX all-missing)
  LASSO FAILS in every screen (ES / SPY, 1 / 3 min, k 1.5 / 2 / 2.5 / 3, Screen A and B): no combined model.
  TIER 2 (0DTE flow, 0DTE delta, SPY / SPXW walls, implied-move band) never beats tier 1 on the same rows.
  Surviving single inputs (BH + 5/6 slices), all IC ~0.02: ES 1m beyond 1.5 sigma -- VW_DIR +0.023 (a stretch carrying
  price AWAY from VWAP walks, one heading back toward it snaps back), VWAP +0.021, HTF +0.020, STACK +0.016, BW_PCT +0.013,
  EXT -0.017; Screen B ES 1m -- BW_PCT, PX_E5 (-), VW_DIR; SPY 1m beyond 2 sigma -- GEX -0.036 (p .004, 6/6 slices), RV20.
  DYNAMIC MULTIPLIER = GEX SIGN (calibration, realised HOLD bp by |z| bucket 1.5-2 / 2-2.5 / 2.5-3 / 3+):
    ES 1m   GEX+ -0.09 / -0.44 / -0.68 / -0.60   GEX- -0.01 / -0.04 / -0.04 / +0.12
    SPY 1m  GEX+ -0.23 / -0.75 / -0.68 / -1.10   GEX- +0.15 / -0.14 / -0.05 / +0.12
    ES 3m   GEX+ -0.26 / -0.27 / -0.61 / +0.09   GEX- -0.04 / -0.02 / +0.23 / +0.82
    SPY 3m  GEX+ -0.26 / -0.37 / -1.18 / -0.04   GEX- +0.02 / +0.01 / +0.24 / +0.29
  -> after a GEX+ day stretches snap back more the further they go; after a GEX- day they walk past ~2.5 sigma. Same
  odd-month data as explore_bbands (consistent, not independent). Tiny (0.5-1 bp). The AZ x GEX interaction alone
  (IC -0.006..-0.009, p ~.06) does not pass. Holdout candidate: GEX- minus GEX+ HOLD at |z| >= 2 > 0 (ES + SPY 1m).

    python -X utf8 explore_bbands_screen.py
"""
from __future__ import annotations

import datetime as dt
import os
import pickle
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import explore_sessions as X                                       # noqa: E402
import explore_ema_stack as E                                      # noqa: E402
from explore_trend_engine_a import rsi                             # noqa: E402

CACHE = os.path.join(ROOT, "_ema_stack_cache")
OPT = os.path.join(ROOT, "_bb_opt_cache")
LAKE0 = dt.date(2023, 10, 12)
T1 = ["AZ", "DZ", "BW_PCT", "SQ10", "BW_EXP", "BARS_OUT", "RSI7", "RSI14", "RSI21", "DRSI14", "MACD", "MACDH", "DMACDH",
      "STACK", "PX_E5", "PX_E21", "HTF", "VWAP", "VW_DIR", "EXT", "RANGE", "RVOL30", "RV20", "TOD", "GEX"]
T2 = ["SPY_FLOW5", "SPY_FLOWCUM", "SPX_FLOW5", "SPX_FLOWCUM", "SPY_DELTA5", "SPY_DELTACUM", "SPX_DELTA5", "SPX_DELTACUM",
      "WALL_D", "WALL_M", "WALLX_D", "WALLX_M", "IMB"]
INTER = [("AZxGEX", "GEX"), ("AZxRSI14", "RSI14"), ("AZxSQ10", "SQ10"), ("AZxOPEN", "OPEN"), ("AZxRV20", "RV20")]


def ims():
    import glob
    import polars as pl
    import implied_move as IM
    st = pl.concat([pl.read_parquet(f) for f in glob.glob("_implied_move_cache/*.parquet")
                    if pl.read_parquet_schema(f).get("win") is not None], how="diagonal")
    st = st.filter((pl.col("root") == "SPY") & (pl.col("win") == "am") & (pl.col("expiry") == pl.col("date")) & pl.col("strad").is_not_null())
    up, dn = IM.RATIOS["SPY"]["am"][0.65]
    return {r["date"]: (float(r["spot"]), float(r["spot"]) + up * float(r["strad"]), float(r["spot"]) - dn * float(r["strad"]))
            for r in st.iter_rows(named=True)}


def session_rows(o, h, l, c, v, tf, r0, last, mod0, rv20, atr, gex, opt, spy_close, im):
    n1 = len(c)
    sig1 = E.rstd(np.r_[np.nan, np.diff(np.log(c))], 60, 20)
    tp = (h + l + c) / 3
    vv = np.where(np.arange(n1) >= r0, v, 0.0)
    cvol = np.cumsum(vv)
    vwap = np.where(cvol > 0, np.cumsum(tp * vv) / np.maximum(cvol, 1e-9), np.nan)
    e5m = E.ema(c[4::5], 21)
    e5m[:21] = np.nan
    O, Hh, Ll, C, V = E.bars_tf(o, h, l, c, v, tf)
    s_ = pd.Series(C)
    sma, sd = s_.rolling(20).mean().to_numpy(), s_.rolling(20).std(ddof=0).to_numpy()
    z = (C - sma) / np.where(sd > 0, sd, np.nan)
    bw = sd / sma
    bwp = pd.Series(bw).rolling(60, min_periods=30).apply(lambda x: (x[:-1] < x[-1]).mean(), raw=True).to_numpy()
    sq10 = pd.Series((bwp <= 0.10).astype(float)).rolling(10, min_periods=1).max().to_numpy()
    e5, e9, e21 = E.ema(C, 5), E.ema(C, 9), E.ema(C, 21)
    m12, m26 = E.ema(C, 12), E.ema(C, 26)
    macd = m12 - m26
    sig9 = pd.Series(macd).ewm(span=9, adjust=False).mean().to_numpy()
    hist = macd - sig9
    r7, r14, r21 = rsi(C, 7), rsi(C, 14), rsi(C, 21)
    vol30 = pd.Series(V).rolling(30, min_periods=10).mean().to_numpy()
    out = 2 * (np.abs(z) >= 2) * np.sign(z)
    bars_out = np.zeros(len(C))
    for j in range(1, len(C)):
        bars_out[j] = bars_out[j - 1] + 1 if np.abs(z[j]) >= 2 and np.sign(z[j]) == np.sign(z[j - 1]) else (1.0 if np.abs(z[j]) >= 2 else 0.0)
    rows = []
    for j in range(30, len(C)):
        t1 = j * tf + tf - 1
        if not (r0 <= t1 < last) or t1 + 15 >= n1 or not np.isfinite(z[j]) or abs(z[j]) < 1.5 or not np.isfinite(sig1[t1]):
            continue
        s = 1.0 if z[j] > 0 else -1.0
        P = c[t1]
        sg = sig1[t1]
        b = sg * np.sqrt(15)
        res, val = E.first_hits(h, l, np.array([t1]), np.array([P]), np.array([b]), 15)
        if not val[0] or res[0] == 2:
            continue
        rr = int(res[0]) * s
        hold = b if rr == 1 else (-b if rr == -1 else s * np.log(c[t1 + 15] / P))
        sb = sd[j]
        mod = (t1 + mod0) % 1440
        k5 = (t1 + 1) // 5 - 1
        row = dict(t=t1, mod=mod, s=s, walk=(rr == 1) if rr != 0 else np.nan, hold=1e4 * hold,
                   AZ=abs(z[j]), DZ=abs(z[j]) - abs(z[j - 3]), BW_PCT=bwp[j], SQ10=sq10[j], BW_EXP=bw[j] / bw[j - 5] - 1,
                   BARS_OUT=bars_out[j], RSI7=s * (r7[j] - 50), RSI14=s * (r14[j] - 50), RSI21=s * (r21[j] - 50),
                   DRSI14=s * (r14[j] - r14[j - 3]), MACD=s * macd[j] / sb, MACDH=s * hist[j] / sb,
                   DMACDH=s * (hist[j] - hist[j - 3]) / sb,
                   STACK=float((s * (e5[j] - e9[j]) > 0) and (s * (e9[j] - e21[j]) > 0)),
                   PX_E5=s * (C[j] - e5[j]) / sb, PX_E21=s * (C[j] - e21[j]) / sb,
                   HTF=s * (e5m[k5] - e5m[k5 - 1]) / (sg * P) if k5 >= 1 and np.isfinite(e5m[k5]) else np.nan,
                   VWAP=s * (P - vwap[t1]) / (sg * P), VW_DIR=s * np.sign(P - vwap[t1]),
                   EXT=((np.max(h[r0:t1 + 1]) - P) if s > 0 else (P - np.min(l[r0:t1 + 1]))) / (sg * P),
                   RANGE=(np.max(h[r0:t1 + 1]) - np.min(l[r0:t1 + 1])) / atr if atr else np.nan,
                   RVOL30=V[j] / vol30[j] if vol30[j] and np.isfinite(vol30[j]) else np.nan, RV20=rv20,
                   TOD=mod - 570, GEX=gex, cross15=abs(z[j]) >= 1.5 > abs(z[j - 1]), cross2=abs(z[j]) >= 2 > abs(z[j - 1]),
                   cross25=abs(z[j]) >= 2.5 > abs(z[j - 1]), cross3=abs(z[j]) >= 3 > abs(z[j - 1]))
        if opt is not None and 570 <= mod < 960:
            i = mod - 570
            for tk in ("SPY", "SPX"):
                rec = opt.get(tk)
                if not rec:
                    continue
                for nm, arr in (("FLOW", rec["flow"]), ("DELTA", rec["delta"])):
                    a = arr[:i + 1]
                    scale = np.abs(a).mean() if i >= 0 else 0
                    row[f"{tk}_{nm}5"] = s * a[-5:].sum() / (5 * scale + 1e-9) if scale > 0 else 0.0
                    row[f"{tk}_{nm}CUM"] = s * a.sum() / (np.abs(a).sum() + 1e-9)
            ps = spy_close.get(mod) if spy_close else None
            if ps:
                for key, tk, conv in (("WALL", "SPY", 1.0), ("WALLX", "SPX", None)):
                    rec = opt.get(tk)
                    if not rec or not rec.get("walls"):
                        continue
                    if conv is None:
                        if not (opt.get("SPY") and opt["SPY"].get("spot") and rec.get("spot")):
                            continue
                        conv = rec["spot"] / opt["SPY"]["spot"]
                    px = ps * conv
                    side = [(k, m) for k, m in rec["walls"] if s * (k - px) > 0]
                    if side:
                        k, m = min(side, key=lambda w: abs(w[0] - px))
                        row[f"{key}_D"] = min(abs(k - px) / (sg * px), 20.0)
                        row[f"{key}_M"] = m
                    else:
                        row[f"{key}_D"], row[f"{key}_M"] = 20.0, 0.0
                if im:
                    A, hi_, lo_ = im
                    row["IMB"] = s * (ps - A) / ((hi_ - A) if s > 0 else (A - lo_))
        rows.append(row)
    return rows


def build():
    import polars as pl
    g = pl.read_parquet("historical/GEXSPY.parquet", columns=["date", "net_gex_prior"]).to_pandas()
    gex = dict(zip(pd.to_datetime(g.date).dt.date, np.sign(g.net_gex_prior)))     # keys as dates (Timestamps never matched)
    IMS = ims()
    SP = E.spy_days()
    spy_close = {}
    for d, (O, H, L, C, V) in SP.items():
        if d.month % 2 == 1:
            spy_close[d] = {480 + i: float(C[i]) for i in range(len(C)) if np.isfinite(C[i])}
    out = []
    for inst in ("ES", "SPY"):
        S = X.sessions("ES") if inst == "ES" else SP
        fill = X.fill if inst == "ES" else E.fill
        r0, last, mod0 = (930, 1290, 1080) if inst == "ES" else (90, 450, 480)
        rth = (930, 1320) if inst == "ES" else (90, 480)
        sigs, rngs = [], []
        print(f"  {inst}", flush=True)
        for k, (day, (O, H, L, C, V)) in enumerate(S.items()):
            o, h, l, c = fill(O, H, L, C)
            sigs.append(float(np.std(np.diff(np.log(c[rth[0]:rth[1]])))))
            rngs.append(float(np.max(h[rth[0]:rth[1]]) - np.min(l[rth[0]:rth[1]])))
            if day.month % 2 == 0 or day >= dt.date(2026, 12, 7) or k < 21:
                continue
            opt = None
            p = os.path.join(OPT, f"{day}.pkl")
            if day >= LAKE0 and os.path.exists(p):
                opt = pickle.load(open(p, "rb"))
            for tf in (1, 3):
                rows = session_rows(o, h, l, c, V, tf, r0, last, mod0, float(np.mean(sigs[-21:-1])), float(np.mean(rngs[-21:-1])),
                                    gex.get(day, np.nan), opt, spy_close.get(day), IMS.get(day))
                for r in rows:
                    r.update(inst=inst, day=day, tf=tf)
                out += rows
            if k % 300 == 0:
                print(f"    {k}", flush=True)
    D = pd.DataFrame(out)
    D.to_pickle(os.path.join(CACHE, "bb_screen_odd.pkl"))
    return D


def screen(S, feats, label, inter=False, placebos=20):
    from check_ic_screen import bh, day_boot_ic
    from explore_cross9_ic import lasso_walk, memberships
    S = S.sort_values(["day", "t"]).reset_index(drop=True)
    y = S.hold.to_numpy()
    days = S.day.to_numpy()
    ud = sorted(set(days))
    cut = {d: min(5, i * 6 // len(ud)) for i, d in enumerate(ud)}
    seg = np.array([cut[d] for d in days])
    base = [f for f in feats if S[f].notna().mean() > 0.05]
    M = memberships(S.assign(OPEN=(S.TOD < 60).astype(float)), base + (["OPEN"] if inter else []))
    names = base + (["OPEN"] if inter else [])
    if inter:
        ia = names.index("AZ")
        extra = []
        for nm, other in INTER:
            if other in names:
                extra.append(0.5 + 2 * (M[:, ia] - 0.5) * (M[:, names.index(other)] - 0.5))
                names.append(nm)
        M = np.column_stack([M] + extra)
    walk = S.walk.to_numpy(dtype=float)
    res = []
    for j, f in enumerate(names):
        if f == "OPEN":
            continue
        ic, lo, hi, p = day_boot_ic(M[:, j], y, list(days), n=500)
        per = []
        for s_ in range(6):
            m = seg == s_
            per.append(np.corrcoef(pd.Series(M[m, j]).rank(), pd.Series(y[m]).rank())[0, 1] if M[m, j].std() else 0.0)
        ok = np.isfinite(walk)
        icw = np.corrcoef(pd.Series(M[ok, j]).rank(), pd.Series(walk[ok]).rank())[0, 1] if M[ok, j].std() else 0.0
        res.append(dict(input=f, IC=ic, lo=lo, hi=hi, p=p, slices=sum(np.sign(x) == np.sign(ic) for x in per), IC_walk=icw))
    R = pd.DataFrame(res)
    R["bh"] = bh(R.p.to_numpy(), q=0.10)
    R["PASS"] = R.bh & (R.slices >= 5)
    print(f"\n{'=' * 104}\n{label}: {len(S)} rows, {len(ud)} days; HOLD mean {y.mean():+.3f} bp; WALK "
          f"{100 * np.nanmean(walk):.1f}% of decided\n{'=' * 104}")
    print(R.sort_values("p").head(14).round(4).to_string(index=False))
    print(f"  PASSING: {', '.join(R[R.PASS].input) or 'NONE'}  ({len(R)} inputs)")
    Xm = M - 0.5
    rows, coefs, nnz = lasso_walk(Xm, y, seg)
    xs, ys = np.array([r[1] for r in rows]), np.array([y[r[0]] for r in rows])
    ic, lo, hi, _p = day_boot_ic(xs, ys, [days[r[0]] for r in rows], n=500)
    per = []
    for k in range(1, 6):
        rk = [r for r in rows if r[2] == k]
        a, b = [r[1] for r in rk], [y[r[0]] for r in rk]
        per.append(np.corrcoef(pd.Series(a).rank(), pd.Series(b).rank())[0, 1] if np.std(a) else 0.0)
    rng = np.random.default_rng(7)
    plac = []
    for _ in range(placebos):
        rp, _c, _n = lasso_walk(Xm[rng.permutation(len(Xm))], y, seg)
        a, b = [r[1] for r in rp], [y[r[0]] for r in rp]
        plac.append(np.corrcoef(pd.Series(a).rank(), pd.Series(b).rank())[0, 1] if np.std(a) else 0.0)
    L1, L2, L3 = lo > 0, ic > (np.percentile(plac, 95) if plac else 0), sum(x > 0 for x in per) >= 4
    print(f"  LASSO chained IC {ic:+.4f} [{lo:+.4f}, {hi:+.4f}]  placebo p95 {np.percentile(plac, 95) if plac else np.nan:+.4f}  "
          f"per-slice {', '.join(f'{x:+.3f}' for x in per)} -> {'PASS' if L1 and L2 and L3 else 'FAIL'}; kept {list(nnz.values())}")
    K = pd.DataFrame(coefs, index=names)
    nz = K[(K != 0).sum(axis=1) >= 3]
    if len(nz):
        print("  kept in >= 3 of 5 slices: " + ", ".join(f"{i} {v.mean():+.3f}" for i, v in nz.iterrows()))
    return dict(ic=ic, rows=rows, S=S, y=y)


def calib(out, label):
    """chained predictions vs realised HOLD by AZ bucket x regime -- the dynamic multiplier read-off."""
    S, rows, y = out["S"], out["rows"], out["y"]
    P = pd.DataFrame([(i, p) for i, p, _k in rows], columns=["i", "pred"]).set_index("i")
    T = S.join(P, how="inner")
    T["azb"] = pd.cut(T.AZ, [1.5, 2, 2.5, 3, 99], labels=["1.5-2", "2-2.5", "2.5-3", "3+"], right=False)
    T["rsiX"] = np.where(T.RSI14 > 20, "RSI ext", "RSI not")
    T["gexs"] = T.GEX.map({1.0: "GEX+", -1.0: "GEX-"}).fillna("GEX n/a")
    print(f"  calibration ({label}): chained prediction / realised HOLD (bp) by |z| x regime")
    for col in ("gexs", "rsiX"):
        t = T.groupby([col, "azb"], observed=True).agg(pred=("pred", "mean"), real=("hold", "mean"), n=("hold", "size"))
        print("   " + " | ".join(f"{a} {b}: {r.pred:+.2f}/{r.real:+.2f} (n{r.n})" for (a, b), r in t.iterrows()))


def main():
    p = os.path.join(CACHE, "bb_screen_odd.pkl")
    D = pd.read_pickle(p) if os.path.exists(p) and "--rebuild" not in sys.argv else build()
    for inst, tf in (("ES", 1), ("SPY", 1), ("ES", 3), ("SPY", 3)):
        A = D[(D.inst == inst) & (D.tf == tf)]
        print(f"\n\n######## {inst} {tf}-min ########")
        # SCREEN A, tier 1, k = 2 primary
        screen(A[A.cross2], T1, f"A  {inst} {tf}m  first close beyond 2 sigma  TIER 1")
        for k, col in ((1.5, "cross15"), (2.5, "cross25"), (3.0, "cross3")):
            if A[col].sum() > 1500:
                screen(A[A[col]], T1, f"A  {inst} {tf}m  first close beyond {k} sigma  TIER 1", placebos=10)
        # SCREEN B, tier 1, with the interactions
        o = screen(A, T1, f"B  {inst} {tf}m  every bar |z| >= 1.5  TIER 1 + AZ x regime", inter=True, placebos=10)
        calib(o, f"{inst} {tf}m tier 1")
        # TIER 2 on the lake days: tier 1 refit vs tier 1 + options, same rows
        L = A[A.day >= LAKE0]
        if len(L[L.cross2]) > 800:
            r1 = screen(L[L.cross2], T1, f"A  {inst} {tf}m  beyond 2 sigma  TIER 1 on lake days", placebos=10)
            r2 = screen(L[L.cross2], T1 + T2, f"A  {inst} {tf}m  beyond 2 sigma  TIER 2 (+ options)", placebos=10)
            print(f"  TIER 2 vs TIER 1, same rows: chained IC {r2['ic']:+.4f} vs {r1['ic']:+.4f}")
            r1 = screen(L, T1, f"B  {inst} {tf}m  |z| >= 1.5  TIER 1 on lake days", inter=True, placebos=5)
            r2 = screen(L, T1 + T2, f"B  {inst} {tf}m  |z| >= 1.5  TIER 2 (+ options)", inter=True, placebos=5)
            print(f"  TIER 2 vs TIER 1, same rows: chained IC {r2['ic']:+.4f} vs {r1['ic']:+.4f}")


if __name__ == "__main__":
    main()
