"""
explore_trend_engine_a.py -- ENGINE A, TIER 1 of the EMA trend-scoring engine (user, 2026-12-08): at a fixed morning
cutoff, is TODAY a day on which the 1-minute 5/9/21 stack is worth listening to? EXPLORATORY, ES, ODD calendar months
only (the even months stay unread until the model and its inputs are locked). Inputs are ES price / volume only (tier 1;
tiers 2a / 2b add straddle, GEX, vol gauge, cues later and must beat this on the same days).

CUTOFF   10:30 ET primary, 10:00 reported beside it. Every input uses data up to the cutoff minute only.
TARGET   (primary) after the cutoff, the stack's continuation share on that day: over minutes from the cutoff to 15:45
         that are FULLY stacked (5>9>21 or mirrored), C / (C + B) of the 15-minute 1-sigma barrier race scored in the
         stack's direction (explore_ema_stack.py machinery; a random walk gives 50%). Days weighted by decided minutes.
         (descriptive) rest-of-day efficiency |close - cutoff price| / rest-of-day range >= 0.5 ("trend day");
         rest-of-day range / morning range.
INPUTS (tier 1, ES)
  A2  RNG_REL   morning range (09:30-cutoff) / mean of the same window over the prior 20 sessions
  A3  DRIVE     |cutoff price - RTH open| / morning range;  PATH = |net| / sum |1-min moves|
  A4  GAP       |RTH open - prior RTH close| / ATR20 (mean prior 20 RTH ranges);  GAPFILL = prior close traded by cutoff
  A5  ON_REL    overnight (18:00-09:29) range / prior-20 mean;  ON_POS = |open position in the ON range - 0.5|;
      ON_TAKEN  overnight high / low taken out by the cutoff (0, 1, 2)
  A6  PD_RNG    prior day RTH range / ATR20;  PD_EFF = prior |close - open| / range;  PD_LOC = |prior close loc - 0.5|
  A7  VW_SIDE   |share of morning minutes above VWAP - 0.5|;  VW_X = VWAP crosses;  VW_DIST = |cutoff - VWAP| / morning sigma
  A8  RVOL      morning volume / prior-20 mean of the same window
  A9  RV_REL    morning 1-min realised sigma / prior-20 mean
  A10 STK_FULL  share of morning minutes fully stacked;  STK_X = 5x21 crosses in the morning
  A13 IDX_AGREE ES / NQ / RTY morning moves with the same sign (0..1: 1 = all three);  IDX_DISP = sd of the three
      moves in morning-sigma units
  A15 RSI_EXT   morning minutes with RSI14 > 70 or < 30 (share);  RSI21 = |RSI21 at cutoff - 50|
  A17 STK_AM    the stack's continuation share THIS morning (minutes whose 15-min outcome resolved by the cutoff)
  A18 STK_PD    yesterday's full-session stack continuation share;  STK_5D = mean of the prior 5 sessions
  DOW           day of week (one-hot in the linear model)
MODELS   ridge (standardised inputs) and gradient boosting (sklearn HistGradientBoosting, shallow), out-of-fold: 5 folds,
         whole calendar months kept together. Each model also refit on 200 within-fold target shuffles (null).
SCORE    OOF: top-tercile minus bottom-tercile pooled continuation share (pts), interval by resampling days; weighted
         correlation; the shuffle distribution of the same spread. Single-input tercile spreads (descriptive).
         Trend-day AUC (logistic, descriptive).

RESULT (2026-12-08, ES odd months, 948 days; printout _engine_a_odd.txt): NULL.
  10:30: rest-of-day stack continuation pooled 49.8%. Ridge OOF top-minus-bottom tercile -1.52 pts (shuffle p 0.965);
  GBM +1.14 [-0.55, +2.87] (p 0.150); trend-day AUC 0.506. 10:00: ridge -1.52 (p 0.98), GBM -1.34 (p 0.93), AUC 0.499.
  Single inputs: 2 of 25 intervals exclude 0 (ON_POS -1.9, DRIVE +1.6; ~1.2 expected by chance). STK_AM / STK_PD /
  STK_5D ~0 or negative: the stack's skill does not persist within or across days (lag-1 autocorr -0.05).
  WHY: the day-level target has NO real variance -- day sd of the continuation share 10.84 pts real vs 11.14 on the
  sign-flip random walk (explore_ema_stack rows) -> true day-to-day sd ~0. There are no "stack days" to predict at
  this horizon; the trend / range split in step 1 is circular (an outcome label). Tiers 2a / 2b on this target are moot.

    python -X utf8 explore_trend_engine_a.py          (-> _ema_stack_cache/engine_a_odd.pkl)
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import explore_sessions as X                                       # noqa: E402
import explore_ema_stack as E                                      # noqa: E402

CACHE = os.path.join(ROOT, "_ema_stack_cache")
R0, R1 = 930, 1320                       # 09:30 .. 16:00 in session minutes (0 = 18:00)
CUTS = {"10:30": 990, "10:00": 960}
H = 15
LAST = 1305                              # last scored minute (15:45)
rng = np.random.default_rng(20261208)


def rsi(c, n):
    d = np.diff(c, prepend=c[0])
    up, dn = np.clip(d, 0, None), np.clip(-d, 0, None)
    au = pd.Series(up).ewm(alpha=1 / n, adjust=False).mean().to_numpy()
    ad = pd.Series(dn).ewm(alpha=1 / n, adjust=False).mean().to_numpy()
    return 100 - 100 / (1 + au / np.maximum(ad, 1e-12))


def stack_rows(o, h, l, c, v):
    """1-min stack rows over RTH (real path): t, full, cont / decided at H."""
    r = E.run_session(o, h, l, c, v, [("RTH", R0, R1, R0)], 1)
    res, val, d = r[f"r{H}"], r[f"v{H}"], r["d"]
    ok = val & r["full"]
    return r["t"][ok], (res[ok] == d[ok]), (res[ok] == -d[ok]), r


def share(t, cont, brk, lo, hi):
    m = (t >= lo) & (t < hi)
    dec = cont[m].sum() + brk[m].sum()
    return (cont[m].sum() / dec if dec else np.nan), int(dec)


def build():
    print("loading ES / NQ / RTY sessions ...", flush=True)
    ES = X.sessions("ES")
    NQ, RTY = X.sessions("NQ"), X.sessions("RTY")
    days = list(ES)
    base = []                            # per session: things later sessions need (trailing means, prior day)
    rows = []
    for k, day in enumerate(days):
        O, Hh, L, C, V = ES[day]
        o, h, l, c = X.fill(O, Hh, L, C)
        t, cont, brk, r = stack_rows(o, h, l, c, V)
        full_share, full_dec = share(t, cont, brk, R0 + 21, LAST + 1)
        rth_o = o[R0]
        rth_c = c[R1 - 1]
        rth_hi, rth_lo = np.max(h[R0:R1]), np.min(l[R0:R1])
        on_hi, on_lo = np.max(h[:R0]), np.min(l[:R0])
        rec = dict(day=day, rth_rng=rth_hi - rth_lo, rth_o=rth_o, rth_c=rth_c, rth_hi=rth_hi, rth_lo=rth_lo,
                   on_rng=on_hi - on_lo, stk=full_share)
        lr = np.diff(np.log(c))
        e5, e9, e21 = (E.ema(c, s) for s in (5, 9, 21))
        full = ((e5 > e9) & (e9 > e21)) | ((e5 < e9) & (e9 < e21))
        side = np.sign(e5 - e21)
        r14, r21 = rsi(c, 14), rsi(c, 21)
        tp = (h + l + c) / 3
        for cut_lab, cut in CUTS.items():
            rec[f"am_rng_{cut_lab}"] = np.max(h[R0:cut]) - np.min(l[R0:cut])
            rec[f"am_vol_{cut_lab}"] = V[R0:cut].sum()
            rec[f"am_sig_{cut_lab}"] = np.std(lr[R0:cut - 1])
        base.append(rec)
        if day.month % 2 == 0 or k < 21:
            continue                                                # odd months only; need 20 prior sessions
        prev = base[-21:-1]
        pd_ = base[-2]
        atr = np.mean([b["rth_rng"] for b in prev])
        for cut_lab, cut in CUTS.items():
            am_hi, am_lo = np.max(h[R0:cut]), np.min(l[R0:cut])
            am_rng = am_hi - am_lo
            P = c[cut - 1]
            sig = np.std(lr[R0:cut - 1]) * P
            cv = np.cumsum(tp[R0:cut] * V[R0:cut])
            vv = np.cumsum(V[R0:cut])
            vwap = np.where(vv > 0, cv / np.maximum(vv, 1e-9), np.nan)
            above = c[R0:cut] > vwap
            xs = np.sum(np.diff(above.astype(int)) != 0)
            idx_moves = []
            for S in (ES, NQ, RTY):
                if day in S:
                    Oo, Hx, Lx, Cx, _ = S[day]
                    oo, hx, lx, cx = X.fill(Oo, Hx, Lx, Cx)
                    s_ = np.std(np.diff(np.log(cx[R0:cut]))) or np.nan
                    idx_moves.append(np.log(cx[cut - 1] / oo[R0]) / (s_ * np.sqrt(cut - R0)))
            sgn = np.sign(idx_moves)
            am_share, am_dec = share(t, cont, brk, R0 + 21, cut - H)
            tgt, n_dec = share(t, cont, brk, cut, LAST + 1)
            rest_hi, rest_lo = np.max(h[cut:R1]), np.min(l[cut:R1])
            row = dict(
                day=day, cut=cut_lab, y=tgt, w=n_dec,
                trend_day=float(abs(rth_c - P) / max(rest_hi - rest_lo, 1e-9) >= 0.5),
                rest_ext=(rest_hi - rest_lo) / max(am_rng, 1e-9),
                RNG_REL=am_rng / np.mean([b[f"am_rng_{cut_lab}"] for b in prev]),
                DRIVE=abs(P - rth_o) / max(am_rng, 1e-9),
                PATH=abs(c[cut - 1] - c[R0 - 1]) / max(np.sum(np.abs(np.diff(c[R0 - 1:cut]))), 1e-9),
                GAP=abs(rth_o - pd_["rth_c"]) / atr,
                GAPFILL=float(am_lo <= pd_["rth_c"] <= am_hi),
                ON_REL=rec["on_rng"] / np.mean([b["on_rng"] for b in prev]),
                ON_POS=abs((rth_o - np.min(l[:R0])) / max(rec["on_rng"], 1e-9) - 0.5),
                ON_TAKEN=float(am_hi > np.max(h[:R0])) + float(am_lo < np.min(l[:R0])),
                PD_RNG=pd_["rth_rng"] / atr,
                PD_EFF=abs(pd_["rth_c"] - pd_["rth_o"]) / max(pd_["rth_rng"], 1e-9),
                PD_LOC=abs((pd_["rth_c"] - pd_["rth_lo"]) / max(pd_["rth_rng"], 1e-9) - 0.5),
                VW_SIDE=abs(np.nanmean(above) - 0.5),
                VW_X=float(xs),
                VW_DIST=abs(P - vwap[-1]) / max(sig, 1e-9),
                RVOL=V[R0:cut].sum() / max(np.mean([b[f"am_vol_{cut_lab}"] for b in prev]), 1e-9),
                RV_REL=np.std(lr[R0:cut - 1]) / np.mean([b[f"am_sig_{cut_lab}"] for b in prev]),
                STK_FULL=float(np.mean(full[R0:cut])),
                STK_X=float(np.sum(np.diff(side[R0:cut]) != 0)),
                IDX_AGREE=float(abs(np.nansum(sgn)) == len(sgn)) if len(sgn) == 3 else np.nan,
                IDX_DISP=float(np.nanstd(idx_moves)) if len(idx_moves) == 3 else np.nan,
                RSI_EXT=float(np.mean((r14[R0:cut] > 70) | (r14[R0:cut] < 30))),
                RSI21=abs(r21[cut - 1] - 50),
                STK_AM=am_share, STK_AM_N=am_dec,
                STK_PD=pd_["stk"], STK_5D=np.nanmean([b["stk"] for b in base[-6:-1]]),
                DOW=day.weekday())
            rows.append(row)
        if k % 200 == 0:
            print(f"  {k}/{len(days)} sessions", flush=True)
    D = pd.DataFrame(rows)
    D.to_pickle(os.path.join(CACHE, "engine_a_odd.pkl"))
    return D


FEATS = ["RNG_REL", "DRIVE", "PATH", "GAP", "GAPFILL", "ON_REL", "ON_POS", "ON_TAKEN", "PD_RNG", "PD_EFF", "PD_LOC",
         "VW_SIDE", "VW_X", "VW_DIST", "RVOL", "RV_REL", "STK_FULL", "STK_X", "IDX_AGREE", "IDX_DISP", "RSI_EXT", "RSI21",
         "STK_AM", "STK_PD", "STK_5D"]


def spread(y, w, p):
    """pooled continuation share (decided-weighted) in the top tercile of p minus the bottom tercile, pts."""
    q1, q2 = np.nanquantile(p, [1 / 3, 2 / 3])
    top, bot = p >= q2, p <= q1
    return 100 * ((y[top] * w[top]).sum() / w[top].sum() - (y[bot] * w[bot]).sum() / w[bot].sum())


def design(D):
    Xm = D[[c for c in FEATS if D[c].notna().mean() > 0.8]].copy()       # STK_AM is empty at 10:00 (nothing resolved yet)
    for c in Xm.columns:
        Xm[c] = Xm[c].fillna(Xm[c].median())
    dow = pd.get_dummies(D["DOW"], prefix="dow", drop_first=True).astype(float)
    return pd.concat([Xm, dow], axis=1)


def oof(D, kind, ycol="y", shuffle=False):
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    Xm = design(D).to_numpy()
    y = D[ycol].to_numpy().copy()
    w = D["w"].to_numpy()
    grp = D["day"].map(lambda d: d.year * 100 + d.month).to_numpy()
    ug = np.unique(grp)
    fold_of = {g: i % 5 for i, g in enumerate(rng.permutation(ug))}
    folds = np.array([fold_of[g] for g in grp])
    pred = np.full(len(y), np.nan)
    for f in range(5):
        tr, te = folds != f, folds == f
        yt = y[tr].copy()
        if shuffle:
            yt = rng.permutation(yt)
        m = (make_pipeline(StandardScaler(), Ridge(alpha=50.0)) if kind == "ridge" else
             HistGradientBoostingRegressor(max_depth=2, learning_rate=0.05, max_iter=150, min_samples_leaf=40,
                                           random_state=0))
        if kind == "ridge":
            m.fit(Xm[tr], yt, ridge__sample_weight=w[tr])
        else:
            m.fit(Xm[tr], yt, sample_weight=w[tr])
        pred[te] = m.predict(Xm[te])
    return pred


def report(D):
    for cut_lab in CUTS:
        S = D[(D.cut == cut_lab) & D.y.notna() & (D.w >= 20)].reset_index(drop=True)
        y, w = S.y.to_numpy(), S.w.to_numpy().astype(float)
        pooled = 100 * (y * w).sum() / w.sum()
        print(f"\n{'=' * 100}\nCUTOFF {cut_lab}: {len(S)} odd-month ES days, rest-of-day stack continuation pooled "
              f"{pooled:.1f}% (day sd {100 * np.std(y):.1f} pts; 50 = random walk)\n{'=' * 100}")
        print("\n-- single inputs: pooled continuation in the input's top tercile minus bottom tercile (pts) [95% by days]")
        out = []
        for c in FEATS:
            p = S[c].to_numpy()
            if np.isnan(p).mean() > 0.2:
                continue
            ok = ~np.isnan(p)
            s0 = spread(y[ok], w[ok], p[ok])
            bs = []
            for _ in range(500):
                i = rng.integers(0, ok.sum(), ok.sum())
                bs.append(spread(y[ok][i], w[ok][i], p[ok][i]))
            lo, hi = np.percentile(bs, [2.5, 97.5])
            out.append((c, s0, lo, hi))
        for c, s0, lo, hi in sorted(out, key=lambda r: -abs(r[1])):
            flag = " *" if lo > 0 or hi < 0 else ""
            print(f"   {c:10} {s0:+6.2f}  [{lo:+.2f}, {hi:+.2f}]{flag}")
        print(f"   (* = interval excludes 0; {len(out)} inputs, so ~{0.05 * len(out):.1f} expected by chance)")
        for kind in ("ridge", "gbm"):
            p = oof(S, kind)
            sp = spread(y, w, p)
            bs = []
            for _ in range(1000):
                i = rng.integers(0, len(y), len(y))
                bs.append(spread(y[i], w[i], p[i]))
            lo, hi = np.percentile(bs, [2.5, 97.5])
            nulls = [spread(y, w, oof(S, kind, shuffle=True)) for _ in range(200 if kind == "ridge" else 40)]
            pr = np.mean(np.array(nulls) >= sp)
            cw = np.cov(p, y, aweights=w)[0, 1] / np.sqrt(np.cov(p, aweights=w) * np.cov(y, aweights=w))
            print(f"\n-- {kind.upper()} out-of-fold: top-minus-bottom tercile {sp:+.2f} pts [{lo:+.2f}, {hi:+.2f}];  "
                  f"shuffle null mean {np.mean(nulls):+.2f}, 95th pct {np.percentile(nulls, 95):+.2f}, p = {pr:.3f};  "
                  f"weighted corr {cw:+.3f}")
            q = pd.qcut(p, 3, labels=["low", "mid", "high"])
            tb = pd.DataFrame(dict(q=q, y=y, w=w, trend=S.trend_day, ext=S.rest_ext)).groupby("q", observed=True).apply(
                lambda g: pd.Series(dict(days=len(g), cont=100 * (g.y * g.w).sum() / g.w.sum(),
                                         trend_days=100 * g.trend.mean(), rest_ext=g.ext.median())), include_groups=False)
            print(tb.round(2).to_string())
        # descriptive: trend-day AUC
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import roc_auc_score
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        Xm = design(S).to_numpy()
        yt = S.trend_day.to_numpy()
        grp = S["day"].map(lambda d: d.year * 100 + d.month).to_numpy()
        ug = np.unique(grp)
        fo = {g: i % 5 for i, g in enumerate(rng.permutation(ug))}
        folds = np.array([fo[g] for g in grp])
        pp = np.zeros(len(yt))
        for f in range(5):
            m = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
            m.fit(Xm[folds != f], yt[folds != f])
            pp[folds == f] = m.predict_proba(Xm[folds == f])[:, 1]
        print(f"\n-- descriptive: rest-of-day TREND DAY (efficiency >= 0.5) base {100 * yt.mean():.1f}%; logistic OOF AUC "
              f"{roc_auc_score(yt, pp):.3f}")


def main():
    os.makedirs(CACHE, exist_ok=True)
    p = os.path.join(CACHE, "engine_a_odd.pkl")
    D = pd.read_pickle(p) if os.path.exists(p) and "--rebuild" not in sys.argv else build()
    report(D)


if __name__ == "__main__":
    main()
