"""
explore_ema_cross9.py -- the fast-EMA warning, scored as a decision (user, 2026-12-08). Once the 5/9/21 stack is
aligned, the first sign of trouble is the 5 crossing back through the 9. Most of those are noise (explore_ema_stack:
the old trend continued +2..+3 pts MORE than a random walk after them on ES). Question: from what is known AT the cross,
can the real breaks be told from the false ones? Both are tradeable (user):
  REAL  -> a NEW position in the new direction        (enter at the cross close, -sgn)
  FALSE -> HOLD an open trend position through the noise instead of closing it at the cross
EXPLORATORY, ODD calendar months only; the even months stay unread until the model and inputs are locked.

EVENT    tf = 1- and 3-minute bars. Old trend sgn = +1 (or -1 mirrored): at bar j the 5 crosses BELOW the 9
         (e5[j] < e9[j], e5[j-1] >= e9[j-1]) while e9 > e21 and the 21 still slopes up. ES RTH 09:30-15:30, SPY RTH.
TRUTH    PRICE (primary): 1-minute path from the cross close, barrier 1 sigma1 x sqrt(H) (H = 5, 15, 30): CONT = the
         trend-side barrier first (FALSE break), REV = the other first (REAL break). A random walk gives 50%.
         STACK: within 60 bars, does the 9 cross the 21 against the trend (REAL) before the 5 re-crosses the 9 with the
         trend (FALSE)? Scored against the same events on the sign-flip random walk (its own base rate).
VALUES   HOLD (pts, trend direction, H = 15): +b if CONT, -b if REV, else the 15-min move -- holding vs closing at the
         cross (the exit is paid either way). REVERSAL trade (pts, -sgn) = -HOLD - cost, cost 0.90 ES pt round trip
         (MES ~$4.5, exit-lab scalps). SPY in $ per share, cost $0.02.
INPUTS (oriented so + = "the trend is still strong")
  NTH       how many 5x9 counter-crosses this leg has had (1 = the FIRST one -- the user's case)
  AGE       bars since the stack (5>9>21) last formed
  SLOPE5    -5's slope at the cross / sigma (how hard the fast line is rolling over)
  GAP_PRE   max 5-21 gap over the 10 bars before / sigma;  GAP9 = 9-21 gap now;  NARROW = change of the 9-21 gap, 5 bars
  S21       21 slope (per 3 bars) / sigma
  DEPTH     close vs the 21 / sigma (how deep the pullback reached)
  VOLR      volume of the last 3 bars / mean of the 10 bars before them (the notes: light volume on a pullback)
  RSI7 RSI14 RSI21   oriented (RSI - 50) x sgn;  DRSI14 = 3-bar change, oriented
  VWAP      (close - VWAP) / sigma x sgn
  EXT       distance from the day's extreme on the trend side / sigma (small = at the high of an up trend)
  RANGE     RTH range so far / ATR20
  HTF       5-minute EMA21 slope, oriented
  TOD       minutes since 09:30
  IDX       ES events: NQ's 5-21 on the trend side at the same minute (1/0);  SPY events: ES's (2023-10..)
MODELS   logistic (standardised) and gradient boosting; out-of-fold, 5 folds of whole months; 100 shuffled-target refits.
SCORE    deciles of OOF P(FALSE break): CONT share top vs bottom, interval by days; HOLD value in the top 30%, REVERSAL
         trade value in the bottom 30% (after cost) vs every event; single-input tercile spreads.

RESULT (odd months, 2026-12-08; printout _cross9_odd.txt)
  ES 1-min, 15,548 events / 948 days: FALSE-break (trend resumes) 52.1% vs random walk 49.7%.
    FIRST counter-cross of the leg (59% of events): 53.1% [51.8, 54.4] vs rw 48.8% (+4.3 pts); HOLD through it 15 min
    +0.39 bp [+0.11, +0.67] vs rw -0.15 (~+0.37 ES pt, ~$1.8 per MES). 2nd+ crosses: 50.6% vs 51.1% = coin flip.
  Models: ES 1-min logistic AUC 0.512, top-decile 54.3% vs bottom 50.1% (beats shuffles p 0.00 but Brier WORSE than the
  base rate); GBM 0.513. Best decile ~54% -- nowhere near the ~58% bar. REVERSAL trades on the model's "real break"
  third: -1.0 ES pt per trade after cost (pre-cost ~0). Hold on the model's top 30% +0.35 pt vs +0.21 every event.
  Leading single inputs (ES 1m): NTH -5.0 (first cross most often false), NARROW -2.6, SLOPE5 +2.5, S21 +2.4, GAP9 +2.4.
  ES 3-min weaker (first 52.7% vs 50.2%); SPY 1m / 3m nothing (first 51.7% vs 50.9%). STACK truth: after the cross the 9
  crosses the 21 51.2% vs rw 52.9% (slightly LESS than chance -- same direction).
  READ: on ES, the FIRST 5x9 counter-cross is noise more often than chance -> hold through it; do not reverse on it.
  Small (~0.4 pt per 15 min) and not filterable beyond "first or not". Holdout candidate: ES even months + NQ / RTY.

    python -X utf8 explore_ema_cross9.py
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
from explore_trend_engine_a import rsi                             # noqa: E402

CACHE = os.path.join(ROOT, "_ema_stack_cache")
HS = (5, 15, 30)
COST = {"ES": 0.90, "SPY": 0.02}
rng = np.random.default_rng(20261209)
FEATS = ["NTH", "AGE", "SLOPE5", "GAP_PRE", "GAP9", "NARROW", "S21", "DEPTH", "VOLR", "RSI7", "RSI14", "RSI21", "DRSI14",
         "VWAP", "EXT", "RANGE", "HTF", "TOD", "IDX"]


def events(o, h, l, c, v, tf, r0, r1, last, atr, other_c=None):
    """5x9 counter-cross events on tf bars of one session; features + outcomes."""
    n1 = len(c)
    sig1 = E.rstd(np.r_[np.nan, np.diff(np.log(c))], 60, 20)
    tp = (h + l + c) / 3
    vv = np.where(np.arange(n1) >= r0, v, 0.0)
    cvol = np.cumsum(vv)
    vwap = np.where(cvol > 0, np.cumsum(tp * vv) / np.maximum(cvol, 1e-9), np.nan)
    e5m = E.ema(c[4::5], 21)
    e5m[:21] = np.nan
    O, Hh, Ll, C, V = E.bars_tf(o, h, l, c, v, tf)
    nb = len(C)
    e5, e9, e21 = E.ema(C, 5), E.ema(C, 9), E.ema(C, 21)
    for e in (e5, e9, e21):
        e[:21] = np.nan
    sigb = E.rstd(np.r_[np.nan, np.diff(np.log(C))], max(60 // tf, 10), 10) * C
    r7, r14, r21 = rsi(C, 7), rsi(C, 14), rsi(C, 21)
    if other_c is not None:
        oc = E.bars_tf(other_c, other_c, other_c, other_c, np.zeros(n1), tf)[3]
        oe5, oe21 = E.ema(oc, 5), E.ema(oc, 21)
    out = []
    leg_sgn, leg_start, nth = 0, 0, 0
    for j in range(22, nb):
        t1 = j * tf + tf - 1
        # track the current aligned leg: a new full stack in a direction starts a leg
        for sgn in (1, -1):
            full = sgn * (e5[j] - e9[j]) > 0 and sgn * (e9[j] - e21[j]) > 0
            if full and leg_sgn != sgn:
                leg_sgn, leg_start, nth = sgn, j, 0
        if leg_sgn and leg_sgn * (e9[j] - e21[j]) < 0:
            leg_sgn = 0                                              # the 9 crossed the 21: the leg is over
        sgn = leg_sgn
        if not sgn or not (r0 <= t1 < last) or not np.isfinite(sigb[j]) or sigb[j] <= 0:
            continue
        s21 = (e21[j] - e21[j - 3]) / sigb[j]
        if not (sgn * (e5[j] - e9[j]) < 0 <= sgn * (e5[j - 1] - e9[j - 1]) and sgn * (e9[j] - e21[j]) > 0 and sgn * s21 > 0):
            continue
        nth += 1
        P = c[t1]
        sg = sig1[t1]
        if not np.isfinite(sg) or sg <= 0:
            continue
        sb = sigb[j]
        rth_hi, rth_lo = np.max(h[r0:t1 + 1]), np.min(l[r0:t1 + 1])
        k5 = (t1 + 1) // 5 - 1
        row = dict(t=t1, sgn=sgn, P=P,
                   NTH=min(nth, 6), AGE=min(j - leg_start, 120),
                   SLOPE5=-sgn * (e5[j] - e5[j - 1]) / sb,
                   GAP_PRE=np.nanmax(sgn * (e5[j - 10:j] - e21[j - 10:j])) / sb,
                   GAP9=sgn * (e9[j] - e21[j]) / sb,
                   NARROW=sgn * ((e9[j] - e21[j]) - (e9[j - 5] - e21[j - 5])) / sb,
                   S21=sgn * s21, DEPTH=sgn * (C[j] - e21[j]) / sb,
                   VOLR=V[j - 2:j + 1].mean() / max(V[j - 12:j - 2].mean(), 1e-9),
                   RSI7=sgn * (r7[j] - 50), RSI14=sgn * (r14[j] - 50), RSI21=sgn * (r21[j] - 50),
                   DRSI14=sgn * (r14[j] - r14[j - 3]),
                   VWAP=sgn * (P - vwap[t1]) / (sg * P),
                   EXT=((rth_hi - P) if sgn > 0 else (P - rth_lo)) / (sg * P),
                   RANGE=(rth_hi - rth_lo) / atr if atr else np.nan,
                   HTF=sgn * (e5m[k5] - e5m[k5 - 1]) / (sg * P) if k5 >= 1 else np.nan,
                   TOD=(t1 - r0), IDX=float(sgn * (oe5[j] - oe21[j]) > 0) if other_c is not None else np.nan)
        # PRICE truth
        for H in HS:
            b = sg * np.sqrt(H)
            if t1 + H >= n1:
                row[f"r{H}"] = np.nan
                continue
            res, val = E.first_hits(h, l, np.array([t1]), np.array([P]), np.array([b]), H)
            r_ = int(res[0]) * sgn if res[0] in (1, -1) else int(res[0])      # +1 = trend-side first (FALSE break)
            row[f"r{H}"] = r_ if val[0] else np.nan
            if H == 15:
                hold = b * P if r_ == 1 else (-b * P if r_ == -1 else sgn * (c[t1 + 15] - P))
                row["hold"] = hold if r_ != 2 else 0.0
        # STACK truth
        st = 0
        for k in range(j + 1, min(nb, j + 61)):
            if sgn * (e5[k] - e9[k]) > 0:
                st = 1
                break
            if sgn * (e9[k] - e21[k]) < 0:
                st = -1
                break
        row["stack"] = st
        out.append(row)
    return out


def collect():
    rows = []
    ES = X.sessions("ES")
    NQ = X.sessions("NQ")
    days = list(ES)
    rngs = []
    print(f"ES: {len(days)} sessions", flush=True)
    for k, day in enumerate(days):
        O, H, L, C, V = ES[day]
        o, h, l, c = X.fill(O, H, L, C)
        rngs.append(np.max(h[930:1320]) - np.min(l[930:1320]))
        if day.month % 2 == 0 or k < 21:
            continue
        atr = float(np.mean(rngs[-21:-1]))
        nq = None
        if day in NQ:
            nq = X.fill(*NQ[day][:4])[3]
        for kind in ("real", "null"):
            oo, hh, ll, cc = (o, h, l, c) if kind == "real" else E.flip(o, h, l, c)
            oq = nq if kind == "real" else None
            for tf in (1, 3):
                for r in events(oo, hh, ll, cc, V, tf, 930, 1290, 1290, atr, oq):
                    r.update(inst="ES", day=day, kind=kind, tf=tf)
                    rows.append(r)
        if k % 300 == 0:
            print(f"  ES {k}/{len(days)}", flush=True)
    SP = E.spy_days()
    sp_days = list(SP)
    rngs = []
    es_rth = {d: X.fill(*ES[d][:4])[3] for d in ES if d.month % 2 == 1}
    print(f"SPY: {len(sp_days)} days", flush=True)
    for k, day in enumerate(sp_days):
        O, H, L, C, V = SP[day]
        o, h, l, c = E.fill(O, H, L, C)
        rngs.append(np.max(h[90:480]) - np.min(l[90:480]))
        if day.month % 2 == 0 or k < 21:
            continue
        atr = float(np.mean(rngs[-21:-1]))
        es_c = None
        if day in es_rth:
            ec = es_rth[day]                     # ES session index: SPY index 0 (08:00) = ES 840
            es_c = ec[840:840 + 480] if len(ec) >= 1320 else None
        for kind in ("real", "null"):
            oo, hh, ll, cc = (o, h, l, c) if kind == "real" else E.flip(o, h, l, c)
            for tf in (1, 3):
                for r in events(oo, hh, ll, cc, V, tf, 90, 450, 450, atr, es_c if kind == "real" else None):
                    r.update(inst="SPY", day=day, kind=kind, tf=tf)
                    rows.append(r)
    D = pd.DataFrame(rows)
    D.to_pickle(os.path.join(CACHE, "cross9_odd.pkl"))
    return D


def months_folds(days):
    g = np.array([d.year * 100 + d.month for d in days])
    ug = np.unique(g)
    fo = {x: i % 5 for i, x in enumerate(rng.permutation(ug))}
    return np.array([fo[x] for x in g])


def fit_oof(Xm, y, folds, kind, shuffle=False):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    p = np.full(len(y), np.nan)
    for f in range(5):
        tr, te = folds != f, folds == f
        yt = rng.permutation(y[tr]) if shuffle else y[tr]
        m = (make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000)) if kind == "logit" else
             HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=100,
                                            random_state=0))
        m.fit(Xm[tr], yt)
        p[te] = m.predict_proba(Xm[te])[:, 1]
    return p


def rate_ci(y, days, n=1000):
    d = pd.DataFrame(dict(y=y, day=days)).groupby("day").y.agg(["sum", "size"])
    s, c = d["sum"].to_numpy(), d["size"].to_numpy()
    idx = rng.integers(0, len(d), (n, len(d)))
    r = s[idx].sum(1) / c[idx].sum(1)
    return 100 * s.sum() / c.sum(), *np.percentile(100 * r, [2.5, 97.5])


def mean_ci(x, days, n=1000):
    d = pd.DataFrame(dict(x=x, day=days)).groupby("day").x.agg(["sum", "size"])
    s, c = d["sum"].to_numpy(), d["size"].to_numpy()
    idx = rng.integers(0, len(d), (n, len(d)))
    r = s[idx].sum(1) / c[idx].sum(1)
    return s.sum() / c.sum(), *np.percentile(r, [2.5, 97.5])


def report(D):
    for inst in ("ES", "SPY"):
        for tf in (1, 3):
            A = D[(D.inst == inst) & (D.tf == tf)]
            R, N = A[A.kind == "real"], A[A.kind == "null"]
            print(f"\n{'=' * 104}\n{inst} {tf}-min stack, odd months: {len(R)} 5x9 counter-cross events on {R.day.nunique()} days "
                  f"(first-of-leg {100 * (R.NTH == 1).mean():.0f}%)\n{'=' * 104}")
            for H in HS:
                for lab, S in (("real", R), ("null", N)):
                    x = S[f"r{H}"]
                    dec = x.isin([1, -1])
                    print(f"  H{H:>2} {lab}: FALSE-break (trend resumes) {100 * (x[dec] == 1).mean():5.1f}% of decided, "
                          f"timeout {100 * (x == 0).mean():4.1f}%", end="   ")
                print()
            for lab, S in (("real", R), ("null", N)):
                print(f"  STACK truth {lab}: 5 re-crosses 9 first (FALSE) {100 * (S["stack"] == 1).mean():.1f}%, 9 crosses 21 "
                      f"first (REAL) {100 * (S["stack"] == -1).mean():.1f}%, neither {100 * (S["stack"] == 0).mean():.1f}%")
            for lab, m in (("FIRST cross of the leg", R.NTH == 1), ("2nd+", R.NTH > 1)):
                x = R.loc[m, "r15"]
                dec = x.isin([1, -1])
                print(f"  {lab:24}: n {m.sum():6d}  FALSE-break H15 {100 * (x[dec] == 1).mean():.1f}%  "
                      f"hold value {R.loc[m, 'hold'].mean():+.3f}")
            # models on the price truth, H = 15
            S = R[R.r15.isin([1, -1])].reset_index(drop=True)
            y = (S.r15 == 1).to_numpy().astype(int)
            feats = [f for f in FEATS if S[f].notna().mean() > 0.8]
            Xm = S[feats].copy()
            for f in feats:
                Xm[f] = Xm[f].fillna(Xm[f].median())
            Xm = Xm.to_numpy()
            folds = months_folds(S.day)
            base = 100 * y.mean()
            print(f"\n  single inputs (H15 FALSE-break %, top tercile minus bottom, pts; base {base:.1f}%):")
            sl = []
            for f in feats:
                q = pd.qcut(S[f].rank(method="first"), 3, labels=False)
                a = rate_ci(y[q == 2], S.day[q == 2], 300)
                b = rate_ci(y[q == 0], S.day[q == 0], 300)
                sl.append((f, a[0] - b[0], a[0], b[0]))
            print("   " + " | ".join(f"{f} {d:+.1f}" for f, d, _a, _b in sorted(sl, key=lambda r: -abs(r[1]))))
            for kind in ("logit", "gbm"):
                p = fit_oof(Xm, y, folds, kind)
                q = pd.qcut(pd.Series(p).rank(method="first"), 10, labels=False).to_numpy()
                top = rate_ci(y[q == 9], S.day[q == 9])
                bot = rate_ci(y[q == 0], S.day[q == 0])
                nul = []
                for _ in range(100 if kind == "logit" else 20):
                    pn = fit_oof(Xm, y, folds, kind, shuffle=True)
                    qn = pd.qcut(pd.Series(pn).rank(method="first"), 10, labels=False).to_numpy()
                    nul.append(100 * (y[qn == 9].mean() - y[qn == 0].mean()))
                sp = top[0] - bot[0]
                from sklearn.metrics import roc_auc_score
                print(f"\n  {kind.upper()}: AUC {roc_auc_score(y, p):.3f};  top decile FALSE-break {top[0]:.1f}% [{top[1]:.1f}, "
                      f"{top[2]:.1f}], bottom decile {bot[0]:.1f}% [{bot[1]:.1f}, {bot[2]:.1f}];  spread {sp:+.1f} pts vs "
                      f"shuffles 95th pct {np.percentile(nul, 95):+.1f} (p {np.mean(np.array(nul) >= sp):.2f});  "
                      f"Brier {np.mean((p - y) ** 2):.4f} vs base {np.mean((y.mean() - y) ** 2):.4f}")
                hold = S.hold.to_numpy()
                hi30, lo30 = q >= 7, q <= 2
                h_all = mean_ci(hold, S.day)
                h_hi = mean_ci(hold[hi30], S.day[hi30])
                rv = -hold[lo30] - COST[inst]
                r_lo = mean_ci(rv, S.day[lo30])
                unit = "pts" if inst == "ES" else "$"
                print(f"     HOLD through the cross (15 min, {unit}): every event {h_all[0]:+.3f}; model's top 30% "
                      f"{h_hi[0]:+.3f} [{h_hi[1]:+.3f}, {h_hi[2]:+.3f}]")
                print(f"     REVERSAL trade on the model's bottom 30% after cost {COST[inst]}: {r_lo[0]:+.3f} "
                      f"[{r_lo[1]:+.3f}, {r_lo[2]:+.3f}] per trade (n {lo30.sum()})")


def main():
    os.makedirs(CACHE, exist_ok=True)
    p = os.path.join(CACHE, "cross9_odd.pkl")
    D = pd.read_pickle(p) if os.path.exists(p) and "--rebuild" not in sys.argv else collect()
    report(D)


if __name__ == "__main__":
    main()
