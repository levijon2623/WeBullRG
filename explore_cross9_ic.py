"""
explore_cross9_ic.py -- the project's standard IC + Lasso screen (check_ic_screen.py's method) on the 5x9 counter-cross
events of explore_ema_cross9.py (user, 2026-12-08: "let's run the IC + Lasso, then reconvene"). ODD months only, the same
events (_ema_stack_cache/cross9_odd.pkl, real paths). Even months unread.

TARGET   PRIMARY  HOLD = the trend-direction outcome of holding 15 min from the cross close, in bp of price
                  (+barrier if the trend-side 1-sigma barrier is hit first, -barrier if the other, else the 15-min move).
         SECONDARY  FALSE-break (1 / 0, decided events) -- reported.
MEMBERSHIP each input -> its percentile among events of STRICTLY EARLIER days (the prior 250 sessions of the sample),
         >= 100 values else 0.5; missing 0.5 (check_ic_screen's rule).
SLICES   the odd-month days in date order, cut into 6 equal slices.
PART 1   IC = Spearman(membership, HOLD), pooled and per slice; p = two-sided day-block bootstrap (1,000).
         PASS THE SCREEN = Benjamini-Hochberg q < 0.10 across the 19 inputs AND the pooled sign in >= 5 of 6 slices.
PART 2   Lasso walk-forward: X = membership - 0.5, y = HOLD winsorised at the training 1 / 99 pct; slice k (2..6) is
         predicted by a model trained on slices < k, alpha by leave-one-slice-out CV inside the training set.
         L1 chained Spearman(prediction, HOLD) day-block 95% CI lower > 0;  L2 > p95 of 20 placebos (input rows
         permuted, y kept);  L3 > 0 in >= 4 of the 5 predicted slices.  PASS = L1-L3.
         Reported: inputs kept per slice, coefficients, chained IC when capped at 1 / 2 / 3 / 5 inputs.

RESULT (2026-12-08, odd months; printout _cross9_ic_odd.txt): NOTHING PASSES.
  ES 1-min (15,537 events / 948 days): no input survives BH q < 0.10 (best S21 IC +0.020 p .008, NARROW -0.022 p .018,
  GAP9 +0.020, HTF +0.020; NTH -0.007 p .41 vs HOLD, -0.021 vs FALSE-break). Lasso chained IC -0.018 -> L1/L2/L3 FAIL.
  ES 3-min: none (RSI21 +0.030 p .022 best); Lasso FAIL. SPY 1-min: none (DRSI14 -0.032 p .022); Lasso keeps 0 inputs.
  READ: no input sorts real 5x9 breaks from false ones. What remains is a LEVEL, not a filter: ES 1-min counter-crosses
  as a group (and the first of each leg most) resume the trend more often than a random walk (explore_ema_cross9).

    python -X utf8 explore_cross9_ic.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from check_ic_screen import bh, day_boot_ic                         # noqa: E402
from explore_ema_cross9 import FEATS                                # noqa: E402

CACHE = os.path.join(ROOT, "_ema_stack_cache")


def memberships(S, feats):
    days = sorted(S.day.unique())
    di = {d: i for i, d in enumerate(days)}
    S = S.assign(di=S.day.map(di))
    M = np.full((len(S), len(feats)), 0.5)
    for j, f in enumerate(feats):
        vals = S[f].to_numpy()
        dix = S.di.to_numpy()
        order = np.argsort(dix, kind="stable")
        for d in range(len(days)):
            cur = np.where(dix == d)[0]
            if not len(cur):
                continue
            hist = vals[(dix < d) & (dix >= d - 250) & np.isfinite(vals)]
            if len(hist) < 100:
                continue
            hs = np.sort(hist)
            v = vals[cur]
            ok = np.isfinite(v)
            M[cur[ok], j] = np.searchsorted(hs, v[ok], side="right") / len(hs)
        _ = order
    return M


def lasso_walk(X, y, seg, cap=None):
    from sklearn.linear_model import LassoCV, lars_path
    rows, coefs, nnz = [], {}, {}
    for k in range(1, 6):
        tr, te = np.where(seg < k)[0], np.where(seg == k)[0]
        lo, hi = np.quantile(y[tr], [0.01, 0.99])
        yt = np.clip(y[tr], lo, hi)
        Xt = X[tr]
        if cap is None:
            g = seg[tr]
            ug = sorted(set(g))
            if len(ug) >= 2:
                cv = [(np.where(g != u)[0], np.where(g == u)[0]) for u in ug]
            else:
                cv = 5
            m = LassoCV(cv=cv, alphas=40, max_iter=5000).fit(Xt, yt)
            coef, icpt = m.coef_, m.intercept_
        else:
            _a, _act, path = lars_path(Xt - Xt.mean(0), yt - yt.mean(), method="lasso")
            j = max(i for i in range(path.shape[1]) if np.count_nonzero(path[:, i]) <= cap)
            coef = path[:, j]
            icpt = yt.mean() - Xt.mean(0) @ coef
        coefs[k], nnz[k] = coef, int(np.count_nonzero(coef))
        for i in te:
            rows.append((i, float(X[i] @ coef + icpt), k))
    return rows, coefs, nnz


def run(S, label):
    S = S.dropna(subset=["hold"]).reset_index(drop=True)
    S = S[S.r15 != 2].reset_index(drop=True)
    feats = list(FEATS)
    y = 1e4 * S.hold.to_numpy() / S.P.to_numpy()
    fb = np.where(S.r15.isin([1, -1]), (S.r15 == 1).astype(float), np.nan)
    days = S.day.to_numpy()
    ud = sorted(set(days))
    cut = {d: min(5, i * 6 // len(ud)) for i, d in enumerate(ud)}
    seg = np.array([cut[d] for d in days])
    M = memberships(S, feats)
    print(f"\n{'=' * 100}\n{label}: {len(S)} events, {len(ud)} odd-month days; HOLD mean {y.mean():+.3f} bp\n{'=' * 100}")
    print("PART 1 -- single-factor IC vs HOLD (membership ranks)   [FALSE-break IC beside it]")
    res = []
    for j, f in enumerate(feats):
        ic, lo, hi, p = day_boot_ic(M[:, j], y, list(days))
        per = []
        for s in range(6):
            m = seg == s
            a, b = M[m, j], y[m]
            per.append(np.corrcoef(pd.Series(a).rank(), pd.Series(b).rank())[0, 1] if a.std() else 0.0)
        same = sum(np.sign(x) == np.sign(ic) for x in per)
        ok = np.isfinite(fb)
        icb = np.corrcoef(pd.Series(M[ok, j]).rank(), pd.Series(fb[ok]).rank())[0, 1]
        res.append(dict(input=f, IC=ic, lo=lo, hi=hi, p=p, slices_same=same, IC_false=icb))
    R = pd.DataFrame(res)
    R["bh"] = bh(R.p.to_numpy(), q=0.10)
    R["PASS"] = R.bh & (R.slices_same >= 5)
    print(R.sort_values("p").round(4).to_string(index=False))
    print(f"  passing the screen: {', '.join(R[R.PASS].input) or 'NONE'}")
    X = M - 0.5
    rows, coefs, nnz = lasso_walk(X, y, seg)
    xs = [r[1] for r in rows]
    ys = [y[r[0]] for r in rows]
    ic, lo, hi, _p = day_boot_ic(xs, ys, [days[r[0]] for r in rows])
    per = []
    for k in range(1, 6):
        rk = [r for r in rows if r[2] == k]
        a, b = [r[1] for r in rk], [y[r[0]] for r in rk]
        per.append(np.corrcoef(pd.Series(a).rank(), pd.Series(b).rank())[0, 1] if np.std(a) else 0.0)
    rng = np.random.default_rng(7)
    plac = []
    for _ in range(20):
        Xp = X[rng.permutation(len(X))]
        rp, _c, _n = lasso_walk(Xp, y, seg)
        a, b = [r[1] for r in rp], [y[r[0]] for r in rp]
        plac.append(np.corrcoef(pd.Series(a).rank(), pd.Series(b).rank())[0, 1] if np.std(a) else 0.0)
    L1, L2, L3 = lo > 0, ic > np.percentile(plac, 95), sum(x > 0 for x in per) >= 4
    print(f"\nPART 2 -- LASSO walk-forward (slices 2-6): chained IC {ic:+.4f} [{lo:+.4f}, {hi:+.4f}]  "
          f"placebo p95 {np.percentile(plac, 95):+.4f}  per-slice {', '.join(f'{x:+.3f}' for x in per)}")
    print(f"  L1 {'ok' if L1 else 'FAIL'} | L2 {'ok' if L2 else 'FAIL'} | L3 {'ok' if L3 else 'FAIL'}  ->  "
          f"{'PASS' if L1 and L2 and L3 else 'FAIL'};  inputs kept per slice {list(nnz.values())}")
    kept = pd.DataFrame({k: v for k, v in coefs.items()}, index=feats)
    nz = kept[(kept != 0).any(axis=1)]
    if len(nz):
        print("  coefficients (rows kept in any slice):")
        print(nz.round(3).to_string())
    for cap in (1, 2, 3, 5):
        rc, cc, _n = lasso_walk(X, y, seg, cap=cap)
        a, b = [r[1] for r in rc], [y[r[0]] for r in rc]
        icc = np.corrcoef(pd.Series(a).rank(), pd.Series(b).rank())[0, 1] if np.std(a) else 0.0
        first = [feats[int(np.flatnonzero(v)[0])] if np.count_nonzero(v) else "-" for v in cc.values()] if cap == 1 else None
        print(f"  cap {cap}: chained IC {icc:+.4f}" + (f"   (the one input per slice: {first})" if first else ""))


def main():
    D = pd.read_pickle(os.path.join(CACHE, "cross9_odd.pkl"))
    D = D[D.kind == "real"]
    for inst, tf in (("ES", 1), ("ES", 3), ("SPY", 1)):
        run(D[(D.inst == inst) & (D.tf == tf)].sort_values(["day", "t"]), f"{inst} {tf}-min 5x9 counter-crosses")


if __name__ == "__main__":
    main()
