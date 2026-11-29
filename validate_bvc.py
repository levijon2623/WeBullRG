"""
validate_bvc.py -- can an ESTIMATED aggressor delta from 1-minute OHLCV bars sign volume clusters? (user, 2026-11-29:
"Is there a way to sign/directionalize the volume clusters?" -- step 1 before any signed-cluster study.)

ESTIMATE (bulk volume classification, Easley / Lopez de Prado / O'Hara): per Databento ES 1-minute bar, buy share =
Phi(dP / sigma), dP = close - previous close, sigma = standard deviation of the 100 prior dP (same contract); estimated
delta = volume x (2 x buy share - 1).
TRUTH: UW's ES tape (lake/silver/futures-1s: every print's aggressor side, per second, front contract, blocks excluded),
RTH only (09:25-16:00) -- so the comparison is RTH only.
COMPARED: (1) per minute, (2) per 30-minute bar, (3) per CLUSTER -- the rejection-setup turns (check_rejection_levels) in
the overlap whose turn window (bars p-2 .. min(p+2, r)) lies inside RTH: the delta traded INSIDE the zone's price band in
that window (truth: seconds whose last price is in the band; estimate: each minute's estimated delta x the share of its
high-low range inside the band). USABLE if the cluster delta SIGN agrees on >= 75% of clusters.

    python validate_bvc.py
"""
from __future__ import annotations

import glob
import os
from math import erf, sqrt

import numpy as np
import polars as pl

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
import check_rejection_levels as R                                # noqa: E402

PHI = np.vectorize(lambda z: 0.5 * (1 + erf(z / sqrt(2))))


def bvc(D):
    c = D["c"]
    dp = np.r_[0.0, np.diff(c)]
    dp[np.r_[False, D["iid"][1:] != D["iid"][:-1]]] = 0.0           # no change across a roll
    s = pl.Series(dp).rolling_std(100).shift(1).to_numpy()
    z = np.where(s > 0, dp / s, 0.0)
    return D["v"] * (2 * PHI(np.nan_to_num(z)) - 1)


def truth_by_minute(day):
    p = f"lake/silver/futures-1s/date={day}/ES.parquet"
    if not os.path.exists(p):
        return None
    return pl.read_parquet(p).with_columns(m=pl.col("sec") // 60)


def main():
    D = R.load("ES")
    est = bvc(D)
    days = sorted(os.path.basename(os.path.dirname(p))[5:] for p in glob.glob("lake/silver/futures-1s/date=*/ES.parquet"))
    days = [d for d in days if d >= "2026-07-27"]
    tmin = D["t"]
    rows_m, rows_30 = [], []
    T = {}
    for d in days:
        x = truth_by_minute(d)
        if x is None or x.height < 1000:
            continue
        T[d] = x
        g = x.group_by("m").agg(td=(pl.col("buy") - pl.col("sell")).sum()).sort("m")
        base = int(np.datetime64(d, "m").astype(int))
        for m, td in g.iter_rows():
            k = np.searchsorted(tmin, base + m)
            if k < len(tmin) and tmin[k] == base + m and 570 <= m < 960:
                rows_m.append((td, est[k], (base + m) // 30))
    A = np.array(rows_m, float)
    print(f"{len(T)} sessions with the UW tape, {len(A):,} RTH minutes matched")
    sp = lambda a, b: np.corrcoef(np.argsort(np.argsort(a)), np.argsort(np.argsort(b)))[0, 1]   # noqa: E731
    nz = A[:, 0] != 0
    print(f"(1) per minute: Spearman {sp(A[:, 0], A[:, 1]):+.3f}, sign agreement {np.mean(np.sign(A[nz, 0]) == np.sign(A[nz, 1])) * 100:.1f}%")
    k30 = A[:, 2]
    u, inv = np.unique(k30, return_inverse=True)
    t30 = np.bincount(inv, weights=A[:, 0]); e30 = np.bincount(inv, weights=A[:, 1])
    nz = t30 != 0
    print(f"(2) per 30-min bar ({len(u):,}): Spearman {sp(t30, e30):+.3f}, sign agreement {np.mean(np.sign(t30[nz]) == np.sign(e30[nz])) * 100:.1f}%")
    # (3) clusters at rejection-setup turns inside the overlap, turn window inside RTH
    seg, adr, B = R.prepare(D)
    out = []
    for p, r, side, A_ in R.turns(B, adr):
        lv = R.level_for(D, seg, B, p, r, side, A_)
        if lv is None:
            continue
        L, F, rv, end, t_r = lv
        lo_b, hi_b = min(L, F), max(L, F)
        b0, b1 = max(p - 2, 0), min(p + 2, r)
        i0, i1 = B["a"][b0], B["b"][b1]
        t0, t1 = tmin[i0], tmin[i1 - 1]
        day = str(np.datetime64(int(t0), "m").astype("datetime64[D]"))
        if day not in T or str(np.datetime64(int(t1), "m").astype("datetime64[D]")) != day:
            continue
        m0, m1 = int(t0 % 1440), int(t1 % 1440)
        if m0 < 570 or m1 >= 960:
            continue
        x = T[day].filter((pl.col("m") >= m0) & (pl.col("m") <= m1) & (pl.col("last") >= lo_b) & (pl.col("last") <= hi_b))
        td = float((x["buy"] - x["sell"]).sum())
        h, l = D["h"][i0:i1], D["l"][i0:i1]
        share = np.clip((np.minimum(h, hi_b) - np.maximum(l, lo_b)) / np.maximum(h - l, 1e-9), 0, 1)
        share = np.where((h - l) == 0, ((l >= lo_b) & (l <= hi_b)).astype(float), share)
        ed = float((est[i0:i1] * share).sum())
        out.append((td * side, ed * side, rv if rv is not None else np.nan))
    C = np.array(out, float)
    if len(C):
        nz = C[:, 0] != 0
        agree = np.mean(np.sign(C[nz, 0]) == np.sign(C[nz, 1])) * 100
        print(f"(3) CLUSTERS at rejection-setup turns (RTH turn windows): {len(C)} clusters, sign agreement {agree:.1f}% "
              f"({nz.sum()} with a nonzero true delta), Spearman {sp(C[:, 0], C[:, 1]):+.3f}")
        print(f"    true cluster delta signed by the turn (+ = with the reversal): median {np.median(C[:, 0]):+,.0f}; "
              f"share 'absorption' (against the reversal) {np.mean(C[nz, 0] < 0) * 100:.0f}%")
        print(f"    VERDICT: {'USABLE' if agree >= 75 else 'NOT usable'} for signing clusters (bar: >= 75%)")


if __name__ == "__main__":
    main()
