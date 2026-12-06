"""
check_pe_holdout.py -- LOCKED even-month holdout for the Probability Expansion context study (user, 2026-12-06).
LOCAL ONLY (never push Polymarket work). Read ONCE; never retune after it runs.

Discovery was on ODD months (pe_features.py, explore_pe_extremes.py, explore_probability_expansion.py). This reads the
EVEN months once. Games from 2026-12-07 on are an untouched forward tier and are excluded.

DATA      Polymarket closed moneylines, >= $200k traded, start not mis-anchored (bad_starts: first play > 30 min off the
          listed start), game-state timeline + catalyst events (collect_game_context.py), trade paths = own prints +
          (1 - other side's prints) after the first play, up to resolution.
EDGE60    win - the last print within 60 s after the touch (cents): did holding past the touch beat a realistic sale?
DRIVEN    the side's margin moved its way within 120 s before the touch (NBA / WNBA: a 4-point run in 180 s) or a
          catalyst within 120 s (opponent penalty, injury, pitching change); FLOW = none of these. For drops, mirrored:
          margin moved against the side, or own penalty / own injury / own pitcher pulled.

HYPOTHESES (one-sided, day-block bootstrap 5,000, Benjamini-Hochberg q = 0.05 across H1-H6; PASS = BH-significant)
  H1  underdog (0.40 <= p < 0.50 at the listed start), first print >= 0.58, DRIVEN:        mean edge60 > 0
  H2  favorite (0.51 <= p < 0.60), first print >= 0.70, FLOW:                               mean edge60 < 0
  H3  underdog 0.58 touches in the last third of the game: mean edge60 DRIVEN - FLOW        > 0
  H4  in-game first drops to <= 0.30 / 0.20 / 0.15 / 0.10 (pooled), DRIVEN:                  mean edge60 < 0
  H5  same drops, FLOW:                                                                     mean edge60 > 0
  H6  pregame sides 0.10 <= p < 0.50 at the listed start (minute series, all >= $200k games): mean (win - p) > 0
STRATEGIES (reported with 95% CIs, not pass/fail)
  S1  buy the H1 underdog at the 60-s price as a taker (half spread 0.5c + fee 0.0695 p(1-p), no rebate), hold
  S2  after an H2 touch, buy the OTHER side at 1 - 60-s price as a taker, hold
  Benchmarks on the user's entry (underdog bought at p, maker; resting sell 0.58 filled on a print >= 0.59; unfilled ->
  settlement): B1 sell 100% at 0.58 | B2 hold all | B3 50% runner | C runner only on DRIVEN fills (runner = settlement)
BREAKDOWNS  every hypothesis and strategy by sport (hockey / baseball / basketball / football) and league -- comparison
            only; pass/fail is the pooled number. Also 2025 vs 2026.
MACHINERY   the same code on ODD months must reproduce the exploration (H1 +2.8, H2 -5.5, H3 +6.8 vs -11.8, H6 > 0).

RESULT 2026-12-06 (even months, read once; machinery reproduced the odd months exactly):
  H1 -0.12c [-3.15, +2.88]  FAIL  (score-driven underdog continuation did not replicate; odd was +2.79)
  H2 -2.92c [-6.60, +0.54]  FAIL  (right sign, p .049, misses BH)
  H3 +11.0c [-2.5, +24.3]   FAIL  (driven +6.0 vs flow -5.0; right sign, p .048, misses BH)
  H4 -1.16c [-2.38, +0.08]  FAIL  (right sign, p .035, misses BH)
  H5 +2.17c [+0.75, +3.54]  PASS  (flow drops to <= 0.30 bounce; positive in every sport and league; odd was +0.82 ns)
  H6 +1.55c [+0.10, +2.96]  FAIL  (p .0178 vs BH .0167; pregame 0.10-0.50 sides win more than priced, both samples)
  S1 -2.20c [-5.2, +0.8]; S2 +1.01c [-2.4, +4.7]; user's rule B1 sell 0.58 -1.37c [-2.53, -0.19] (negative in BOTH
  samples); B2 hold +0.54; B3 50% runner -0.41; C conditional runner -0.39.
  Verdict: the score/flow runner idea is spent; one survivor, H5 (flow drops revert), for the forward tier.

    python -X utf8 check_pe_holdout.py --machinery    (odd months only)
    python -X utf8 check_pe_holdout.py                (machinery, then the one-time even-month read)
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from explore_probability_expansion import FEE_RATE, HALF_SPREAD
import pe_features
import explore_pe_extremes

SPORT = explore_pe_extremes.SPORT
NBOOT, Q = 5000, 0.05


def cost(p):
    return HALF_SPREAD + FEE_RATE * p * (1 - p)


def day_boot(df, col, n=NBOOT, seed=20261206):
    d = df[["day", col]].dropna()
    by = {k: v[col].values for k, v in d.groupby("day")}
    days = np.array(list(by))
    rng = np.random.default_rng(seed)
    out = np.empty(n)
    for b in range(n):
        v = np.concatenate([by[k] for k in rng.choice(days, len(days))])
        out[b] = v.mean()
    return out


def diff_boot(a, b, n=NBOOT, seed=20261206):
    """mean(a.edge) - mean(b.edge), resampling days jointly."""
    A = {k: v.edge.values for k, v in a.groupby("day")}
    B = {k: v.edge.values for k, v in b.groupby("day")}
    days = np.array(sorted(set(A) | set(B)))
    rng = np.random.default_rng(seed)
    out = np.empty(n)
    for i in range(n):
        pick = rng.choice(days, len(days))
        va = [A[k] for k in pick if k in A]; vb = [B[k] for k in pick if k in B]
        out[i] = np.concatenate(va).mean() - np.concatenate(vb).mean()
    return out


def sets(months):
    df = pe_features.build(months)
    D = explore_pe_extremes.build_drops(months)
    G = explore_pe_extremes.build_pregame(months)
    df["sport"] = df.league.map(SPORT)
    U = df[df.p < 0.50]; F = df[df.p >= 0.51]
    t = U[U.u58_touch == True].copy()
    t["edge"] = (t.win - t.u58_px_60s) * 100
    t["driven"] = t.u58_cause != "FLOW"
    f = F[F.u70_touch == True].copy()
    f["edge"] = (f.win - f.u70_px_60s) * 100
    f["driven"] = f.u70_cause != "FLOW"
    D = D.copy(); D["edge"] = (D.win - D.px60) * 100
    G = G[(G.p >= 0.10) & (G.p < 0.50)].copy(); G["edge"] = (G.win - G.p) * 100
    late = t[t.u58_prog >= 2 / 3]
    H = {
        "H1": (t[t.driven], +1), "H2": (f[~f.driven], -1),
        "H3": ((late[late.driven], late[~late.driven]), +1),
        "H4": (D[D.cause == "DRIVEN"], -1), "H5": (D[D.cause == "FLOW"], +1), "H6": (G, +1),
    }
    # strategies
    s1 = t[t.driven].copy(); s1["pnl"] = (s1.win - s1.u58_px_60s - cost(s1.u58_px_60s)) * 100
    s2 = f[~f.driven].copy(); q = 1 - s2.u70_px_60s
    s2["pnl"] = ((1 - s2.win) - q - cost(q)) * 100
    u = U.copy()
    fill = (u.u58_touch == True) & (u.u58_strict == True)
    drv = u.u58_cause.fillna("FLOW") != "FLOW"
    w, p = u.win, u.p
    u["B1"] = np.where(fill, 0.58 - p, w - p) * 100
    u["B2"] = (w - p) * 100
    u["B3"] = np.where(fill, 0.5 * (0.58 - p) + 0.5 * (w - p), w - p) * 100
    u["C"] = np.where(fill & drv, 0.5 * (0.58 - p) + 0.5 * (w - p), np.where(fill, 0.58 - p, w - p)) * 100
    S = {"S1": (s1, "pnl"), "S2": (s2, "pnl"), "B1 sell 0.58": (u, "B1"), "B2 hold all": (u, "B2"),
         "B3 50% runner": (u, "B3"), "C conditional runner": (u, "C")}
    return H, S


def evaluate(H, S, label):
    print(f"\n================ {label} ================")
    rows = []
    for k, (data, sign) in H.items():
        if k == "H3":
            a, b = data
            bt = diff_boot(a, b)
            est, n = a.edge.mean() - b.edge.mean(), f"{len(a)}/{len(b)}"
            extra = f"driven {a.edge.mean():+.2f} vs flow {b.edge.mean():+.2f}"
        else:
            bt = day_boot(data, "edge")
            est, n, extra = data.edge.mean(), str(len(data)), ""
        pval = float(np.mean(bt * sign <= 0))
        lo, hi = np.percentile(bt, [2.5, 97.5])
        rows.append(dict(h=k, n=n, est=est, lo=lo, hi=hi, p=pval, extra=extra))
    R = pd.DataFrame(rows).sort_values("p").reset_index(drop=True)
    m = len(R)
    R["bh_crit"] = [(i + 1) / m * Q for i in range(m)]
    passed = R.p <= R.bh_crit
    k_max = passed[::-1].idxmax() if passed.any() else -1
    R["PASS"] = [i <= k_max for i in range(m)]
    R = R.sort_values("h")
    for _, r in R.iterrows():
        print(f"  {r.h}  n={r.n:>9s}  {r.est:+6.2f}c  95% [{r.lo:+.2f}, {r.hi:+.2f}]  one-sided p={r.p:.4f}  "
              f"BH crit {r.bh_crit:.4f}  {'PASS' if r.PASS else 'FAIL'}  {r.extra}")
    print("\n  strategies (cents per share, 95% day-bootstrap CI):")
    for k, (data, col) in S.items():
        bt = day_boot(data, col)
        lo, hi = np.percentile(bt, [2.5, 97.5])
        print(f"   {k:22s} n={len(data):5d}  {data[col].mean():+6.2f}c  [{lo:+.2f}, {hi:+.2f}]")
    print("\n  breakdowns (mean c, n):")
    for k, (data, sign) in H.items():
        if k == "H3":
            a, b = data
            parts = []
            for s in sorted(set(a.sport) | set(b.sport)):
                A, B = a[a.sport == s], b[b.sport == s]
                parts.append(f"{s} {A.edge.mean():+.1f}/{B.edge.mean():+.1f} ({len(A)}/{len(B)})")
            print(f"   {k} by sport (driven/flow): " + ", ".join(parts))
            continue
        for by in ("sport", "league", "year"):
            g = data.groupby(by).edge.agg(["mean", "size"])
            print(f"   {k} by {by:6s}: " + ", ".join(f"{i} {r['mean']:+.1f} ({int(r['size'])})" for i, r in g.iterrows()))
    for k in ("S1", "S2"):
        data, col = S[k]
        g = data.groupby("league")[col].agg(["mean", "size"])
        print(f"   {k} by league: " + ", ".join(f"{i} {r['mean']:+.1f} ({int(r['size'])})" for i, r in g.iterrows()))
    return R


if __name__ == "__main__":
    H, S = sets("odd")
    evaluate(H, S, "MACHINERY CHECK: ODD months (must reproduce the exploration)")
    h1 = H["H1"][0].edge.mean(); h2 = H["H2"][0].edge.mean()
    ok = abs(h1 - 2.79) < 0.3 and abs(h2 + 5.53) < 0.3
    print(f"\n  machinery {'OK' if ok else 'MISMATCH'} (H1 {h1:+.2f} vs +2.79, H2 {h2:+.2f} vs -5.53)")
    if "--machinery" in sys.argv or not ok:
        sys.exit(0 if ok else 1)
    H, S = sets("even")
    evaluate(H, S, "HOLDOUT: EVEN months (one-time read)")
