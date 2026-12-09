"""
check_cross9_holdout.py -- PRE-REGISTERED 2026-12-08 (user: "Please proceed" with the lock + run). Committed BEFORE any
holdout or replication sample is read. Run ONCE (writes _ema_stack_cache/CROSS9_RESULT.txt and refuses to run again).

CLAIM (explore_ema_cross9.py, ES odd months, discovery): once the 1-minute 5/9/21 stack is aligned, the FIRST time the
5 EMA crosses back through the 9 against the trend is a FALSE break (the trend resumes) more often than a random walk:
53.1% [51.8, 54.4] vs 48.8%; holding through it 15 min +0.39 bp vs -0.15. The standard IC + Lasso screen found no input
that sorts the events further (explore_cross9_ic.py) -- so the claim is a LEVEL, tested here as such. No retuning.

DEFINITIONS (explore_ema_cross9.events, unchanged): 1-minute bars of the futures session (lake/silver/futures-ohlcv-1m,
explore_sessions.sessions: 18:00 D-1 .. 16:59 D, roll sessions dropped), EMAs 5/9/21 from the session start. A LEG
starts when 5>9>21 (or mirrored) forms; it ends when the 9 crosses the 21. EVENT = in an up leg, the 5 crosses below
the 9 while 9 > 21 and the 21 still rises (mirrored down), at 09:30-15:29 ET. FIRST = the first such event of its leg.
TRUTH: from the event close, 1-sigma barriers (sigma = std of 1-min log returns over the prior 60 min) x sqrt(15);
FALSE break = the trend-side barrier is touched first within 15 min; decided = either barrier first (both in one
minute excluded). HOLD = +barrier / -barrier / the 15-min move if neither, in bp of price, trend direction.
NULL: 10 sign-flipped paths per session (each 1-minute bar keeps its size, its direction random; explore_ema_stack.flip)
run through the identical machinery. STATISTIC per sample: pooled FALSE-break share of FIRST events (real) minus the
pooled share over the session's 10 null paths, in points; interval by resampling sessions (2,000), real and null
resampled together; one-sided lower bound = 5th percentile.

SAMPLES (each read ONCE, in this order):
  H   ES EVEN calendar months, sessions before 2026-12-07 (the discovery holdout).
      PASS = lower bound > 0  AND  the HOLD statistic (real - null, bp) > 0.
  R1  NQ, every kept session before 2026-12-07 (never opened for this question).  REPLICATED if lower bound > 0.
  R2  RTY, every kept session before 2026-12-07.                                   REPLICATED if lower bound > 0.
VERDICT: PASS + both replicated = a fact about 1-min index futures; PASS + one = partial; no PASS = nothing, whatever the
replications show. Descriptive with each (not scored): every counter-cross, the 2nd+ ones, the 3-minute stack, by year.
MACHINERY (first, on ES ODD months -- discovery, already read; a failure stops the run before any sample is read):
  M1 the discovery real share of FIRST events reproduces (53.1%, within 0.2);
  M2 null path #0 scored as if real against null paths #1-9: statistic within +-1.0 pt of 0.
WHAT A PASS BUYS: a descriptive trading fact for the user's discretion ("on ES 1-min, don't close an aligned-stack
position on the first 5x9 counter-cross"), worth ~0.4 ES pt per occurrence in discovery -- not an automated rule.

RESULT (run once, 2026-12-08; _ema_stack_cache/CROSS9_RESULT.txt): machinery OK (M1 53.17%, M2 +0.68).
  H  ES even months, 968 sessions, 5,369 decided FIRST events: 52.43% vs random walk 49.94% -> +2.49 pts [+1.11, +3.85],
     one-sided lower +1.31; HOLD +0.182 bp -> PASS.
  R1 NQ 1,937 sessions: 51.40% vs 50.02% -> +1.38 [+0.39, +2.32] -> REPLICATED.
  R2 RTY 1,833 sessions: 50.46% vs 50.12% -> +0.34 [-0.72, +1.38] -> not replicated.
  VERDICT: PASS + replicated 1 of 2 (partial).
  Descriptive: ES even ALL crosses +2.30, LATER ones +2.01 (so "first" is not special -- matches the IC screen: it is
  a level for every 5x9 counter-cross on ES); ES even 3-min FIRST +3.26 [+1.10, +5.47]. BY YEAR (ES even FIRST):
  2019 +5.4, 2020 +3.0, 2021 +2.7, 2022 +4.8, 2023 +1.5, 2024 +2.3, 2025 -0.5, 2026 +0.0 -- FADED in the last two years.
  Size: HOLD +0.18 bp ~ 0.12 ES pt per occurrence.

    python -X utf8 check_cross9_holdout.py
"""
from __future__ import annotations

import datetime as dt
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import explore_sessions as X                                       # noqa: E402
import explore_ema_stack as E                                      # noqa: E402
from explore_ema_cross9 import events                              # noqa: E402

OUT = os.path.join(ROOT, "_ema_stack_cache", "CROSS9_RESULT.txt")
FWD = dt.date(2026, 12, 7)
NNULL, NB = 10, 2000
E.rng = np.random.default_rng(20261208)          # the flip() generator
rng = np.random.default_rng(20261209)


def tally(evs, first_only=True, tf=None):
    """-> (false, decided, hold_bp_sum, n) over events."""
    f = d = n = 0
    hs = 0.0
    for r in evs:
        if first_only is True and r["NTH"] != 1:
            continue
        if first_only == "later" and r["NTH"] == 1:
            continue
        r15 = r.get("r15")
        if r15 in (1, -1):
            d += 1
            f += r15 == 1
        if r15 is not None and np.isfinite(r15) and r15 != 2 and np.isfinite(r.get("hold", np.nan)):
            hs += 1e4 * r["hold"] / r["P"]
            n += 1
    return f, d, hs, n


def sample(S, keep, tf=1, pseudo=False):
    """per session: real and null tallies for FIRST / all / later."""
    rows = []
    for day, (O, H, L, C, V) in S.items():
        if not keep(day):
            continue
        o, h, l, c = X.fill(O, H, L, C)
        paths = [E.flip(o, h, l, c) for _ in range(NNULL)]
        real_path = paths[0] if pseudo else (o, h, l, c)
        nulls = paths[1:] if pseudo else paths
        ev_r = events(*real_path, V, tf, 930, 1290, 1290, 1.0, None)
        ev_n = [events(*p, V, tf, 930, 1290, 1290, 1.0, None) for p in nulls]
        rec = dict(day=day)
        for lab, fo in (("first", True), ("all", False), ("later", "later")):
            rec[f"r_{lab}"] = tally(ev_r, fo)
            tn = [tally(e, fo) for e in ev_n]
            rec[f"n_{lab}"] = tuple(sum(x[i] for x in tn) for i in range(4))
        rows.append(rec)
    return rows


def stat(rows, lab="first"):
    R = np.array([r[f"r_{lab}"] for r in rows], float)
    N = np.array([r[f"n_{lab}"] for r in rows], float)
    def s(Ri, Ni):
        return (100 * (Ri[:, 0].sum() / max(Ri[:, 1].sum(), 1) - Ni[:, 0].sum() / max(Ni[:, 1].sum(), 1)),
                Ri[:, 2].sum() / max(Ri[:, 3].sum(), 1) - Ni[:, 2].sum() / max(Ni[:, 3].sum(), 1))
    est, hold = s(R, N)
    idx = rng.integers(0, len(R), (NB, len(R)))
    bs = np.array([s(R[i], N[i])[0] for i in idx])
    share_r = 100 * R[:, 0].sum() / max(R[:, 1].sum(), 1)
    share_n = 100 * N[:, 0].sum() / max(N[:, 1].sum(), 1)
    return dict(est=est, lo5=float(np.percentile(bs, 5)), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)),
                hold=hold, real=share_r, null=share_n, n=int(R[:, 1].sum()), sessions=len(R))


def fmt(name, s):
    return (f"{name}: {s['sessions']} sessions, {s['n']} decided FIRST events: real {s['real']:.2f}% vs random walk "
            f"{s['null']:.2f}% -> {s['est']:+.2f} pts [95% {s['lo']:+.2f}, {s['hi']:+.2f}; one-sided lower {s['lo5']:+.2f}]; "
            f"HOLD real - null {s['hold']:+.3f} bp")


def main():
    if os.path.exists(OUT):
        sys.exit(f"{OUT} exists -- run once")
    L = []
    ES = X.sessions("ES")
    disc = sample(ES, lambda d: d.month % 2 == 1 and d < FWD)
    m1 = stat(disc)["real"]
    m2 = stat(sample(ES, lambda d: d.month % 2 == 1 and d < FWD, pseudo=True))["est"]
    ok = abs(m1 - 53.1) <= 0.2 and abs(m2) <= 1.0
    L.append(f"MACHINERY (ES odd months): M1 discovery FIRST real share {m1:.2f}% (53.1 +-0.2) | M2 pseudo-real {m2:+.2f} "
             f"pts (+-1.0) -> {'OK' if ok else 'STOP'}")
    print(L[-1], flush=True)
    if not ok:
        open(OUT, "w").write("\n".join(L) + "\nmachinery failed -- nothing read\n")
        sys.exit("machinery failed -- nothing read")
    H = sample(ES, lambda d: d.month % 2 == 0 and d < FWD)
    sH = stat(H)
    passed = sH["lo5"] > 0 and sH["hold"] > 0
    L.append(fmt("H  ES EVEN months (holdout)", sH) + f"  -> {'PASS' if passed else 'FAIL'}")
    print(L[-1], flush=True)
    reps = []
    for prod in ("NQ", "RTY"):
        S = X.sessions(prod)
        rows = sample(S, lambda d: d < FWD)
        s = stat(rows)
        reps.append(s["lo5"] > 0)
        L.append(fmt(f"R  {prod} all sessions (replication)", s) + f"  -> {'REPLICATED' if reps[-1] else 'not replicated'}")
        print(L[-1], flush=True)
        for lab in ("all", "later"):
            d_ = stat(rows, lab)
            L.append(f"     descriptive {prod} {lab}: real {d_['real']:.2f}% vs {d_['null']:.2f}% -> {d_['est']:+.2f} "
                     f"[{d_['lo']:+.2f}, {d_['hi']:+.2f}]; HOLD {d_['hold']:+.3f} bp")
    for lab in ("all", "later"):
        d_ = stat(H, lab)
        L.append(f"     descriptive ES even {lab}: real {d_['real']:.2f}% vs {d_['null']:.2f}% -> {d_['est']:+.2f} "
                 f"[{d_['lo']:+.2f}, {d_['hi']:+.2f}]; HOLD {d_['hold']:+.3f} bp")
    by = {}
    for r in H:
        by.setdefault(r["day"].year, []).append(r)
    L.append("     descriptive ES even FIRST by year: " + ", ".join(f"{y} {stat(v)['est']:+.1f} (n {stat(v)['n']})"
                                                               for y, v in sorted(by.items())))
    H3 = sample(ES, lambda d: d.month % 2 == 0 and d < FWD, tf=3)
    d3 = stat(H3)
    L.append(f"     descriptive ES even 3-min FIRST: real {d3['real']:.2f}% vs {d3['null']:.2f}% -> {d3['est']:+.2f} "
             f"[{d3['lo']:+.2f}, {d3['hi']:+.2f}]")
    verdict = ("PASS + replicated 2 of 2" if passed and all(reps) else
               "PASS + replicated 1 of 2 (partial)" if passed and any(reps) else
               "PASS, not replicated" if passed else "FAIL (nothing, whatever the replications show)")
    L.append(f"VERDICT: {verdict}")
    print("\n".join(L[-8:]))
    open(OUT, "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
