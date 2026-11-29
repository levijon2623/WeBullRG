"""
check_london_extreme.py -- PRE-REGISTERED 2026-11-28 (user: "Yes, please proceed with London-extreme"). Committed before
the holdout or either replication sample is read.

CLAIM (ICT / Market Profile lore, the user's International_Price_Study.txt): the London session sets the day's high or
low. explore_sessions.py found it the ONLY lore claim beating a random walk on ES discovery (odd months, 969 sessions):
17.6% of sessions vs 14.6% for a sign-flip walk; against the DRIFT-KEEPING bridge below 12.3% -> +5.4 pts [+3.0, +7.9].

DEFINITIONS (as explore_sessions): data lake/silver/futures-ohlcv-1m/{ES,NQ,RTY}.parquet (Databento, continuous by
volume). SESSION D = 18:00 ET on D-1 .. 16:59 ET on D; kept: >= 380 RTH minutes (09:30-15:59), >= 170 London minutes,
no contract roll inside, data from 18:05 at the latest. EVENT = the London window's (02:00-04:59 ET) high equals the
session's high OR its low equals the session's low.
NULL (primary, "bridge"): 100 paths per session; each 1-minute bar keeps the size of its open->close step, its gap from
the previous close and its high / low excursions, with the direction of the step and of the gap flipped at random; the
path is then tilted (the shortfall spread over the minutes in proportion to their size) so it ends exactly at the real
16:59 close -- the session's volatility clock AND its net move, with the timing left to chance. Secondary: the same
without the tilt (zero drift), reported only.
STATISTIC per sample: mean over sessions of (EVENT real - share of null paths with the EVENT), in points; 95% interval
by resampling sessions (2,000); one-sided p = share of resamples <= 0.
SAMPLES (each read ONCE, in this order):
  H  ES EVEN calendar months (the discovery holdout).          PASS = interval above 0.
  R1 NQ, every kept session (never opened).                    REPLICATED if its interval is above 0.
  R2 RTY, every kept session (never opened).                   REPLICATED if its interval is above 0.
VERDICT: PASS + both replicated = a fact about where the day's extremes form on US index futures; PASS + one = partial;
no PASS = nothing, whatever the replications show. Descriptive with each: London high vs low separately, by year.
MACHINERY (first, on ES ODD months -- discovery, already read -- a failure stops the run): M1 every bridge path ends at
the real close (|error| < 1e-9 in log); M2 one bridge path per session scored as if real, 20 times: mean statistic
within +-1.0 pt of 0; M3 the discovery number reproduces (+5.4 pts, within 0.5).
WHAT A PASS BUYS: a descriptive fact for the viewer / journal ("London's extreme holds as the day's extreme in ~1 in 6
sessions"), not a trading rule -- whether it is tradeable is a separate question.

RESULT (run once, 2026-11-28): machinery OK (M1 1.8e-15, M2 +0.01, M3 +5.35). H ES even months 968 sessions: 16.4% vs
bridge 12.1% -> +4.3 pts [+2.0, +6.6] PASS. R1 NQ 1,937: 14.7% vs 10.7% -> +4.0 [+2.4, +5.5] replicated. R2 RTY 1,833:
14.3% vs 11.0% -> +3.4 [+1.8, +4.9] replicated. Both sides (high / low ~ equal), positive in 23 of 24 ticker-years.
VERDICT: PASS + replicated 2 of 2 -- London's extreme holds as the day's extreme ~1 session in 6-7 vs ~1 in 9 by chance
(~+35%); on ~84% of sessions it does NOT hold. Descriptive fact; tradeability untested.

    python check_london_extreme.py      (writes _london_cache/RESULT.txt; refuses to run again)
"""
from __future__ import annotations

import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import explore_sessions as X                                       # noqa: E402  (sessions(), fill(), windows)

CACHE = os.path.join(ROOT, "_london_cache")
NPATH, NB = 100, 2000


def event(h, l):
    lo, hi = X.LON
    return float(h[lo:hi].max() >= h.max() or l[lo:hi].min() <= l.min())


def null_paths(o, h, l, c, rng, tilt=True):
    step = np.log(c / o)
    gap = np.log(o / np.r_[o[0], c[:-1]])
    up, dn = np.log(h / np.maximum(o, c)), np.log(np.minimum(o, c) / l)
    sg = rng.choice([-1.0, 1.0], (NPATH, X.N))
    gg = rng.choice([-1.0, 1.0], (NPATH, X.N))
    s_step, s_gap = sg * step, gg * gap
    if tilt:
        R = np.log(c[-1] / o[0])
        size = np.abs(gap) + np.abs(step)
        w = size / size.sum() if size.sum() else np.full(X.N, 1 / X.N)
        short = R - (s_step + s_gap).sum(1, keepdims=True)
        frac = np.abs(step) / np.maximum(size, 1e-12)
        s_step = s_step + short * w * frac
        s_gap = s_gap + short * w * (1 - frac)
    lc = np.log(o[0]) + np.cumsum(s_gap + s_step, 1)
    lo_ = lc - s_step
    hh = np.maximum(lo_, lc) + np.where(sg > 0, up, dn)
    ll = np.minimum(lo_, lc) - np.where(sg > 0, dn, up)
    return hh, ll, lc


def sample(S, keep, rng):
    rows = []
    for s, (O, H, L, C, V) in S.items():
        if not keep(s):
            continue
        o, h, l, c = X.fill(O, H, L, C)
        hh, ll, lc = null_paths(o, h, l, c, rng)
        hz, lz, _ = null_paths(o, h, l, c, rng, tilt=False)
        lo, hi = X.LON
        rows.append(dict(
            s=s, real=event(h, l),
            null=float(np.mean([event(hh[k], ll[k]) for k in range(NPATH)])),
            null0=float(np.mean([event(hz[k], lz[k]) for k in range(NPATH)])),
            pseudo=event(hh[0], ll[0]),
            hi=float(h[lo:hi].max() >= h.max()), lo=float(l[lo:hi].min() <= l.min()),
            nhi=float(np.mean(hh[:, lo:hi].max(1) >= hh.max(1))), nlo=float(np.mean(ll[:, lo:hi].min(1) <= ll.min(1))),
            end_err=float(np.max(np.abs(lc[:, -1] - np.log(c[-1]))))))
    return rows


def stat(rows, rng, key="real"):
    d = np.array([r[key] - r["null"] for r in rows])
    b = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(NB)])
    return d.mean() * 100, np.percentile(b, 2.5) * 100, np.percentile(b, 97.5) * 100, (1 + np.sum(b <= 0)) / (NB + 1)


def report(name, rows, rng, L):
    m, lo, hi, p = stat(rows, rng)
    r = np.mean([x["real"] for x in rows]) * 100
    n = np.mean([x["null"] for x in rows]) * 100
    n0 = np.mean([x["null0"] for x in rows]) * 100
    L.append(f"{name}: {len(rows)} sessions {rows[0]['s']} .. {rows[-1]['s']} | London sets the 24H extreme {r:.1f}% vs bridge "
             f"null {n:.1f}% (zero-drift null {n0:.1f}%) -> {m:+.1f} pts [{lo:+.1f}, {hi:+.1f}] p {p:.4f}"
             f"{'   INTERVAL ABOVE 0' if lo > 0 else ''}")
    L.append(f"    high side {np.mean([x['hi'] for x in rows]) * 100:.1f}% vs {np.mean([x['nhi'] for x in rows]) * 100:.1f}% | "
             f"low side {np.mean([x['lo'] for x in rows]) * 100:.1f}% vs {np.mean([x['nlo'] for x in rows]) * 100:.1f}%")
    yrs = sorted({x["s"].year for x in rows})
    L.append("    by year (real - null, pts): " + " ".join(
        f"{y} {np.mean([x['real'] - x['null'] for x in rows if x['s'].year == y]) * 100:+.1f}" for y in yrs))
    return lo > 0


def main():
    out = os.path.join(CACHE, "RESULT.txt")
    if os.path.exists(out):
        sys.exit(f"{out} exists -- run once")
    rng = np.random.default_rng(20261128)
    L = []
    ES = X.sessions("ES")
    disc = sample(ES, lambda s: s.month % 2 == 1, rng)
    m1 = max(r["end_err"] for r in disc)
    ps = []
    for _ in range(20):
        ps.append(stat([dict(r, pseudo=r["pseudo"]) for r in disc], rng, key="pseudo")[0])
        for r in disc:                                                   # a fresh pseudo-real path each round
            O, H, Lw, C, V = ES[r["s"]]
            o, h, l, c = X.fill(O, H, Lw, C)
            hh, ll, _ = null_paths(o, h, l, c, rng)
            r["pseudo"] = event(hh[0], ll[0])
    m2 = float(np.mean(ps))
    m3 = stat(disc, rng)[0]
    ok = m1 < 1e-9 and abs(m2) <= 1.0 and abs(m3 - 5.4) <= 0.5
    L.append(f"MACHINERY (ES odd months, discovery): M1 path end error {m1:.1e} | M2 pseudo-real mean {m2:+.2f} pts | "
             f"M3 discovery reproduces {m3:+.2f} pts -> {'OK' if ok else 'STOP'}")
    if not ok:
        print("\n".join(L))
        sys.exit("machinery failed -- nothing read")
    passed = report("H  ES EVEN months (holdout)", sample(ES, lambda s: s.month % 2 == 0, rng), rng, L)
    reps = 0
    for prod, tag in (("NQ", "R1 NQ (replication)"), ("RTY", "R2 RTY (replication)")):
        reps += report(tag, sample(X.sessions(prod), lambda s: True, rng), rng, L)
    L.append(f"VERDICT: {'PASS' if passed else 'NO PASS'} on the ES holdout; replicated on {reps} of 2 "
             f"({'a fact on US index futures' if passed and reps == 2 else 'partial' if passed and reps else 'nothing' if not passed else 'ES only'})")
    os.makedirs(CACHE, exist_ok=True)
    open(out, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
