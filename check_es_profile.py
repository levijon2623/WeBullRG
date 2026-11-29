"""
check_es_profile.py -- PRIOR-DAY VOLUME PROFILE LEVELS ON ES (user, 2026-11-29: indices for price discovery; agreed: ES
volume profile as the second re-test -- profile traders use ES volume; ours used ETF volume split over many venues).
PRE-REGISTERED 2026-11-29, committed before any level outcome below is computed on any session.

PRIOR WORK (all on ETF volume, all null): check_amt / check_amt_variants (prior-day POC / VA levels, open location, 80%
rule, IB, naked POC: 0 of 48 cells), check_multiweek_amt, check_poc_stack, check_wpoc_gate. ES 1-minute RTH returns
correlate +0.988 with SPY's (no lead at a minute), so the ONLY new ingredient is ES's own VOLUME locating the levels, plus
new years. TEST SAMPLE = sessions 2019-02-01 .. 2023-11-30 (never tested); 2023-12 .. 2026-11 reported only.

DATA lake/silver/futures-ohlcv-1m/ES.parquet via explore_sessions.sessions (session D = 18:00 D-1 .. 16:59 D, contract
rolls inside a session excluded). Pairs (P, D) = consecutive kept sessions, both with full RTH.
PROFILE of P's RTH (09:30-15:59): each 1-minute bar's volume spread evenly over its 0.25-point ticks low..high (1-minute
bars carry no volume at price -- the standard approximation). POC = the tick with the most volume (ties: nearest the
profile's middle). VALUE AREA: from the POC, repeatedly add the neighbouring tick (above or below) with more volume until
>= 70% of the volume -> VAL / VAH.
D = 0.10 x the 5-day ADR (mean 24H range of the 5 prior kept sessions).
FIRST TOUCH of a level L on D's RTH: the side is sign(D's 09:30 open - L); the first bar from 09:31 whose low <= L <= high
(a level the 09:30 bar already straddles is skipped). HOLD = after the touch, price moves D back to the approach side
before moving D through to the far side (both in one bar = neither); neither by 15:59 = left out.
RANDOM WALK: 50 paths per session -- D's 09:30 open fixed, each RTH minute keeps its open->close step, gap and high / low
excursions with a random direction (the real volatility clock, no direction). The same levels and rules on every path.
TESTS (pooled over sessions; statistic = real rate - random-walk rate, points; 95% CI from 2,000 resamples of sessions;
one-sided p = share <= 0):
  P1  POC first touch: HOLD rate.
  P2  VAH / VAL first touch (each edge from the side the open was on; both edges pooled): HOLD rate.
  P3  80% RULE: D opens outside [VAL, VAH]; re-entry = two consecutive 30-minute brackets (09:30-09:59, 10:00-10:29, ...)
      CLOSE inside the VA; outcome = trades to the opposite edge after the second bracket, by 15:59. Rate.
  PASS (each) = estimate > 0, CI above 0, Benjamini-Hochberg q < 0.10 over the three.
MACHINERY (before the verdict; a failure stops the run): M1 one random path per session scored as if real (20 rounds):
  every statistic within +-1.5 pts of 0; M2 the profile check -- POC inside [VAL, VAH] and the VA volume share 70-80% on
  every session.

DEVIATION (2026-11-29, after run 1 stopped at M1, BEFORE any real outcome was read): M1 as written (every one of 60
pseudo-real statistics within +-1.5 pts) was mis-specified -- one random path per session has a sampling sd of 1.8 /
2.2 / 3.0 pts (P2 / P1 / P3: ~940 / 500 / 250 events), so its MAX over 60 draws reaches 5-7 pts by chance. Measured on
random paths only: mean over 50 paths +0.00 / +0.01 / +0.02 -- no bias. M1 now checks the BIAS it was meant to catch:
the MEAN pseudo-real statistic over 50 paths within +-0.5 pts for each test. Tests, levels, rules and the pass rule
are unchanged.

RESULT (scored once 2026-11-29, after the deviation): machinery OK. ALL FAIL. P1 POC hold 53.9% vs random walk 53.9%
(n 503) -0.1 pts [-4.4, +4.4]; P2 VAH/VAL 53.1% vs 53.1% (n 979) -0.0 [-3.4, +2.9]; P3 80% rule 52.0% vs 50.1% (n 250)
+1.9 [-4.2, +8.4]. SEEN 2023-12+: +0.2 / +1.5 / +5.6 (n 152 for P3). ES's own volume locates levels that behave exactly
like any price at that distance; the '80% rule' traverses about half the time, as a random walk does.

    python check_es_profile.py      (writes _es_profile_cache/RESULT.txt; refuses to run again)
"""
from __future__ import annotations

import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import explore_sessions as X                                       # noqa: E402

OUT = os.path.join(ROOT, "_es_profile_cache", "RESULT.txt")
TEST = ("2019-02-01", "2023-11-30")
SEEN = ("2023-12-01", "2026-11-25")
NP, NB, TICK = 50, 2000, 0.25
R0, R1 = X.RTH


def profile(o, h, l, c, v):
    lo_t, hi_t = np.floor(l[R0:R1].min() / TICK), np.ceil(h[R0:R1].max() / TICK)
    n = int(hi_t - lo_t) + 1
    vol = np.zeros(n)
    for k in range(R0, R1):
        a, b = int(np.floor(l[k] / TICK) - lo_t), int(np.ceil(h[k] / TICK) - lo_t)
        vol[a:b + 1] += v[k] / (b - a + 1)
    poc = int(np.flatnonzero(vol == vol.max())[np.argmin(np.abs(np.flatnonzero(vol == vol.max()) - n / 2))])
    a = b = poc
    tot, acc = vol.sum(), vol[poc]
    while acc < 0.70 * tot and (a > 0 or b < n - 1):
        up = vol[b + 1] if b < n - 1 else -1
        dn = vol[a - 1] if a > 0 else -1
        if up >= dn:
            b += 1; acc += vol[b]
        else:
            a -= 1; acc += vol[a]
    px = lambda i: (lo_t + i) * TICK                               # noqa: E731
    return px(poc), px(a), px(b), acc / tot


def first_touch_hold(h, l, L, side, D):
    """None (no touch / neither) or True / False; h, l = RTH bars from 09:30 (index 0 = 09:30)."""
    if l[0] <= L <= h[0]:
        return None
    hit = np.flatnonzero((l[1:] <= L) & (h[1:] >= L))
    if not hit.size:
        return None
    t = hit[0] + 1
    if side > 0:                                                   # approached from above: back up = hold
        back, thru = np.flatnonzero(h[t:] >= L + D), np.flatnonzero(l[t:] <= L - D)
    else:
        back, thru = np.flatnonzero(l[t:] <= L - D), np.flatnonzero(h[t:] >= L + D)
    b0 = back[0] if back.size else 10 ** 9
    t0 = thru[0] if thru.size else 10 ** 9
    if b0 == t0:
        return None
    return bool(b0 < t0)


def eighty(h, l, c, op, val, vah):
    """None (no setup) or True / False: open outside the VA, two consecutive 30-min closes inside, then the far edge."""
    if val <= op <= vah:
        return None
    above = op > vah
    closes = [c[min(k * 30 + 29, len(c) - 1)] for k in range(13)]
    for k in range(12):
        if val <= closes[k] <= vah and val <= closes[k + 1] <= vah:
            start = (k + 2) * 30
            if start >= len(c):
                return None
            return bool(l[start:].min() <= val) if above else bool(h[start:].max() >= vah)
    return None


def rth_paths(o, h, l, c, rng, n):
    oo, hh, ll, cc = o[R0:R1], h[R0:R1], l[R0:R1], c[R0:R1]
    step = np.log(cc / oo); gap = np.log(oo / np.r_[oo[0], cc[:-1]])
    up, dn = np.log(hh / np.maximum(oo, cc)), np.log(np.minimum(oo, cc) / ll)
    sg = rng.choice([-1.0, 1.0], (n, len(step))); gg = rng.choice([-1.0, 1.0], (n, len(step)))
    lc = np.log(oo[0]) + np.cumsum(gg * gap + sg * step, 1)
    lo_ = lc - sg * step
    return (np.exp(np.maximum(lo_, lc) + np.where(sg > 0, up, dn)), np.exp(np.minimum(lo_, lc) - np.where(sg > 0, dn, up)),
            np.exp(lc))


def session_rows(S, rng):
    order = list(S)
    rngs = {s: np.nanmax(S[s][1]) - np.nanmin(S[s][2]) for s in S}
    out = []
    for k in range(6, len(order)):
        P, D = order[k - 1], order[k]
        if (D - P).days > 5:
            continue
        op_, hp, lp, cp = X.fill(*S[P][:4])
        poc, val, vah, share = profile(op_, hp, lp, cp, S[P][4])
        adr = float(np.mean([rngs[order[j]] for j in range(k - 5, k)]))
        od, hd, ld, cd = X.fill(*S[D][:4])
        Dd = 0.10 * adr
        h, l, c = hd[R0:R1], ld[R0:R1], cd[R0:R1]
        op = od[R0]
        lv = {"POC": poc, "VAH": vah, "VAL": val}

        def score(h, l, c):
            r = {"P1": first_touch_hold(h, l, poc, np.sign(op - poc), Dd)}
            p2 = [first_touch_hold(h, l, lv[e], np.sign(op - lv[e]), Dd) for e in ("VAH", "VAL") if op != lv[e]]
            r["P2"] = [x for x in p2 if x is not None]
            r["P3"] = eighty(h, l, c, op, val, vah)
            return r
        real = score(h, l, c)
        PH, PL, PC = rth_paths(od, hd, ld, cd, rng, NP)
        null = [score(PH[j], PL[j], PC[j]) for j in range(NP)]
        out.append(dict(D=D, real=real, null=null, share=share, poc_in=val <= poc <= vah))
    return out


def counts(rows, key, which="real", j=None):
    """per session (hits, n) for one test."""
    res = []
    for r in rows:
        x = r[which] if j is None else r["null"][j]
        if which == "null" and j is None:
            vals = [v for nn in r["null"] for v in (nn[key] if key == "P2" else [nn[key]]) if v is not None]
        else:
            vals = [v for v in (x[key] if key == "P2" else [x[key]]) if v is not None]
        res.append((sum(vals), len(vals)))
    return np.array(res, float)


def stat(real, null, idx=None):
    i = np.arange(len(real)) if idx is None else idx
    a, b = real[i], null[i]
    return (a[:, 0].sum() / a[:, 1].sum() - b[:, 0].sum() / b[:, 1].sum()) * 100 if a[:, 1].sum() and b[:, 1].sum() else np.nan


def bh(ps):
    ps = np.asarray(ps); n = len(ps); o = np.argsort(ps); q = np.empty(n); prev = 1.0
    for k, i in enumerate(o[::-1]):
        prev = min(prev, ps[i] * n / (n - k)); q[i] = prev
    return q


def main():
    if os.path.exists(OUT):
        sys.exit(f"{OUT} exists -- scored once")
    rng = np.random.default_rng(20261129)
    S = X.sessions("ES")
    rows = session_rows(S, rng)
    T = [r for r in rows if TEST[0] <= r["D"].isoformat() <= TEST[1]]
    SN = [r for r in rows if SEEN[0] <= r["D"].isoformat() <= SEEN[1]]
    L = [f"check_es_profile: TEST {len(T)} sessions {T[0]['D']} .. {T[-1]['D']}; SEEN {len(SN)}"]
    m2 = all(r["poc_in"] for r in rows) and all(0.70 <= r["share"] <= 0.80 for r in rows)
    m1 = {}
    for key in ("P1", "P2", "P3"):
        nu_ = counts(T, key, "null")
        m1[key] = float(np.nanmean([stat(counts(T, key, "null", j), nu_) for j in range(NP)]))
    ok = m2 and all(abs(v) <= 0.5 for v in m1.values())
    L.append(f"MACHINERY: M1 mean pseudo-real stat " + ", ".join(f"{k} {v:+.2f}" for k, v in m1.items()) +
             f" pts (deviation: mean, not max) | M2 profiles ok {m2} -> {'OK' if ok else 'STOP'}")
    if not ok:
        print("\n".join(L)); sys.exit("machinery failed -- nothing scored")
    res = []
    for key, lab in (("P1", "POC first touch HOLD"), ("P2", "VAH / VAL first touch HOLD"), ("P3", "80% rule: reaches the far edge")):
        re_, nu = counts(T, key), counts(T, key, "null")
        est = stat(re_, nu)
        b = np.array([stat(re_, nu, rng.integers(0, len(re_), len(re_))) for _ in range(NB)])
        lo, hi = np.nanpercentile(b, [2.5, 97.5])
        p = (1 + np.sum(b <= 0)) / (NB + 1)
        res.append((key, lab, est, lo, hi, p, re_[:, 0].sum() / re_[:, 1].sum() * 100, nu[:, 0].sum() / nu[:, 1].sum() * 100, int(re_[:, 1].sum())))
    q = bh([r[5] for r in res])
    for (key, lab, est, lo, hi, p, rr, nr, n), qq in zip(res, q):
        ps = est > 0 and lo > 0 and qq < 0.10
        L.append(f"{key} {lab:<34} real {rr:5.1f}% vs random walk {nr:5.1f}% (n {n}) -> {est:+.1f} pts [{lo:+.1f}, {hi:+.1f}] "
                 f"p {p:.3f} q {qq:.3f}  {'PASS' if ps else 'FAIL'}")
    L.append("-- SEEN 2023-12 .. 2026-11 (reported only)")
    for key in ("P1", "P2", "P3"):
        re_, nu = counts(SN, key), counts(SN, key, "null")
        L.append(f"   {key} real {re_[:, 0].sum() / re_[:, 1].sum() * 100:5.1f}% vs {nu[:, 0].sum() / nu[:, 1].sum() * 100:5.1f}% "
                 f"-> {stat(re_, nu):+.1f} pts (n {int(re_[:, 1].sum())})")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
