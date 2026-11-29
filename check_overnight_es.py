"""
check_overnight_es.py -- BIG OVERNIGHT MOVES AND THE OPEN, ON ES WITH THE FULL NIGHT (user, 2026-11-29: the indices
"lead in price discovery ... some of the tests would have been better suited for the indices"; agreed: the overnight
question first, because the ETF data was its weak point). PRE-REGISTERED 2026-11-29, committed before any outcome after
09:30 is computed on any night.

WHY A RE-TEST. check_overnight.py (11-25, SPY / QQQ / IWM) Q1 FAILED but was positive in all six reads (SPY +0.16 / +0.26,
QQQ +0.02 / +0.29, IWM +0.14 / +0.10) on ~150 big nights -- underpowered, consistent sign. Its night was SPY's 16:00-19:59 +
04:00-09:29 (no 20:00-04:00; ES's overnight extreme fell there on 18% of nights), on 1-minute ETF closes from 2023-12.
ES 1-minute bars (Databento, 2019-2026) give the FULL night and ~3.5 more years. ES and SPY 1-minute RTH returns correlate
+0.988 (no lead at 1 minute; 11-29), so 2023-12 .. 2026-11 nights are the SAME market moves already scored on SPY: they are
reported, never scored. The test sample is the NEW years only.

DATA lake/silver/futures-ohlcv-1m/ES.parquet (continuous by volume; ts_et). A night is dropped if the contract changes
between P's 15:59 bar and D's 10:30 bar (roll jumps 60-90 bp), or if D lacks 09:30 / 09:39 / 10:30 bars or P lacks 15:59.
NIGHT D (between RTH session P and RTH session D; all known by 09:29:59 on D) -- check_overnight's definitions on ES:
  C0  close of P's 15:59 bar.   E = P 16:00-16:59 + 18:00 (P) .. 09:29 (D), 1-minute closes (no 20:00-04:00 gap).
  s = +1 if max(E) - C0 >= C0 - min(E) else -1;  X = the extreme close of E in direction s.
  M = |X - C0| / C0;  z = M / median(M over the 20 prior nights).
  P0 = close of D's 09:29 bar;  F = (X - P0) / (X - C0)  (0 = still at the extreme, 1 = back to C0).
  BIG = z at or above the 66.67th percentile of z over the TEST sample (a predictor-only cut: top third, as on 11-25,
        recomputed because ES's full night measures M differently).   NO FADE = F < 1/3.
OUTCOME (ES RTH, as check_overnight): O = D's 09:30 open; S10 = close(09:39) - O;
  REV = -sign(S10) x (close(10:30) - close(09:39)) / median(|close(10:30) - close(09:39)| over the 20 prior sessions).
  > 0 = the 51 minutes after the shootout went AGAINST it. S10 == 0 -> REV = 0.

Q1 (confirmatory, the 11-25 primary unchanged): mean REV on BIG NO-FADE nights minus mean REV on NOT-BIG nights.
  TEST SAMPLE = nights 2019-02-01 .. 2023-11-30 (the first 20 nights feed the baselines), scored ONCE.
  PASS = estimate > 0 with the bootstrap 95% CI (2,000 resamples of nights) above 0.
  NULL CHECK first (a failure stops the run): random relabels of the same number of nights as BIG NO-FADE (200 draws) --
  the estimand must centre within +-0.05.
REPORTED, not scored: P(REV > 0) by group; the same estimand on 2023-12-01 .. 2026-11-25 (already seen through SPY);
  by year; nights whose extreme fell 20:00-04:00 (SPY's blind spot) vs the rest; gap fill (C0 touched 09:30-15:59) by night
  type (11-25: big no-fade 26-29% vs 61-77%); the shootout WITH the overnight move (sign(S10) = s) by group.

LOOKED AT BEFORE COMMIT (predictors only, no outcome): TEST 1,183 nights 2019-02-01 .. 2023-11-30, BIG cut z >= 1.244,
big 395 = no fade 248 / faded 147; extreme in 20:00-04:00 on 27% of nights. SEEN 731 nights, big 278 = 173 / 105.

RESULT (scored once 2026-11-29): null centre +0.045 (OK, but a small upward machinery tilt). Q1 TEST +0.172 [-0.098,
+0.458], 248 vs 788 nights -> FAIL. Big no-fade REV > 0 50.4% (a coin flip); the gap comes from ORDINARY nights' shootout
continuing slightly (mean REV -0.099), not big nights reversing (+0.072). SEEN 2023-12..2026-11 +0.240 [-0.124, +0.629].
By year +0.20 / +0.70 / -0.11 / -0.30 / +0.33. Positive in 8 of 8 reads across SPY / QQQ / IWM / ES, never significant:
at most a small effect (~0.15-0.2 of a typical 51-minute move), not a tradeable reversal. Gap fill: big no-fade 22% /
25% vs ~68-73% faded / ordinary (7 years, replicates 11-25; bigger gaps are farther -- largely geometry).

    python check_overnight_es.py      (writes _overnight_cache/RESULT-es.txt; refuses to run again)
"""
from __future__ import annotations

import os
import sys

import numpy as np
import polars as pl

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
OUT = os.path.join(ROOT, "_overnight_cache", "RESULT-es.txt")
TEST = ("2019-02-01", "2023-11-30")
SEEN = ("2023-12-01", "2026-11-25")


def load():
    x = pl.read_parquet("lake/silver/futures-ohlcv-1m/ES.parquet").with_columns(
        d=pl.col("ts_et").dt.date(), m=pl.col("ts_et").dt.hour().cast(pl.Int32) * 60 + pl.col("ts_et").dt.minute().cast(pl.Int32))
    return x.sort("ts_et")


def nights(x):
    """one row per RTH day D with its night variables and outcome inputs (predictors and outcomes computed together;
    the outcome is only READ in score())."""
    by = {d: g for (d,), g in x.group_by("d")}
    days = sorted(d for d, g in by.items() if g.filter((pl.col("m") >= 570) & (pl.col("m") < 960)).height >= 380)
    rows = []
    for i in range(1, len(days)):
        P, D = days[i - 1], days[i]
        gp, gd = by[P], by[D]
        # the night: P 16:00-16:59 + every bar from 18:00 after P (incl. calendar days between) .. D 09:29
        night = x.filter((pl.col("ts_et") > pl.lit(f"{P} 15:59:00").str.to_datetime().dt.replace_time_zone("America/New_York"))
                         & (pl.col("ts_et") < pl.lit(f"{D} 09:30:00").str.to_datetime().dt.replace_time_zone("America/New_York")))
        c0 = gp.filter(pl.col("m") == 959)
        dd = {m: v for m, v in zip(gd["m"].to_list(), gd["close"].to_list())}
        op = gd.filter(pl.col("m") == 570)
        if not c0.height or not op.height or night.height < 300 or any(k not in dd for k in (569, 579, 630)):
            continue
        ids = set(night["instrument_id"].to_list()) | {c0["instrument_id"][0]} | set(gd.filter(pl.col("m") <= 630)["instrument_id"].to_list())
        if len(ids) > 1:
            continue
        C0 = float(c0["close"][0])
        E = night["close"].to_numpy()
        up, dn = E.max() - C0, C0 - E.min()
        s = 1 if up >= dn else -1
        X = E.max() if s > 0 else E.min()
        kx = int(np.argmax(E) if s > 0 else np.argmin(E))
        tx = night["ts_et"][kx]
        P0 = dd[569]
        rows.append(dict(D=D, s=s, M=abs(X - C0) / C0, F=(X - P0) / (X - C0) if X != C0 else 0.0,
                         blind=(tx.hour >= 20 or tx.hour < 4), O=float(op["open"][0]), c939=dd[579], c1030=dd[630], C0=C0,
                         rth_hi=float(gd.filter((pl.col("m") >= 570) & (pl.col("m") < 960))["high"].max()),
                         rth_lo=float(gd.filter((pl.col("m") >= 570) & (pl.col("m") < 960))["low"].min())))
    # baselines: z over the 20 prior nights; the 20-session median |10:30 - 09:39| move
    for i, r in enumerate(rows):
        prev = rows[max(0, i - 20):i]
        r["z"] = r["M"] / np.median([p["M"] for p in prev]) if len(prev) == 20 and np.median([p["M"] for p in prev]) > 0 else None
        mv = [abs(p["c1030"] - p["c939"]) for p in prev]
        r["unit"] = float(np.median(mv)) if len(prev) == 20 and np.median(mv) > 0 else None
    return [r for r in rows if r["z"] is not None and r["unit"] is not None]


def rev(r):
    s10 = r["c939"] - r["O"]
    return 0.0 if s10 == 0 else -np.sign(s10) * (r["c1030"] - r["c939"]) / r["unit"]


def estimand(R, cut):
    big = [rev(r) for r in R if r["z"] >= cut and r["F"] < 1 / 3]
    nb = [rev(r) for r in R if r["z"] < cut]
    return (np.mean(big) - np.mean(nb)) if big and nb else np.nan, len(big), len(nb)


def boot(R, cut, rng, nb=2000):
    R = list(R)
    out = []
    for _ in range(nb):
        pick = [R[i] for i in rng.integers(0, len(R), len(R))]
        out.append(estimand(pick, cut)[0])
    return np.nanpercentile(out, 2.5), np.nanpercentile(out, 97.5)


def main():
    if os.path.exists(OUT):
        sys.exit(f"{OUT} exists -- scored once")
    rng = np.random.default_rng(20261129)
    rows = nights(load())
    T = [r for r in rows if TEST[0] <= r["D"].isoformat() <= TEST[1]]
    S = [r for r in rows if SEEN[0] <= r["D"].isoformat() <= SEEN[1]]
    cut = float(np.percentile([r["z"] for r in T], 100 * 2 / 3))
    L = [f"check_overnight_es: {len(T)} TEST nights {T[0]['D']} .. {T[-1]['D']}; BIG = z >= {cut:.3f} (top third, predictors only)"]
    nbnf = sum(1 for r in T if r["z"] >= cut and r["F"] < 1 / 3)
    nulls = []
    for _ in range(200):
        lab = set(rng.choice(len(T), nbnf, replace=False).tolist())
        a = [rev(r) for i, r in enumerate(T) if i in lab]
        b = [rev(r) for i, r in enumerate(T) if i not in lab and r["z"] < cut]
        nulls.append(np.mean(a) - np.mean(b))
    nc = float(np.mean(nulls))
    L.append(f"NULL CHECK (random relabels of {nbnf} nights, 200 draws): centre {nc:+.3f} -> {'OK' if abs(nc) <= 0.05 else 'STOP'}")
    if abs(nc) > 0.05:
        print("\n".join(L)); sys.exit("null check failed -- nothing scored")
    est, nbig, nnb = estimand(T, cut)
    lo, hi = boot(T, cut, rng)
    L.append(f"Q1 TEST (2019-02 .. 2023-11): BIG NO-FADE {nbig} nights vs NOT-BIG {nnb}: REV difference {est:+.3f} [{lo:+.3f}, {hi:+.3f}]"
             f" -> {'PASS' if est > 0 and lo > 0 else 'FAIL'}")
    def grp(R):
        g = {"big no-fade": [r for r in R if r["z"] >= cut and r["F"] < 1 / 3], "big faded": [r for r in R if r["z"] >= cut and r["F"] >= 1 / 3],
             "not big": [r for r in R if r["z"] < cut]}
        return g
    for lab, R in (("TEST", T), ("SEEN 2023-12..2026-11 (reported only)", S)):
        L.append(f"-- {lab}")
        if lab.startswith("SEEN"):
            e2, a2, b2 = estimand(R, cut)
            l2, h2 = boot(R, cut, rng)
            L.append(f"   same estimand: {e2:+.3f} [{l2:+.3f}, {h2:+.3f}] (big no-fade {a2}, not big {b2})")
        for g, rr in grp(R).items():
            if not rr:
                continue
            rv = np.array([rev(r) for r in rr])
            with_ = np.mean([np.sign(r["c939"] - r["O"]) == r["s"] for r in rr]) * 100
            fill = np.mean([(r["rth_lo"] <= r["C0"] <= r["rth_hi"]) for r in rr]) * 100
            L.append(f"   {g:<12} n {len(rr):4d} | mean REV {rv.mean():+.3f}, REV > 0 {np.mean(rv > 0) * 100:4.1f}% | shootout WITH "
                     f"the night {with_:4.1f}% | gap filled {fill:4.1f}%")
    yrs = sorted({r["D"].year for r in T})
    L.append("   TEST by year (estimand): " + " ".join(f"{y} {estimand([r for r in T if r['D'].year == y], cut)[0]:+.2f}" for y in yrs))
    for b, lab in ((True, "extreme set 20:00-04:00 (SPY's blind spot)"), (False, "extreme set outside 20:00-04:00")):
        R = [r for r in T if r["blind"] == b or r["z"] < cut]
        e3, a3, _ = estimand(R, cut)
        L.append(f"   {lab}: estimand {e3:+.3f} (big no-fade {a3})")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
