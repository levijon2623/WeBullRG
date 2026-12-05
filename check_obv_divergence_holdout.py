"""
check_obv_divergence_holdout.py -- PRE-REGISTERED 2026-12-05 (user: "Yes, lock and run it"), committed BEFORE the even
months are read for any OBV-divergence question.

CLAIM (explore_obv_divergence, odd months, seen): the classic OBV-divergence reading is backwards. A new 20-session
closing extreme that the RANGE-WEIGHTED OBV (Accumulation / Distribution: ((C-L)-(H-C))/(H-L) x volume, cumulative)
CONFIRMS reverses MORE over the next session than one it does not confirm -- mostly at lows (volume-backed pushes into
a new low bounce: a weeks-long cousin of the volume-climax reversal). Odd months, 1 session ahead: futures SIGNED
-0.219 [-0.441, -0.009], ETF -0.321 [-0.612, -0.100] (SIGNED > 0 = the classic reading).

DEFINITIONS (explore_obv_divergence, imported unchanged): daily RTH series; futures continuous front month with the
  roll-day gap replaced by that session's open-to-close return; new 20-session HIGH = close above the max of the prior
  19 closes (LOW mirror); CONFIRMED = RWOBV at or beyond its own prior-19 extreme, else DIVERGENT; forward z-return =
  log return over k sessions / (20-session daily return sd x sqrt(k)).
  SIGNED = mean over {HIGH, LOW} of [ -(div - conf) at highs, +(div - conf) at lows ] (> 0 = classic, < 0 = reverse).
SAMPLE   PRIMARY: ES / NQ / RTY, event sessions in EVEN calendar months 2019-02 .. 2026-10. Read ONCE.
PRIMARY  RWOBV, k = 1 session, SIGNED, three products pooled; 95% interval by resampling calendar MONTHS (2,000, seed
         20261204). PASS = the whole interval BELOW 0 (the reverse of the classic reading holds).
REPORTED, not tested: k = 5 and 10; the LOWS-only and HIGHS-only contrasts; classic OBV and VWAP-bucketed OBV on the
         same futures; the ETF even months (SPY / QQQ / IWM 2023-12 .. 2026-10, incl. options net delta) -- reported,
         not pooled, since they trade the same sessions as the futures from 2023-10.
MACHINERY (first; a failure stops the run) the same code on the ODD months reproduces futures RWOBV 1d SIGNED -0.219
         and ETF RWOBV 1d -0.321 (+-0.005).
WHAT A PASS BUYS: a "volume-backed new 20-day extreme" flag on the viewer (next-session reversal lean), and its own
  forward check before it touches any sizing or entry.

RESULT (run once, 2026-12-05): machinery OK (futures -0.219, ETF -0.321). FUTURES EVEN months 2019-02 .. 2026-10, 851
  RWOBV extreme events (623 highs, 228 lows): PRIMARY 1d SIGNED -0.122 [-0.448, +0.155] -> FAIL. Same (reverse) sign,
  not significant. Reported: 5d -0.202 [-0.412, +0.008]; lows-only divergent - confirmed 1d -0.165, 5d -0.312 [-0.637,
  +0.059]; highs +0.08 / +0.09; classic OBV 1d +0.083, VWOBV -0.001. ETF even months RWOBV -0.399 [-1.010, +0.174], OBV
  -0.152, VWOBV -0.248, NDELTA +0.349 (n 306, wide). VERDICT: the classic divergence reading is not supported anywhere;
  the reverse ("volume-backed extremes snap back") leans the same way but does not hold up. OBV divergence carries no
  reliable information either way at 1-10 sessions.

    python check_obv_divergence_holdout.py      (writes _cue_cache/obv_divergence_RESULT.txt; refuses to run twice)
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from explore_obv_divergence import CACHE, signals

RESULT = os.path.join("_cue_cache", "obv_divergence_RESULT.txt")
SEED = 20261204


def eff(sub, f):
    out = []
    for kind, sgn in (("HIGH", -1), ("LOW", 1)):
        a = sub[(sub.kind == kind) & sub["div"]][f]
        b = sub[(sub.kind == kind) & ~sub["div"]][f]
        if len(a) and len(b):
            out.append(sgn * (a.mean() - b.mean()))
    return np.mean(out) if out else np.nan


def contrast(sub, f, kind):
    a = sub[(sub.kind == kind) & sub["div"]][f]
    b = sub[(sub.kind == kind) & ~sub["div"]][f]
    return a.mean() - b.mean(), len(a), len(b)


def boot(sub, fn, rng, n=2000):
    um = np.unique(sub.month)
    grp = {m: sub[sub.month == m] for m in um}
    bs = [fn(pd.concat([grp[um[j]] for j in rng.integers(0, len(um), len(um))])) for _ in range(n)]
    return np.nanpercentile(bs, [2.5, 97.5])


def main():
    if os.path.exists(RESULT):
        raise SystemExit(f"{RESULT} exists -- this test is read ONCE.")
    lines = []

    def say(s=""):
        print(s, flush=True); lines.append(s)
    ev = signals(pd.read_pickle(CACHE))
    ev = ev[ev.kind.isin(["HIGH", "LOW"])].copy()
    ev["month"] = ev["day"].map(lambda d: d.year * 100 + d.month)
    odd = ev[ev["day"].map(lambda d: d.month % 2 == 1)]
    mf = eff(odd[(odd.asset == "FUT") & (odd["var"] == "RWOBV")].dropna(subset=["f1"]), "f1")
    me = eff(odd[(odd.asset == "ETF") & (odd["var"] == "RWOBV")].dropna(subset=["f1"]), "f1")
    ok = abs(mf + 0.219) <= 0.005 and abs(me + 0.321) <= 0.005
    say(f"MACHINERY odd months RWOBV 1d SIGNED: futures {mf:+.3f} (exp -0.219), ETF {me:+.3f} (exp -0.321)  "
        f"{'OK' if ok else 'FAILED'}")
    if not ok:
        os.makedirs("_cue_cache", exist_ok=True); open(RESULT, "w").write("\n".join(lines) + "\n")
        return
    rng = np.random.default_rng(SEED)
    even = ev[ev["day"].map(lambda d: d.month % 2 == 0)]
    F = even[(even.asset == "FUT") & (even["var"] == "RWOBV")].dropna(subset=["f1"])
    say(f"\nFUTURES EVEN months {F.day.min()} .. {F.day.max()}: {len(F)} RWOBV extreme events "
        f"({(F.kind == 'HIGH').sum()} highs, {(F.kind == 'LOW').sum()} lows)")
    e = eff(F, "f1"); lo, hi = boot(F, lambda s: eff(s, "f1"), rng)
    say(f"PRIMARY RWOBV 1d SIGNED {e:+.3f} [{lo:+.3f}, {hi:+.3f}]  -> {'PASS' if hi < 0 else 'FAIL'}")
    say("\nreported, not tested (futures even months):")
    for k in (1, 5, 10):
        f = f"f{k}"; S = F.dropna(subset=[f])
        if k > 1:
            e2 = eff(S, f); l2, h2 = boot(S, lambda s: eff(s, f), rng)
            say(f"   RWOBV {k:>2}d SIGNED {e2:+.3f} [{l2:+.3f}, {h2:+.3f}]")
        for kind in ("LOW", "HIGH"):
            d, na, nb = contrast(S, f, kind)
            l3, h3 = boot(S, lambda s: contrast(s, f, kind)[0], rng)
            say(f"   RWOBV {k:>2}d {kind:4} divergent - confirmed {d:+.3f} [{l3:+.3f}, {h3:+.3f}]  (div n{na}, conf n{nb})")
    for var in ("OBV", "VWOBV"):
        S = even[(even.asset == "FUT") & (even["var"] == var)].dropna(subset=["f1"])
        e3 = eff(S, "f1"); l4, h4 = boot(S, lambda s: eff(s, "f1"), rng)
        say(f"   {var:6} 1d SIGNED {e3:+.3f} [{l4:+.3f}, {h4:+.3f}]")
    say("\nETF even months (reported, not pooled):")
    for var in ("RWOBV", "OBV", "VWOBV", "NDELTA"):
        S = even[(even.asset == "ETF") & (even["var"] == var)].dropna(subset=["f1"])
        if len(S):
            e5 = eff(S, "f1"); l5, h5 = boot(S, lambda s: eff(s, "f1"), rng)
            say(f"   {var:6} 1d SIGNED {e5:+.3f} [{l5:+.3f}, {h5:+.3f}]  (n {len(S)})")
    os.makedirs("_cue_cache", exist_ok=True)
    open(RESULT, "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
