"""
check_vwap_pin.py -- PRE-REGISTERED 2026-12-03 (user: "Yes to all"), committed BEFORE the even months are read.

CLAIM (explore_breach_patterns.py, odd months 2023-11..2026-11, seen): when session VWAP sits AT a whole-dollar strike
(within $0.10) and price crosses that strike for the 3rd or later time within 30 minutes, it reaches the next strike less
often than the same setup at non-strike levels -- the strike + VWAP coincidence PINS price. Odd months: NEXT 29.1% (n 525)
vs half-dollar 36.2% (n 508) and 27-cent 35.0% (n 483); and the follow-ups lean the same way (stall 22.5% vs 16-18%;
after a failure, RECLAIM 50% vs 41-43%). Found by looking through many cells -> this test is the real check.

DEFINITIONS -- explore_breach_patterns.py exactly as committed with this file (its path, smoothing, breach rule, outcome,
pattern, VWAP position, follow-ups); nothing re-tuned:
  path     15-second last-price bars of underlying_price on option prints (lake trades-core), trailing median of 3
  breach   of level L: the smoothed path reaches L +/- $0.10 after having been >= 5 bp on the other side since its last
           same-way breach of L; 09:45-15:30
  CELL     the breach is the 3rd+ breach (either way) of L within 30 min AND VWAP (minute bars, through the previous
           minute) is within $0.10 of L
  NEXT     within 30 min the path reaches the next level (L +/- $1) before falling back to L -/+ $0.30
  levels   STRIKE grid = whole dollars; PLACEBO = the half-dollar grid and the 27-cent grid, POOLED
SAMPLE   SPY, QQQ, IWM; EVEN calendar months 2023-12 .. 2026-10 (trades-core coverage), read ONCE.
PRIMARY  D = NEXT% (STRIKE cell) - NEXT% (PLACEBO cell). 95% interval by resampling SESSIONS (2,000).
         PASS = the whole interval below 0 (the strike + VWAP pins).
SECONDARY (reported with the primary, they say whether it is a pin):
  S1 share of cell breaches whose path is within $0.30 of L 30 min later: STRIKE - PLACEBO (pin -> > 0)
  S2 among cell breaches that fail BACK first, the share that RECLAIM L (+/- $0.10) within the next 30 min: STRIKE -
     PLACEBO (pin -> > 0)
  S3 the stall share (NEITHER within 30 min): STRIKE - PLACEBO
MACHINERY (first; a failure stops the run): M1 the odd-month numbers above reproduce from this code (STRIKE cell NEXT
  29.1% within 0.5 pt, n 525 +- 5). M2 on the even months, HALF cell vs 27-cent cell (two placebo grids against each
  other): interval must include 0 (the placebo levels agree with each other).
WHAT A PASS BUYS: a "PINNED" tag on the viewer when a strike and VWAP coincide during chop -- display, not a trading rule.

RESULT (run once, 2026-12-03): M1 OK (odd months reproduce: n 525, 29.1%). Even months 378 sessions, cell breaches STRIKE 451 /
  HALF 429 / OFF27 489; M2 OK (HALF vs OFF27 +3.4 pts [-2.9, +10.0]). PRIMARY: strike 37.0% vs placebo 37.4% -> -0.3 pts
  [-5.7, +5.4] -> FAIL. S1 within $0.30 at +30 min -2.2 [-7.8, +3.3]; S2 reclaim after a failure -2.5 [-11.4, +5.7]; S3 stall
  +1.7 [-3.3, +6.6] -- the odd-month "pin" was chance; a strike + VWAP coincidence behaves like any level + VWAP. No tag.

    python check_vwap_pin.py      (machinery, then the holdout once; writes _cue_cache/vwap_pin_RESULT.txt, refuses to rerun)
"""
from __future__ import annotations

import datetime as dt
import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
import explore_breach_patterns as E      # noqa: E402

RESULT = os.path.join("_cue_cache", "vwap_pin_RESULT.txt")
N_BOOT, SEED = 2000, 20261203


def rows_for(days):
    out = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for r in ex.map(E.one_day, days, chunksize=2):
            out += [x for x in r if x["grid"] != "NULL"]
    return pd.DataFrame(out)


def cell(df):
    return df[(df.vpos == "AT") & (df.cross >= 3)]


def rate(g, what):
    if what == "NEXT":
        return (g.out == "NEXT").mean()
    if what == "NEAR":
        return g.near30.mean()
    if what == "RECLAIM":
        b = g[g.f1 == "BACK"]
        return (b.f2 == "RECLAIM").mean() if len(b) else np.nan
    if what == "STALL":
        return (g.out == "NEITHER").mean()


def diff_ci(c, grid_a, grid_b, what, rng):
    a, b = c[c.grid.isin(grid_a)], c[c.grid.isin(grid_b)]
    d0 = rate(a, what) - rate(b, what)
    days = np.array(sorted(c.day.unique()))
    ia = {d: g for d, g in a.groupby("day")}
    ib = {d: g for d, g in b.groupby("day")}
    bs = []
    for _ in range(N_BOOT):
        pick = rng.choice(days, len(days))
        A = pd.concat([ia[d] for d in pick if d in ia]) if any(d in ia for d in pick) else a.iloc[:0]
        B = pd.concat([ib[d] for d in pick if d in ib]) if any(d in ib for d in pick) else b.iloc[:0]
        bs.append(rate(A, what) - rate(B, what))
    bs = np.array([x for x in bs if np.isfinite(x)])
    return d0, float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975)), len(a), len(b)


def main():
    if os.path.exists(RESULT):
        sys.exit(f"already run -- see {RESULT}")
    rng = np.random.default_rng(SEED)
    all_days = sorted(dt.date.fromisoformat(p.split("date=")[1][:10]) for p in glob.glob("lake/silver/trades-core/date=*"))
    all_days = [d for d in all_days if d <= dt.date(2026, 11, 13)]
    lines = []
    # M1 -- the odd-month discovery numbers reproduce
    odd = rows_for([d for d in all_days if d.month % 2 == 1])
    c = cell(odd)
    s_n, s_r = int((c.grid == "STRIKE").sum()), rate(c[c.grid == "STRIKE"], "NEXT") * 100
    ok1 = abs(s_r - 29.1) <= 0.5 and abs(s_n - 525) <= 5
    lines.append(f"M1 odd months: STRIKE cell n {s_n}, NEXT {s_r:.1f}% (expect 525 / 29.1) -> {'OK' if ok1 else 'FAIL'}")
    print(lines[-1], flush=True)
    if not ok1:
        sys.exit("machinery M1 failed -- stop")
    # the holdout
    even = rows_for([d for d in all_days if d.month % 2 == 0])
    c = cell(even)
    lines.append(f"HOLDOUT even months: {even.day.nunique()} sessions; cell breaches STRIKE {int((c.grid == 'STRIKE').sum())}, "
                 f"HALF {int((c.grid == 'HALF').sum())}, OFF27 {int((c.grid == 'OFF27').sum())}")
    d, lo, hi, na, nb = diff_ci(c, ["HALF"], ["OFF27"], "NEXT", rng)
    ok2 = lo <= 0 <= hi
    lines.append(f"M2 HALF vs OFF27 NEXT: {d * 100:+.1f} pts [{lo * 100:+.1f}, {hi * 100:+.1f}] -> {'OK' if ok2 else 'FAIL'}")
    if not ok2:
        lines.append("machinery M2 failed -- verdict withheld")
    for what, lab in (("NEXT", "PRIMARY NEXT% strike - placebo"), ("NEAR", "S1 within $0.30 at +30 min"),
                      ("RECLAIM", "S2 RECLAIM after a failure"), ("STALL", "S3 stall share")):
        d, lo, hi, na, nb = diff_ci(c, ["STRIKE"], ["HALF", "OFF27"], what, rng)
        ra, rb = rate(c[c.grid == "STRIKE"], what) * 100, rate(c[c.grid.isin(["HALF", "OFF27"])], what) * 100
        tag = ""
        if what == "NEXT":
            tag = " -> PASS (pins)" if (ok2 and hi < 0) else " -> FAIL"
        lines.append(f"{lab}: strike {ra:.1f}% vs placebo {rb:.1f}% -> {d * 100:+.1f} pts [{lo * 100:+.1f}, {hi * 100:+.1f}]{tag}")
    txt = "\n".join(lines)
    print(txt)
    open(RESULT, "w").write(f"run {dt.datetime.now():%Y-%m-%d %H:%M}\n" + txt + "\n")


if __name__ == "__main__":
    main()
