"""
check_ndelta_tail.py -- PRE-REGISTERED 2026-12-05 (user: "Lock and run the net delta test"), committed BEFORE the ETF even
months are read for this question.

CLAIM (explore_obv_trendday addendum, ETF odd months, seen): on days when the morning's cumulative OPTIONS NET DELTA
(UW net-prem-ticks `net_delta`, 09:30-10:59) is extreme against its own recent history -- |z| >= 2, z = (today - mean) /
sd of the same window over the 60 PRIOR sessions -- the underlying keeps moving in the z's direction for the rest of the
day: odd months |z| >= 2 +0.102 ATR [+0.006, +0.199], n 92.

SAMPLE   SPY / QQQ / IWM, EVEN calendar months 2023-12 .. 2026-10 (net-prem history ends 2026-11-13), ticker-sessions
         with a 60-session z (>= 40 prior sessions present) and an 11:00 / 15:55 bar. Read ONCE.
EVENT    |z| >= 2 at 11:00 (z from the prior 60 sessions, current session excluded).
OUTCOME  sign(z) x (15:55 close - 10:59 close) / ATR20 (mean RTH range of the 20 prior sessions) -- explore_obv_trendday's
         DIR target, signed by the z.
PRIMARY  mean OUTCOME over all events, three tickers pooled; 95% interval by resampling SESSIONS (2,000, seed 20261204).
         PASS = the whole interval ABOVE 0.
REPORTED, not tested: z >= +2 and z <= -2 separately, by ticker, the morning-agreement share, the efficiency ratio on
         event days vs others, and the same rule on net premium (the bot's flow) for comparison.
MACHINERY (first; a failure stops the run) the same code on the ODD months reproduces |z| >= 2: n 92, mean +0.102 (+-0.005).
WHAT A PASS BUYS: an "options net delta z" readout on the viewer at 11:00, and a candidate input for the bot's day
  selection -- each with its own forward check.

RESULT (run once, 2026-12-05): machinery OK (odd n 92, +0.102). EVEN months 1,109 ticker-sessions (371 sessions):
  PRIMARY net delta |z| >= 2: n 51, -0.021 ATR [-0.142, +0.101] -> FAIL. z >= +2 -0.035 (n 19), z <= -2 -0.013 (n 32);
  SPY +0.076 / QQQ -0.033 / IWM -0.123; agrees with the morning move 63%; efficiency ratio 0.048 vs 0.060; net premium
  |z| >= 2 +0.053 [-0.060, +0.171]. The odd-month tail was noise; morning options flow extremes say nothing about the
  rest of the day.

    python check_ndelta_tail.py      (writes _cue_cache/ndelta_tail_RESULT.txt; refuses to run twice)
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from explore_obv_trendday import CACHE, netprem

RESULT = os.path.join("_cue_cache", "ndelta_tail_RESULT.txt")
SEED = 20261204


def zframe():
    Z = []
    for tk in ("SPY", "QQQ", "IWM"):
        NP = netprem(tk).sort_index()
        for k, lab in (("net_delta", "zND"), ("net_premium", "zNP")):
            s = NP[k].astype(float)
            mu = s.shift(1).rolling(60, min_periods=40).mean()
            sd = s.shift(1).rolling(60, min_periods=40).std()
            Z.append(pd.DataFrame({"tk": tk, "day": s.index, "var": lab, "z": ((s - mu) / sd).values}))
    return pd.concat(Z).pivot_table(index=["tk", "day"], columns="var", values="z").reset_index()


def events(d, col):
    e = d[d[col].abs() >= 2].copy()
    e["out"] = np.sign(e[col]) * e["DIR"]
    return e


def boot(e, rng):
    days = sorted(e.day.unique())
    g = {x: e.out.to_numpy()[(e.day == x).to_numpy()] for x in days}
    arr = [g[x] for x in days]
    bs = [np.concatenate([arr[j] for j in rng.integers(0, len(arr), len(arr))]).mean() for _ in range(2000)]
    return np.percentile(bs, [2.5, 97.5])


def main():
    if os.path.exists(RESULT):
        raise SystemExit(f"{RESULT} exists -- this test is read ONCE.")
    lines = []

    def say(s=""):
        print(s, flush=True); lines.append(s)
    df = pd.read_pickle(CACHE).merge(zframe(), on=["tk", "day"], how="inner").dropna(subset=["zND", "DIR"])
    rng = np.random.default_rng(SEED)
    odd = df[df.day.map(lambda x: x.month % 2 == 1)]
    m = events(odd, "zND")
    ok = len(m) == 92 and abs(m.out.mean() - 0.102) <= 0.005
    say(f"MACHINERY odd months |z|>=2: n {len(m)} mean {m.out.mean():+.3f}  (expected n 92, +0.102)  {'OK' if ok else 'FAILED'}")
    if not ok:
        os.makedirs("_cue_cache", exist_ok=True); open(RESULT, "w").write("\n".join(lines) + "\n")
        return
    ev = df[df.day.map(lambda x: x.month % 2 == 0)]
    say(f"\nEVEN months: {len(ev)} ticker-sessions with a z ({ev.day.nunique()} sessions)")
    e = events(ev, "zND")
    lo, hi = boot(e, rng)
    say(f"PRIMARY net delta |z| >= 2: n {len(e)}  mean {e.out.mean():+.3f} ATR [{lo:+.3f}, {hi:+.3f}]  "
        f"-> {'PASS' if lo > 0 else 'FAIL'}")
    say("\nreported, not tested:")
    for lab, s in (("z >= +2", e[e.zND >= 2]), ("z <= -2", e[e.zND <= -2])):
        if len(s) >= 5:
            l2, h2 = boot(s, rng)
            say(f"   {lab:10} n {len(s):>3}  {s.out.mean():+.3f} [{l2:+.3f}, {h2:+.3f}]")
    for tk in ("SPY", "QQQ", "IWM"):
        s = e[e.tk == tk]
        say(f"   {tk:10} n {len(s):>3}  {s.out.mean():+.3f}")
    say(f"   agrees with the morning move: {np.mean(np.sign(e.zND) == np.sign(e.MOVE)) * 100:.0f}%;  efficiency ratio event "
        f"days {e.ER.mean():.3f} vs others {ev[ev.zND.abs() < 2].ER.mean():.3f}")
    p = events(ev, "zNP")
    if len(p) >= 5:
        l3, h3 = boot(p, rng)
        say(f"   net PREMIUM |z| >= 2 (comparison): n {len(p)}  {p.out.mean():+.3f} [{l3:+.3f}, {h3:+.3f}]")
    say(f"   scale: mean |rest-of-day| {ev.DIR.abs().mean():.3f} ATR")
    os.makedirs("_cue_cache", exist_ok=True)
    open(RESULT, "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
