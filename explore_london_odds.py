"""
explore_london_odds.py -- CONDITIONAL odds that the overnight extreme holds, by WHO set it and HOW FAR it is at 09:30
(user, 2026-11-28: "look into the conditional odds ... adding the London Extremes wouldn't hurt as context", after
check_london_extreme PASSED + replicated). DESCRIPTIVE, ES ODD months (discovery) only.

At 09:30 the overnight high (ONH, 18:00-09:29) was set in one window: ASIA 18:00-01:59 (incl. 18-19), LONDON 02:00-04:59 or
NY PRE 05:00-09:29 (the ONL likewise). Per session and side: DIST = |level - 09:30 open| / the 5-day ADR (mean 24H
range of the 5 prior kept sessions). HOLD = the level is never exceeded 09:30-16:59 (it stays the session's extreme).
RANDOM WALK: 100 paths that keep the real path to 09:29 and, from 09:30, each minute's size with a random direction
(zero drift) -- the odds a level at that distance survives the day's own RTH volatility by chance.

    python explore_london_odds.py
"""
from __future__ import annotations

import os

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
import explore_sessions as X                                       # noqa: E402

rng = np.random.default_rng(31)
BUCKETS = [(0, 0.05), (0.05, 0.10), (0.10, 0.20), (0.20, 0.35), (0.35, 9)]
WIN = {"Asia": (0, X.LON[0]), "London": X.LON, "NY pre": (X.LON[1], X.RTH[0])}


def collect(prod="ES", keep=lambda s: s.month % 2 == 1):
    """two rows (high, low) per kept session: who set the overnight extreme, its distance (ADR units), hold, rw odds."""
    S = X.sessions(prod)
    order = list(S)
    rngs = {s: np.nanmax(S[s][1]) - np.nanmin(S[s][2]) for s in S}
    rows = []
    for k, s in enumerate(order):
        if not keep(s) or k < 5:
            continue
        adr = float(np.mean([rngs[order[j]] for j in range(k - 5, k)]))
        O, H, L, C, V = S[s]
        o, h, l, c = X.fill(O, H, L, C)
        r0 = X.RTH[0]
        onh, onl = h[:r0].max(), l[:r0].min()
        wh = next(w for w, (a, b) in WIN.items() if h[a:b].size and h[a:b].max() >= onh)
        wl = next(w for w, (a, b) in WIN.items() if l[a:b].size and l[a:b].min() <= onl)
        op = o[r0]
        # random-walk RTH paths from the real 09:30 open
        step = np.log(c[r0:] / o[r0:]); gap = np.log(o[r0:] / np.r_[c[r0 - 1], c[r0:-1]])
        up, dn = np.log(h[r0:] / np.maximum(o[r0:], c[r0:])), np.log(np.minimum(o[r0:], c[r0:]) / l[r0:])
        n = len(step)
        sg = rng.choice([-1.0, 1.0], (100, n)); gg = rng.choice([-1.0, 1.0], (100, n))
        lc = np.log(c[r0 - 1]) + np.cumsum(gg * gap + sg * step, 1)
        lo_ = lc - sg * step
        hh = np.exp(np.maximum(lo_, lc) + np.where(sg > 0, up, dn)).max(1)
        ll = np.exp(np.minimum(lo_, lc) - np.where(sg > 0, dn, up)).min(1)
        rows.append(dict(side="high", win=wh, dist=(onh - op) / adr, hold=bool(h[r0:].max() <= onh),
                         rw=float(np.mean(hh <= onh)), above=op <= onh))
        rows.append(dict(side="low", win=wl, dist=(op - onl) / adr, hold=bool(l[r0:].min() >= onl),
                         rw=float(np.mean(ll >= onl)), above=op >= onl))
    return rows


def main():
    rows = collect("ES")
    print(f"ES discovery (odd months): {len(rows) // 2} sessions; per side, the overnight extreme at 09:30 by who set it")
    for w in WIN:
        sh = np.mean([r["win"] == w for r in rows]) * 100
        print(f"  set in {w:<7} {sh:4.1f}% of overnight extremes")
    print("\nP(the overnight extreme HOLDS as the session's extreme through 16:59), by distance from the 09:30 open "
          "(5-day ADR units)\n  real % (random walk %, n)")
    hdr = "  {:<10}".format("set in") + "".join(f"{f'{a:.2f}-{b:.2f}' if b < 9 else f'>= {a:.2f}':>20}" for a, b in BUCKETS) + f"{'all':>20}"
    print(hdr)
    for w in WIN:
        cells = []
        for a, b in BUCKETS + [(-9, 99)]:
            g = [r for r in rows if r["win"] == w and a <= r["dist"] < b and r["above"]]
            cells.append(f"{np.mean([r['hold'] for r in g]) * 100:5.1f} ({np.mean([r['rw'] for r in g]) * 100:4.1f}, {len(g):3d})" if len(g) >= 15 else f"{'n ' + str(len(g)):>18}")
        print(f"  {w:<10}" + "".join(f"{x:>20}" for x in cells))
    print("\n  by side, London-set only:")
    for sd in ("high", "low"):
        cells = []
        for a, b in BUCKETS + [(-9, 99)]:
            g = [r for r in rows if r["win"] == "London" and r["side"] == sd and a <= r["dist"] < b and r["above"]]
            cells.append(f"{np.mean([r['hold'] for r in g]) * 100:5.1f} ({np.mean([r['rw'] for r in g]) * 100:4.1f}, {len(g):3d})" if len(g) >= 15 else f"{'n ' + str(len(g)):>18}")
        print(f"  {sd:<10}" + "".join(f"{x:>20}" for x in cells))
    g = [r for r in rows if r["above"]]
    real = np.array([r["hold"] for r in g], float); rw = np.array([r["rw"] for r in g])
    lon = np.array([r["win"] == "London" for r in g])
    print(f"\n  excess over the random walk (real - rw, pts): London {np.mean(real[lon] - rw[lon]) * 100:+.1f} (n {lon.sum()}), "
          f"Asia {np.mean(real[np.array([r['win'] == 'Asia' for r in g])] - rw[np.array([r['win'] == 'Asia' for r in g])]) * 100:+.1f}, "
          f"NY pre {np.mean(real[np.array([r['win'] == 'NY pre' for r in g])] - rw[np.array([r['win'] == 'NY pre' for r in g])]) * 100:+.1f}")


if __name__ == "__main__":
    main()
