"""
explore_probability_expansion.py -- the user's "Probability Expansion" idea and its reverse, ODD months only
(user, 2026-12-05/06). LOCAL ONLY - never push Polymarket work (user, 2026-12-06).

UNDERDOG  buy a team priced 40-49c at the game start, rest a limit sell at u (51-60c), hold to settlement if
          it never fills ("doesn't take much to push the underdog into 50-60%, filling orders, regardless of who wins").
FAVORITE  the reverse: buy a team priced 51-59c, rest the sell at u (62-78c). Same as selling the underdog and
          buying it back lower.

DATA      _polymarket_cache/prices.jsonl (collect_polymarket_games.py): minute price series -1h..+6h around
          gameStartTime. Games with volume >= $200k only (below that the minute series shows fills no trade made;
          at >= $200k it UNDERSTATES real fills by ~3 pts -- see memory cleanbot-polymarket-data). ODD calendar months
          (UTC month of the game start) only; the even months are the holdout and are not read here.
ENTRY     p = last minute price at or before gameStartTime.
FILL      in-game minute high >= u before resolution (first print >= 0.99 or <= 0.01, else +6h).
P&L/share u - p if filled, else settlement (1 / 0 from outcomePrices) - p. HOLD = settlement - p.
NULL      a fair (martingale) price touches u before 0 with probability p / u, and every rule here has expected
          value 0 before costs. EXCESS = fill rate - mean(p / u).
COSTS     exit = resting limit = maker = no fee. Entry: (a) maker at p, no fee; (b) taker at p + 0.5c half-spread plus
          fee = 0.05 x p x (1 - p) per share -- ASSUMED formula (feeSchedule gives rate 0.03-0.05, exponent 1,
          taker only); confirm before any lock.
STOPS     reported shape only: a stop at s (underdog 0.30 / 0.35, favorite 0.40 / 0.45) exits at s if touched first.
Intervals: resampling game DAYS (2,000). Calibration: the same rules on the 300-game trade sample, minute vs trades.

Usage: python explore_probability_expansion.py
"""
from __future__ import annotations

import datetime as dt
import json
from collections import defaultdict

import numpy as np

CACHE = "_polymarket_cache"
VMIN = 2e5
FEE_RATE, HALF_SPREAD = 0.05, 0.005
RULES = {"UNDERDOG": ((0.40, 0.50), np.round(np.arange(0.51, 0.605, 0.01), 2), (0.30, 0.35)),
         "FAVORITE": ((0.51, 0.60), np.round(np.arange(0.62, 0.785, 0.01), 2), (0.40, 0.45))}


def sides(path=f"{CACHE}/prices.jsonl", months="odd", vmin=VMIN, ids=None):
    out = []
    for line in open(path):
        g = json.loads(line)
        if ids is not None and g["id"] not in ids:
            continue
        if float(g["volume"] or 0) < vmin or not all(g["hist"]):
            continue
        t0 = g["t0"]
        day = dt.datetime.fromtimestamp(t0, dt.timezone.utc).date()
        if months == "odd" and day.month % 2 == 0:
            continue
        if months == "even":
            raise SystemExit("even months are the holdout")
        won = [float(x) for x in json.loads(g["outcomePrices"])]
        if sorted(won) != [0.0, 1.0]:
            continue
        for i in (0, 1):
            h = g["hist"][i]
            pre = [p for t, p in h if t <= t0]
            ing = [(t, p) for t, p in h if t > t0]
            if not pre or len(ing) < 30:
                continue
            end = next((t for t, p in ing if p >= 0.99 or p <= 0.01), t0 + 6 * 3600)
            path_ = np.array([p for t, p in ing if t <= end])
            out.append(dict(id=g["id"], oi=i, league=g["league"], day=day, year=day.year, p=pre[-1], win=won[i],
                            path=path_))
    return out


def trade(s, u, stop=None):
    """P&L per share and whether the sell filled, walking the in-game path."""
    for x in s["path"]:
        if x >= u:
            return u - s["p"], True
        if stop is not None and x <= stop:
            return stop - s["p"], False
    return s["win"] - s["p"], False


def boot_days(days, vals, rng, n=2000):
    ud = sorted(set(days))
    g = defaultdict(list)
    for d, v in zip(days, vals):
        g[d].append(v)
    arr = [np.array(g[d]) for d in ud]
    bs = [np.concatenate([arr[j] for j in rng.integers(0, len(arr), len(arr))]).mean() for _ in range(n)]
    return np.percentile(bs, [2.5, 97.5])


def table(S, name, rng):
    (lo, hi), levels, stops = RULES[name]
    T = [s for s in S if lo <= s["p"] < hi]
    days = [s["day"] for s in T]
    p = np.array([s["p"] for s in T])
    hold = np.array([s["win"] - s["p"] for s in T])
    taker = HALF_SPREAD + FEE_RATE * p * (1 - p)
    print(f"\n{'=' * 104}\n{name}: {len(T)} sides priced {lo:.2f}-{hi - 0.01:.2f} at the start ({len(set(days))} days), "
          f"mean p {p.mean():.3f}")
    hl, hh = boot_days(days, hold, rng)
    print(f"  HOLD to settlement: win rate {np.mean([s['win'] for s in T]):.1%} vs priced {p.mean():.1%}  "
          f"P&L {hold.mean() * 100:+.2f}c [{hl * 100:+.2f}, {hh * 100:+.2f}]")
    print(f"  {'sell':>5} {'fill':>6} {'p/u':>6} {'excess':>7} {'P&L maker':>10} {'95% (days)':>18} {'P&L taker':>10}")
    for u in levels:
        r = [trade(s, u) for s in T]
        pnl = np.array([x[0] for x in r]); fill = np.array([x[1] for x in r])
        null = np.mean(p / u)
        l2, h2 = boot_days(days, pnl, rng)
        print(f"  {u:5.2f} {fill.mean():6.1%} {null:6.1%} {(fill.mean() - null) * 100:+6.1f}p {pnl.mean() * 100:+9.2f}c "
              f"[{l2 * 100:+6.2f}, {h2 * 100:+6.2f}] {(pnl - taker).mean() * 100:+9.2f}c")
    mid = levels[len(levels) // 2]
    print(f"  stops at sell {mid:.2f}: " + "  ".join(
        f"stop {st:.2f} P&L {np.mean([trade(s, mid, st)[0] for s in T]) * 100:+.2f}c" for st in stops))
    print("  by league (sell %.2f): " % mid + "  ".join(
        f"{lg} n{sum(s['league'] == lg for s in T)} "
        f"{np.mean([trade(s, mid)[0] for s in T if s['league'] == lg]) * 100:+.2f}c"
        for lg in ("MLB", "NHL", "NBA", "CFB", "NFL", "WNBA") if any(s["league"] == lg for s in T)))
    print("  by year  (sell %.2f): " % mid + "  ".join(
        f"{y} n{sum(s['year'] == y for s in T)} {np.mean([trade(s, mid)[0] for s in T if s['year'] == y]) * 100:+.2f}c"
        for y in sorted({s["year"] for s in T})))


def calibration():
    """Same rules on the 300-game trade sample (all months, all volumes >= $200k): minute path vs trade path."""
    tr = {json.loads(l)["id"]: json.loads(l) for l in open(f"{CACHE}/trades.jsonl")}
    S = [s for s in sides(months="all", ids=set(tr))]
    print(f"\n{'=' * 104}\nCALIBRATION on the trade sample (>= $200k, all months): minute path vs actual trades")
    for name, ((lo, hi), levels, _) in RULES.items():
        diffs = []
        for s in S:
            if not lo <= s["p"] < hi:
                continue
            g = tr[s["id"]]
            t0 = g["t0"]
            # rebuild the trade path for this side: trades on the same outcome index, in time order
            oi = s["oi"]
            tp = np.array([pr for ts, pr, sz, sd, o, tx in g["trades"] if o == oi and ts > t0])
            if len(tp) == 0:
                continue
            u = levels[len(levels) // 2]
            m_pnl = trade(s, u)[0]
            t_pnl = trade(dict(s, path=tp), u)[0]
            diffs.append(m_pnl - t_pnl)
        d = np.array(diffs)
        print(f"  {name} sell {levels[len(levels) // 2]:.2f}: n {len(d)}  minute P&L - trade P&L mean {d.mean() * 100:+.2f}c  "
              f"(nonzero {np.mean(d != 0):.0%})")


def main():
    rng = np.random.default_rng(20261206)
    S = sides()
    print(f"ODD months, volume >= ${VMIN / 1e3:.0f}k: {len(S)} sides, {len({s['id'] for s in S})} games")
    for name in RULES:
        table(S, name, rng)
    calibration()


if __name__ == "__main__":
    main()
