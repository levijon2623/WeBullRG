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
          fee = 0.0695 x p x (1 - p) per share. CONFIRMED 12-06: Polymarket US "Fee = Θ x C x p x (1 - p)", taker
          only, Θ = 0.0695 for all API traders (0.11 retail tier 1), rounded to $0.01 per trade
          (docs.polymarket.us/fees, effective 2026-11-25; 70% API taker rebate until 2026-12-31). International:
          C x 0.05 x p x (1 - p), sports taker only (docs.polymarket.com/trading/fees).
STOPS     reported shape only: a stop at s (underdog 0.30 / 0.35, favorite 0.40 / 0.45) exits at s if touched first.
Intervals: resampling game DAYS (2,000). Calibration: the same rules on the 300-game trade sample, minute vs trades.

REFERENCE (odd months, TRADE paths, >= $200k, mis-anchored starts dropped; 2026-12-06) -- the baseline every context
idea must beat. Not tested; the even months stay untouched until one locked check runs the base rules + the best
context variants together. Dropped: games whose first play (collect_game_context.py) is > 30 min from Polymarket's
gameStartTime (postponed / delayed / suspended-and-resumed: 144 of 4,605, CFB 9%); first play normally lands
1-11 min after the listed start (MLB ~1, NHL ~9, NBA ~11).
  UNDERDOG (n 2,243, mean p 0.452, 352 days)
    R1 user's rule, sell 0.55, no runner : fill 78.8% vs p/u 82.2%;  P&L maker -1.60c [-2.46, -0.70], taker -3.81c
    R2 sell 0.58, 50% runner             : P&L maker +0.35c (sell 0.58 alone -0.84c [-1.84, +0.16]), taker ~ -1.9c
    R3 hold to settlement                : win 46.8% vs priced 45.2%;  P&L +1.55c [-0.44, +3.54]
    underdogs that touch the sell win 3-4 pts more than the sell price (59.0% at 0.55, 61.2% at 0.58)
  FAVORITE (n 2,024, mean p 0.552)
    sell 0.70                            : fill 76.1% vs 78.9%;  P&L maker -1.66c [-2.89, -0.44], taker -3.87c;
                                           touched-0.70 favorites win 69.7% (no follow-through); stop 0.45 +0.75c
  (before the start-time drop: R1 -1.46c, R2 +0.41c, R3 +1.48c, favorite -1.52c)

Usage: python explore_probability_expansion.py            (minute paths)
       python explore_probability_expansion.py --trades   (trade paths: own prints + 1 - other side, the real fills)
"""
from __future__ import annotations

import datetime as dt
import json
import sys
from collections import defaultdict

import numpy as np

CACHE = "_polymarket_cache"
VMIN = 2e5
FEE_RATE, HALF_SPREAD = 0.0695, 0.005    # Polymarket US API taker coefficient (docs.polymarket.us/fees, 2026-11-25)
RULES = {"UNDERDOG": ((0.40, 0.50), np.round(np.arange(0.51, 0.605, 0.01), 2), (0.30, 0.35)),
         "FAVORITE": ((0.51, 0.60), np.round(np.arange(0.62, 0.785, 0.01), 2), (0.40, 0.45))}


def bad_starts(limit_min=30):
    """Games whose first play (MLB Stats API / ESPN wallclock, collect_game_context.py) is more than `limit_min`
    minutes from Polymarket's gameStartTime: postponements, delays, suspended-and-resumed games (12-06: 144 of 4,605,
    CFB 9%). Their entry price and in-game window are mis-anchored, so they are dropped."""
    import os
    mk = {}
    for line in open(f"{CACHE}/markets.jsonl"):
        m = json.loads(line)
        mk[m["id"]] = m["gameStartTime"]
    bad = set()
    for lg in ("mlb", "nhl", "nba", "nfl", "cfb", "wnba"):
        fn = f"{CACHE}/context_{lg}.jsonl"
        if not os.path.exists(fn):
            continue
        for line in open(fn):
            r = json.loads(line)
            if r["plays"]:
                s0 = mk[r["id"]].replace("+00", "+00:00").replace(" ", "T")
                off = min(p[0] for p in r["plays"]) - dt.datetime.fromisoformat(s0).timestamp()
                if abs(off) > limit_min * 60:
                    bad.add(r["id"])
    return bad


BAD = None


def sides(path=f"{CACHE}/prices.jsonl", months="odd", vmin=VMIN, ids=None):
    global BAD
    if BAD is None:
        BAD = bad_starts()
    out = []
    for line in open(path):
        g = json.loads(line)
        if ids is not None and g["id"] not in ids:
            continue
        if g["id"] in BAD:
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


def trade_sides(S):
    """Swap each side's minute path for its TRADE path: in-game prints on its own token plus 1 - prints on the
    other token (a resting sell of A at u also fills against a sell of B at 1 - u), in time order, up to resolution."""
    tr = {}
    for line in open(f"{CACHE}/trades_all.jsonl"):
        r = json.loads(line)
        tr[r["id"]] = r
    out = []
    for s in S:
        r = tr.get(s["id"])
        if r is None:
            continue
        t0 = r["t0"]
        seq = sorted((ts, pr if o == s["oi"] else 1 - pr) for ts, pr, sz, sd, o, tx in r["trades"] if ts > t0)
        if not seq:
            continue
        path = []
        for ts, x in seq:
            path.append(x)
            if x >= 0.99 or x <= 0.01:
                break
        out.append(dict(s, path=np.array(path)))
    return out


def trade_table(T0, name, rng):
    (lo, hi), levels, stops = RULES[name]
    T = [s for s in T0 if lo <= s["p"] < hi]
    days = [s["day"] for s in T]
    p = np.array([s["p"] for s in T])
    taker = HALF_SPREAD + FEE_RATE * p * (1 - p)
    print(f"\n{'=' * 104}\n{name} on TRADES: {len(T)} sides ({len(set(days))} days), mean p {p.mean():.3f}")
    print(f"  {'sell':>5} {'fill':>6} {'p/u':>6} {'excess':>7} {'P&L maker':>10} {'95% (days)':>18} {'cons +1c':>9} "
          f"{'taker':>8} | {'won|filled':>10} {'run 25%':>8} {'run 50%':>8}")
    for u in levels:
        r = [trade(s, u) for s in T]
        pnl = np.array([x[0] for x in r]); fill = np.array([x[1] for x in r])
        cons = np.array([trade(s, u + 0.01)[0] if not trade(s, u + 0.01)[1] else u - s["p"] for s in T])
        null = np.mean(p / u)
        l2, h2 = boot_days(days, pnl, rng)
        won_f = np.mean([s["win"] for s, f in zip(T, fill) if f])
        settle = np.array([s["win"] - s["p"] for s in T])
        run = {f_: np.where(fill, (1 - f_) * pnl + f_ * settle, pnl).mean() for f_ in (0.25, 0.5)}
        print(f"  {u:5.2f} {fill.mean():6.1%} {null:6.1%} {(fill.mean() - null) * 100:+6.1f}p {pnl.mean() * 100:+9.2f}c "
              f"[{l2 * 100:+6.2f}, {h2 * 100:+6.2f}] {cons.mean() * 100:+8.2f}c {(pnl - taker).mean() * 100:+7.2f}c | "
              f"{won_f:10.1%} {run[0.25] * 100:+7.2f}c {run[0.5] * 100:+7.2f}c")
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


def main():
    rng = np.random.default_rng(20261206)
    S = sides()
    print(f"ODD months, volume >= ${VMIN / 1e3:.0f}k: {len(S)} sides, {len({s['id'] for s in S})} games")
    if "--trades" in sys.argv:
        T = trade_sides(S)
        print(f"trade paths for {len(T)} sides")
        for name in RULES:
            trade_table(T, name, rng)
        return
    for name in RULES:
        table(S, name, rng)
    calibration()


if __name__ == "__main__":
    main()
