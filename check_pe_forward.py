"""
check_pe_forward.py -- LOCKED forward test of the one holdout survivor (H5) of the Probability Expansion study
(user, 2026-12-06). LOCAL ONLY (never push Polymarket work). Never retune.

WHAT      H5 from check_pe_holdout.py: an in-game first drop of a side to <= 0.30 / 0.20 / 0.15 / 0.10 (pooled) with
          no score and no adverse catalyst (own penalty / own injury / own pitcher pulled) in the prior 120 s
          (NBA / WNBA: no 4-point run against in 180 s) = FLOW drop. edge60 = win - last print within 60 s after the drop.
          Odd months +0.82c (ns), even-month holdout +2.17c [+0.75, +3.54] PASS.
SAMPLE    games with listed start >= 2026-12-07 (FORWARD), same filters as the holdout: Polymarket closed moneyline,
          >= $200k traded, a team priced 40-59c at the start, start not mis-anchored, timeline + events matched.
PRIMARY   F1  mean edge60 of FLOW drops > 0, one-sided day-block bootstrap (5,000), alpha 0.05.
SECONDARY (reported with 95% CIs, no pass/fail): F2 taker version -- buy at the 60-s price + half spread 0.5c + fee
          0.0695 p(1-p), hold to settlement; F3 maker version -- resting bid at the level, filled on a print <= level
          - 1c within 5 min, hold; the other holdout questions H1-H4, H6 as descriptive estimates; every row by sport,
          league and entry level.
WHEN      EARLY read (descriptive only, no verdict): first refresh on or after 2027-03-15.
          FINAL read: first refresh on or after 2027-06-15 with >= 1,500 forward study games; if fewer, wait until
          1,500 (power ~80% at the holdout's +2.2c; ~250 study games / month, Feb-Mar ~100).
REFRESH   (in order, all incremental except markets, which re-lists everything)
            python collect_polymarket_games.py markets ; ... prices ; ... trades_all
            python collect_game_context.py mlb | nhl | nba | nfl | cfb | wnba
            python collect_game_context.py events nhl nfl cfb mlb

    python -X utf8 check_pe_forward.py --early     (descriptive)
    python -X utf8 check_pe_forward.py             (final; refuses before 2027-06-15 or < 1,500 games)
"""
from __future__ import annotations

import datetime as dt
import sys

import numpy as np

from check_pe_holdout import day_boot, sets

EARLY, FINAL, MIN_GAMES = dt.date(2027, 3, 15), dt.date(2027, 6, 15), 1500


def ci(df, col):
    bt = day_boot(df, col)
    return df[col].mean(), *np.percentile(bt, [2.5, 97.5]), bt


def main():
    today = dt.date.today()
    early = "--early" in sys.argv
    if today < (EARLY if early else FINAL):
        sys.exit(f"locked: {'early' if early else 'final'} read not before {EARLY if early else FINAL}")
    H, S = sets("forward")
    D = H["H5"][0].copy()
    n_games = H["H6"][0].id.nunique()
    print(f"FORWARD sample: {n_games} games with a 10-50c pregame side; {D.id.nunique()} games with a FLOW drop; "
          f"{len(D)} FLOW drops; days {D.day.min()} .. {D.day.max()}")
    if not early and n_games < MIN_GAMES:
        sys.exit(f"final read needs >= {MIN_GAMES} games; have {n_games}. Refresh later.")
    m, lo, hi, bt = ci(D, "edge")
    p = float(np.mean(bt <= 0))
    verdict = "(early read: no verdict)" if early else ("PASS" if p < 0.05 else "FAIL")
    print(f"\nF1  FLOW-drop edge60 {m:+.2f}c  95% [{lo:+.2f}, {hi:+.2f}]  one-sided p={p:.4f}  {verdict}")
    D["tk"] = D.tk_hold * 100
    D["mk"] = D.mk_hold * 100
    for k, col in (("F2 taker, hold", "tk"), ("F3 maker bid, hold", "mk")):
        x = D.dropna(subset=[col])
        m, lo, hi, _ = ci(x, col)
        print(f"{k:20s} n={len(x)}  {m:+.2f}c  [{lo:+.2f}, {hi:+.2f}]   per $ {m / (x.L.mean() * 100):+.1%}")
    for by in ("sport", "league", "L", "phase"):
        g = D.groupby(by).agg(n=("edge", "size"), edge=("edge", "mean"), tk=("tk", "mean"))
        print(f"  by {by:6s}: " + ", ".join(f"{i} {r.edge:+.1f}/{r.tk:+.1f} ({int(r.n)})" for i, r in g.iterrows()))
    print("\n  descriptive (holdout questions, cents):")
    for k in ("H1", "H2", "H4", "H6"):
        d = H[k][0]
        m, lo, hi, _ = ci(d, "edge")
        print(f"   {k} n={len(d)}  {m:+.2f}  [{lo:+.2f}, {hi:+.2f}]")
    a, b = H["H3"][0]
    print(f"   H3 late driven {a.edge.mean():+.2f} (n {len(a)}) vs flow {b.edge.mean():+.2f} (n {len(b)})")
    for k in ("S1", "S2", "B1 sell 0.58", "B2 hold all"):
        d, col = S[k]
        m, lo, hi, _ = ci(d, col)
        print(f"   {k:14s} n={len(d)}  {m:+.2f}  [{lo:+.2f}, {hi:+.2f}]")


if __name__ == "__main__":
    main()
