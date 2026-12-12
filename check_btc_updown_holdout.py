"""
check_btc_updown_holdout.py -- LOCKED HOLDOUT for the BTC Up/Down 5m "late near-certain side" rule (user, 2026-12-12: "lock the
rule, collect the holdout, and run it"). Written and committed BEFORE any even-month data was collected. Runs ONCE: it writes
check_btc_updown_holdout_RESULT.txt and refuses to run again. LOCAL ONLY (Polymarket work is never pushed).

ORIGIN  explore_btc_updown_highs.py on the ODD months (5m, 747 windows, 2026-03..11): a side's FIRST touch of 93 / 94 / 95c
        with <= 60 s left, held to resolution, no stop: +2.65 / +2.55 / +2.40 c per share after the taker fee (CIs > 0);
        stops only lowered EV.

DATA    5m BTC Up/Down windows of the EVEN calendar months, sampled exactly as the discovery sample was:
        python -X utf8 collect_btc_updown.py --months even --kinds 5m --n 150   (150 random windows per month, seeded)
        -> _btc_updown_cache/5m_even_{markets.jsonl,trades.parquet}. Windows with < 20 in-window trades are dropped (as in
        discovery). Price path = explore_btc_updown.paths (Up price per traded second; Down = 1 - Up).
RULE    for each window, each side, each level L in {0.93, 0.94, 0.95}: find the side's FIRST trade at price >= L. If that
        trade happens with <= 60 s left in the window, it is an ENTRY at price L, held to resolution:
        P&L = (1 if the side won else 0) - L - 0.05 x L x (1 - L)        (taker fee, Polymarket docs)
        A window can give up to 3 entries per side (overlapping levels, as in discovery).
PRIMARY mean P&L per entry pooled over the three levels; 95% day-block bootstrap (2,000 resamples, seed 20261212).
        PASS = the lower bound > 0. (Discovery pooled ~ +2.5c.)
SECONDARY (reported, not pass/fail): per level; entry at the touching trade's own price instead of L (realistic fill); win rate
        vs break-even; worst losing day.
M1      before reading the even months, the same code on the ODD months must reproduce discovery: 93 / 94 / 95c means within
        0.05c of +2.65 / +2.55 / +2.40 and entry counts 273 / 284 / 296. A failure stops the run (no even-month number shown).

    python -X utf8 check_btc_updown_holdout.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import polars as pl

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
import explore_btc_updown as B          # noqa: E402  (paths)

C = "_btc_updown_cache"
OUT = "check_btc_updown_holdout_RESULT.txt"
LEVELS = (0.93, 0.94, 0.95)
LEFT = 60
FEE = 0.05
SEED = 20261212
M1_TARGET = {0.93: (2.65, 273), 0.94: (2.55, 284), 0.95: (2.40, 296)}


def load(months):
    M = {}
    for l in open(f"{C}/5m_{months}_markets.jsonl"):
        m = json.loads(l)
        if m.get("status") == "ok":
            M[m["slug"]] = m
    T = pl.read_parquet(f"{C}/5m_{months}_trades.parquet").filter(pl.col("slug").is_in(list(M)))
    return M, B.paths(M, T)


def entries(M, P):
    rows = []
    for slug, (s, u) in P.items():
        m = M[slug]
        L = m["end"] - m["start"]
        day = m["start"] // 86400
        for side in ("Up", "Down"):
            px = u if side == "Up" else 1 - u
            won = float((m["winner"] == "Up") == (side == "Up"))
            for lv in LEVELS:
                hit = np.flatnonzero(px >= lv - 1e-9)
                if not len(hit) or L - s[hit[0]] > LEFT:
                    continue
                p_real = float(px[hit[0]])
                rows.append(dict(day=day, level=lv, won=won,
                                 pnl=won - lv - FEE * lv * (1 - lv),
                                 pnl_real=won - p_real - FEE * p_real * (1 - p_real)))
    return rows


def boot(v, d, nb=2000):
    rng = np.random.default_rng(SEED)
    v, d = np.asarray(v, float), np.asarray(d)
    ud = np.unique(d)
    sums = np.array([v[d == x].sum() for x in ud]); cnt = np.array([(d == x).sum() for x in ud])
    pk = rng.integers(0, len(ud), (nb, len(ud)))
    bs = sums[pk].sum(1) / cnt[pk].sum(1)
    return v.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def main():
    if os.path.exists(OUT):
        sys.exit(f"{OUT} exists -- the holdout has been read; it runs once.")
    lines = []
    M, P = load("odd")
    E = entries(M, P)
    ok = True
    for lv, (tgt, n) in M1_TARGET.items():
        g = [e["pnl"] for e in E if e["level"] == lv]
        got = np.mean(g) * 100
        good = abs(got - tgt) <= 0.05 and len(g) == n
        ok &= good
        lines.append(f"M1 odd {lv * 100:.0f}c: {got:+.2f}c n {len(g)} (target {tgt:+.2f}c n {n}) -> {'OK' if good else 'FAIL'}")
    if not ok:
        print("\n".join(lines)); sys.exit("M1 failed -- even months NOT read.")
    M, P = load("even")
    E = entries(M, P)
    days = sorted({M[s]["start"] // 86400 for s in P})
    lines.append(f"EVEN months: {len(P)} windows with trades, {len(days)} days, {len(E)} entries")
    v = [e["pnl"] for e in E]; d = [e["day"] for e in E]
    m, lo, hi = boot(v, d)
    verdict = "PASS" if lo > 0 else "FAIL"
    lines.append(f"PRIMARY pooled 93/94/95c, <= {LEFT} s left, hold: {m * 100:+.2f}c per share [{lo * 100:+.2f}, {hi * 100:+.2f}] -> {verdict}")
    for lv in LEVELS:
        g = [e for e in E if e["level"] == lv]
        if not g:
            continue
        mm, l2, h2 = boot([e["pnl"] for e in g], [e["day"] for e in g])
        wr = np.mean([e["won"] for e in g]) * 100
        lines.append(f"  {lv * 100:.0f}c: n {len(g)} win {wr:.1f}% (break-even {(lv + FEE * lv * (1 - lv)) * 100:.1f}%) "
                     f"{mm * 100:+.2f}c [{l2 * 100:+.2f}, {h2 * 100:+.2f}]")
    mr, lr, hr = boot([e["pnl_real"] for e in E], d)
    lines.append(f"SECONDARY realistic fill (touching trade's own price): {mr * 100:+.2f}c [{lr * 100:+.2f}, {hr * 100:+.2f}]")
    by_day = {}
    for e in E:
        by_day[e["day"]] = by_day.get(e["day"], 0.0) + e["pnl"]
    lines.append(f"worst day (sum of entries, $ per 1 share each): {min(by_day.values()):+.2f}; losing days "
                 f"{sum(1 for x in by_day.values() if x < 0)} of {len(by_day)}")
    txt = "\n".join(lines)
    print(txt)
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write(txt + "\n")


if __name__ == "__main__":
    main()
