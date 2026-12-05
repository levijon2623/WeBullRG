"""
explore_entry_level.py
======================
WHAT WAS "RED", AND THE FIRST TRIGGER AS AN ENTRY LEVEL (user, 2026-12-04: "adding while the position is red didn't make
a better profile -- what was 'red', had price moved adversely past entry, or was it theta? I had been wondering about
the first trigger setting an entry level, how often price crossed back and forth, and how far the swings were.")

EXPLORATORY / DESCRIPTIVE on seen windows (PRE context / IS / OOS; option-bars cache ends 2026-08-21).

PART A -- THE ADDS (check_addon_triggers' cache: deployed walk, adds on later gated triggers >= 10 min apart, max 2,
          closed no later than the base). At each add minute the BASE position's mark (bid - 0.5 x spread vs its entry)
          is split by the UNDERLYING's move since the base entry, in the trade's direction:
            PRICE-RED  base red, underlying moved AGAINST the trade (past the entry price)
            DECAY-RED  base red, underlying at / beyond the entry price IN the trade's favour (theta, IV, spread)
            GREEN      base green (split the same way)
          Reported: n, the add's ROE (mean / median / win), the move in bp, minutes since entry, the base's final ROE.
PART B -- THE ENTRY LEVEL. For the FIRST trigger per rule-day, L = the underlying's 1-min close at the trigger minute.
          From there to the rule's flatten:
            CROSSES      side switches through L with a dead band of +-H bp (H = 2 and 5): price must leave the band on
                         the other side to count -- tick noise around L is not a cross
            SWINGS       each excursion between crosses, its farthest point from L (bp); MAE / MFE for the day
            RIGHT SIDE   share of minutes on the trade's side of L
            END          the flatten close vs L (bp, signed in the trade's direction)
          vs RANDOM levels: 20 random minutes within +-30 min of the trigger on the same day (rule hours, >= 09:35,
          < 15:00) -- the same day's path from a level that is NOT a trigger.
          Plus the deployed walk's P&L on those rule-days by crossing count.
Underlying = check_reentry.bars (historical/{T}.parquet RTH 1-min).

RESULT 2026-12-04:
  A (IS + OOS, 262 adds): when an add came in, 38% of base positions were PRICE-RED (underlying a median -14.5 bp
    against, mark -29%), 15% DECAY-RED (underlying +6.3 bp IN favour, mark only -8% -- mostly the spread paid on entry
    plus some theta), 47% GREEN (+26.5 bp, +26%). The ADD did the same in every group (mean +33 / +38 / +31%; medians
    -0.3 / +10.4 / -6.8%) -- the base's state says nothing about the add; the day does. The BASE itself finished
    -1.7% (price-red), +49% (decay-red), +73% (green): price against you 20-odd minutes in does mark weaker days.
    PRE (rules failing) negative in every group.
  B (first trigger per rule-day; real vs 20 random levels the same day, +-30 min): the trigger's level behaves like any
    nearby level. +-5 bp band: median 2 crosses (mean ~3), 20-27% never cross back, median swing 21-26 bp, ~3 swings
    of >= 10 bp a day; MAE median 21-32 bp, MFE 41-87 bp; price on the right side 61-74% of the time (50% PRE) --
    real ~= random on every column. Crossing count (hindsight anyway) does not sort the bot's outcome: IS 0 / 1 / 2-3
    / 4+ crosses +72 / +25 / +16 / -19%, but OOS +14 / -15 / +4 / +14%.
  -> The entry price is not a level: swings of ~20-30 bp back through it are routine on days that still trend (which
     is why tight stops kept failing). VWAP, a DAY-level reference, is where the one exit signal came from.

Usage: python explore_entry_level.py
"""
import datetime as dt
import pickle
from collections import defaultdict

import numpy as np

import check_reentry as RE
import config
import sim_core

IS0, SPLIT = dt.date(2024, 8, 20), dt.date(2025, 8, 21)
N_RAND, WIN, SEED = 20, 30, 20261204


def window(d):
    return "PRE" if d < IS0 else "IS" if d < SPLIT else "OOS"


def px_at(u, m):
    um, uc = u
    i = np.searchsorted(um, m, side="right") - 1
    return float(uc[i]) if i >= 0 else None


def level_stats(u, m, em, side, H):
    um, uc = u
    i0 = np.searchsorted(um, m, side="right") - 1
    i1 = np.searchsorted(um, em, side="right") - 1
    if i0 < 0 or i1 <= i0 + 5:
        return None
    L = uc[i0]
    x = side * (uc[i0:i1 + 1] - L) / L * 1e4             # bp in the trade's direction
    state, crosses, swings, cur = 0, 0, [], 0.0
    for v in x[1:]:
        s = 1 if v > H else -1 if v < -H else 0
        if s and state and s != state:
            crosses += 1
            swings.append(cur)
            cur = 0.0
        if s:
            state = s
        cur = max(cur, abs(v)) if state else cur
    if state:
        swings.append(cur)
    return dict(crosses=crosses, swings=swings, mae=float(-min(x.min(), 0)), mfe=float(max(x.max(), 0)),
                right=float(np.mean(x[1:] > 0)), end=float(x[-1]),
                first_adverse=bool(len(x) > 1 and next((v for v in x[1:] if abs(v) > H), 0) < 0))


def part_a(bases, U):
    print("\n" + "=" * 110 + "\nPART A -- what 'red' was when an add came in (base mark split by the underlying's move "
          "since the base entry)")
    rows = []
    for b in bases:
        side = 1 if b["tk"] and b["rule"].split()[-1] == "CALL" else -1
        u = U[b["tk"]].get(b["day"])
        if u is None:
            continue
        p0 = px_at(u, b["mod"])
        for a in b["adds"]:
            p1 = px_at(u, a["mod"])
            if p0 is None or p1 is None or a["base_mark"] is None:
                continue
            mv = side * (p1 - p0) / p0 * 1e4
            red = a["base_mark"] <= 0
            grp = ("PRICE-RED" if mv < 0 else "DECAY-RED") if red else ("GREEN, price against" if mv < 0 else "GREEN")
            rows.append(dict(w=window(b["day"]), grp=grp, mv=mv, mins=a["mod"] - b["mod"], add=a["roe"],
                             mark=a["base_mark"] * 100, base=b["base"]))
    for w in ("PRE", "IS", "OOS", "IS+OOS"):
        sub = [r for r in rows if (r["w"] == w if w != "IS+OOS" else r["w"] in ("IS", "OOS"))]
        print(f"\n   {w}: {len(sub)} adds")
        print(f"   {'group':22}{'n':>5}{'share':>7}{'move bp':>9}{'base mark':>10}{'mins in':>8}"
              f"{'add mean':>10}{'add med':>9}{'add win':>8}{'base final':>11}")
        for g in ("PRICE-RED", "DECAY-RED", "GREEN", "GREEN, price against"):
            s = [r for r in sub if r["grp"] == g]
            if not s:
                continue
            a = np.array([r["add"] for r in s])
            print(f"   {g:22}{len(s):>5}{len(s) / len(sub) * 100:>6.0f}%{np.median([r['mv'] for r in s]):>+9.1f}"
                  f"{np.median([r['mark'] for r in s]):>+9.0f}%{np.median([r['mins'] for r in s]):>8.0f}"
                  f"{a.mean():>+9.1f}%{np.median(a):>+8.1f}%{np.mean(a > 0) * 100:>7.0f}%"
                  f"{np.mean([r['base'] for r in s]):>+10.1f}%")


def part_b(bases, U, rules):
    print("\n" + "=" * 110 + "\nPART B -- the first trigger per rule-day as an entry level, vs random levels the same day")
    rng = np.random.default_rng(SEED)
    first = {}
    for b in sorted(bases, key=lambda x: (x["rule"], x["day"], x["mod"])):
        first.setdefault((b["rule"], b["day"]), b)
    for H in (2, 5):
        res = defaultdict(list)
        for (rn, d), b in first.items():
            r = rules[rn]
            side = 1 if r["direction"].upper() == "CALL" else -1
            em = sim_core.eod_mod(r)
            u = U[r["ticker"]].get(d)
            if u is None:
                continue
            st = level_stats(u, b["mod"], em, side, H)
            if st is None:
                continue
            hours = set(r.get("hours", range(9, 15)))
            offs = [o for o in range(-WIN, WIN + 1) if o and ((b["mod"] + o) // 60) in hours
                    and (b["mod"] + o) // 60 < 15 and b["mod"] + o >= config.NO_ENTRY_BEFORE_MOD]
            rs = [level_stats(u, b["mod"] + int(o), em, side, H)
                  for o in (rng.choice(offs, size=min(N_RAND, len(offs)), replace=False) if offs else [])]
            rs = [x for x in rs if x]
            res[window(d)].append((st, rs, b["base"]))
        print(f"\n   dead band +-{H} bp")
        print(f"   {'window':7}{'n':>4} {'':6}{'crosses med':>12}{'mean':>6}{'0 cross':>8}{'swing med':>10}"
              f"{'swings>=10bp':>13}{'MAE med':>8}{'MFE med':>8}{'right side':>11}{'end med':>8}{'adverse 1st':>12}")
        for w in ("PRE", "IS", "OOS"):
            v = res[w]
            if not v:
                continue
            for lab, pick in (("real", lambda t: [t[0]]), ("random", lambda t: t[1])):
                xs = [s for t in v for s in pick(t)]
                sw = [x for s in xs for x in s["swings"]]
                print(f"   {w:7}{len(v):>4} {lab:6}{np.median([s['crosses'] for s in xs]):>12.0f}"
                      f"{np.mean([s['crosses'] for s in xs]):>6.1f}{np.mean([s['crosses'] == 0 for s in xs]) * 100:>7.0f}%"
                      f"{np.median(sw):>10.1f}{np.mean([sum(x >= 10 for x in s['swings']) for s in xs]):>13.1f}"
                      f"{np.median([s['mae'] for s in xs]):>8.1f}{np.median([s['mfe'] for s in xs]):>8.1f}"
                      f"{np.mean([s['right'] for s in xs]) * 100:>10.0f}%{np.median([s['end'] for s in xs]):>+8.1f}"
                      f"{np.mean([s['first_adverse'] for s in xs]) * 100:>11.0f}%")
        if H == 5:
            print("\n   the bot's first trade (deployed exit) on those rule-days, by crosses through the entry level (+-5 bp)")
            for w in ("IS", "OOS", "PRE"):
                v = res[w]
                print(f"   {w:4}", end="")
                for lo_, hi_, lab in ((0, 0, "0"), (1, 1, "1"), (2, 3, "2-3"), (4, 99, "4+")):
                    s = [t[2] for t in v if lo_ <= t[0]["crosses"] <= hi_]
                    print(f"   {lab:>3} crosses n={len(s):>3} {np.mean(s) if s else float('nan'):>+6.1f}%", end="")
                print()


if __name__ == "__main__":
    bases = pickle.load(open("_exit_lab_cache/addon_triggers.pkl", "rb"))
    rules = {r["name"]: r for r in sim_core.research_rules()}
    for b in bases:
        b["tk"] = rules[b["rule"]]["ticker"]
    U = {}
    for tk in {r["ticker"] for r in rules.values()}:
        B = RE.bars(tk)
        U[tk] = {d: (g.index.to_numpy(int), g["close"].to_numpy(float)) for d, g in B.items()}
    part_a(bases, U)
    part_b(bases, U, rules)
