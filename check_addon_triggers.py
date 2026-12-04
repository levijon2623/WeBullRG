"""
check_addon_triggers.py -- PRE-REGISTERED 2026-12-04, FORWARD TEST (user: "pre-register the add-on-repeat-triggers test")

WHY. explore_bot_vs_random (0227d37) found the flow trigger's edge is the DAY, not the minute: random entries within
+-30 min of a trigger (and 1-30 min AFTER it) do as well as the trigger, random days do far worse, and 82% of the bot's
holds see another gated trigger arrive while the ticker is held -- which the one-position guard refuses. If the edge is
"this is a trend day", a repeat trigger is more evidence of it, and ADDING to the position (not swapping it -- that is
check_volume_exit, -2029pp OOS) should earn the trend-day return on the extra units. It also does not cut the position,
the only kind of exit intervention that ever helped (leg-in vertical, +5.2pp).

WHAT IS UNREAD. Nothing historical. The deployed window 2024-08-20 .. 2026-08-21 was read for this question on 12-04
(the first refused trigger, taken alone, +28.6% vs the held trade +32.9%); the pre-sample 2023-10-12 .. 2024-08-19 was
spent as the book's holdout on 2026-09-12 (PRESAMPLE_PLAN 6a: in-sample context only, never a holdout). So the TEST is
FORWARD: sessions from FWD_START = 2026-08-24, the first session after the option-bars cache every bot-trigger study has
used (it ends 2026-08-21). They enter as the cache is rebuilt from the lake. The live bot's refused_triggers.jsonl
(deployed with 0227d37) is a cross-check on live vs sim, not the test.
Historical windows are printed DESCRIPTIVELY and labelled: PRE (in-sample context), IS, OOS (both seen for this question).

POLICY (fixed here, never retuned)
  rules    sim_core.research_rules() -- META LOWVOL PUT, NVDA LOWVOL PUT, SPY CHOP CALL, QQQ HIVOL CALL, IWM HIVOL CALL --
           full live gate stack (sim_core.deployed_candidates, since=None), the one builder's contract pick + $0.50 floor.
  BASE     sim_core.walk: one position per ticker, the rule's deployed exit (policy_for), fills botcap + research_cap,
           commission_frac. Unchanged by the adds.
  ADD      while a base position is open (base entry < m < base exit), a later gated trigger at minute m opens ONE add
           if m >= (the previous unit's entry) + 10 min, at most 2 adds per base position. Each add buys the contract the
           builder picks at ITS minute (same fills), runs the same deployed exit on its own path, and is closed no later
           than the base's exit minute (a market sale at that bar, sim_core.simulate with eod = min(rule flatten, base
           exit)) -- one position per ticker with adds, closed together at the latest.

HYPOTHESIS AND PASS RULE (FORWARD window only)
  H1  the adds make money: mean add ROE (% of each add's own premium, after fills and fees) > 0, with the 95%
      day-block bootstrap interval (2,000 resamples of sessions, seed 7) entirely above 0. PASS needs >= 40 adds.
  Reported alongside, not tested: book per rule-day (base vs base + adds, in units of one premium, and per unit risked),
  worst session, adds made while the base is green vs red at the add minute (base sell mark = bid - 0.5 x spread vs its
  entry), and adds at RANDOM minutes of the same hold through the same builder (does the trigger matter for the add?).

READ SCHEDULE. One verdict read at the first option-bars cache rebuild on or after 2027-04-01 that holds >= 40 forward
adds; if fewer, re-check at each monthly rebuild and read at 2027-10-01 with whatever exists (n reported; < 40 = no
verdict). Before then `--window fwd` prints COUNTS ONLY. Never retuned; a failed read is final for this policy.

MACHINERY CHECK (deterministic, seen data): BASE on IS / OOS must reproduce explore_bot_vs_random's TAKEN set exactly
(IS n=119 mean +11.5%, OOS n=96 mean +40.5% -- the per-entry deployed-exit ROE), or the run stops.

RUN LOG
  2026-12-04 (after the lock, descriptive windows only; machinery OK: IS n=119 +11.51%, OOS n=96 +40.52%):
    PRE  88 adds  mean -8.2% [-19.3, +6.2], median -21.4%; book/unit -10.7% -> -9.3%; worst session -185 -> -385 pp
    IS  155 adds  mean +16.5% [+1.2, +34.2], median -5.8%;  book/unit +11.5% -> +14.3%; worst -232 -> -441 pp
    OOS 108 adds  mean +56.9% [+15.6, +102.6], median +3.3%; book/unit +40.5% -> +49.2%; worst -91 -> -175 pp
    Adds earn about the base's per-unit return (leverage on the day effect, not a repair of bad periods); base green
    vs red at the add: no consistent difference. KNOWN DEVIATION (descriptive line only, code left as locked): the
    "adds at RANDOM minutes" null is empty for PRE because explore_bot_vs_random._build calls the builder with its
    default floor (DEPLOYED_START); the FWD verdict does not use that line.

Usage: python check_addon_triggers.py                    # machinery + PRE / IS / OOS descriptive
       python check_addon_triggers.py --window fwd       # forward counts; the verdict only on/after READ_DATE
"""
import argparse
import datetime as dt
import os
import pickle
from collections import defaultdict

import numpy as np

import directional_flow_backtester as D
import sim_core
from explore_bot_vs_random import _build, boot

DIR = "_exit_lab_cache"
CACHE = os.path.join(DIR, "addon_triggers.pkl")
PRE0, IS0, SPLIT, FWD_START = dt.date(2023, 10, 12), dt.date(2024, 8, 20), dt.date(2025, 8, 21), dt.date(2026, 8, 24)
READ_DATE, LAST_READ, MIN_ADDS = dt.date(2027, 4, 1), dt.date(2027, 10, 1), 40
SPACING, MAX_ADDS, SEED = 10, 2, 20261204
MACHINERY = {"IS": (119, 11.5), "OOS": (96, 40.5)}


def window(d):
    return "PRE" if d < IS0 else "IS" if d < SPLIT else "OOS" if d < FWD_START else "FWD"


def _mark(path, m, em):
    """Base position's sell-side ROE at minute m (bid - 0.5 x spread vs the bot's entry), or None."""
    e_mid, e_ask, cl, hi, lo, bid, ask, mod = path
    entry = min(round(e_mid + 0.01, 2), round(e_ask, 2))
    i = np.searchsorted(mod, m, side="right") - 1
    if i < 0 or bid[i] <= 0:
        return None
    return (bid[i] - 0.5 * max(ask[i] - bid[i], 0) - entry) / entry


def build():
    rng = np.random.default_rng(SEED)
    bases = []
    for rule in sim_core.research_rules():
        tk, name = rule["ticker"], rule["name"]
        pol, em, cap = sim_core.policy_for(rule), sim_core.eod_mod(rule), sim_core.research_cap(tk)
        print(f"{name} ...", flush=True)
        trigs = sim_core.deployed_trigs(D, rule)
        cand = sim_core.deployed_candidates(D, rule, trigs=trigs, since=None)
        if not cand:
            continue
        picks = []
        res = sim_core.walk(cand, pol, em, fill="botcap", cush_cap=cap, picks_out=picks)
        rand_keys, rows = set(), []
        for (d, pnl), (ci, xm) in zip(res, picks):
            _, m0, p0 = cand[ci]
            adds, last = [], m0
            for cj in range(ci + 1, len(cand)):
                dj, mj, pj = cand[cj]
                if dj != d or mj >= xm:
                    break
                if mj <= m0 or mj < last + SPACING or len(adds) >= MAX_ADDS:
                    continue
                r_ = sim_core.simulate(pj, pol, min(em, xm), fill="botcap", cush_cap=cap)[0]
                adds.append(dict(mod=mj, roe=r_ * 100, base_mark=_mark(p0, mj, em)))
                last = mj
            # null: the same number of adds at random minutes inside the hold (>= 1 min after entry, < exit)
            span = [x for x in range(m0 + 1, xm) if x < 15 * 60]
            rnd = sorted(int(x) for x in rng.choice(span, size=min(len(adds), len(span)), replace=False)) if adds and span else []
            rand_keys.update((d, x) for x in rnd)
            rows.append(dict(rule=name, tk=tk, day=d, mod=m0, exit=xm, base=pnl * 100, adds=adds, rnd=rnd))
        pr = _build(rule, rand_keys)
        for r in rows:
            r["rnd_roe"] = [sim_core.simulate(pr[(r["day"], x)], pol, min(em, r["exit"]), fill="botcap",
                                              cush_cap=cap)[0] * 100 for x in r["rnd"] if (r["day"], x) in pr]
        bases.extend(rows)
    os.makedirs(DIR, exist_ok=True)
    pickle.dump(bases, open(CACHE, "wb"))
    return bases


def machinery(bases):
    ok = True
    for w, (n0, m0) in MACHINERY.items():
        v = [b["base"] for b in bases if window(b["day"]) == w]
        n, m = len(v), float(np.mean(v)) if v else float("nan")
        good = n == n0 and abs(m - m0) < 0.06
        ok &= good
        print(f"   machinery {w}: base n={n} mean {m:+.2f}%  (expected n={n0} {m0:+.1f}%)  {'OK' if good else 'MISMATCH'}")
    return ok


def describe(bases, w, verdict=False):
    sub = [b for b in bases if window(b["day"]) == w]
    adds = [(b["day"], a) for b in sub for a in b["adds"]]
    print(f"\n== {w}: {len(sub)} base trades on {len({b['day'] for b in sub})} sessions; "
          f"{sum(1 for b in sub if b['adds'])} carried adds; {len(adds)} adds")
    if not adds:
        return
    dv = defaultdict(list)
    for d, a in adds:
        dv[d].append(a["roe"])
    mu, lo, hi = boot({d: np.array(x) for d, x in dv.items()})
    v = np.array([a["roe"] for _, a in adds])
    print(f"   ADD ROE  mean {mu:+.1f}% [{lo:+.1f}, {hi:+.1f}]  median {np.median(v):+.1f}%  win {np.mean(v > 0) * 100:.0f}%")
    rv = [x for b in sub for x in b["rnd_roe"]]
    if rv:
        print(f"   adds at RANDOM minutes of the same holds: mean {np.mean(rv):+.1f}%  median {np.median(rv):+.1f}%  (n={len(rv)})")
    g = [a["roe"] for _, a in adds if a["base_mark"] is not None and a["base_mark"] > 0]
    r = [a["roe"] for _, a in adds if a["base_mark"] is not None and a["base_mark"] <= 0]
    print(f"   base GREEN at the add: n={len(g)} mean {np.mean(g) if g else float('nan'):+.1f}%   "
          f"base RED: n={len(r)} mean {np.mean(r) if r else float('nan'):+.1f}%")
    base = sum(b["base"] for b in sub); tot = base + sum(v)
    units = len(sub) + len(v)
    day_b, day_t = defaultdict(float), defaultdict(float)
    for b in sub:
        day_b[b["day"]] += b["base"]; day_t[b["day"]] += b["base"] + sum(a["roe"] for a in b["adds"])
    print(f"   BOOK  base {base:+.0f} pp over {len(sub)} units ({base / len(sub):+.1f}%/unit)  ->  with adds {tot:+.0f} pp over "
          f"{units} units ({tot / units:+.1f}%/unit);  worst session {min(day_b.values()):+.0f} -> {min(day_t.values()):+.0f} pp")
    if verdict:
        res = "PASS" if (len(v) >= MIN_ADDS and lo > 0) else ("NO VERDICT (n < 40)" if len(v) < MIN_ADDS else "FAIL")
        print(f"   H1 VERDICT: {res}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--window", choices=("hist", "fwd"), default="hist")
    a = ap.parse_args()
    bases = build() if (a.rebuild or not os.path.exists(CACHE)) else pickle.load(open(CACHE, "rb"))
    if not machinery(bases):
        raise SystemExit("machinery check failed -- fix before reading anything")
    if a.window == "hist":
        for w in ("PRE", "IS", "OOS"):
            print(f"\n   [{w}: DESCRIPTIVE -- {'in-sample context (PRESAMPLE_PLAN 6a)' if w == 'PRE' else 'seen for this question 12-04'}]")
            describe(bases, w)
    else:
        sub = [b for b in bases if window(b["day"]) == "FWD"]
        n_add = sum(len(b["adds"]) for b in sub)
        today = dt.date.today()
        print(f"\n== FWD (from {FWD_START}): {len(sub)} base trades, {n_add} adds so far")
        if today >= LAST_READ or (today >= READ_DATE and n_add >= MIN_ADDS):
            describe(bases, "FWD", verdict=True)
        else:
            print(f"   counts only until {READ_DATE} with >= {MIN_ADDS} adds (or {LAST_READ}) -- no outcomes printed")
