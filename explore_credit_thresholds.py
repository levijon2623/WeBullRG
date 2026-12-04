"""
explore_credit_thresholds.py
============================
DO CREDIT SPREADS KEEP THEIR WIN RATE AT LOWER FLOW THRESHOLDS? (user, 2026-12-04: "since credit spreads need less
directionality, could they maintain that win rate at lower flow thresholds -- thus increasing the frequency?")

EXPLORATORY / DESCRIPTIVE, same machinery as explore_credit_vs_single (spread construction, user fills, intrinsic exit
fallback, return on capital at risk, held to the rule's flatten). Each research rule keeps its regime / amp / amt /
macro / confirm gates and only its FLOW gate steps down a ladder:
  deployed   the rule as configured (META p65, NVDA p80, SPY z>=2, QQQ p95, IWM p80)
  p80/p65/p50  min_flow_pct on the trailing daily-median crossover flow (only rungs below the rule's own)
  any        every EMA crossover in the gated regime (no flow size gate)
  any-noreg  every crossover, regime / amp / amt gates off too -- the floor, close to a random crossover minute
Frequency = rule-days with a trigger per year of sessions in the window (FIRST trigger per rule-day = one spread a day).
Spreads: ATM short, width 0.5% and 1% of spot (the two best in explore_credit_vs_single). Single = the bot's contract,
deployed exit (bot fills), for reference. Windows PRE (context) / IS / OOS; option-bars cache ends 2026-08-21.

RESULT 2026-12-04 (FIRST per rule-day, five rules pooled; a rung = gate at most that tight; credit ATM, width 1%):
  frequency  deployed ~54-65 rule-days/yr -> p65 ~89-100 -> p50 ~113-116 -> any ~133-139 -> any-noreg ~890-1060
  win rate   IS 77 / 71 / 71 / 72 / 71 / 64%;  OOS 63 / 66 / 70 / 65 / 63 / 61%  (deployed, p80, p65, p50, any, any-noreg)
  mean ROR   IS +6.0 / +4.2 / +4.6 / +0.6 / +0.8 / -4.0;  OOS -0.4 / +0.1 / -0.4 / -1.4 / -6.3 / -6.8  (no interval > 0)
  -> The WIN RATE holds as the gate loosens -- because it is mostly the STRUCTURE's: every crossover with no regime or
     flow gate still wins 61-64%. What it buys is not edge: the mean is ~0 at the deployed gate and stays ~0 to p65
     (1.5x the days), then slides toward the random-crossover floor (-4..-7%). ATM 0.5% width is worse at every rung.
     A high win rate with a ~0 mean is small frequent wins paid for by occasional full losses (5th pct -46..-100%).

Usage: python explore_credit_thresholds.py [--rebuild]
"""
import argparse
import copy
import datetime as dt
import os
import pickle
from collections import defaultdict

import numpy as np

import directional_flow_backtester as D
import sim_core
from explore_bot_vs_random import boot
from explore_credit_vs_single import Day, spread, window

DIR = "_exit_lab_cache"
CACHE = os.path.join(DIR, "credit_thresholds.pkl")
GRID = [(0.0, 0.005), (0.0, 0.010)]
LEVELS = ["deployed", "p80", "p65", "p50", "any", "any-noreg"]
YEARS = {"PRE": (dt.date(2023, 10, 12), dt.date(2024, 8, 20)), "IS": (dt.date(2024, 8, 20), dt.date(2025, 8, 21)),
         "OOS": (dt.date(2025, 8, 21), dt.date(2026, 8, 22))}


def variant(rule, level):
    r = copy.deepcopy(rule)
    if level == "deployed":
        return r
    own = r.get("min_flow_pct") if not r.get("flow_zscore") else 90
    r.pop("flow_zscore", None)
    if level.startswith("p"):
        p = int(level[1:])
        if own is not None and p >= own:
            return None                     # not below the rule's own gate
        r["min_flow_pct"] = p
        return r
    r.pop("min_flow_pct", None); r.pop("flow_pct", None)
    r["flow_abs"] = 0.0
    if level == "any-noreg":
        for k in ("regime", "amp_min", "amt_open"):
            r.pop(k, None)
    return r


def build():
    out = []
    for rule in sim_core.research_rules():
        tk, name, direction = rule["ticker"], rule["name"], rule["direction"].upper()
        pol, em, cap = sim_core.policy_for(rule), sim_core.eod_mod(rule), sim_core.research_cap(tk)
        per_level = {}
        for lv in LEVELS:
            rv = variant(rule, lv)
            if rv is None:
                continue
            meta = []
            cand = sim_core.deployed_candidates(D, rv, since=None, meta_out=meta)
            firsts, seen_d = [], set()
            for (d, m, p), mt in zip(cand, meta):      # FIRST per rule-day only (one spread a day)
                if d not in seen_d:
                    firsts.append((d, m, p, mt["cid"])); seen_d.add(d)
            per_level[lv] = firsts
            print(f"{name} {lv}: {len(cand)} entries", flush=True)
        tb = D._ticker_bars(tk)
        idx = tb.groupby("date").indices
        sessions = sorted(idx)
        keys = sorted({(d, m, cid) for v in per_level.values() for d, m, _p, cid in v})
        res, cur = {}, (None, None)
        for d, m, cid in keys:
            if cur[0] != d:
                cur = (d, Day(tb.iloc[idx[d]]) if d in idx else None)
            day = cur[1]
            if day is None or cid not in day.c:
                continue
            exp = day.c[cid]["exp"]
            res[(d, m, cid)] = {g: spread(day, m, em, exp, direction, *g) for g in GRID}
        for lv, v in per_level.items():
            seen = set()
            for d, m, p, cid in v:
                if (d, m, cid) not in res:
                    continue
                out.append(dict(rule=name, level=lv, day=d, first=d not in seen, sp=res[(d, m, cid)],
                                single=sim_core.simulate(p, pol, em, fill="botcap", cush_cap=cap)[0]))
                seen.add(d)
        out.append(dict(rule=name, level="_sessions", sessions=sessions))
    os.makedirs(DIR, exist_ok=True)
    pickle.dump(out, open(CACHE, "wb"))
    return out


def stat(pairs):
    dv = defaultdict(list)
    for d, v in pairs:
        dv[d].append(v * 100)
    mu, lo, hi = boot({d: np.array(x) for d, x in dv.items()})
    v = np.array([x for _, x in pairs]) * 100
    return mu, lo, hi, np.median(v), np.mean(v > 0) * 100, np.percentile(v, 5)


def report(out):
    sess = {r["rule"]: r["sessions"] for r in out if r["level"] == "_sessions"}
    raw = [r for r in out if r["level"] != "_sessions"]
    # A rung at or above a rule's own gate does not exist for that rule (variant() -> None); there the rule keeps its
    # tighter DEPLOYED gate, so every pooled row holds all five rules (a rung = "gate at most this tight").
    have = defaultdict(set)
    for r in raw:
        have[r["rule"]].add(r["level"])
    rows = []
    for rn in have:
        last = None
        for lv in LEVELS:
            src = lv if lv in have[rn] else last
            last = src
            rows += [dict(r, level=lv) for r in raw if r["rule"] == rn and r["level"] == src]
    for w, (a, b) in YEARS.items():
        print(f"\n== {w}{' (in-sample context)' if w == 'PRE' else ''} -- FIRST trigger per rule-day, all five rules pooled; "
              f"return on capital at risk %")
        print(f"   {'level':10}{'days/yr':>8}  {'credit ATM 0.5%: mean [95%]':>29} {'win':>5} {'5th':>6}   "
              f"{'credit ATM 1%: mean [95%]':>27} {'win':>5} {'5th':>6}   {'single dep':>10}")
        for lv in LEVELS:
            sub = [r for r in rows if r["level"] == lv and r["first"] and a <= r["day"] < b]
            if not sub:
                continue
            yrs = sum(len([s for s in sess[rn] if a <= s < b]) for rn in {r["rule"] for r in sub}) / 252.0
            nrules = len({r["rule"] for r in sub})
            line = f"   {lv:10}{len(sub) / max(yrs, 1e-9) * nrules:>8.0f}  "
            for g in GRID:
                pr = [(r["day"], r["sp"][g][0]) for r in sub if r["sp"][g] is not None]
                mu, lo, hi, md, wn, p5 = stat(pr)
                line += f"{mu:>+9.1f} [{lo:>+6.1f},{hi:>+6.1f}] n={len(pr):<4}{wn:>4.0f}% {p5:>+6.1f}   "
            line += f"{np.mean([r['single'] for r in sub]) * 100:>+9.1f}"
            print(line)
    print("\n   days/yr = rule-days with a trigger per year, summed over the five rules (one spread per rule-day)")
    print("\n== per rule, IS + OOS pooled, credit ATM 1%: mean / win by level")
    for rn in sorted(sess):
        parts = []
        for lv in LEVELS:
            sub = [r for r in rows if r["rule"] == rn and r["level"] == lv and r["first"] and r["day"] >= YEARS["IS"][0]
                   and r["sp"][(0.0, 0.010)] is not None]
            if sub:
                v = np.array([r["sp"][(0.0, 0.010)][0] for r in sub]) * 100
                parts.append(f"{lv} {v.mean():+5.1f}/{np.mean(v > 0) * 100:3.0f}% (n={len(v)})")
        print(f"   {rn:17} " + "  ".join(parts))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    a = ap.parse_args()
    out = build() if (a.rebuild or not os.path.exists(CACHE)) else pickle.load(open(CACHE, "rb"))
    report(out)
