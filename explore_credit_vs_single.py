"""
explore_credit_vs_single.py
===========================
CREDIT SPREADS SOLD WITH THE BOT'S FLOW TRIGGERS vs THE SINGLE-LEG LONG (user, 2026-12-04: "to tie in yesterday's work,
how would credit spreads perform compared to the single-leg's?")

EXPLORATORY / DESCRIPTIVE. Never tested before: build_structure_tape's `credit_vert` sold the SAME type as the trigger
(short ATM + long OTM call on a CALL trigger = a bet AGAINST it, its "inverted thesis"); check_debit_verticals /
check_legin_vertical / check_spread_feasibility were debit structures and friction. Here the spread is sold WITH the
trigger. No window is blind for it -- explore_bot_vs_random already showed trigger days keep going in the trigger's
direction (underlying +38 bp to the flatten OOS), and the spread's outcome is a function of that same path -- so anything
promising here is a FORWARD test, never a historical PASS.

ENTRIES  the five research rules' gated triggers (sim_core.deployed_candidates, since=None, meta_out for spot / expiry),
         windows PRE (2023-10-12.., in-sample context), IS (2024-08-20..), OOS (2025-08-21 .. 2026-08-21).
         FIRST trigger per rule-day (a held-to-flatten structure takes one per day) and ALL gated triggers.
SPREAD   CALL trigger -> bull PUT credit spread (short put at / below spot x (1 - off), long put >= width lower);
         PUT trigger  -> bear CALL credit spread (short call at / above spot x (1 + off), long call >= width higher);
         the bot's expiry (0DTE, else 1DTE). off in {ATM: 0, 0.5%}, width in {0.5%, 1%} of spot, nearest listed strikes.
         Held to the rule's flatten (15:55; sim_core.eod_mod).
FILLS    user's real fills per leg: sell mid - $0.08, buy mid + $0.06; fees $0.045 / contract / order ($0.18 per spread
         round trip, $0.09 per single). Entry quote = last within 3 min of the trigger (the builder's rule). Exit quote =
         last within 10 min of the flatten, else INTRINSIC (+ $0.01 on a leg bought back) -- check_band_followups.xquote's
         fix: a far 0DTE leg goes quiet exactly when price runs away from it, and dropping those trades flatters.
RETURN   on capital at risk: spread P&L / (width - credit); single P&L / premium paid. Day-block 95% intervals.
SINGLES  the same entries' bot contract: deployed exit and held to flatten under the bot's fill model (sim_core
         botcap), and held to flatten at the user's fills (mid + 0.06 in, mid - 0.08 out, $0.09).
NULL     each spread also sold at the SAME minute on 10 random sessions of the same window (gates off): is it the
         trigger, or does selling a 0DTE spread at that minute pay on any day?

RESULT 2026-12-04 (return on capital at risk; user fills; descriptive):
  * The credit spread sold WITH the trigger roughly breaks even: ALL triggers OOS ATM 0.5% +4.8 [-0.8, +9.1], ATM 1%
    +4.4 [+0.1, +7.7]; IS +0.2 / +4.0; PRE -15.6 / -9.4 (the rules' bad window). Wins often (56-77%), small left tail
    (5th pct -18..-40% vs the single's -56..-100%).
  * The trigger DOES help the spread: on FIRST triggers it beats the same spread at the same minute on random days by
    ~+5..+18 pts (IS ATM 0.5%: +3.2 vs -14.7; OOS -1.2 vs -9.0) -- the day effect again. But selling the spread on a
    random day loses 5-15% of risk at these fills, so the trigger only lifts it to ~0.
  * The single leg earns far more on average (ALL OOS deployed +41.6 [+19.6, +61.7], held +92.4; IS +14.9 / +14.1) with
    a lower win rate -- every rule, every window except PRE. The bot's edge is the RIGHT TAIL of trend days; a credit
    spread caps the gain at the credit (~10-24% of width) and sells exactly that tail away.
  * Costs matter: two legs crossed twice at $0.06-0.08 is ~10-12% of risk on a $3 SPY spread and far more on IWM's $1-2
    spreads; a combo fill nearer mid would add roughly that back -- still well short of the single.

Usage: python explore_credit_vs_single.py [--rebuild]       (cache _exit_lab_cache/credit_vs_single.pkl)
"""
import argparse
import datetime as dt
import os
import pickle
from collections import defaultdict

import numpy as np
import pandas as pd

import directional_flow_backtester as D
import sim_core
from explore_bot_vs_random import boot

DIR = "_exit_lab_cache"
CACHE = os.path.join(DIR, "credit_vs_single.pkl")
IS0, SPLIT = dt.date(2024, 8, 20), dt.date(2025, 8, 21)
SELL_C, BUY_C, FEE_SPREAD, FEE_SINGLE = 0.08, 0.06, 0.0018, 0.0009
GRID = [(0.0, 0.005), (0.0, 0.010), (0.005, 0.005), (0.005, 0.010)]
N_NULL, SEED = 10, 20261204


def window(d):
    return "PRE" if d < IS0 else "IS" if d < SPLIT else "OOS"


class Day:
    """One session's chain: quotes per contract, minute-indexed."""

    def __init__(self, df):
        self.c = {}
        for cid, g in df.groupby("option_chain_id"):
            g = g.sort_values("minute_et")
            mi = g["minute_et"]
            self.c[cid] = dict(type=g["option_type"].iat[0], k=float(g["strike"].iat[0]), exp=g["expiry"].iat[0],
                               mod=(mi.dt.hour * 60 + mi.dt.minute).to_numpy(int),
                               bid=g["bid_close"].to_numpy(float), ask=g["ask_close"].to_numpy(float))
        u = df.groupby("minute_et")["underlying_close"].median()
        self.umod = (u.index.hour * 60 + u.index.minute).to_numpy(int)
        self.upx = u.to_numpy(float)

    def spot(self, m):
        i = np.searchsorted(self.umod, m, side="right") - 1
        return float(self.upx[i]) if i >= 0 else None

    def quote(self, cid, m, lookback):
        x = self.c[cid]
        i = np.searchsorted(x["mod"], m, side="right") - 1
        while i >= 0 and x["mod"][i] >= m - lookback:
            if x["bid"][i] > 0 and x["ask"][i] >= x["bid"][i]:
                return x["bid"][i], x["ask"][i]
            i -= 1
        return None

    def chain(self, otype, exp):
        return sorted((x["k"], cid) for cid, x in self.c.items() if x["type"] == otype and x["exp"] == exp)


def spread(day, m, em, exp, direction, off, width):
    """Credit spread sold at minute m, closed at em. -> (ror, credit/width) or None."""
    s = day.spot(m)
    if s is None:
        return None
    otype = "put" if direction == "CALL" else "call"
    ch = day.chain(otype, exp)
    if len(ch) < 2:
        return None
    ks = np.array([k for k, _ in ch])
    if otype == "put":
        i = np.flatnonzero(ks <= s * (1 - off))
        if not len(i):
            return None
        si = i[-1]
        j = np.flatnonzero(ks <= ks[si] - width * s)
        if not len(j):
            return None
        li = j[-1]
    else:
        i = np.flatnonzero(ks >= s * (1 + off))
        if not len(i):
            return None
        si = i[0]
        j = np.flatnonzero(ks >= ks[si] + width * s)
        if not len(j):
            return None
        li = j[0]
    ks_, cs = ch[si]
    kl, cl = ch[li]
    qs, ql = day.quote(cs, m, 3), day.quote(cl, m, 3)
    if qs is None or ql is None:
        return None
    credit = ((qs[0] + qs[1]) / 2 - SELL_C) - ((ql[0] + ql[1]) / 2 + BUY_C)
    w = abs(ks_ - kl)
    if credit <= 0 or credit >= w:
        return None
    se = day.spot(em)
    if se is None:
        return None
    intr = (lambda k: max(k - se, 0.0)) if otype == "put" else (lambda k: max(se - k, 0.0))
    xs, xl = day.quote(cs, em, 10), day.quote(cl, em, 10)
    buy_back = ((xs[0] + xs[1]) / 2 + BUY_C) if xs else intr(ks_) + 0.01
    sell_long = max(((xl[0] + xl[1]) / 2 - SELL_C), 0.0) if xl else intr(kl)
    pnl = credit - buy_back + sell_long - FEE_SPREAD
    return pnl / (w - credit), credit / w


def single_user(path, em):
    e_mid, e_ask, cl, hi, lo, bid, ask, mod = path
    entry = e_mid + BUY_C
    ok = np.flatnonzero((mod <= em) & (bid > 0))
    if not len(ok):
        return None
    i = ok[-1]
    ex = max((bid[i] + ask[i]) / 2 - SELL_C, 0.0)
    return (ex - entry - FEE_SINGLE) / entry


def build():
    rng = np.random.default_rng(SEED)
    rows = []
    for rule in sim_core.research_rules():
        tk, name, direction = rule["ticker"], rule["name"], rule["direction"].upper()
        pol, em, cap = sim_core.policy_for(rule), sim_core.eod_mod(rule), sim_core.research_cap(tk)
        print(f"{name} ...", flush=True)
        meta = []
        cand = sim_core.deployed_candidates(D, rule, since=None, meta_out=meta)
        tb = D._ticker_bars(tk)
        by_day = tb.groupby("date").indices          # positions only -- a dict of frames would copy the cache
        cache = {}

        def get(d):
            if d not in cache:
                cache.clear()
                cache[d] = Day(tb.iloc[by_day[d]]) if d in by_day else None
            return cache[d]

        days_by_w = defaultdict(list)
        for d in by_day:
            if d >= dt.date(2023, 10, 12) and d <= dt.date(2026, 8, 21):
                days_by_w[window(d)].append(d)
        seen = set()
        for (d, m, p), mt in zip(cand, meta):
            day = get(d)
            if day is None:
                continue
            exp = day.c[mt["cid"]]["exp"] if mt["cid"] in day.c else None
            if exp is None:
                continue
            r = dict(rule=name, day=d, mod=m, first=(d not in seen),
                     dep=sim_core.simulate(p, pol, em, fill="botcap", cush_cap=cap)[0],
                     hold=sim_core.simulate(p, {}, em, fill="botcap", cush_cap=cap)[0],
                     user=single_user(p, em), sp={}, null={})
            seen.add(d)
            for g in GRID:
                r["sp"][g] = spread(day, m, em, exp, direction, *g)
            rows.append(r)
        # null: FIRST entries only, same minute on random sessions of the same window
        firsts = [r for r in rows if r["rule"] == name and r["first"]]
        plan = defaultdict(list)
        for r in firsts:
            pool = [x for x in days_by_w[window(r["day"])] if x != r["day"]]
            for x in rng.choice(pool, size=min(N_NULL, len(pool)), replace=False):
                plan[x].append(r)
        for x in sorted(plan):
            day = get(x)
            if day is None:
                continue
            exps = sorted({c["exp"] for c in day.c.values()})
            for r in plan[x]:
                dte_pref = [dd for dd in rule.get("dte", [0, 1])]
                exp = None
                for dd in dte_pref:
                    cand_e = [e for e in exps if (e - x).days == dd] if dd == 0 else [e for e in exps if e > x]
                    if cand_e:
                        exp = cand_e[0]
                        break
                if exp is None:
                    continue
                for g in GRID:
                    v = spread(day, r["mod"], em, exp, direction, *g)
                    if v is not None:
                        r["null"].setdefault(g, []).append(v[0])
    os.makedirs(DIR, exist_ok=True)
    pickle.dump(rows, open(CACHE, "wb"))
    return rows


def line(lab, pairs, extra=""):
    """pairs: [(day, value as fraction)]"""
    if not pairs:
        return
    dv = defaultdict(list)
    for d, v in pairs:
        dv[d].append(v * 100)
    mu, lo, hi = boot({d: np.array(x) for d, x in dv.items()})
    v = np.array([x for _, x in pairs]) * 100
    print(f"   {lab:34}{len(v):>5}  {mu:>+7.1f} [{lo:>+6.1f},{hi:>+6.1f}]  {np.median(v):>+7.1f}  {np.mean(v > 0) * 100:>4.0f}%"
          f"  {np.percentile(v, 5):>+7.1f}{extra}")


def report(rows):
    for pop, f in (("FIRST trigger per rule-day", lambda r: r["first"]), ("ALL gated triggers", lambda r: True)):
        for w in ("PRE", "IS", "OOS"):
            sub = [r for r in rows if f(r) and window(r["day"]) == w]
            print(f"\n== {pop} -- {w}{' (in-sample context)' if w == 'PRE' else ''}: {len(sub)} entries"
                  f"   return on capital at risk, %")
            print(f"   {'':34}{'n':>5}  {'mean [95% day-block]':>23}  {'median':>7}  {'win':>4}  {'5th pct':>7}")
            line("single, deployed exit (bot fills)", [(r["day"], r["dep"]) for r in sub])
            line("single, held to flatten (bot)", [(r["day"], r["hold"]) for r in sub])
            line("single, held (user fills)", [(r["day"], r["user"]) for r in sub if r["user"] is not None])
            for g in GRID:
                lab = f"credit {'ATM' if g[0] == 0 else f'{g[0] * 100:.1f}% OTM'}, width {g[1] * 100:.1f}%"
                ok = [r for r in sub if r["sp"][g] is not None]
                cw = np.mean([r["sp"][g][1] for r in ok]) * 100 if ok else float("nan")
                line(lab, [(r["day"], r["sp"][g][0]) for r in ok], f"   credit {cw:.0f}% of width")
                if pop.startswith("FIRST"):
                    nv = [(r["day"], x) for r in ok for x in r["null"].get(g, [])]
                    line("   same spread, random days", nv)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    a = ap.parse_args()
    rows = build() if (a.rebuild or not os.path.exists(CACHE)) else pickle.load(open(CACHE, "rb"))
    report(rows)
