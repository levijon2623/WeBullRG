"""
check_vwap_exit_forward.py -- PRE-REGISTERED 2026-12-04, FORWARD TEST (user: "please push and draft")

WHY. explore_position_mgmt (81ee53a) scored strike x exit as full walks on the research rules. Holding to the flatten
and OTM strikes lost; the VWAP exit in place of the trail lost; but the deployed exit PLUS a VWAP-cross exit was
positive in every window: PRE +5.0, IS +7.4, OOS +7.4 pp per rule-day vs the deployed book with the VWAP exit priced as
an adverse exit (+5.1 / +9.1 / +10.4 at the default pricing), 4 of 5 rules. No single window's interval cleared 0, and
every historical window is now seen for this question -- so the test is FORWARD.

POLICY (fixed here, never retuned)
  rules   sim_core.research_rules(), full live gate stack (sim_core.deployed_candidates), ATM (no strike offset).
  BASE    the deployed book: sim_core.walk with sim_core.policy_for(rule) (trail 50%; META / NVDA static bracket).
  VWAPX   the same walk and exit, PLUS: close the position at minute t when the underlying's 1-minute close at t-1 is on
          the WRONG side of the session VWAP (below for a CALL, above for a PUT) after having been on the RIGHT side at
          some minute since the entry minute (armed). VWAP = check_vwap.vwap_series on check_reentry.bars (typical price
          x volume from the 09:30 bar -- the live chart's convention); explore_position_mgmt.vwap_sig. The exit frees
          the slot, so the next gated trigger can re-enter (sim_core.walk semantics).
  FILLS   botcap + research_cap, commission_frac; the VWAP exit is priced as an ADVERSE exit (config.ADVERSE_TAGS
          + "sig") -- the conservative pricing, since it fires on a move against the trade.

HYPOTHESIS AND PASS RULE (FORWARD window only: sessions >= FWD_START = 2026-08-24, past the option-bars cache every
bot-trigger study has used; they enter as the cache is rebuilt from the lake)
  H1  P&L per rule-day (sum of the day's trades' ROE, one unit of premium per trade), VWAPX minus BASE, paired on the
      union of rule-days: mean > 0 with the 95% day-block bootstrap interval (2,000 resamples, seed 7) entirely above 0.
      Needs >= 80 forward rule-days.
  Reported, not tested: per-rule differences (H1 says nothing per rule), trades per rule-day, share of trades closed
  by the VWAP signal, worst rule-day, per-trade mean / median / win.

READ SCHEDULE. The historical effect (~+7 pp per rule-day, interval width ~+-12 on ~55 rule-days) needs roughly 4x that
n to clear 0 if real, so: one verdict read at the first option-bars cache rebuild on or after 2027-10-01 holding >= 80
forward rule-days; if fewer, at 2028-04-01 with whatever exists (< 80 = no verdict, reported as such). Before then
`--window fwd` prints COUNTS ONLY. Never retuned; a failed read is final for this policy.

MACHINERY CHECK (deterministic, seen data): BASE per rule-day IS +21.4 / OOS +72.0 and VWAPX - BASE IS +7.4 / OOS +7.4
(explore_position_mgmt's adverse-priced re-score, 12-04) must reproduce to 0.1, or the run stops.

NOT IN THIS TEST: a paper-only shadow of the VWAP exit inside the live bot (would log when the live position's
underlying crosses VWAP against it) -- offered 12-04, not built; the refused-trigger log is the live record for now.

Usage: python check_vwap_exit_forward.py                 # machinery + PRE / IS / OOS descriptive
       python check_vwap_exit_forward.py --window fwd    # forward counts; the verdict only per READ SCHEDULE
"""
import argparse
import datetime as dt
import os
import pickle
from collections import defaultdict

import numpy as np

import check_reentry as RE
import directional_flow_backtester as D
import sim_core
from check_vwap import vwap_series
from explore_bot_vs_random import boot
from explore_position_mgmt import vwap_sig

DIR = "_exit_lab_cache"
CACHE = os.path.join(DIR, "vwap_exit_forward.pkl")
IS0, SPLIT, FWD_START = dt.date(2024, 8, 20), dt.date(2025, 8, 21), dt.date(2026, 8, 24)
READ_DATE, LAST_READ, MIN_DAYS = dt.date(2027, 10, 1), dt.date(2028, 4, 1), 80
MACHINERY = {"IS": (21.4, 7.4), "OOS": (72.0, 7.4)}


def window(d):
    return "PRE" if d < IS0 else "IS" if d < SPLIT else "OOS" if d < FWD_START else "FWD"


def build():
    sim_core.ADVERSE_TAGS = tuple(sim_core.ADVERSE_TAGS) + ("sig",)      # the VWAP exit pays the adverse cushion
    out = []
    for rule in sim_core.research_rules():
        tk, name = rule["ticker"], rule["name"]
        side = 1 if rule["direction"].upper() == "CALL" else -1
        em, cap = sim_core.eod_mod(rule), sim_core.research_cap(tk)
        print(f"{name} ...", flush=True)
        B = RE.bars(tk)
        U = {}
        for d, g in B.items():
            vw = vwap_series(g)
            ok = vw.notna().to_numpy()
            U[d] = (g.index.to_numpy(int)[ok], g["close"].to_numpy(float)[ok], vw.to_numpy(float)[ok])
        cand = sim_core.deployed_candidates(D, rule, since=None)
        sigs = [vwap_sig(p, d, m, side, U) for d, m, p in cand]
        pol = sim_core.policy_for(rule)
        for arm, sg in (("BASE", None), ("VWAPX", sigs)):
            for d, pnl, tag in sim_core.walk(cand, pol, em, fill="botcap", cush_cap=cap, sigs=sg, with_tags=True):
                out.append(dict(rule=name, arm=arm, day=d, pnl=pnl * 100, tag=tag))
    os.makedirs(DIR, exist_ok=True)
    pickle.dump(out, open(CACHE, "wb"))
    return out


def compare(out, w):
    bk = {a: defaultdict(float) for a in ("BASE", "VWAPX")}
    tr = defaultdict(list)
    for r in out:
        if window(r["day"]) == w:
            bk[r["arm"]][(r["rule"], r["day"])] += r["pnl"]
            tr[r["arm"]].append(r)
    keys = set(bk["BASE"]) | set(bk["VWAPX"])
    dv = defaultdict(list)
    for k in keys:
        dv[k[1]].append(bk["VWAPX"].get(k, 0.0) - bk["BASE"].get(k, 0.0))
    mu, lo, hi = boot({d: np.array(x) for d, x in dv.items()})
    return bk, tr, keys, (mu, lo, hi)


def describe(out, w, verdict=False):
    bk, tr, keys, (mu, lo, hi) = compare(out, w)
    if not keys:
        print(f"\n== {w}: no rule-days")
        return
    print(f"\n== {w}: {len(keys)} rule-days")
    for a in ("BASE", "VWAPX"):
        t = np.array([r["pnl"] for r in tr[a]])
        tags = [r["tag"] for r in tr[a]]
        print(f"   {a:6} per rule-day {np.mean(list(bk[a].values())):+7.1f}  trades/day {len(t) / max(len(bk[a]), 1):.2f}  "
              f"per trade {t.mean():+6.1f} median {np.median(t):+6.1f} win {np.mean(t > 0) * 100:.0f}%  "
              f"worst day {min(bk[a].values()):+.0f}  sig-closed {tags.count('sig') / len(tags) * 100:.0f}%")
    print(f"   VWAPX - BASE per rule-day {mu:+.1f} [{lo:+.1f}, {hi:+.1f}]")
    for rn in sorted({k[0] for k in keys}):
        ks = [k for k in keys if k[0] == rn]
        dif = [bk["VWAPX"].get(k, 0.0) - bk["BASE"].get(k, 0.0) for k in ks]
        print(f"     {rn:17} n={len(ks):>3}  {np.mean(dif):+6.1f}")
    if verdict:
        res = "NO VERDICT (n < 80)" if len(keys) < MIN_DAYS else ("PASS" if lo > 0 else "FAIL")
        print(f"   H1 VERDICT: {res}")


def machinery(out):
    ok = True
    for w, (b0, d0) in MACHINERY.items():
        bk, _tr, _k, (mu, _lo, _hi) = compare(out, w)
        b = np.mean(list(bk["BASE"].values()))
        good = abs(b - b0) < 0.1 and abs(mu - d0) < 0.1
        ok &= good
        print(f"   machinery {w}: BASE {b:+.2f} (exp {b0:+.1f})  diff {mu:+.2f} (exp {d0:+.1f})  {'OK' if good else 'MISMATCH'}")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--window", choices=("hist", "fwd"), default="hist")
    a = ap.parse_args()
    out = build() if (a.rebuild or not os.path.exists(CACHE)) else pickle.load(open(CACHE, "rb"))
    if not machinery(out):
        raise SystemExit("machinery check failed -- fix before reading anything")
    if a.window == "hist":
        for w in ("PRE", "IS", "OOS"):
            print(f"\n   [{w}: DESCRIPTIVE -- seen for this question 12-04]")
            describe(out, w)
    else:
        n = len({(r["rule"], r["day"]) for r in out if window(r["day"]) == "FWD"})
        today = dt.date.today()
        print(f"\n== FWD (from {FWD_START}): {n} rule-days so far")
        if today >= LAST_READ or (today >= READ_DATE and n >= MIN_DAYS):
            describe(out, "FWD", verdict=True)
        else:
            print(f"   counts only until {READ_DATE} with >= {MIN_DAYS} rule-days (or {LAST_READ}) -- no outcomes printed")
