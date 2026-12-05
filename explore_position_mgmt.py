"""
explore_position_mgmt.py
========================
POSITION MANAGEMENT AFTER THE "TREND DAY, NOT THE MINUTE" FINDING (user, 2026-12-04): hold-to-flatten vs the deployed
exit re-scored as a proper WALK, the strike (ATM vs OTM) under each exit, and a VWAP exit.

EXPLORATORY / DESCRIPTIVE -- every window is seen for these questions (PRE spent 09-12, IS / OOS read 12-04). Anything
worth adopting gets a forward test.

WHY NOW, AND WHAT IS NOT A REPEAT
  * explore_bot_vs_random (12-04): the edge is the DAY (a big flow crossover marks a day that keeps trending for hours),
    and on the SAME entries held-to-flatten beat the deployed trail (OOS TAKEN median -4 -> +6%). Per entry is not a
    policy: holding takes one trade per ticker-day, the trail re-enters after each exit. Scored here as sim_core.walk.
    check_trigger_paths (10-12) found the two ~equal under the pre-11-14 fills on shorter data.
  * STRIKE: check_strike_selection (09-07, brackets, pre-fill-correction) -- ATM ~ OTM+1 on the book, OTM+2 higher mean
    but 3x bumpier, per-rule splits (SPY CHOP CALL breaks OTM); check_strike_offset (09-26) the corrected-fill rerun;
    check_scalein_otm: OTM adds worse. None crossed strike with HOLD -- if the edge is a trend day paying over hours,
    OTM convexity may only show when the position is allowed to run.
  * VWAP EXIT: never tested (check_vwap 09-21 was an ENTRY filter, null; check_signal_exits used RSI / EMA). On a trend
    day price stays on its side of VWAP; a close back through VWAP AGAINST the trade says "not a trend day after all".
    check_vwap_magnet (PASS 12-04): VWAP is a magnet price lingers at, not a wall.

ARMS  strike offset k in {0 = ATM (deployed), 1, 2 strikes OTM} (rule["strike_offset"], the one builder)
      x exit in:
        DEP        the rule's deployed exit (sim_core.policy_for: trail 50%; META / NVDA a static bracket)
        HOLD       no exit until the rule's flatten (15:55)
        VWAPX      HOLD, but exit once the underlying's 1-min close is on the WRONG side of the session VWAP after having
                   been on the right side since entry (armed); the signal is read at minute t-1 and the option sold at
                   minute t's bar (no same-bar look-ahead). check_vwap's vwap_series / check_reentry.bars (= live chart).
        DEP+VWAPX  the deployed exit, plus the VWAP exit, whichever first
      Every arm is a sim_core.walk (one position per ticker; an exit frees the slot, so DEP / VWAPX re-enter on the
      next trigger -- that IS the policy), fills botcap + research_cap, commission_frac, $0.50 floor, gated triggers.
METRIC  P&L per rule-day = sum of that day's trades' ROE (one unit of premium per trade), compared PAIRED with the
        deployed arm (ATM / DEP) on the union of rule-days; 95% day-block bootstrap. Also trades per rule-day, per-trade
        mean / median / win, worst rule-day. Windows PRE (context) / IS / OOS; option-bars cache ends 2026-08-21.

RESULT 2026-12-04 (P&L per rule-day vs the deployed ATM / DEP book, paired, 95% day-block):
  * HOLD LOSES AS A POLICY. ATM HOLD: PRE -8.7, IS +15.3 [-11.1, +50.1], OOS -38.5 [-63.7, -14.4]. The per-entry edge
    of holding (explore_bot_vs_random) reverses in the walk: the trail exits and RE-ENTERS on later triggers (1.8 trades
    per rule-day vs 1.0), and those later trades pay. The deployed exit stays.
  * OTM STILL NO. OOS every OTM arm is below deployed (OTM+1 DEP -56.3 [-129.3, -5.7]; OTM+2 HOLD -35.2 [-66.4, -2.2]);
    the $0.50 floor drops whole days (OOS 32 / 23 rule-days vs 54 ATM). Per day traded, OTM HOLD earns a lot (+74..+86
    OOS) but the policy loses the rejected days. IS is mixed and wide. Same verdict as check_strike_selection 09-07.
  * VWAP EXIT IN PLACE OF THE TRAIL: no (ATM VWAPX OOS -22.3 [-48.9, +2.4]).
  * VWAP EXIT ADDED TO THE TRAIL (ATM DEP+VWAPX): PRE +5.1 [-4.4, +15.7], IS +9.1 [-5.0, +24.7], OOS +10.4 [-0.0, +21.8]
    -- the same sign in all three windows (including PRE, where the rules lose), 4 of 5 rules (IWM +35 -> +49, META +36
    -> +47, QQQ +58 -> +70, SPY +122 -> +125; NVDA +56 -> +50). ~2.5-3 trades per rule-day vs 1.8-1.9: the VWAP exit
    frees the slot and the next trigger re-enters -- unlike check_volume_exit's re-entry (-2029pp OOS), a VWAP cross
    against the trade appears to mark a failed trend day. One spec, untuned.
    FILL SENSITIVITY: the VWAP exit is a move AGAINST the trade, so re-scored with "sig" priced as an adverse exit
    (config.ADVERSE_TAGS + "sig"; matters for META / NVDA only -- SPY / QQQ / IWM pay FILL_COST either way):
    PRE +5.0 [-4.6, +16.2], IS +7.4 [-7.2, +23.2], OOS +7.4 [-2.9, +18.3]. Smaller, same sign everywhere, no single
    window's interval clears 0 -> a FORWARD-TEST candidate, not a result.

Usage: python explore_position_mgmt.py [--rebuild]
"""
import argparse
import copy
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

DIR = "_exit_lab_cache"
CACHE = os.path.join(DIR, "position_mgmt.pkl")
IS0, SPLIT = dt.date(2024, 8, 20), dt.date(2025, 8, 21)
OFFSETS = (0, 1, 2)
EXITS = ("DEP", "HOLD", "VWAPX", "DEP+VWAPX")


def window(d):
    return "PRE" if d < IS0 else "IS" if d < SPLIT else "OOS"


def vwap_sig(path, d, m, side, U):
    """Per-option-minute bool: exit at this bar because the PREVIOUS minute's underlying close sat on the wrong side of
    VWAP after having been on the right side at some minute >= the entry minute."""
    mod = path[7]
    u = U.get(d)
    sig = np.zeros(len(mod), bool)
    if u is None:
        return sig
    um, uc, uv = u
    k0 = np.searchsorted(um, m, side="left")
    if k0 >= len(um):
        return sig
    s = side * (uc[k0:] - uv[k0:])
    armed = np.maximum.accumulate(s > 0)
    flag = armed & (s < 0)
    for i, t in enumerate(mod):
        j = np.searchsorted(um[k0:], t - 1, side="right") - 1
        if j >= 0 and flag[j]:
            sig[i] = True
    return sig


def build():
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
        trigs = sim_core.deployed_trigs(D, rule)
        for k in OFFSETS:
            rk = copy.deepcopy(rule)
            rk["strike_offset"] = k
            cand = sim_core.deployed_candidates(D, rk, trigs=trigs, since=None)
            if not cand:
                continue
            sigs = [vwap_sig(p, d, m, side, U) for d, m, p in cand]
            dep = sim_core.policy_for(rule)
            for ex in EXITS:
                pol = {} if ex in ("HOLD", "VWAPX") else dep
                sg = sigs if "VWAPX" in ex else None
                res = sim_core.walk(cand, pol, em, fill="botcap", cush_cap=cap, sigs=sg, with_tags=True)
                for d, pnl, tag in res:
                    out.append(dict(rule=name, k=k, ex=ex, day=d, pnl=pnl * 100, tag=tag))
            print(f"  k={k}: {len(cand)} candidates", flush=True)
    os.makedirs(DIR, exist_ok=True)
    pickle.dump(out, open(CACHE, "wb"))
    return out


def report(out):
    for w in ("PRE", "IS", "OOS"):
        sub = [r for r in out if window(r["day"]) == w]
        book = defaultdict(lambda: defaultdict(float))       # arm -> (rule, day) -> pp
        trades = defaultdict(list)
        for r in sub:
            book[(r["k"], r["ex"])][(r["rule"], r["day"])] += r["pnl"]
            trades[(r["k"], r["ex"])].append(r)
        base = book[(0, "DEP")]
        print(f"\n== {w}{' (in-sample context)' if w == 'PRE' else ''}: P&L per rule-day in pp of premium "
              f"(paired vs ATM / DEP, the deployed book)")
        print(f"   {'arm':18}{'rule-days':>9}{'tr/day':>7}{'per day':>9}  {'vs deployed [95% day-block]':>28}"
              f"{'per trade':>10}{'median':>8}{'win':>6}{'worst day':>10}")
        for k in OFFSETS:
            for ex in EXITS:
                bk = book.get((k, ex))
                if not bk:
                    continue
                keys = set(bk) | set(base)
                dv = defaultdict(list)
                for rk in keys:
                    dv[rk[1]].append(bk.get(rk, 0.0) - base.get(rk, 0.0))
                mu, lo, hi = boot({d: np.array(x) for d, x in dv.items()})
                tr = np.array([r["pnl"] for r in trades[(k, ex)]])
                lab = f"{['ATM', 'OTM+1', 'OTM+2'][k]} {ex}"
                print(f"   {lab:18}{len(bk):>9}{len(tr) / len(bk):>7.2f}{np.mean(list(bk.values())):>+9.1f}  "
                      f"{mu:>+8.1f} [{lo:>+7.1f},{hi:>+7.1f}]     {tr.mean():>+9.1f}{np.median(tr):>+8.1f}"
                      f"{np.mean(tr > 0) * 100:>5.0f}%{min(bk.values()):>+10.0f}")
    print("\n== per rule, IS + OOS: P&L per rule-day (pp) by arm")
    rules = sorted({r["rule"] for r in out})
    arms = [(k, ex) for k in OFFSETS for ex in EXITS]
    print(f"   {'rule':17}" + "".join(f"{['ATM', 'O+1', 'O+2'][k] + ' ' + ex:>15}" for k, ex in arms))
    for rn in rules:
        line = f"   {rn:17}"
        for k, ex in arms:
            bk = defaultdict(float)
            for r in out:
                if r["rule"] == rn and r["k"] == k and r["ex"] == ex and r["day"] >= IS0:
                    bk[r["day"]] += r["pnl"]
            line += f"{(np.mean(list(bk.values())) if bk else float('nan')):>+15.1f}"
        print(line)
    print("\n== VWAPX exit tags (share of trades the VWAP signal closed), IS + OOS, ATM")
    for ex in ("VWAPX", "DEP+VWAPX"):
        t = [r["tag"] for r in out if r["k"] == 0 and r["ex"] == ex and r["day"] >= IS0]
        print(f"   {ex:10} n={len(t)}  " + "  ".join(f"{g} {t.count(g) / len(t) * 100:.0f}%" for g in sorted(set(t))))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    a = ap.parse_args()
    out = build() if (a.rebuild or not os.path.exists(CACHE)) else pickle.load(open(CACHE, "rb"))
    report(out)
