"""
explore_exit_step1.py -- EXIT LAB STEP 1 (user, 2026-12-04: "start Step 1 with my trades and the bot's too"). Do real ENTRIES
lift the chance that a MES-style bracket hits its target first, over random entries? Step 0 (explore_mes_scalp) says a
$0.40-0.60 SPY-move scalp breaks even only if the entry lifts the target-first rate by ~11-17 points. Descriptive.

ENTRY SETS
  USER      the user's own discretionary entries: manual_executions.jsonl "open" rows (adopted positions dropped), SPY / QQQ
            / IWM, calls = long, puts = short; entry time to the second. (Copied from the box to _exit_lab_cache/, never
            committed.)
  BOT_LIVE  the bot's logged entries (bot_executions_log.jsonl ENTRY_*), SPY / QQQ / IWM.
  BOT_SIM   the deployed rules' full trigger history from the simulator (sim_core.deployed_candidates: SPY CHOP CALL, QQQ /
            IWM HIVOL CALL), entry at the trigger minute's end -- cached in _exit_lab_cache/bot_sim.json.
PATH     each ticker's last price per 15 seconds from the option tape (explore_breach_patterns.path); the entry price is the
         first 15-second bar at or after the entry time. Lake tape ends 2026-11-25.
BRACKETS in basis points of the entry price, so QQQ / IWM count too (~ SPY $ at 730): targets 5.5 / 6.8 / 8.2 bp (~$0.40
         / $0.50 / $0.60), stops 4.1 / 5.5 bp (~$0.30 / $0.40), time limits 2 / 5 / 10 min; a target needs one ES tick
         through (+0.35 bp); first of target / stop / time.
MATCHED RANDOM  for every entry, 20 entries at random 15-second bars within +-30 min on the SAME ticker, day and side
         (09:35-15:30): the same day's volatility and time of day, no signal.
OUTPUT   per entry set and cell: target-first rate of the real entries minus their matched randoms, with a day-block
         bootstrap 95% interval; and the 5-minute maximum favourable excursion (MFE) in bp vs the randoms. For USER,
         also where their own exits landed (the underlying move entry -> their close, bp).

    python explore_exit_step1.py            (--rebuild-sim to recompute the bot's trigger history)

RESULT 2026-12-04 (lake path to 2026-11-25):
  USER 270 entries / 30 days (SPY 170, IWM 89, QQQ 11): target-first lift over matched random +3 to +5 pts at 2-5 min
    (CIs ~ -1 .. +11), fading to +1-3 by 10 min; 5-min MFE +1.6 bp [+0.1, +3.5]; calls +4.4, puts +5.8; SPY MFE +2.2 bp,
    IWM +0.3. Own exits: median hold 92 s, underlying move entry -> exit +0.14 bp (median -0.67), positive 45%. On MES the
    +4.9 pts is worth ~$1.3/trade against a -$4.6 base -> still ~-$3.2.
  BOT_LIVE 55 entries / 13 days (QQQ, IWM): +10 to +18 pts at 5-10 min (several CIs above 0) -- but BOT_SIM, the same rules'
    658 entries over 2 years: ~0 everywhere (-0.7 .. +1.3 pts). The live sample is small (many cells); its history says no.
  None clears the +11-17 pts a MES scalp needs.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
import explore_breach_patterns as E      # noqa: E402

NY = ZoneInfo("America/New_York")
DIR = "_exit_lab_cache"
TARGETS, STOPS, LIMITS = (5.5, 6.8, 8.2), (4.1, 5.5), (2, 5, 10)
THRU = 0.35
N_RAND, SEED = 20, 20261204
LAST_DAY = dt.date(2026, 11, 25)


def load_entries(rebuild_sim=False):
    out = []
    m = [json.loads(x) for x in open(os.path.join(DIR, "manual_executions.jsonl")) if x.strip()]
    closes = {r["trade_id"]: r for r in m if r.get("kind") == "close"}
    for r in m:
        if r.get("kind") != "open" or r.get("adopted") or r.get("ticker") not in ("SPY", "QQQ", "IWM"):
            continue
        t = dt.datetime.fromtimestamp(r["ts"], NY)
        c = closes.get(r["trade_id"])
        out.append(dict(src="USER", tk=r["ticker"], day=t.date(), sec=t.hour * 3600 + t.minute * 60 + t.second,
                        side=1 if r.get("right") == "C" else -1,
                        exit_sec=(lambda x: x.hour * 3600 + x.minute * 60 + x.second)(dt.datetime.fromtimestamp(c["ts"], NY))
                        if c else None))
    b = [json.loads(x) for x in open(os.path.join(DIR, "bot_executions_log.jsonl")) if x.strip()]
    for r in b:
        if str(r.get("action", "")).startswith("ENTRY") and r.get("ticker") in ("SPY", "QQQ", "IWM"):
            t = dt.datetime.fromisoformat(r["timestamp"]).astimezone(NY)
            out.append(dict(src="BOT_LIVE", tk=r["ticker"], day=t.date(), sec=t.hour * 3600 + t.minute * 60 + t.second,
                            side=1 if r.get("direction") == "CALL" else -1, exit_sec=None))
    sim_f = os.path.join(DIR, "bot_sim.json")
    if rebuild_sim or not os.path.exists(sim_f):
        import config
        import sim_core
        import directional_flow_backtester as D
        sims = []
        for rule in config.RULES:
            if rule.get("enabled", True) and rule["ticker"] in ("SPY", "QQQ", "IWM"):
                for d, mod, _p in sim_core.deployed_candidates(D, rule):
                    sims.append(dict(tk=rule["ticker"], day=str(d), mod=int(mod), side=1 if rule["direction"] == "CALL" else -1))
        json.dump(sims, open(sim_f, "w"))
    for r in json.load(open(sim_f)):
        out.append(dict(src="BOT_SIM", tk=r["tk"], day=dt.date.fromisoformat(r["day"]), sec=(r["mod"] + 1) * 60,
                        side=r["side"], exit_sec=None))
    return [e for e in out if e["day"] <= LAST_DAY and 34200 + 5 * 60 <= e["sec"] <= 34200 + 6 * 3600]


def bracket(c, i, side, T, X, n):
    """(target_first, stop_first, gross_bp) for an entry at bar i."""
    p0 = c[i]
    w = side * (c[i + 1:i + 1 + n] - p0) / p0 * 1e4
    if not len(w):
        return None
    ht = np.flatnonzero(w >= T + THRU); hx = np.flatnonzero(w <= -X)
    it = ht[0] if len(ht) else 10 ** 6; ix = hx[0] if len(hx) else 10 ** 6
    if it < ix:
        return 1, 0, T
    if ix < it:
        return 0, 1, min(float(w[ix]), -X)
    return 0, 0, float(w[-1])


def mfe(c, i, side, n):
    p0 = c[i]
    w = side * (c[i + 1:i + 1 + n] - p0) / p0 * 1e4
    return float(w.max()) if len(w) else np.nan


def one_day(args):
    day, ents = args
    P = E.path(day)
    rng = np.random.default_rng(int(day.strftime("%Y%m%d")))
    rows = []
    lo, hi = (34200 + 5 * 60 - 34200) // E.BAR, (34200 + 6 * 3600 - 34200) // E.BAR
    for e in ents:
        c = P.get(e["tk"])
        if c is None:
            continue
        i = int(np.ceil((e["sec"] - 34200) / E.BAR))
        if not (0 <= i < len(c) - 41):
            continue
        rnd = rng.integers(max(lo, i - 120), min(hi, i + 120) + 1, N_RAND)
        rec = dict(src=e["src"], tk=e["tk"], day=day, side=e["side"], mfe5=mfe(c, i, e["side"], 20),
                   mfe5_r=float(np.nanmean([mfe(c, j, e["side"], 20) for j in rnd])))
        if e.get("exit_sec"):
            k = int(np.ceil((e["exit_sec"] - 34200) / E.BAR))
            if i < k < len(c):
                rec["user_exit_bp"] = e["side"] * (c[k] - c[i]) / c[i] * 1e4
                rec["hold_s"] = e["exit_sec"] - e["sec"]
        for N in LIMITS:
            n = N * 60 // E.BAR
            for T in TARGETS:
                for X in STOPS:
                    a = bracket(c, i, e["side"], T, X, n)
                    rr = [bracket(c, j, e["side"], T, X, n) for j in rnd]
                    rr = [x for x in rr if x]
                    if not a or not rr:
                        continue
                    rec[f"t_{T}_{X}_{N}"] = a[0]
                    rec[f"tr_{T}_{X}_{N}"] = float(np.mean([x[0] for x in rr]))
                    rec[f"g_{T}_{X}_{N}"] = a[2]
                    rec[f"gr_{T}_{X}_{N}"] = float(np.mean([x[2] for x in rr]))
        rows.append(rec)
    return rows


def boot_diff(g, a, b, rng, n=2000):
    d = (g[a] - g[b]).to_numpy(float)
    days = g.day.to_numpy()
    ud, inv = np.unique(days, return_inverse=True)
    s = np.bincount(inv, weights=d, minlength=len(ud)); k = np.bincount(inv, minlength=len(ud)).astype(float)
    bs = [s[j].sum() / k[j].sum() for j in (rng.integers(0, len(ud), len(ud)) for _ in range(n))]
    return d.mean(), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))


def main():
    ents = load_entries("--rebuild-sim" in sys.argv)
    by = defaultdict(list)
    for e in ents:
        by[e["day"]].append(e)
    print(f"entries: " + ", ".join(f"{s} {sum(e['src'] == s for e in ents)}" for s in ("USER", "BOT_LIVE", "BOT_SIM")), flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for r in ex.map(one_day, sorted(by.items()), chunksize=2):
            rows += r
    df = pd.DataFrame(rows)
    df.to_pickle(os.path.join(DIR, "step1.pkl"))
    rng = np.random.default_rng(SEED)
    for src in ("USER", "BOT_LIVE", "BOT_SIM"):
        g = df[df.src == src]
        if len(g) < 20:
            continue
        m, lo, hi = boot_diff(g, "mfe5", "mfe5_r", rng)
        print(f"\n== {src}: {len(g)} entries on {g.day.nunique()} days ({', '.join(f'{t} {(g.tk == t).sum()}' for t in ('SPY', 'QQQ', 'IWM'))})")
        print(f"   5-min max favourable excursion: {g.mfe5.mean():.1f} bp vs matched random {g.mfe5_r.mean():.1f} bp -> "
              f"{m:+.1f} [{lo:+.1f}, {hi:+.1f}]")
        if src == "USER" and "user_exit_bp" in g:
            u = g.dropna(subset=["user_exit_bp"])
            print(f"   own exits: median hold {u.hold_s.median():.0f}s, underlying move entry -> exit {u.user_exit_bp.mean():+.2f} bp "
                  f"(median {u.user_exit_bp.median():+.2f}), positive {(u.user_exit_bp > 0).mean() * 100:.0f}%")
        print(f"   {'bracket (target/stop bp, min)':32} {'target-first: entries vs random':>34}   lift [95%]            gross bp vs random")
        for N in LIMITS:
            for T in TARGETS:
                for X in STOPS:
                    k = f"{T}_{X}_{N}"
                    if f"t_{k}" not in g:
                        continue
                    h = g.dropna(subset=[f"t_{k}", f"tr_{k}"])
                    d, l2, h2 = boot_diff(h, f"t_{k}", f"tr_{k}", rng)
                    print(f"   T {T:3.1f} X {X:3.1f} {N:2d}m {'':14} {h[f't_{k}'].mean() * 100:5.1f}% vs {h[f'tr_{k}'].mean() * 100:5.1f}%"
                          f"   {d * 100:+5.1f} [{l2 * 100:+5.1f},{h2 * 100:+5.1f}]   {h[f'g_{k}'].mean():+5.2f} vs {h[f'gr_{k}'].mean():+5.2f}")


if __name__ == "__main__":
    main()
