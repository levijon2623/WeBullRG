"""
explore_bot_vs_random.py
========================
THE BOT'S HISTORICAL TRIGGERS AGAINST MATCHED RANDOM ENTRIES (user, 2026-12-04)

"The comparison of the bot's historical trades to random is a good idea, to better understand the starting point."

EXPLORATORY / DESCRIPTIVE -- nothing is scored against a locked hypothesis, nothing changes a rule. The rules were SELECTED
on this history (split 2025-08-21: before = where they were picked, after = out of sample), so every "real" number before
the split carries selection bias; read the OOS column for the honest picture.

WHAT IS NEW. The exit studies (check_trigger_paths, check_exit_sweep, check_giveback, check_volume_exit ...; memory
cleanbot-bot-exit-history) all measured the bot's triggers on their own. "94% green at some point", "63% favourable at
60 min" have no baseline. Here every trigger gets matched random entries pushed through the SAME builder (contract pick,
$0.50 floor), the SAME deployed exit (sim_core.policy_for) and the SAME fills (botcap + research_cap, commission_frac):
  NULL A  same rule, same DAY, 20 random minutes within +-30 min (inside the rule's hours, >= NO_ENTRY_BEFORE, < 15:00)
          -> does the flow trigger's TIMING add anything within the day?
  NULL B  same rule, same MINUTE, 20 random other sessions in the deployed window, regime / amp / amt gates OFF
          -> does the rule's DAY selection (regime gates + trigger present) add anything?
  NULL C  same rule, same MINUTE, up to 20 random other sessions that PASS the rule's day gates (regime / amp / amt)
          -> splits B: real vs C = the flow trigger's day; C vs B = the regime gate.
  NULL A+ null A restricted to entries AFTER the trigger (+1..+30 min) -- A's earlier entries "know" a trigger is coming.
Outcomes per entry: the deployed exit's ROE; held to the rule's flatten; peak ROE a sell could have booked (bid - 0.5 x
spread, less fees); ever green; the underlying move in the trade's direction at +15 / +60 / +120 min and at the flatten.
Lift = real - mean(its matched randoms); 95% intervals from a day-block bootstrap.
Populations: ALL (every gated trigger, overlapping), FIRST (first per rule-day), TAKEN (sim_core.walk: one position per
ticker, deployed exit -- the book). Plus, for the TAKEN book: how many triggers arrive while a position is open (the live
guard bot_runner.py `if ticker in self.active_snipes: continue`) and what those refused triggers did on their own.

RESULT 2026-12-04 (1,424 gated triggers on 118 rule-days, five research rules, option-bars cache 2024-08-20 .. 2026-08-21; lifts = real - random):
  * "Ever green" is a property of ANY 0DTE entry: random days at the same minute go green 88-90% of the time with a
    mean peak sellable ROE ~+80%; the bot's 92-94% is barely above it. MFE in hindsight says almost nothing.
  * THE MINUTE DOES NOT MATTER. vs NULL A (same day +-30 min), ALL triggers OOS: deployed +1.8% [-2.1, +6.3],
    underlying +60m -0.0 bp, to flatten +0.1 bp. vs NULL A+ (entries 1-30 min AFTER the trigger, no look-ahead):
    deployed +2.2 [-4.7, +8.6]; TAKEN OOS -1.4. Entering half an hour late costs nothing.
  * THE DAY DOES. vs NULL B (same minute, random day, gates off) ALL OOS: deployed +44.9 [+22.2, +66.7], held to
    flatten +96.9, underlying to flatten +38.4 bp [+11.8, +64.8] (IS +20.3 / +38.7 bp) -- every rule positive.
  * AND IT IS THE TRIGGER, NOT THE REGIME GATE. vs NULL C (same minute, random days that PASS the rule's day gates)
    ALL OOS: deployed +38.8 [+17.5, +58.9], underlying to flatten +31.6 bp [+6.4, +58.7]; regime-passing days alone
    earn ~+1.6% / +10 bp, little over gates-off days. A big flow crossover marks a day that keeps going in its
    direction for hours (flow moves WITH price -- cleanbot-cue-bars -- so this is intraday momentum by another name).
  * DURING HOLDS: 82% of taken trades see >= 1 more gated trigger while open (median 4; the first ~9 min after
    entry); that first refused trigger alone books +28.6% vs the held trade's +32.9% -- swapping changes nothing,
    consistent with check_volume_exit (-2029pp OOS).
  * POINTER, NOT A RESULT: on the SAME entries, held-to-flatten beats the deployed trail almost everywhere (OOS
    TAKEN median -4.0 -> +6.2%, mean +40.5 -> +65.2; IS TAKEN mean +11.5 -> +26.9). Per-entry, not a walk -- holding
    changes which later triggers are taken -- so it does not overturn check_exit_sweep by itself.

Usage: python explore_bot_vs_random.py [--rebuild]      (cache: _exit_lab_cache/bot_vs_random.pkl, git-ignored)
"""
import argparse
import datetime as dt
import os
import pickle
from collections import defaultdict

import numpy as np

import config
import directional_flow_backtester as D
import sim_core

DIR = "_exit_lab_cache"
CACHE = os.path.join(DIR, "bot_vs_random.pkl")
SPLIT = dt.date(2025, 8, 21)
N_RAND = 20
WIN = 30
SEED = 20261204


def _trig(d, mod, direction):
    return dict(date=d, ts=np.datetime64(f"{d.isoformat()}T{mod // 60:02d}:{mod % 60:02d}:00"), hour=mod // 60,
                dir=direction, abs_flow=1e18, mu=0.0, sd=1.0)


def _build(rule, keys, gates_off=False):
    """Payloads for arbitrary (date, minute) entries through THE builder. -> {(date, mod): payload}"""
    rb = {k: v for k, v in rule.items() if k not in ("min_flow_pct", "flow_zscore")}
    rb["flow_abs"] = 0.0
    if gates_off:
        for k in ("regime", "amp_min", "amt_open"):
            rb.pop(k, None)
    trigs = [_trig(d, m, rule["direction"].upper()) for d, m in sorted(keys)]
    return {(d, m): p for d, m, p in sim_core.build_candidates(D, rb, trigs=trigs)}


def _underlying(tk):
    tb = D._ticker_bars(tk)
    u = tb.groupby(["date", "minute_et"])["underlying_close"].median()
    out = {}
    for d, s in u.groupby(level=0):
        mi = s.index.get_level_values(1)
        out[d] = ((mi.hour * 60 + mi.minute).to_numpy(int), s.to_numpy(float))
    return out


def _outcomes(path, pol, em, cap, und, d, m, side):
    e_mid, e_ask, cl, hi, lo, bid, ask, mod = path
    dep = sim_core.simulate(path, pol, em, fill="botcap", cush_cap=cap)[0]
    hold = sim_core.simulate(path, {}, em, fill="botcap", cush_cap=cap)[0]
    entry = min(round(e_mid + 0.01, 2), round(e_ask, 2))
    ok = (mod < em) & (bid > 0)
    if ok.any():
        sell = bid[ok] - 0.5 * np.maximum(ask[ok] - bid[ok], 0)
        peak = float(np.max(sell / entry - 1.0)) - D.commission_frac(entry)
    else:
        peak = np.nan
    r = dict(dep=dep * 100, hold=hold * 100, peak=peak * 100, green=float(peak > 0) if peak == peak else np.nan)
    u = und.get(d)
    for h in (15, 60, 120, "eod"):
        r[f"u{h}"] = np.nan
    if u is not None:
        um, uc = u
        i0 = np.searchsorted(um, m, side="right") - 1
        if i0 >= 0:
            p0 = uc[i0]
            for h in (15, 60, 120, "eod"):
                t = em if h == "eod" else m + h
                if t > em:
                    continue
                i = np.searchsorted(um, t, side="right") - 1
                if i > i0:
                    r[f"u{h}"] = side * (uc[i] - p0) / p0 * 1e4
    return r


def build():
    rng = np.random.default_rng(SEED)
    rows = []          # one per real gated trigger
    holds = []         # one per TAKEN trade
    for rule in sim_core.research_rules():
        tk, name = rule["ticker"], rule["name"]
        side = 1 if rule["direction"].upper() == "CALL" else -1
        pol, em, cap = sim_core.policy_for(rule), sim_core.eod_mod(rule), sim_core.research_cap(tk)
        hours = set(rule.get("hours", range(9, 15)))
        print(f"{name}: triggers ...", flush=True)
        trigs = sim_core.deployed_trigs(D, rule)
        cand = sim_core.deployed_candidates(D, rule, trigs=trigs)
        if not cand:
            continue
        und = _underlying(tk)
        days = sorted(d for d in und if d >= sim_core.DEPLOYED_START and d <= max(c[0] for c in cand))

        def allowed(mm):
            return (mm // 60) in hours and mm // 60 < 15 and mm >= config.NO_ENTRY_BEFORE_MOD

        ka, kb, kc, plan = set(), set(), set(), []
        for d, m, _p in cand:
            offs = [o for o in range(-WIN, WIN + 1) if o and allowed(m + o)]
            a = [(d, m + int(o)) for o in rng.choice(offs, size=min(N_RAND, len(offs)), replace=False)] if offs else []
            pool = [x for x in days if x != d]
            b = [(x, m) for x in rng.choice(pool, size=min(N_RAND, len(pool)), replace=False)] if pool else []
            c = [(x, m) for x in rng.choice(pool, size=min(4 * N_RAND, len(pool)), replace=False)] if pool else []
            ka.update(a); kb.update(b); kc.update(c); plan.append((a, b, c))
        print(f"  {len(cand)} real, building {len(ka)} null-A + {len(kb)} null-B + {len(kc)} null-C entries ...", flush=True)
        pa, pb, pc = _build(rule, ka), _build(rule, kb, gates_off=True), _build(rule, kc)
        memo = {}

        def oc(key, p):
            if key not in memo:
                memo[key] = _outcomes(p, pol, em, cap, und, key[0], key[1], side)
            return memo[key]

        picks = []
        sim_core.walk(cand, pol, em, fill="botcap", cush_cap=cap, picks_out=picks)
        taken = {ci: xm for ci, xm in picks}
        seen_day = set()
        for ci, ((d, m, p), (a, b, c)) in enumerate(zip(cand, plan)):
            ra = [oc(k, pa[k]) for k in a if k in pa]
            rap = [oc(k, pa[k]) for k in a if k in pa and k[1] > m]
            rc = [_outcomes(pc[k], pol, em, cap, und, k[0], k[1], side) for k in [k for k in c if k in pc][:N_RAND]]
            rb_ = [_outcomes(pb[k], pol, em, cap, und, k[0], k[1], side) for k in b if k in pb]
            rows.append(dict(rule=name, tk=tk, day=d, mod=m, real=oc((d, m), p), A=ra, B=rb_, C=rc, Ap=rap,
                             first=(d not in seen_day), taken=ci in taken))
            seen_day.add(d)
        for ci, xm in picks:
            d, m, _p = cand[ci]
            during = [cj for cj, (dj, mj, _q) in enumerate(cand) if dj == d and m < mj < xm]
            holds.append(dict(rule=name, day=d, mod=m, exit=xm, real=oc((d, m), cand[ci][2]),
                              refused=[oc((d, cand[cj][1]), cand[cj][2]) for cj in during],
                              refused_mods=[cand[cj][1] for cj in during]))
    os.makedirs(DIR, exist_ok=True)
    pickle.dump(dict(rows=rows, holds=holds), open(CACHE, "wb"))
    return rows, holds


def boot(day_vals, reps=2000, seed=7):
    """day_vals: {day: [values]} -> (mean, lo, hi) by resampling days."""
    ds = list(day_vals)
    if not ds:
        return np.nan, np.nan, np.nan
    sums = np.array([np.nansum(day_vals[d]) for d in ds]); cnts = np.array([np.sum(~np.isnan(day_vals[d])) for d in ds])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ds), size=(reps, len(ds)))
    bs = sums[idx].sum(1) / np.maximum(cnts[idx].sum(1), 1)
    return sums.sum() / max(cnts.sum(), 1), *np.percentile(bs, [2.5, 97.5])


METRICS = [("dep", "deployed exit ROE %"), ("hold", "held to flatten ROE %"), ("peak", "peak sellable ROE %"),
           ("green", "ever green (share)"), ("u15", "underlying +15m bp"), ("u60", "underlying +60m bp"),
           ("u120", "underlying +120m bp"), ("ueod", "underlying to flatten bp")]


def table(rows, null, label):
    desc = {"A": "same day +-30 min", "Ap": "same day, +1..+30 min AFTER the trigger",
            "B": "same minute, random day, gates off", "C": "same minute, random day passing the rule's day gates"}
    print(f"\n   {label}: real vs NULL {null} ({desc[null]})")
    print(f"   {'':26}{'n':>5}  {'real':>8} {'random':>8}   {'lift [95% day-block]':>24}")
    for k, lab in METRICS:
        dv, n, rs, ms = defaultdict(list), 0, [], []
        for r in rows:
            v = r["real"][k]
            rv = [x[k] for x in r[null] if x[k] == x[k]]
            if v != v or len(rv) < (3 if null == "Ap" else 5):
                continue
            dv[r["day"]].append(v - np.mean(rv)); rs.append(v); ms.append(np.mean(rv)); n += 1
        if not n:
            continue
        mu, lo, hi = boot({d: np.array(x) for d, x in dv.items()})
        sc = 100 if k == "green" else 1
        print(f"   {lab:26}{n:>5}  {np.mean(rs) * sc:>8.1f} {np.mean(ms) * sc:>8.1f}   "
              f"{mu * sc:>+7.1f} [{lo * sc:>+6.1f},{hi * sc:>+6.1f}]")


def report(rows, holds):
    print(f"\n{len(rows)} gated triggers on {len({(r['rule'], r['day']) for r in rows})} rule-days; "
          f"null A matched {np.mean([len(r['A']) for r in rows]):.1f}/trigger, null B {np.mean([len(r['B']) for r in rows]):.1f}")
    for pop, f in (("TAKEN (the book: one position per ticker, deployed exit)", lambda r: r["taken"]),
                   ("FIRST trigger per rule-day", lambda r: r["first"]),
                   ("ALL gated triggers (overlapping)", lambda r: True)):
        for per, g in (("IS (before 2025-08-21, where the rules were picked)", lambda r: r["day"] < SPLIT),
                       ("OOS (2025-08-21 on)", lambda r: r["day"] >= SPLIT)):
            sub = [r for r in rows if f(r) and g(r)]
            print(f"\n== {pop} -- {per}: {len(sub)}")
            for null in ("A", "Ap", "B", "C"):
                table(sub, null, "")
    print("\n== per rule, TAKEN, deployed-exit ROE % and underlying +60m bp, all periods (null A / null B)")
    for name in sorted({r["rule"] for r in rows}):
        sub = [r for r in rows if r["rule"] == name and r["taken"]]
        out = []
        for k in ("dep", "u60"):
            for null in ("A", "B", "C"):
                dv = defaultdict(list)
                for r in sub:
                    rv = [x[k] for x in r[null] if x[k] == x[k]]
                    if r["real"][k] == r["real"][k] and len(rv) >= 3:
                        dv[r["day"]].append(r["real"][k] - np.mean(rv))
                mu, lo, hi = boot({d: np.array(x) for d, x in dv.items()})
                out.append(f"{k} {null} {mu:+.1f} [{lo:+.1f},{hi:+.1f}]")
        print(f"   {name:18} n={len(sub):>4}  " + "  ".join(out))

    print("\n== triggers arriving DURING a hold (the live guard refuses them)")
    nh = len(holds)
    w = [h for h in holds if h["refused"]]
    print(f"   {nh} taken trades; {len(w)} ({len(w) / max(nh, 1) * 100:.0f}%) had >=1 trigger arrive while open; "
          f"{sum(len(h['refused']) for h in holds)} refused in all (median {np.median([len(h['refused']) for h in w]) if w else 0:.0f} per such hold)")
    if w:
        held = np.array([h["real"]["dep"] for h in w])
        first_ref = np.array([h["refused"][0]["dep"] for h in w])
        gap = np.array([h["refused_mods"][0] - h["mod"] for h in w])
        print(f"   on those holds: the held trade booked {held.mean():+.1f}% (median {np.median(held):+.1f}); "
              f"the FIRST refused trigger, taken on its own with the same exit, {np.nanmean(first_ref):+.1f}% "
              f"(median {np.nanmedian(first_ref):+.1f}); it arrived a median {np.median(gap):.0f} min after the entry")
        # what was the held trade's open ROE when the first refused trigger arrived? (sell-side mark)
        print("   (exit-and-re-enter as a POLICY was already scored: check_volume_exit, -2029pp OOS)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    a = ap.parse_args()
    if a.rebuild or not os.path.exists(CACHE):
        rows, holds = build()
    else:
        z = pickle.load(open(CACHE, "rb")); rows, holds = z["rows"], z["holds"]
    report(rows, holds)
