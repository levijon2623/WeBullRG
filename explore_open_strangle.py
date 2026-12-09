"""
explore_open_strangle.py -- open a long 0DTE strangle at the bell beyond the implied-move band, and leg into a credit spread
on a quick pop (user, 2026-12-08). EXPLORATORY on SPENT data (the condor lake 2023-10..2026-11 has been read many times):
descriptive only, for ideas.

THE IDEA (user): right at the open buy a call 2 strikes past the 65% (or 90%) band high and a put 2 strikes past the band
low. In the first 10 minutes, does each leg become profitable even briefly, how often, by how much? If a leg reaches +5%,
immediately SELL the band strike on that side (the 65% / 90% strike, nearer the money) -> a credit spread (short band
strike, long the further one) opened for a net credit: the "small gain that adds up".

ENTRIES  BELL  09:31 quotes, band = the PRE-OPEN band (prior session's 15:55 next-expiry straddle x implied_move.RATIOS pm,
               anchored at its spot) -- the only band known at the bell.
         09:36 quotes, band = the AM band (09:35 straddle x RATIOS am), the live band.
STRIKES  band strike KB = first listed strike at / beyond the band edge (quoted at entry); LONG = two listed strikes further.
         Same-day expiry (0DTE), SPY / QQQ / IWM.
FILLS    the user's real 0DTE fills: buy mid + $0.0006, sell mid - $0.0008 per share, fees $0.045 per contract per order.
WINDOW   10 minutes after entry, 1-minute quotes (no intra-minute peaks -- the "briefly" is measured at minute closes).
         GAIN = (sell value - cost) / cost each minute; HIT = first minute GAIN >= +5%.
OUTCOMES per leg (in $ per contract):
  SCALP    hit -> sell the long at the hit minute (~+5%); no hit -> sell at the window end.
  LEG-IN   hit -> sell KB at the hit minute (credit spread), hold both to 15:55, close at user fills (no quote in the last
           10 min -> intrinsic + $0.01, the condor exit fix); no hit -> sell the long at the window end.
  HOLD     the long alone to 15:55 (reference).
Reported: hit rate and max gain by band / entry / ticker / entry price tier; per-leg and per-strangle P&L; the net credit
of the legged spreads and how they finished; by period (P1 2023-10..2025-08-20, P2 ..2026-10-02, LIVE 2026-10-05..).

RESULT (2026-12-08, 769 lake days, 17,604 legs; printout _open_strangle.txt) -- descriptive, spent data.
  HOW OFTEN +5% within 10 min (minute-close quotes): 65% band, 09:36 entry: calls 48%, puts 57% (median max gain +2.8% /
  +8.9%); 90% band 28% / 44%; at the BELL (pre-open band) lower (42 / 50%, 24 / 32%). Per strangle: at least one leg
  hits 83% (65%, 09:36) / 62% (90%); both legs 21% / 11%. Legs under $3 rarely hit (tick size); $10+ legs ~60%.
  P&L per leg ($/contract, user fills + fees): SCALP (+5% or out at 10 min) -0.37 (65%, 09:36), -0.32 (90%); LEG-IN
  -0.09 / -0.57; HOLD the long -1.33 / +0.11. BELL entries worse (-0.8..-1.5).
  The legged credit spreads themselves (when a leg hit): 65% 09:36 credit $26.9 on $2 wide, mean +$3.64, win 81%, worst
  -$335; 90% credit $9.7, +$0.70, win 91% -- the condor's thin short-premium profile; the legs that never pop lose about
  what the legged ones make. LIVE era (10-05..11-25) leg-in -$2.5..-$4.6 per leg. SPY 65% the only ticker ~+0.17.
  READ: "briefly profitable" is common (half the legs, 83% of strangles), but it is the minute-to-minute wiggle of a
  cheap option; it does not add up after the misses and fills.

    python -X utf8 explore_open_strangle.py
"""
from __future__ import annotations

import datetime as dt
import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

BUY, SELL, FEE = 0.0006, 0.0008, 0.00045
WIN, HIT = 10, 0.05
M_EXIT = 15 * 60 + 55
TKS = ("SPY", "QQQ", "IWM")
CACHE = os.path.join(ROOT, "_ic_cache", "open_strangle.pkl")


def bands():
    import polars as pl
    st = pl.concat([pl.read_parquet(f) for f in glob.glob("_implied_move_cache/*.parquet")
                    if pl.read_parquet_schema(f).get("win") is not None], how="diagonal")
    st = st.filter(pl.col("root").is_in(list(TKS)) & pl.col("strad").is_not_null())
    am, pm = {}, {}
    for r in st.iter_rows(named=True):
        if r["win"] == "am" and r["expiry"] == r["date"]:
            am[(r["date"], r["root"])] = (float(r["spot"]), float(r["strad"]))
        elif r["win"] == "pm" and r["expiry"] > r["date"]:
            pm[(r["expiry"], r["root"])] = (float(r["spot"]), float(r["strad"]))     # keyed by the day it is FOR
    return am, pm


def one_day(args):
    path, day, bd = args
    import check_ic_vol_trade as VT
    import check_band_followups as BF
    import implied_move as IM
    book = VT.day_book(path, day)
    U = BF.upaths(path, day)
    rows = []
    for tk in TKS:
        bk = book.get(tk)
        if not bk:
            continue
        for entry, m_in, fam in (("BELL", 9 * 60 + 31, "pm"), ("0936", 9 * 60 + 36, "am")):
            b = bd.get((entry, tk))
            if not b:
                continue
            A, S = b
            for tau in (0.65, 0.90):
                up, dn = IM.RATIOS[tk][fam][tau]
                hi, lo = A + up * S, A - dn * S
                for right, edge in (("call", hi), ("put", lo)):
                    ks = sorted(k[2] for k in bk if k[0] == day and k[1] == right and VT.quote(bk, k, m_in, 3) is not None)
                    if right == "call":
                        cand = [k for k in ks if k >= edge]
                        if len(cand) < 3:
                            continue
                        kb, kl = cand[0], cand[2]
                    else:
                        cand = [k for k in reversed(ks) if k <= edge]
                        if len(cand) < 3:
                            continue
                        kb, kl = cand[0], cand[2]
                    qL = VT.quote(bk, (day, right, kl), m_in, 3)
                    mid = (qL[0] + qL[1]) / 2
                    cost = mid + BUY + FEE
                    if cost <= 0:
                        continue
                    gains, hit_m = [], None
                    for m in range(m_in + 1, m_in + WIN + 1):
                        q = VT.quote(bk, (day, right, kl), m, 1)
                        if q is None:
                            continue
                        sv = max((q[0] + q[1]) / 2 - SELL, 0.0) - FEE
                        g = (sv - cost) / cost
                        gains.append(g)
                        if hit_m is None and g >= HIT:
                            hit_m = m
                    if not gains:
                        continue
                    qe = VT.quote(bk, (day, right, kl), m_in + WIN, 3)
                    end_sv = (max((qe[0] + qe[1]) / 2 - SELL, 0.0) - FEE) if qe else 0.0
                    xL = BF.xquote(VT, bk, (day, right, kl), M_EXIT, U.get(tk))
                    xB = BF.xquote(VT, bk, (day, right, kb), M_EXIT, U.get(tk))
                    hold = ((max((xL[0] + xL[1]) / 2 - SELL, 0.0) - FEE) - cost) if xL else np.nan
                    r = dict(tk=tk, day=day, entry=entry, tau=tau, right=right, kb=kb, kl=kl, cost=cost, maxg=max(gains),
                             hit=hit_m is not None, hit_after=(hit_m - m_in) if hit_m else np.nan, hold=hold)
                    if hit_m is not None:
                        qh = VT.quote(bk, (day, right, kl), hit_m, 1)
                        scalp = (max((qh[0] + qh[1]) / 2 - SELL, 0.0) - FEE) - cost
                        qb = VT.quote(bk, (day, right, kb), hit_m, 2)
                        if qb is not None and xL and xB:
                            sell_kb = (qb[0] + qb[1]) / 2 - SELL - FEE
                            credit = sell_kb - cost
                            close = ((xB[0] + xB[1]) / 2 + BUY + FEE) - (max((xL[0] + xL[1]) / 2 - SELL, 0.0) - FEE)
                            r.update(credit=credit, legin=credit - close, width=abs(kl - kb))
                        else:
                            r.update(credit=np.nan, legin=np.nan, width=abs(kl - kb))
                    else:
                        scalp = end_sv - cost
                        r.update(credit=np.nan, legin=end_sv - cost, width=abs(kl - kb))
                    r["scalp"] = scalp
                    rows.append(r)
    return rows


def build():
    am, pm = bands()
    paths = {dt.date.fromisoformat(os.path.basename(os.path.dirname(p)).split("=")[1]): p
             for p in glob.glob("lake/silver/option-contracts-1m/date=*/bars.parquet")}
    jobs = []
    for d, p in sorted(paths.items()):
        bd = {}
        for tk in TKS:
            if (d, tk) in pm:
                bd[("BELL", tk)] = pm[(d, tk)]
            if (d, tk) in am:
                bd[("0936", tk)] = am[(d, tk)]
        if bd:
            jobs.append((p, d, bd))
    print(f"{len(jobs)} lake days", flush=True)
    rows = []
    with ProcessPoolExecutor(6) as ex:
        for i, r in enumerate(ex.map(one_day, jobs, chunksize=4), 1):
            rows += r
            if i % 100 == 0:
                print(f"  {i}/{len(jobs)}", flush=True)
    D = pd.DataFrame(rows)
    D.to_pickle(CACHE)
    return D


def period(d):
    return "P1" if d <= dt.date(2025, 8, 20) else ("P2" if d <= dt.date(2026, 10, 2) else "LIVE")


def report(D):
    D = D.copy()
    D["per"] = D.day.map(period)
    D["tier"] = pd.cut(D.cost, [0, 0.03, 0.10, 0.30, 99], labels=["<$3", "$3-10", "$10-30", ">=$30"])
    for c in ("scalp", "legin", "hold", "credit"):
        D[c] = D[c] * 100                                           # $ per contract
    D["cost_c"] = D.cost * 100
    print(f"{len(D)} legs, {D.day.nunique()} days, {D.tk.nunique()} tickers")
    print("\n== HOW OFTEN does a leg reach +5% within 10 min, and by how much (max gain at minute closes) ==")
    g = D.groupby(["entry", "tau", "right"]).agg(legs=("hit", "size"), cost=("cost_c", "median"), hit=("hit", "mean"),
                                                 maxg_med=("maxg", "median"), maxg_mean=("maxg", "mean"),
                                                 hit_after=("hit_after", "median"))
    g["hit"] *= 100
    g[["maxg_med", "maxg_mean"]] *= 100
    print(g.round(1).to_string())
    print("\n   by entry price tier (cheap legs move in whole ticks):")
    print(D.groupby(["tau", "tier"], observed=True).agg(legs=("hit", "size"), hit=("hit", "mean"),
                                                        maxg_med=("maxg", "median")).assign(
        hit=lambda x: 100 * x.hit, maxg_med=lambda x: 100 * x.maxg_med).round(1).to_string())
    print("   either leg of the strangle hits (per strangle):")
    s = D.groupby(["day", "tk", "entry", "tau"]).hit.agg(["any", "all", "size"])
    s = s[s["size"] == 2]
    print(s.groupby(level=[2, 3]).agg(any=("any", "mean"), both=("all", "mean")).mul(100).round(1).to_string())
    print("\n== P&L per leg ($ per contract, after fills + fees): SCALP (+5% or out at 10 min) | LEG-IN (credit spread "
          "to 15:55) | HOLD the long to 15:55 ==")
    t = D.groupby(["entry", "tau"]).agg(legs=("hit", "size"), cost=("cost_c", "mean"), scalp=("scalp", "mean"),
                                        legin=("legin", "mean"), hold=("hold", "mean"))
    print(t.round(2).to_string())
    H = D[D.hit & D.credit.notna()]
    print("\n   legged spreads only (leg hit +5%): net credit and result")
    print(H.groupby(["entry", "tau"]).agg(n=("credit", "size"), width=("width", "median"), credit=("credit", "mean"),
                                         result=("legin", "mean"), win=("legin", lambda x: 100 * (x > 0).mean()),
                                         worst=("legin", "min")).round(2).to_string())
    print("\n   by period (LEG-IN and SCALP mean $/leg):")
    print(D.groupby(["entry", "tau", "per"]).agg(legs=("hit", "size"), hit=("hit", "mean"), scalp=("scalp", "mean"),
                                                 legin=("legin", "mean")).assign(hit=lambda x: 100 * x.hit).round(2).to_string())
    print("\n   by ticker (09:36 entry): " + " | ".join(
        f"{tk} {tau:.2f}: hit {100 * g_.hit.mean():.0f}% legin ${g_.legin.mean():+.2f}"
        for (tk, tau), g_ in D[D.entry == "0936"].groupby(["tk", "tau"])))


def main():
    D = pd.read_pickle(CACHE) if os.path.exists(CACHE) and "--rebuild" not in sys.argv else build()
    report(D)


if __name__ == "__main__":
    main()
