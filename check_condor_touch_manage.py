"""
check_condor_touch_manage.py -- EXPLORATORY: managing the band condor at the FIRST touch of a 65% band edge (user,
2026-12-03, after the both-sides count -- both edges touched on only ~2% of days, so the untested side almost always
survives: "close the tested and keep the untested; close the tested and add to the untested (same strike, or a strike or
two closer); keep the tested and add to the untested"). Descriptive, seen data, nothing pre-registered.

EXIT QUOTES (fixed 2026-12-03): a leg with no quote in the last 10 minutes before an exit is priced at its intrinsic
value + a penny (check_band_followups.xquote). The first runs DROPPED those trades -- and a far 0DTE leg goes quiet
exactly when price has run AWAY from it, so big one-way days were silently removed and every result was flattered.
BASE CONDOR  09:36, short strikes = first listed beyond the am 65% band (check_condor_band), wings $3, same-day expiry.
TOUCH        the first 1-minute underlying close beyond hi65 or lo65 after 09:36 and before 15:30. The touched side is the
             TESTED spread, the other the UNTESTED one.
VARIANTS     HOLD     nothing (baseline)
             A        close the tested spread at the touch, hold the untested one
             B0/B1/B2 A + sell ONE MORE untested spread at the touch, its short at the same strike / 1 / 2 strikes closer to
                      spot (same $3 width)
             C0/C1/C2 keep the whole condor + sell one more untested spread (as B)
             Days with no touch before 15:30 = the plain condor in every variant. A touch day where the add can't be
             placed counts as the variant WITHOUT the add (B -> A, C -> HOLD): every variant on the SAME days.
RESULT 12-03 (after the exit-quote fix; same days, 2,141 condors, $ per base condor): HOLD +3.46 [-1.45,+8.20];
  A +1.77 (-1.69 vs hold); B0-B2 +1.8..+2.6; C0 +3.53, C1 +3.66, C2 +4.24 = +0.79 [-0.49,+1.81] vs hold, worst -446 -> -541,
  capital ~$248 -> ~$541 once the add is on. Added spread $2.80 / $4.20 / $7.20, its short hit after the touch 2% / 3% / 7%.
  Touch before 11:00 ~-37..-41 whatever is done. (Superseded runs earlier the same day dropped un-placeable adds and trades
  with a quiet exit leg; both biases flattered every number.)
PRICING      each spread priced from leg mids with the user's fills (sell -$0.08 / buy +$0.06 per contract), fees $0.18 per
             spread round trip (2 legs x 2 orders x $0.045); exits 15:55. $ per base condor (adds included).
EXPIRY (12-03): CONDOR_DTE=0 (default) trades the same-day expiry; CONDOR_DTE=1 sells the NEXT listed expiry at the same
09:36 strikes and still closes everything at 15:55 the same day (prop-style intraday 1DTE). Caches get a _1dte suffix.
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
os.chdir(ROOT)
sys.path.insert(0, ROOT)
import check_band_followups as BF      # noqa: E402

CACHE = BF.cache_name("condor_touch_manage")
M_IN, M_OUT, LAST_TOUCH = 9 * 60 + 36, 15 * 60 + 55, 15 * 60 + 30
W = 3.0
SELL, BUY, FEE_V = 0.0008, 0.0006, 0.0018
LIVE0 = dt.date(2026, 10, 5)


def one_day(args):
    path, day, strads = args
    import check_ic_vol_trade as VT
    import implied_move as IM
    book = VT.day_book(path, day)
    U = BF.upaths(path, day)
    out = []
    mid = lambda q: (q[0] + q[1]) / 2                                     # noqa: E731
    for tk, (A, S) in strads.items():
        bk, up = book.get(tk), U.get(tk)
        if not bk or not up or not S or S <= 0:
            continue
        ex = BF.expiry_for(bk, day)
        if ex is None:
            continue
        mods = sorted(m for m in up if m >= M_IN)
        if not mods or mods[-1] < 15 * 60 + 50:
            continue
        u_, d_ = IM.RATIOS[tk]["am"][0.65]
        hi, lo = A + u_ * S, A - d_ * S
        calls = sorted({k[2] for k in bk if k[0] == ex and k[1] == "call"})
        puts = sorted({k[2] for k in bk if k[0] == ex and k[1] == "put"})
        kc = next((k for k in calls if k >= hi and VT.quote(bk, (ex, "call", k), M_IN, 3)), None)
        kp = next((k for k in reversed(puts) if k <= lo and VT.quote(bk, (ex, "put", k), M_IN, 3)), None)
        if kc is None or kp is None:
            continue

        def vert(side, ks, m_in, m_out):
            """$ per share for a short vertical (short ks, long ks +/- W) opened m_in, closed m_out; None if unquoted."""
            typ = "call" if side == "C" else "put"
            kl = ks + W if side == "C" else ks - W
            a, b = (ex, typ, ks), (ex, typ, kl)
            qa, qb = VT.quote(bk, a, m_in, 3), VT.quote(bk, b, m_in, 3)
            ca, cb = BF.xquote(VT, bk, a, m_out, up), BF.xquote(VT, bk, b, m_out, up)
            if None in (qa, qb, ca, cb):
                return None
            credit = (mid(qa) - SELL) - (mid(qb) + BUY)
            debit = (mid(ca) + BUY) - max(mid(cb) - SELL, 0.0)
            return credit, credit - debit - FEE_V

        vc, vp = vert("C", kc, M_IN, M_OUT), vert("P", kp, M_IN, M_OUT)
        if vc is None or vp is None or vc[0] + vp[0] <= 0:
            continue
        base = (vc[1] + vp[1]) * 100
        rec = dict(tk=tk, day=day, credit=(vc[0] + vp[0]) * 100, HOLD=base)
        tm = next((m for m in mods if M_IN < m <= LAST_TOUCH and (up[m] > hi or up[m] < lo)), None)
        rec["touch_m"] = tm
        if tm is None:
            for v in ("A", "B0", "B1", "B2", "C0", "C1", "C2"):
                rec[v] = base
            out.append(rec)
            continue
        tested = "C" if up[tm] > hi else "P"
        untested = "P" if tested == "C" else "C"
        kt, ku = (kc, kp) if tested == "C" else (kp, kc)
        v_t_close = vert(tested, kt, M_IN, tm)           # tested spread closed at the touch
        v_u_hold = vc if untested == "C" else vp         # untested spread held to 15:55
        v_t_hold = vc if tested == "C" else vp
        if v_t_close is None:
            continue
        A_ = (v_t_close[1] + v_u_hold[1]) * 100
        rec.update(tested=tested, A=A_)
        spot = up[tm]
        lst = calls if untested == "C" else puts
        for k in (0, 1, 2):
            # untested short moved k listed strikes TOWARD spot, kept out of the money
            if untested == "C":
                i = lst.index(ku) - k if ku in lst else None
                ks = lst[i] if i is not None and 0 <= i < len(lst) and lst[i] > spot else None
            else:
                i = lst.index(ku) + k if ku in lst else None
                ks = lst[i] if i is not None and 0 <= i < len(lst) and lst[i] < spot else None
            add = vert(untested, ks, tm, M_OUT) if ks is not None else None
            if add is None or add[0] <= 0:
                rec[f"B{k}"] = rec[f"C{k}"] = None
                continue
            rec[f"B{k}"] = A_ + add[1] * 100
            rec[f"C{k}"] = base + add[1] * 100
            rec[f"add{k}_credit"] = add[0] * 100
            rec[f"add{k}_short"] = ks
            after = [m for m in mods if tm < m <= M_OUT]
            rec[f"add{k}_hit"] = any((up[m] <= ks) if untested == "P" else (up[m] >= ks) for m in after)
        out.append(rec)
    return out


def build():
    import polars as pl
    st = pl.concat([pl.read_parquet(f) for f in glob.glob("_implied_move_cache/*.parquet")
                    if pl.read_parquet_schema(f).get("win") is not None], how="diagonal")
    st = st.filter((pl.col("win") == "am") & (pl.col("expiry") == pl.col("date")) & pl.col("root").is_in(["SPY", "QQQ", "IWM"]))
    by_day = {}
    for r in st.iter_rows(named=True):
        by_day.setdefault(r["date"], {})[r["root"]] = (float(r["spot"]), float(r["strad"]) if r["strad"] else None)
    paths = {dt.date.fromisoformat(os.path.basename(os.path.dirname(p)).split("=")[1]): p
             for p in glob.glob("lake/silver/option-contracts-1m/date=*/bars.parquet")}
    jobs = [(paths[d], d, s) for d, s in sorted(by_day.items()) if d in paths]
    print(f"building: {len(jobs)} days", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for i, r in enumerate(ex.map(one_day, jobs, chunksize=4), 1):
            rows += r
    df = pd.DataFrame(rows)
    df.to_pickle(CACHE)
    return df


def main():
    df = build() if ("--rebuild" in sys.argv or not os.path.exists(CACHE)) else pd.read_pickle(CACHE)
    rng = np.random.default_rng(20261203)
    # an add that couldn't be placed (strike unquoted / no credit) = the variant WITHOUT the add, so every variant is
    # scored on the SAME days (the first run dropped those 88 mostly-bad days and flattered B / C by ~$2.70)
    for k in (0, 1, 2):
        df[f"placed{k}"] = df[f"C{k}"].notna()
        df[f"B{k}"] = df[f"B{k}"].fillna(df["A"])
        df[f"C{k}"] = df[f"C{k}"].fillna(df["HOLD"])
    t = df[df.touch_m.notna()]
    print(f"{df.day.nunique()} days {df.day.min()}..{df.day.max()}; {len(df):,} condors, touched before 15:30: {len(t):,} "
          f"({len(t) / len(df) * 100:.0f}%)  ($3 wings, user fills, $ per base condor incl. adds)")
    labs = {"HOLD": "hold (baseline)", "A": "A close tested, keep untested",
            "B0": "B close tested + add, same strike", "B1": "B close tested + add, 1 closer", "B2": "B close tested + add, 2 closer",
            "C0": "C keep tested + add, same strike", "C1": "C keep tested + add, 1 closer", "C2": "C keep tested + add, 2 closer"}
    for scope, g0 in (("ALL DAYS (untouched days = plain condor)", df), ("TOUCH DAYS ONLY", t)):
        print(f"\n== {scope}")
        for v, lab in labs.items():
            g = g0
            m, lo, hi = BF.boot(g[v], g.day, rng)
            d, dlo, dhi = BF.boot(g[v] - g["HOLD"], g.day, rng)
            lv = g[g.day >= LIVE0]
            print(f"  {lab:36} n {len(g):5d} mean {m:+7.2f} [{lo:+6.2f},{hi:+6.2f}] vs hold {d:+6.2f} [{dlo:+5.2f},{dhi:+5.2f}] "
                  f"win {(g[v] > 0).mean() * 100:3.0f}% worst {g[v].min():6.0f} | LIVE {lv[v].mean():+6.1f} (n {len(lv)})")
    print("\n== the added spread on touch days: credit and how often its short got hit after the touch")
    for k in (0, 1, 2):
        g = t[t[f"placed{k}"]]
        print(f"  {k} strike(s) closer: n {len(g)}, credit ${g[f'add{k}_credit'].mean():.1f}, short touched later on "
              f"{g[f'add{k}_hit'].mean() * 100:.0f}% of days")
    print("\n== touch days by WHEN the touch came (mean $ per base condor)")
    for lab, a, b in (("before 11:00", 0, 660), ("11:00-13:00", 660, 780), ("13:00-15:30", 780, 931)):
        g = t[(t.touch_m >= a) & (t.touch_m < b)]
        print(f"  {lab:13} n {len(g):4d} | " + "  ".join(f"{v} {g[v].mean():+6.1f}" for v in labs))
    print("\n== by ticker, ALL DAYS")
    for tk in ("SPY", "QQQ", "IWM"):
        g = df[df.tk == tk]
        print(f"  {tk} n {len(g):4d} | " + "  ".join(f"{v} {g[v].mean():+6.1f}" for v in labs))


if __name__ == "__main__":
    main()
