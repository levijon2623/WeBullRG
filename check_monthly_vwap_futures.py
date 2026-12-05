"""
check_monthly_vwap_futures.py -- PRE-REGISTERED 2026-12-04 (user: "Fantastic, sounds good"), committed BEFORE the futures
are read for any VWAP question.

CLAIM (explore_vwap_age / explore_vwap_opex, ETF odd months, seen): the calendar-month (month-to-date) VWAP is a BOUNCE
level in sessions 2-10 of the month -- price touching it bounces back the way it came MORE often than at fake lines 0.5%
away (ETF odd months +10.9 [+5.0, +17.1], every ticker, both sides, each year; nothing from session 11 on; OPEX-anchored
VWAPs show nothing, so it is the month-to-date line, not expiry or the calendar dates).

SAMPLE  ES / NQ / RTY continuous front month (lake/silver/futures-ohlcv-1m, Databento ohlcv-1m `.v.0`), regular-hours
        minutes 09:30-16:00 ET, sessions 2019-01-02 .. 2023-09-29 -- never used for a VWAP question. Read ONCE.
LEVELS  MONTH  VWAP of the month's RTH minutes (close x volume) from the month's first session through the PREVIOUS minute;
               a session is DROPPED if any session of its month-to-date (itself included) traded a different contract
               (no roll inside the anchor).
        DAILY  the same from the session's 09:30 (reported only, the magnet cross-check).
        FAKES  each level x (1 + 0.005) and x (1 - 0.005), pooled.
TOUCH   on 1-minute CLOSES (the futures have no 15-second path): within 2 bp of the level after >= 15 bp away on one side
        since its last touch of that level, 09:45-15:30; BOUNCE = a close 15 bp back on the side it came from first,
        BREAK = 15 bp through first, within 30 minutes; else NEITHER. Same thresholds as check_vwap_magnet.
SESSION n of the month = the session's rank among the product's RTH sessions in that calendar month (1 = first).

PRIMARY  MONTH, sessions 2-10: BOUNCE% (real) - BOUNCE% (fakes), all three products pooled. 95% interval by resampling
         SESSIONS (2,000, seed 20261204). PASS = the whole interval ABOVE 0.
REPORTED, not tested: sessions 6-10, sessions 11+ (expected ~0), session 1, by product, by approach side, NEITHER gaps,
         and DAILY all-day (expected the magnet: BOUNCE below fakes) as a check that futures behave like the ETFs.

MACHINERY (first; a failure stops the run before any futures data is read)
  M1  the same 1-minute code on the ETF odd months (SPY / QQQ / IWM historical/{T} RTH minutes, 2023-11 .. 2026-11,
      the explore_vwap_age sessions) must reproduce the lead's sign: MONTH sessions 2-10 bounce gap with its 95%
      interval ABOVE 0. (The 15-second path gave +10.9; 1-minute closes see fewer touches, so only the sign and the
      interval are required.)
  M2  DAILY on the same ETF odd months must show the magnet (bounce gap interval BELOW 0).
WHAT A PASS BUYS: a month-to-date VWAP line on the viewer during sessions 2-10, labelled as a bounce level -- and a
  candidate input for the bot's position management (adds / re-entries near it), each with its own forward check.

RESULT (run once, 2026-12-04): machinery OK -- ETF odd months, 1-minute code: M1 MONTH 2-10 +9.3 [+1.9, +17.0] (n 293),
  M2 DAILY -11.5 [-14.4, -8.8]. FUTURES 2019-01 .. 2023-09, 1,269 month-anchored sessions without a roll:
  PRIMARY MONTH sessions 2-10: bounce 42.9% vs fakes 41.9% -> +1.0 [-2.5, +4.6] -> FAIL (the month-to-date VWAP is not
  a bounce level early in the month; the ETF lead was most likely the best of ~80 cells).
  Reported: 6-10 +3.2 [-2.3, +8.7]; 11+ -6.3 [-11.8, -1.1]; session 1 -6.8; by product ES -4.0 / NQ +3.8 / RTY +2.1;
  from above -3.3 / from below +4.9 [+0.0, +10.0]; NEITHER gap +0.5.
  BONUS -- THE DAILY MAGNET REPLICATES on 5 fresh years of futures: DAILY bounce 41.2% vs fakes 49.7% -> -8.5 [-10.0,
  -7.0] (n 10,516), the same size as check_vwap_magnet's ETF holdout (-8.0). VWAP being a magnet, not a wall, now holds
  on two independent samples.
    python check_monthly_vwap_futures.py      (writes _cue_cache/monthly_vwap_futures_RESULT.txt; refuses to run twice)
"""
from __future__ import annotations

import datetime as dt
import os
import sys
from collections import defaultdict

import numpy as np
import polars as pl

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
from explore_vwap_age import rth_minutes    # noqa: E402

RESULT = os.path.join("_cue_cache", "monthly_vwap_futures_RESULT.txt")
TOUCH, AWAY, WIN, FAKE = 0.0002, 0.0015, 30, 0.005
M_T0, M_T1 = 9 * 60 + 45, 15 * 60 + 30
N_BOOT, SEED = 2000, 20261204
F0, F1 = dt.date(2019, 1, 1), dt.date(2023, 9, 30)


def touches_1m(c, ref, mods):
    out, side = [], 0
    for i in range(len(c)):
        if not np.isfinite(ref[i]):
            continue
        dv = (c[i] - ref[i]) / ref[i]
        if dv >= AWAY:
            side = 1
        elif dv <= -AWAY:
            side = -1
        if side and abs(dv) <= TOUCH and M_T0 <= mods[i] <= M_T1:
            res = "NEITHER"
            for j in range(i + 1, min(i + 1 + WIN, len(c))):
                if not np.isfinite(ref[j]):
                    continue
                dj = (c[j] - ref[j]) / ref[j]
                if dj * side >= AWAY:
                    res = "BOUNCE"; break
                if dj * side <= -AWAY:
                    res = "BREAK"; break
            out.append((side, res))
            side = 0
    return out


def scan(sessions, keep_day):
    """sessions: {product: {date: (mods, close, vol, contract)}} -> rows of touches."""
    rows = []
    for prod, S in sessions.items():
        days = sorted(S)
        by_m = defaultdict(list)
        for d in days:
            by_m[(d.year, d.month)].append(d)
        for (_y, _m), md in by_m.items():
            run_pv = run_v = 0.0
            contracts = set()
            for n, d in enumerate(md, 1):
                mods, cl, vo, ctr = S[d]
                contracts.add(ctr)
                pv, vv = np.cumsum(cl * vo), np.cumsum(vo)
                ppv, pvv = np.r_[0.0, pv[:-1]], np.r_[0.0, vv[:-1]]
                if keep_day(d):
                    levels = {"DAILY": np.where(pvv > 0, ppv / np.maximum(pvv, 1e-9), np.nan)}
                    if len(contracts) == 1:
                        den = pvv + run_v
                        levels["MONTH"] = np.where(den > 0, (ppv + run_pv) / np.maximum(den, 1e-9), np.nan)
                    for lab, ref in levels.items():
                        for real, r in ((True, ref), (False, ref * (1 + FAKE)), (False, ref * (1 - FAKE))):
                            for side, res in touches_1m(cl, r, mods):
                                rows.append(dict(prod=prod, day=d, n=n, level=lab, real=real, side=side, out=res))
                run_pv += float(pv[-1]) if len(pv) else 0.0
                run_v += float(vv[-1]) if len(vv) else 0.0
    return rows


def gap(rows, col_out="BOUNCE", rng=None):
    real = [r for r in rows if r["real"]]
    fake = [r for r in rows if not r["real"]]
    days = sorted({r["day"] for r in rows})
    di = {d: i for i, d in enumerate(days)}
    A, F = np.zeros((len(days), 2)), np.zeros((len(days), 2))
    for r in real:
        A[di[r["day"]], 0] += r["out"] == col_out; A[di[r["day"]], 1] += 1
    for r in fake:
        F[di[r["day"]], 0] += r["out"] == col_out; F[di[r["day"]], 1] += 1
    g = A[:, 0].sum() / max(A[:, 1].sum(), 1) - F[:, 0].sum() / max(F[:, 1].sum(), 1)
    idx = (rng or np.random.default_rng(SEED)).integers(0, len(days), size=(N_BOOT, len(days)))
    bs = A[idx, 0].sum(1) / np.maximum(A[idx, 1].sum(1), 1) - F[idx, 0].sum(1) / np.maximum(F[idx, 1].sum(1), 1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return dict(n=len(real), real=A[:, 0].sum() / max(A[:, 1].sum(), 1) * 100,
                fake=F[:, 0].sum() / max(F[:, 1].sum(), 1) * 100, gap=g * 100, lo=lo * 100, hi=hi * 100)


def fmt(lab, s):
    return (f"   {lab:34} n={s['n']:>5}  real {s['real']:5.1f}%  fakes {s['fake']:5.1f}%  gap {s['gap']:+6.1f} "
            f"[{s['lo']:+6.1f}, {s['hi']:+6.1f}]")


def etf_sessions():
    out = {}
    for tk in ("SPY", "QQQ", "IWM"):
        D = rth_minutes(tk)
        out[tk] = {d: (secs // 60, cl, vo, 0) for d, (secs, cl, vo) in D.items()}
    return out


def fut_sessions():
    out = {}
    for prod in ("ES", "NQ", "RTY"):
        f = (pl.scan_parquet(f"lake/silver/futures-ohlcv-1m/{prod}.parquet")
             .with_columns(m=pl.col("ts_et").dt.hour().cast(pl.Int32) * 60 + pl.col("ts_et").dt.minute().cast(pl.Int32),
                           d=pl.col("ts_et").dt.date())
             .filter((pl.col("m") >= 570) & (pl.col("m") < 960) & (pl.col("d") >= F0) & (pl.col("d") <= F1))
             .select("d", "m", "close", "volume", "instrument_id").sort("d", "m").collect())
        S = {}
        for (d,), g in f.group_by(["d"], maintain_order=True):
            S[d] = (g["m"].to_numpy(), g["close"].to_numpy().astype(float), g["volume"].to_numpy().astype(float),
                    int(g["instrument_id"][0]))
        out[prod] = S
    return out


def main():
    if os.path.exists(RESULT):
        raise SystemExit(f"{RESULT} exists -- this test is read ONCE.")
    lines = []

    def say(s=""):
        print(s, flush=True); lines.append(s)

    say("MACHINERY on the ETF odd months (1-minute closes)")
    E = scan(etf_sessions(), lambda d: d.month % 2 == 1 and dt.date(2023, 10, 26) <= d <= dt.date(2026, 11, 25))
    m1 = gap([r for r in E if r["level"] == "MONTH" and 2 <= r["n"] <= 10])
    m2 = gap([r for r in E if r["level"] == "DAILY"])
    say(fmt("M1 ETF MONTH sessions 2-10", m1)); say(fmt("M2 ETF DAILY all-day", m2))
    ok = m1["lo"] > 0 and m2["hi"] < 0
    say(f"   machinery {'OK' if ok else 'FAILED -- the futures are NOT read'}")
    if not ok:
        os.makedirs("_cue_cache", exist_ok=True)
        open(RESULT, "w").write("\n".join(lines) + "\n")
        return

    say(f"\nFUTURES ES / NQ / RTY, {F0} .. {F1} (read once)")
    R = scan(fut_sessions(), lambda d: True)
    M = [r for r in R if r["level"] == "MONTH"]
    say(f"   sessions with a month anchor (no roll inside): {len({(r['prod'], r['day']) for r in M})}")
    p = gap([r for r in M if 2 <= r["n"] <= 10])
    say(fmt("PRIMARY MONTH sessions 2-10", p))
    say(f"   PRIMARY VERDICT: {'PASS' if p['lo'] > 0 else 'FAIL'}")
    say("\n   reported, not tested:")
    say(fmt("MONTH session 1 (= daily)", gap([r for r in M if r["n"] == 1])))
    say(fmt("MONTH sessions 6-10", gap([r for r in M if 6 <= r["n"] <= 10])))
    say(fmt("MONTH sessions 11+", gap([r for r in M if r["n"] >= 11])))
    for prod in ("ES", "NQ", "RTY"):
        say(fmt(f"MONTH 2-10 {prod}", gap([r for r in M if r["prod"] == prod and 2 <= r["n"] <= 10])))
    for sd, nm in ((1, "from above"), (-1, "from below")):
        say(fmt(f"MONTH 2-10 {nm}", gap([r for r in M if r["side"] == sd and 2 <= r["n"] <= 10])))
    say(fmt("MONTH 2-10 NEITHER gap", gap([r for r in M if 2 <= r["n"] <= 10], "NEITHER")))
    say(fmt("DAILY all-day (magnet check)", gap([r for r in R if r["level"] == "DAILY"])))
    os.makedirs("_cue_cache", exist_ok=True)
    open(RESULT, "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
