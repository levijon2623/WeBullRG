"""
explore_vwap_pivots.py
======================
WHERE DOES PRICE TURN, MEASURED AS DISTANCE FROM VWAP? (user, 2026-12-04)

  User's question: "a retracement is price returning to VWAP from its pivot point, which would be the furthest point
  price has so far traveled away from VWAP -- a frequent pivot zone is what we'd be looking for", then "do other factors
  make a zone more likely to be a pivot zone: heavy GEX level, high volume node from the recent past, regime, RVOL".
  Plus the mirror (my first reading of it): where does a pull-back TOWARD VWAP stop and turn away again?

EXPLORATORY DISCOVERY on the ETF ODD months only (SPY / QQQ / IWM, historical/{T}.parquet RTH 1-min, 2023-10 ..
2026-11). The ETF even months are spent for VWAP-touch questions (check_vwap_magnet); the holdout for anything found
here is the ES / NQ / RTY 1-minute futures 2019-01 .. 2023-09 (Databento, never used for a VWAP question; the 09:30
futures VWAP tracks the ETF's within 1-2 bp, explore_vwap_gamma / vwap_compare 12-04) -- pre-registered before it is read.
Stage 2 (GEX / HVN / regime / RVOL) only if stage 1 finds a zone.

DISTANCE   d(t) = (close - session VWAP) / UNIT, VWAP = cum(close x volume) / cum(volume) from 09:30 (close-based so the
           real path and its null are built the same way). UNIT = ATR20, the mean RTH high-low of the 20 PRIOR sessions
           (known at the open, exists for the futures holdout too); also shown in units of the am 0DTE straddle
           (_implied_move_cache, ETFs only). Minutes 09:35 .. 15:55.
EPISODES   an excursion starts when |d| > 0.05 and ends when d returns to 0 (VWAP touched / crossed) or at 15:55 (censored).
  A  FULL-RETURN PIVOTS (the user's): the episode's furthest point M. Per zone (0.05 wide): of the episodes that reached
     the zone, the share whose furthest point was IN it and that then returned all the way to VWAP (the hazard).
     FIRST episode of the day shown separately (the "first retracement").
  A2 PARTIAL PIVOTS: inside an episode, a zig-zag with reversal R = 0.10: every swing away from VWAP that tops out and
     gives back >= R. Per zone: of the up-legs that crossed into it, the share that topped in it.
  B  PULL-BACK TURNS (the mirror): every give-back toward VWAP that turns away again by >= R before touching VWAP. Per
     zone: of the pull-backs that came down into it, the share that turned in it.
NULL       the same day's 1-minute returns with RANDOM SIGNS (20 copies per day): the day's volatility and its timing are
           kept, any real tendency to stretch, stall or revert is destroyed; VWAP is rebuilt on each copy with the real
           volume. A "pivot zone" = a zone whose hazard sits clearly ABOVE the null's AND above its neighbours -- a
           general lift at every distance is reversion to VWAP (check_vwap_magnet's finding), not a zone.
STATS      hazard = events / risk set pooled over days; real - null with a 95% day-block bootstrap (2,000).

RESULT 2026-12-04 (odd months, 1,126 ticker-sessions ATR unit / 1,095 straddle unit): NO PIVOT ZONE.
  * Real ~= its random-sign null in every zone, on every measure, in both units. ~10 of ~170 zone cells flag "above
    null" at 95% (and 1 below) -- about what chance gives -- scattered, not adjacent, and not the same zones in the two
    units (ATR: A1 0.10-0.15, A2 0.55-0.60, B 0.00-0.10 and 0.40-0.45; straddle: A2 0.50-0.55 / 0.60-0.65 / 0.85-0.90,
    B 0.05-0.10 / 0.20-0.25).
  * What IS there is mechanical: 88-90% of excursions return to VWAP (98% of the day's FIRST), most of them from close
    by -- furthest point median 0.12 ATR (quartiles 0.08 / 0.20), 0.16 straddle -- because VWAP follows price; the
    random-sign paths do the same. The "frequent" zone in raw counts is the near-VWAP zone for the null too.
  * Two faint broad lifts, not zones: pull-backs turn slightly more often just before VWAP (B 0.00-0.10 ATR, +1-2 pts
    on ~19-29%), and in straddle units swings 0.35-0.90 out stall a little more than null (A2 +0.3..+2.3) -- both fit
    check_vwap_magnet's "lingers near VWAP", neither is a place.
  * READ THE 88-90% CAREFULLY (user asked, 12-04): it is per EXCURSION, and only a day's LAST excursion can be cut off
    by the close -- ~7.5 excursions a day (null 7.6) makes ~87% nearly automatic. The per-DAY question, "the first time
    price gets X ATR from VWAP, does it touch VWAP again before 15:55?" (odd months, real / random-sign): 0.10 95 / 95%,
    0.20 83 / 84%, 0.30 69 / 69%, 0.50 44 / 43%, 0.75 31 / 26%, 1.00 23 / 17%; reached before noon far likelier to
    return (0.50: 66 / 61%) than after (25 / 24%). Real ~= random throughout; the one hint of a pull is big stretches
    reached after noon (0.75: 22 vs 14%, 1.00: 20 vs 11%; 106 / 41 days).
  -> Stage 2 (GEX / HVN / regime / RVOL as zone makers) not run: with no zone on average, it would be a search for
     conditions that create one out of noise, and those levels already tested as placebo levels on their own
     (strikes, whole dollars, POC / VA, peak gamma). The futures holdout stays unspent.

Usage: python explore_vwap_pivots.py [--rebuild]
"""
import argparse
import datetime as dt
import glob
import os
import pickle
from collections import defaultdict

import numpy as np
import polars as pl

import check_reentry as RE

DIR = "_exit_lab_cache"
CACHE = os.path.join(DIR, "vwap_pivots.pkl")
TICKERS = ("SPY", "QQQ", "IWM")
M0, M1 = 9 * 60 + 35, 15 * 60 + 55
DEP, R, BIN, NB = 0.05, 0.10, 0.05, 24          # zones 0.00 .. 1.20 (last bin open-ended)
N_NULL, SEED = 20, 20261204


def episodes(d):
    """d: signed distance series (UNIT). -> dict of per-zone risk / event counts for A, A_first, A2, B."""
    cnt = {k: (np.zeros(NB), np.zeros(NB)) for k in ("A", "A1", "A2", "B")}
    maxima = []

    def zb(x):
        return min(int(x / BIN), NB - 1)

    def add_full(M, returned, first):
        b = zb(M)
        for k in (("A", "A1") if first else ("A",)):
            cnt[k][0][:b + 1] += 1                     # reached zones 0..b
            if returned:
                cnt[k][1][b] += 1

    def add_up_leg(start, peak, confirmed):
        b0, b1 = zb(start) + 1, zb(peak)               # zones crossed INTO (not the starting zone)
        if b1 >= b0:
            cnt["A2"][0][b0:b1 + 1] += 1
            if confirmed:
                cnt["A2"][1][b1] += 1

    def add_pullback(start, low, turned):
        b0, b1 = zb(start) - 1, zb(low)               # zones come DOWN into
        if b0 >= b1 >= 0:
            cnt["B"][0][b1:b0 + 1] += 1
            if turned:
                cnt["B"][1][b1] += 1

    side, first_done = 0, False
    for v in d:
        if side == 0:
            if abs(v) > DEP:
                side = 1 if v > 0 else -1
                x = side * v
                M, mode, hi, lo, leg0 = x, "up", x, None, 0.0
            continue
        x = side * v
        if x <= 0:                                     # back to VWAP: the episode ends
            if mode == "up":
                add_up_leg(leg0, hi, True)
            else:
                add_pullback(hi_prev, 0.0, False)      # a give-back that ran all the way: passed every zone, no turn
            add_full(M, True, not first_done)
            maxima.append((M, True, not first_done))
            first_done = True
            side = 0
            if abs(v) > DEP:                           # straight through to the other side
                side = 1 if v > 0 else -1
                x = side * v
                M, mode, hi, lo, leg0 = x, "up", x, None, 0.0
            continue
        M = max(M, x)
        if mode == "up":
            if x > hi:
                hi = x
            elif x <= hi - R:                          # pivot: a swing away gave back R
                add_up_leg(leg0, hi, True)
                hi_prev, mode, lo = hi, "down", x
        else:
            if x < lo:
                lo = x
            elif x >= lo + R:                          # pull-back turned away again
                add_pullback(hi_prev, lo, True)
                mode, leg0, hi = "up", lo, x
    if side != 0:                                      # censored at the flatten
        if mode == "up":
            add_up_leg(leg0, hi, False)
        else:
            add_pullback(hi_prev, lo, False)
        add_full(M, False, not first_done)
        maxima.append((M, False, not first_done))
    return cnt, maxima


def dist(c, v, unit, m):
    pv = np.cumsum(c * v)
    cv = np.cumsum(v)
    vw = np.where(cv > 0, pv / np.maximum(cv, 1e-9), np.nan)
    ok = (m >= M0) & (m <= M1) & np.isfinite(vw)
    return (c[ok] - vw[ok]) / unit


def build():
    st = pl.concat([pl.read_parquet(f) for f in glob.glob("_implied_move_cache/*.parquet")
                    if pl.read_parquet_schema(f).get("win") is not None], how="diagonal")
    st = st.filter((pl.col("win") == "am") & (pl.col("expiry") == pl.col("date")) & pl.col("root").is_in(list(TICKERS)))
    strad = {(r["root"], r["date"]): float(r["strad"]) for r in st.iter_rows(named=True) if r["strad"]}
    rng = np.random.default_rng(SEED)
    out = []
    for tk in TICKERS:
        B = RE.bars(tk)
        days = sorted(B)
        rngs = {d: float((g["high"].max() - g["low"].min())) for d, g in B.items()}
        for i, d in enumerate(days):
            if i < 20 or d.month % 2 == 0:             # ODD months only; even months are not read here
                continue
            g = B[d]
            m = g.index.to_numpy(int)
            c = g["close"].to_numpy(float)
            v = g["volume"].to_numpy(float)
            if len(c) < 300 or (c <= 0).any():
                continue
            atr = np.mean([rngs[x] for x in days[i - 20:i]])
            rec = dict(tk=tk, day=d)
            for uname, unit in (("atr", atr), ("strad", strad.get((tk, d)))):
                if not unit:
                    continue
                real, mx = episodes(dist(c, v, unit, m))
                nulls = []
                r = np.diff(np.log(c))
                for _ in range(N_NULL):
                    s = rng.choice((-1.0, 1.0), size=len(r))
                    cn = c[0] * np.exp(np.concatenate(([0.0], np.cumsum(r * s))))
                    nulls.append(episodes(dist(cn, v, unit, m))[0])
                null = {k: (np.mean([n[k][0] for n in nulls], 0), np.mean([n[k][1] for n in nulls], 0)) for k in real}
                rec[uname] = dict(real=real, null=null, maxima=mx)
            out.append(rec)
        print(f"{tk}: {sum(1 for r in out if r['tk'] == tk)} odd-month sessions", flush=True)
    os.makedirs(DIR, exist_ok=True)
    pickle.dump(out, open(CACHE, "wb"))
    return out


LABEL = {"A": "A  FULL-RETURN PIVOTS (all episodes): of episodes reaching the zone, % whose furthest point was here "
              "and that then came back to VWAP",
         "A1": "A1 FIRST episode of the day only (the first retracement)",
         "A2": "A2 PARTIAL PIVOTS: of swings away that crossed into the zone, % that topped here and gave back >= 0.10",
         "B": "B  PULL-BACK TURNS: of give-backs toward VWAP that came down into the zone, % that turned away here"}


def report(out, unit):
    recs = [r for r in out if unit in r]
    print(f"\n{'#' * 110}\nUNIT = {'ATR20 (mean RTH range of the 20 prior sessions)' if unit == 'atr' else 'am 0DTE straddle'}"
          f" -- {len(recs)} ticker-sessions (odd months)")
    rng = np.random.default_rng(7)
    for k in ("A", "A1", "A2", "B"):
        print(f"\n   {LABEL[k]}")
        print(f"   {'zone':>11}{'at risk':>9}{'real %':>8}{'null %':>8}{'real-null [95% day-block]':>27}")
        R_ = np.array([r[unit]["real"][k][0] for r in recs]); E_ = np.array([r[unit]["real"][k][1] for r in recs])
        Rn = np.array([r[unit]["null"][k][0] for r in recs]); En = np.array([r[unit]["null"][k][1] for r in recs])
        idx = rng.integers(0, len(recs), size=(2000, len(recs)))
        for b in range(NB):
            rs, es, rn, en = R_[:, b].sum(), E_[:, b].sum(), Rn[:, b].sum(), En[:, b].sum()
            if rs < 30:
                continue
            h, hn = es / rs, en / max(rn, 1e-9)
            bs = (E_[idx, b].sum(1) / np.maximum(R_[idx, b].sum(1), 1)) - (En[idx, b].sum(1) / np.maximum(Rn[idx, b].sum(1), 1e-9))
            lo, hi = np.percentile(bs, [2.5, 97.5])
            zl = f"{b * BIN:.2f}-{(b + 1) * BIN:.2f}" if b < NB - 1 else f">={b * BIN:.2f}"
            flag = "  <-- above null" if lo > 0 else ("  (below null)" if hi < 0 else "")
            print(f"   {zl:>11}{rs:>9.0f}{h * 100:>7.1f}%{hn * 100:>7.1f}%{(h - hn) * 100:>+9.1f} [{lo * 100:>+5.1f},{hi * 100:>+5.1f}]{flag}")
    mx = [x for r in recs for x in r[unit]["maxima"]]
    ret = np.array([m for m, rt, _ in mx if rt])
    print(f"\n   episodes {len(mx)}; returned to VWAP {len(ret)} ({len(ret) / max(len(mx), 1) * 100:.0f}%); furthest point of "
          f"returned episodes: median {np.median(ret):.2f}, quartiles {np.percentile(ret, 25):.2f} / {np.percentile(ret, 75):.2f}")
    f1 = np.array([m for m, rt, f in mx if rt and f])
    if len(f1):
        print(f"   FIRST episode, returned: median furthest point {np.median(f1):.2f} (quartiles {np.percentile(f1, 25):.2f} / "
              f"{np.percentile(f1, 75):.2f}); {np.mean([rt for m, rt, f in mx if f]) * 100:.0f}% of first episodes return")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    a = ap.parse_args()
    out = build() if (a.rebuild or not os.path.exists(CACHE)) else pickle.load(open(CACHE, "rb"))
    for u in ("atr", "strad"):
        report(out, u)
