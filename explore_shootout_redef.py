"""
explore_shootout_redef.py -- REDEFINE THE SHOOTOUT END (user, 2026-11-28: "Let's go with B, redefine").

WHY. explore_stage2 found the current end (explore_shootout_end: VR of overlapping 5-minute moves over a trailing 15
minutes < 1 for 5 straight minutes) does not separate regimes: on the SAME sessions, movement after it equals that clock
time's norm (0.86 - 1.08). Its reading rests on ~3 independent 5-minute moves -- noisy enough to dip below 1 by chance --
so the end time says how calm the DAY is, not when the opening's excess movement is over.

CANDIDATES (declared here before any is scored; same rule shape -- below 1 for 5 straight minutes, from 09:40, censored
at 12:00 -- only the movement reading changes):
  D0   the current definition (end times from _shootout_cache/end_rows.parquet; censored there at 11:00)
  D20  trailing 20 minutes of 1-minute log returns, bounce-corrected: sum r^2 + 2 sum r_t r_(t-1) (the first-order
       autocovariance term removes bid-ask bounce), / what the ATM 0DTE IV at the window start priced for those minutes
       (iv^2 x n / 1440, daily-calendar convention). From 09:40 on partial windows of >= 10 returns.
  D30  the same over 30 minutes (>= 10 returns early on)
  EW   exponentially weighted (half-life 10 minutes) mean of the same corrected per-minute terms / the ATM IV's
       per-minute rate iv^2 / 1440 (IV of the previous minute)

THE TEST (the one D0 failed). For each definition, the windows AFTER the end that its own reading never saw
(end + 5 .. + 20, + 20 .. + 35, + 35 .. + 50) vs the SAME SESSIONS' pooled norm at that clock minute:
  STEP = sum(realized) / sum(implied at the window start x the matched sessions' pooled realized/implied ratio at that
         start minute). Realized = the corrected 1-minute estimator (lower noise than 5-minute moves).
  A real boundary reads STEP < 1 (calmer than the mix of still-hot and settled days at that time); D0 read ~1.
  PLACEBO: the same with each definition's end times SHUFFLED across sessions of the same ticker (keeps the clock-time
  distribution, breaks the link to the day) -- the machinery's own center; it must sit near 1.
  Day-block bootstrap 95% intervals. DISCOVERY = odd calendar months; the even months stay for confirming the chosen one.
IV units by era (cleanbot-lake-iv-units): annualised before 2024-09-23 and from 2026-01-02 -> / sqrt(365) to daily.

DISCOVERY RESULT (2026-11-28, odd months): placebo 1.00 everywhere; D0 ~0.98 (no boundary, as explore_stage2 found);
D20 mean STEP 0.92 over the 9 cells (0.85 - 0.99), D30 0.92 (0.86 - 0.97), EW 0.96. D20 and D30 tie on strength; CHOSEN
D20: fewer sessions never end by 12:00 (SPY 1% / QQQ 13% / IWM 21% vs 4 / 21 / 27%), which matters live. Median ends
D20 09:58 / 10:21 / 10:34. A modest boundary: the opening's excess movement mostly FADES; the end marks the calmer side.

CONFIRMATION RULE (written before the even months are read; run once with --confirm):
  D20 only, EVEN calendar months. Pooled over the three tickers and the three post windows: STEP = sum(realized) /
  sum(expected), the norm matched per ticker on the even-month sessions that ended. 95% interval by resampling DAYS
  (all of a day's rows together). PASS = upper bound < 1 AND the shuffled placebo's mean within 0.97 - 1.03.
  On PASS, D20 replaces D0 in the countdown (explore + countdown pre-registration redone) and the live pill.

CONFIRMATION RESULT (run once, 2026-11-28, even months, 369 sessions): STEP pooled 1.008 [0.671, 1.561], placebo
1.002 +/- 0.121 -> FAIL. No per-day end -- old or new reading -- marks a regime boundary: the opening's excess movement
fades on a clock-time curve (explore_stage2). Spent; never retune D20/D30/EW on these months.

DEVIATION (documented 2026-11-28, AFTER the confirmation above was read): the series used the 11-27 DATE rule for IV
units, which is wrong for IWM (daily until 2026-06-18) and QQQ (2026-01..05 days with CALLS daily and PUTS annual) --
lake_units.py now decides per day, ticker and option type. Discovery and confirmation are re-run on corrected IV.
Because the even months were already seen, the corrected confirmation is NOT a clean test: a PASS would be a lead
for a forward check only, never a validated boundary. The FAIL above stands as the registered verdict.

    python explore_shootout_redef.py            discovery table
    python explore_shootout_redef.py --confirm  the one confirmation run (even months)
"""
from __future__ import annotations

import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import polars as pl

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import lake_units as LU                                            # noqa: E402
LAKE = os.path.join(ROOT, "lake", "silver")
CACHE = os.path.join(ROOT, "_shootout_cache", "redef_series.parquet")
ENDS0 = os.path.join(ROOT, "_shootout_cache", "end_rows.parquet")
TKS = ("SPY", "QQQ", "IWM")
M0, START, CAP, LAST = 570, 580, 720, 800          # 09:30 bar, first end 09:40, censor 12:00, series to 13:20
SUSTAIN = 5
DEFS = ("D0", "D20", "D30", "EW")
POST = (5, 20, 35)


def mod(col):
    return pl.col(col).dt.hour().cast(pl.Int32) * 60 + pl.col(col).dt.minute().cast(pl.Int32)


def annual_era(d):
    return d < "2024-09-23" or d >= "2026-01-02"


def one(d):
    """per ticker: 1-minute closes (09:30 .. 13:20) and the ATM 0DTE IV (daily) per minute."""
    bp = os.path.join(LAKE, "option-contracts-1m", f"date={d}", "bars.parquet")
    if not os.path.exists(bp):
        return []
    y = (pl.scan_parquet(bp).filter(pl.col("underlying_symbol").is_in(list(TKS)) & (pl.col("expiry") == pl.lit(d).str.to_date()))
         .with_columns(mm=mod("minute_et")).filter((pl.col("mm") >= M0 - 5) & (pl.col("mm") <= LAST))
         .select("underlying_symbol", "option_type", "strike", "mm", "bid_close", "ask_close", "iv_close").collect())
    out = []
    for tk in TKS:
        sp = os.path.join(LAKE, "ext-1m", f"date={d}", f"{tk}.parquet")
        if not os.path.exists(sp):
            continue
        a = (pl.read_parquet(sp).filter(pl.col("market_time") == "r").with_columns(m=mod("minute"))
             .filter((pl.col("m") >= M0) & (pl.col("m") <= LAST)).sort("m"))
        if a.height < (LAST - M0) * 0.9:
            continue
        S = dict(zip(a["m"].to_list(), a["close"].to_list()))
        z = y.filter(pl.col("underlying_symbol") == tk)
        if not z.height:
            continue
        zr = list(z.drop("underlying_symbol").iter_rows())
        un = LU.iv_units(zr, S)                            # per DAY, TICKER and TYPE (lake_units, 2026-11-28)
        ann = {ty: (LU.date_rule(d) if v is None else v) for ty, v in un.items()}
        iv = {}
        for ty, k, mm, _b, _a, v in zr:
            if v is not None:
                iv.setdefault((round(k, 1), int(mm)), {})[ty] = v / np.sqrt(365) if ann[ty] else v
        c, ivs = [], []
        last = None
        for m in range(M0, LAST + 1):
            last = S.get(m, last)
            c.append(last)
            K = round(last) if last else None
            got = None
            for back in range(4):
                q = iv.get((K, m - back), {}) if K else {}
                if "call" in q and "put" in q:
                    got = (q["call"] + q["put"]) / 2
                    break
            ivs.append(got)
        if c[0] is None or sum(v is not None for v in ivs) < (LAST - M0) * 0.8:
            continue
        out.append(dict(d=d, tk=tk, c=c, iv=ivs))
    return out


def ffill(v):
    out, last = [], None
    for x in v:
        last = x if x is not None else last
        out.append(last)
    return np.array([np.nan if x is None else x for x in out], dtype=float)


def corrected_terms(c):
    """per minute m (index i = m - M0): r_i^2 + 2 r_i r_(i-1); index 0 = the 09:30 bar has no return."""
    r = np.diff(np.log(c))
    t = r ** 2
    t[1:] += 2 * r[1:] * r[:-1]
    return np.concatenate([[np.nan], t])          # aligned so term[i] belongs to minute M0 + i


def vr_window(term, iv, w):
    """VR at each minute: corrected realized over the trailing w minutes (>= 10 returns) / iv(start)^2 x n / 1440."""
    n = len(term)
    out = np.full(n, np.nan)
    for i in range(n):
        lo = max(1, i - w + 1)
        k = i - lo + 1
        if k < 10:
            continue
        base = iv[lo - 1]
        if not np.isfinite(base) or base <= 0:
            continue
        out[i] = np.nansum(term[lo:i + 1]) / (base ** 2 * k / 1440)
    return out


def vr_ewma(term, iv, hl=10):
    lam = 0.5 ** (1 / hl)
    out = np.full(len(term), np.nan)
    v = None
    for i in range(1, len(term)):
        if not np.isfinite(term[i]):
            continue
        v = term[i] if v is None else lam * v + (1 - lam) * term[i]
        base = iv[i - 1]
        if i >= 10 and np.isfinite(base) and base > 0:
            out[i] = v / (base ** 2 / 1440)
    return out


def first_end(vr):
    for m in range(START, CAP + 1):
        i = m - M0
        seg = vr[i:i + SUSTAIN]
        if len(seg) == SUSTAIN and np.all(np.isfinite(seg)) and np.all(seg < 1):
            return m
    return CAP


def confirm(R):
    """the one confirmation run: D20 on the EVEN months, pooled over tickers and post windows (rule in the docstring)."""
    R = R.filter(pl.col("d").str.slice(5, 2).cast(pl.Int32) % 2 == 0)
    rng = np.random.default_rng(29)
    print(f"CONFIRMATION (D20, even months): {R['d'].n_unique()} sessions {R['d'].min()} .. {R['d'].max()}")
    starts = np.arange(START, LAST - 14)
    rows, placebo_sets = [], []
    per_tk = {}
    for tk in TKS:
        X = R.filter(pl.col("tk") == tk)
        days = X["d"].to_list()
        T = [corrected_terms(np.array(c, dtype=float)) for c in X["c"].to_list()]
        IV = [ffill(v) for v in X["iv"].to_list()]
        n = len(days)
        RV = np.full((n, len(starts)), np.nan)
        IM = np.full((n, len(starts)), np.nan)
        for j in range(n):
            for s, m in enumerate(starts):
                i = m - M0
                RV[j, s] = np.nansum(T[j][i + 1:i + 16])
                b = IV[j][i]
                IM[j, s] = b ** 2 * 15 / 1440 if np.isfinite(b) else np.nan
        e = np.array([first_end(vr_window(T[j], IV[j], 20)) for j in range(n)])
        sel = np.where(e < CAP)[0]
        norm = np.nansum(RV[sel], axis=0) / np.nansum(IM[sel], axis=0)
        per_tk[tk] = (days, RV, IM, norm, sel, e)

        def collect(eidx):
            out = []
            for jj, ee in zip(sel, eidx):
                for p in POST:
                    s = ee + p - START
                    if 0 <= s < len(starts) and np.isfinite(IM[jj, s]) and np.isfinite(norm[s]):
                        out.append((days[jj], RV[jj, s], IM[jj, s] * norm[s]))
            return out
        rows += collect(e[sel])
        placebo_sets.append([collect(rng.permutation(e[sel])) for _ in range(200)])
        print(f"  {tk}: {n} sessions, ended by 12:00 {len(sel)} ({len(sel) / n * 100:.0f}%), median end "
              f"{int(np.median(e[sel])) // 60}:{int(np.median(e[sel])) % 60:02d}")
    a = np.array([(r[1], r[2]) for r in rows])
    d = np.array([r[0] for r in rows])
    val = a[:, 0].sum() / a[:, 1].sum()
    ud = np.unique(d)
    ix = {u: np.where(d == u)[0] for u in ud}
    bs = []
    for _ in range(2000):
        pk = np.concatenate([ix[u] for u in rng.choice(ud, len(ud))])
        bs.append(a[pk, 0].sum() / a[pk, 1].sum())
    lo, hi = np.percentile(bs, [2.5, 97.5])
    pv = []
    for k in range(200):
        pr = np.array([(r[1], r[2]) for ps in placebo_sets for r in ps[k]])
        pv.append(pr[:, 0].sum() / pr[:, 1].sum())
    pm = float(np.mean(pv))
    ok = hi < 1 and 0.97 <= pm <= 1.03
    print(f"\nSTEP pooled {val:.3f} [{lo:.3f}, {hi:.3f}]  ({len(rows)} windows, {len(ud)} days) | placebo {pm:.3f} ± {np.std(pv):.3f}")
    print("VERDICT:", "PASS -- D20 replaces D0" if ok else "FAIL -- keep D0's caveat; no boundary confirmed")


def main():
    if os.path.exists(CACHE):
        R = pl.read_parquet(CACHE)
    else:
        days = sorted(os.path.basename(os.path.dirname(p))[5:]
                      for p in glob.glob(os.path.join(LAKE, "option-contracts-1m", "date=*", "bars.parquet")))
        with ProcessPoolExecutor(6) as ex:
            rows = [r for rs in ex.map(one, days) for r in rs]
        os.makedirs(os.path.dirname(CACHE), exist_ok=True)
        R = pl.DataFrame(rows)
        R.write_parquet(CACHE)
    if "--confirm" in sys.argv:
        return confirm(R)
    E0 = {(d, tk): e for d, tk, e in pl.read_parquet(ENDS0).select("d", "tk", "end").iter_rows()}
    R = R.filter(pl.col("d").str.slice(5, 2).cast(pl.Int32) % 2 == 1)          # DISCOVERY: odd months only
    rng = np.random.default_rng(11)
    hm = lambda x: f"{int(x) // 60}:{int(x) % 60:02d}"          # noqa: E731
    print(f"discovery: {R['d'].n_unique()} sessions (odd months) {R['d'].min()} .. {R['d'].max()}")
    for tk in TKS:
        X = R.filter(pl.col("tk") == tk)
        days = X["d"].to_list()
        C = [np.array(c, dtype=float) for c in X["c"].to_list()]
        IV = [ffill(v) for v in X["iv"].to_list()]
        T = [corrected_terms(c) for c in C]
        n = len(days)
        # realized (corrected) and implied for every 15-minute window start, per session
        starts = np.arange(START, LAST - 14)
        RV = np.full((n, len(starts)), np.nan)
        IM = np.full((n, len(starts)), np.nan)
        for j in range(n):
            for s, m in enumerate(starts):
                i = m - M0
                RV[j, s] = np.nansum(T[j][i + 1:i + 16])
                b = IV[j][i]
                IM[j, s] = b ** 2 * 15 / 1440 if np.isfinite(b) else np.nan
        ends = {}
        for name in DEFS:
            if name == "D0":
                e = [E0.get((d, tk)) for d in days]
                ends[name] = np.array([x if x is not None else -1 for x in e])
                continue
            out = []
            for j in range(n):
                vr = (vr_window(T[j], IV[j], 20) if name == "D20" else vr_window(T[j], IV[j], 30) if name == "D30"
                      else vr_ewma(T[j], IV[j]))
                out.append(first_end(vr))
            ends[name] = np.array(out)
        print(f"\n================ {tk}  ({n} sessions)")
        print(f"{'def':>4} {'median end':>10} {'IQR':>13} {'censored':>8} | " + " | ".join(
            f"{'+' + str(p) + '..+' + str(p + 15):>9} STEP [95%]      placebo" for p in POST))
        for name in DEFS:
            e = ends[name]
            cap = 660 if name == "D0" else CAP
            ok = (e >= START - 5) & (e < cap)
            q1, q2, q3 = np.percentile(e[ok], [25, 50, 75]) if ok.sum() else (np.nan,) * 3
            cells = []
            for p in POST:
                def step(eidx, sel):
                    """pooled STEP for sessions sel with end times eidx (aligned to sel)."""
                    # matched norm per start minute over the selected sessions
                    rvn = np.nansum(RV[sel], axis=0)
                    imn = np.nansum(IM[sel], axis=0)
                    norm = np.where(imn > 0, rvn / imn, np.nan)
                    num = den = 0.0
                    rows = []
                    for jj, ee in zip(sel, eidx):
                        s = ee + p - START
                        if s < 0 or s >= len(starts) or not np.isfinite(IM[jj, s]) or not np.isfinite(norm[s]):
                            continue
                        rows.append((jj, RV[jj, s], IM[jj, s] * norm[s]))
                    return rows
                sel = np.where(ok)[0]
                rows = step(e[sel], sel)
                if len(rows) < 30:
                    cells.append(" " * 38)
                    continue
                a = np.array([(r[1], r[2]) for r in rows])
                val = a[:, 0].sum() / a[:, 1].sum()
                bs = []
                for _ in range(500):
                    pk = rng.integers(0, len(a), len(a))          # one row per session: session bootstrap
                    bs.append(a[pk, 0].sum() / a[pk, 1].sum())
                lo, hi = np.percentile(bs, [2.5, 97.5])
                pl_v = []
                for _ in range(200):
                    sh = rng.permutation(e[sel])
                    pr = np.array([(r[1], r[2]) for r in step(sh, sel)])
                    pl_v.append(pr[:, 0].sum() / pr[:, 1].sum())
                cells.append(f"{val:5.2f} [{lo:4.2f},{hi:4.2f}]  {np.mean(pl_v):4.2f}±{np.std(pl_v):.2f}")
            print(f"{name:>4} {hm(q2):>10} {hm(q1) + '-' + hm(q3):>13} {(~ok).mean() * 100:7.0f}% | " + " | ".join(cells))
    print("\nSTEP = realized after the end (windows the definition never read) / the same sessions' norm at that clock minute;"
          "\n< 1 = calmer than the day mix at that time = a real boundary. placebo = end times shuffled across sessions (mean ± sd"
          "\nof 200): the machinery's center. D0 censors at 11:00 (its cache), the new ones at 12:00.")


if __name__ == "__main__":
    main()
