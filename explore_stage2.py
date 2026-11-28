"""
explore_stage2.py -- STAGE 2, AFTER THE SHOOTOUT (user, 2026-11-28: "the next stage ... some stabilization (relative to
the shootout) and the day's trend to start forming. Theta still wouldn't be off the cliff, but it may have accelerated").
DESCRIPTIVE ONLY, items 1 + 2 of the plan; nothing is fitted, nothing tested. DISCOVERY (ODD calendar) MONTHS ONLY -- the
even months stay untouched for the pre-registered direction / opening-range tests (items 4 + 5) still to be written.

Per session and ticker (SPY / QQQ / IWM, 0DTE), every 15-minute window, aligned two ways:
  CLOCK   windows starting 09:30, 09:45, ... 15:45
  STAGE   windows starting at the day's Shootout end (explore_shootout_end: VR < 1 for 5 straight minutes, cache
          _shootout_cache/end_rows.parquet) + 5, +20, +35 ... +95 min. The +5 start skips the minutes the END DEFINITION
          itself looked at (its VR windows reach end + 4), so "it calmed down" is not true by construction there.
          Sessions the Shootout never ended by 11:00 (censored) are left out of STAGE.

1. THE COST OF TIME (theta)
   - THETA   the vendor's theta at the window start, $ per minute per contract (x100 / 1440 calendar minutes: a 0DTE
             option's time to expiry is clock time to 16:00, so a clock minute is a calendar minute). ATM straddle
             (call + put at the strike nearest the underlying) and the k-strikes-out options (call K+k, put K-k, mean).
   - STALL   what holding actually cost: the window's change in the mid of the SAME contracts (strikes fixed at the
             start), on windows where the underlying ended within 0.05% of where it started. Spot did nothing, so the
             change is time decay plus IV drift -- the price of waiting.
2. REALIZED vs IMPLIED
   - VR15    realized variance of the window (three non-overlapping 5-minute log returns -- 1-minute returns carry
             bid-ask bounce, see explore_shootout_end) / what the ATM 0DTE IV at the start priced for 15 minutes
             (iv^2 x 15 / 1440, daily-calendar convention). Pooled = sum(realized) / sum(implied) across days.
   - VRCLOSE the same from the window start to 16:00: the fair-value test of buying the ATM straddle THEN and holding
             to the close (< 1 = the options were rich, the buyer lost on average).
🚨 IV units change by DAY and TICKER in the lake (lake_units.py, 2026-11-28 -- the 11-27 date rule mis-converted IWM
until 2026-06 and QQQ's flipping 2026-01 .. 05 days): decided per day from the ATM straddle's implied vol.
🚨 THE VENDOR'S theta_close IS NOT USED. Against the ATM straddle's own decay rate (V / 2T) it reads 0.38x in 2023-10 ..
2024-09 (as if expiry were midnight), 1/365 in 2024-09-23 .. 2025-12, and 1.0x in 2026 (checked 2026-11-28). THETA here
is Black-Scholes from each contract's own (converted) IV and the clock time left to 16:00:
theta/day = -S phi(d1) sigma / (2 sqrt(T)), sigma daily-calendar, T in days, no rates (0DTE).

    python explore_stage2.py            (cache _stage2_cache/windows.parquet; delete it to rebuild)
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
CACHE = os.path.join(ROOT, "_stage2_cache", "windows.parquet")
ENDS = os.path.join(ROOT, "_shootout_cache", "end_rows.parquet")
TKS = ("SPY", "QQQ", "IWM")
M0, CLOSE, CAP = 570, 960, 660
OTM = (1, 2, 3, 5)
STALL = 0.0005
STAGE_OFF = (5, 20, 35, 50, 65, 80, 95)
CLOCK = tuple(range(M0, CLOSE - 14, 15))


def mod(col):
    return pl.col(col).dt.hour().cast(pl.Int32) * 60 + pl.col(col).dt.minute().cast(pl.Int32)


def annual_era(d):
    return d < "2024-09-23" or d >= "2026-01-02"


def bs_theta(S, K, sig, T):
    """Black-Scholes theta, $ per share per CALENDAR DAY, of a call or put (same with no rates): sig daily, T days."""
    if not S or not sig or sig <= 0 or T <= 0:
        return None
    sq = sig * np.sqrt(T)
    d1 = np.log(S / K) / sq + sq / 2
    return float(-S * np.exp(-d1 * d1 / 2) / np.sqrt(2 * np.pi) * sig / (2 * np.sqrt(T)))


def one(args):
    d, ends = args
    bp = os.path.join(LAKE, "option-contracts-1m", f"date={d}", "bars.parquet")
    if not os.path.exists(bp):
        return []
    y = (pl.scan_parquet(bp).filter(pl.col("underlying_symbol").is_in(list(TKS)) & (pl.col("expiry") == pl.lit(d).str.to_date()))
         .with_columns(mm=mod("minute_et")).filter((pl.col("mm") >= M0 - 5) & (pl.col("mm") < CLOSE))
         .select("underlying_symbol", "option_type", "strike", "mm", "bid_close", "ask_close", "iv_close", "theta_close")
         .collect())
    out = []
    for tk in TKS:
        sp = os.path.join(LAKE, "ext-1m", f"date={d}", f"{tk}.parquet")
        if not os.path.exists(sp):
            continue
        a = (pl.read_parquet(sp).filter(pl.col("market_time") == "r").with_columns(m=mod("minute"))
             .filter((pl.col("m") >= M0) & (pl.col("m") < CLOSE)).sort("m"))
        if a.height < 300:
            continue
        S = dict(zip(a["m"].to_list(), a["close"].to_list()))
        z = y.filter(pl.col("underlying_symbol") == tk)
        if not z.height:
            continue
        zr = list(z.drop("underlying_symbol").iter_rows())
        un = LU.iv_units([(ty, k, mm, b, s_, iv) for ty, k, mm, b, s_, iv, _ in zr], S)   # per DAY, TICKER, TYPE (lake_units)
        ann = {ty: (LU.date_rule(d) if v is None else v) for ty, v in un.items()}
        legs = {}
        for ty, k, mm, b, s, iv, _th in zr:
            if ann[ty] and iv is not None:
                iv = iv / np.sqrt(365)
            legs.setdefault((round(k, 1), ty), {})[int(mm)] = (b, s, iv, None)

        def q(K, ty, mm):
            """(mid, iv, theta) of one contract at minute mm, from its last quote within 5 minutes."""
            L = legs.get((round(K, 1), ty))
            if not L:
                return None
            for back in range(6):
                r = L.get(mm - back)
                if r and r[0] is not None and r[1] is not None and r[1] > 0 and r[1] >= r[0]:
                    return (r[0] + r[1]) / 2, r[2], bs_theta(spot(mm), K, r[2], (CLOSE - 1 - mm) / 1440)
            return None

        def spot(mm):
            for back in range(4):
                if mm - back in S:
                    return S[mm - back]
            return None

        def rv(m0, m1):
            """sum of squared non-overlapping 5-minute log returns from m0 to m1 (the last step may be shorter, so the
            realized span is exactly m1 - m0 and matches the implied one)."""
            ks = list(range(m0, m1, 5)) + [m1]
            pts = [spot(k) for k in ks]
            if any(p is None for p in pts) or len(pts) < 2:
                return None
            return float(np.sum(np.square(np.diff(np.log(pts)))))

        def window(kind, ws, off):
            we = min(ws + 15, CLOSE - 1)
            if we - ws < 10:
                return None
            s0, s1 = spot(ws), spot(we)
            if not s0 or not s1:
                return None
            K = round(s0)
            c0, p0 = q(K, "call", ws), q(K, "put", ws)
            if not c0 or not p0 or c0[1] is None or p0[1] is None:
                return None
            iv0 = (c0[1] + p0[1]) / 2
            c1, p1 = q(K, "call", we), q(K, "put", we)
            r = dict(d=d, tk=tk, kind=kind, ws=ws, off=off, s0=s0, s1=s1, ret=float(np.log(s1 / s0)), iv0=iv0,
                     rv15=rv(ws, we), iv15=iv0 ** 2 * (we - ws) / 1440,
                     rvc=rv(ws, CLOSE - 1), ivc=iv0 ** 2 * (CLOSE - 1 - ws) / 1440,
                     str0=c0[0] + p0[0], str1=(c1[0] + p1[0]) if c1 and p1 else None,
                     ext0=c0[0] + p0[0] - abs(s0 - K),
                     th_atm=(c0[2] + p0[2]) * 100 / 1440 if c0[2] is not None and p0[2] is not None else None)
            for k in OTM:
                oc0, op0 = q(K + k, "call", ws), q(K - k, "put", ws)
                oc1, op1 = q(K + k, "call", we), q(K - k, "put", we)
                ok0 = oc0 and op0
                r[f"o{k}_0"] = (oc0[0] + op0[0]) / 2 if ok0 else None
                r[f"o{k}_1"] = (oc1[0] + op1[0]) / 2 if ok0 and oc1 and op1 else None
                r[f"o{k}_th"] = ((oc0[2] + op0[2]) / 2 * 100 / 1440
                                 if ok0 and oc0[2] is not None and op0[2] is not None else None)
            return r

        for ws in CLOCK:
            w = window("clock", ws, ws)
            if w:
                out.append(w)
        e = ends.get(tk)
        if e is not None and e < CAP:
            for off in STAGE_OFF:
                w = window("stage", e + off, off)
                if w:
                    out.append(w)
    return out


def ci(v, days, f, n=1000, seed=7):
    """day-block bootstrap 95% interval of f over rows grouped by day."""
    rng = np.random.default_rng(seed)
    ud = np.unique(days)
    ix = {u: np.where(days == u)[0] for u in ud}
    bs = []
    for _ in range(n):
        pick = np.concatenate([ix[u] for u in rng.choice(ud, len(ud))])
        bs.append(f(v[pick]))
    return np.percentile(bs, [2.5, 97.5])


def main():
    E = pl.read_parquet(ENDS).select("d", "tk", "end")
    ends = {}
    for d, tk, e in E.iter_rows():
        ends.setdefault(d, {})[tk] = int(e)
    if os.path.exists(CACHE):
        W = pl.read_parquet(CACHE)
    else:
        days = sorted(os.path.basename(os.path.dirname(p))[5:]
                      for p in glob.glob(os.path.join(LAKE, "option-contracts-1m", "date=*", "bars.parquet")))
        days = [d for d in days if int(d[5:7]) % 2 == 1]                    # DISCOVERY: odd calendar months only
        with ProcessPoolExecutor(6) as ex:
            rows = [r for rs in ex.map(one, [(d, ends.get(d, {})) for d in days]) for r in rs]
        os.makedirs(os.path.dirname(CACHE), exist_ok=True)
        W = pl.DataFrame(rows, infer_schema_length=None)
        W.write_parquet(CACHE)
    hm = lambda x: f"{int(x) // 60}:{int(x) % 60:02d}"          # noqa: E731
    print(f"{W.filter(pl.col('kind') == 'clock')['d'].n_unique()} discovery sessions (odd months), "
          f"{W['d'].min()} .. {W['d'].max()}; stage-aligned sessions per ticker: "
          + ", ".join(f"{tk} {W.filter((pl.col('kind') == 'stage') & (pl.col('tk') == tk))['d'].n_unique()}" for tk in TKS))

    for tk in TKS:
        X = W.filter(pl.col("tk") == tk)
        print(f"\n================ {tk}")
        for kind, lab in (("clock", "CLOCK (window start, ET)"), ("stage", "STAGE (minutes after the Shootout end)")):
            Y = X.filter(pl.col("kind") == kind)
            keys = CLOCK if kind == "clock" else STAGE_OFF
            print(f"\n-- {lab}")
            print(f"{'start':>8} {'n':>4} | {'straddle':>8} {'ext':>6} {'theta $/min':>11} {'%/15m':>6} | "
                  f"{'OTM1 $':>6} {'th$/m':>6} {'%/15m':>6} | {'OTM3 $':>6} {'th$/m':>6} {'%/15m':>6} | "
                  f"{'STALL n':>7} {'ATM d%':>7} {'OTM1 d%':>7} {'OTM3 d%':>7} | {'VR15':>5} {'[95%]':>13} {'VRclose':>7}")
            for k in keys:
                Z = Y.filter(pl.col("ws" if kind == "clock" else "off") == k)
                if Z.height < 20:
                    continue
                st = Z["str0"].median()
                ext = Z["ext0"].median()
                th = Z["th_atm"].drop_nulls().median()
                thp = Z.select((-pl.col("th_atm") * 15 / (pl.col("str0") * 100) * 100).median()).item()
                o1 = Z["o1_0"].median(); o1t = Z["o1_th"].drop_nulls().median()
                o1p = Z.select((-pl.col("o1_th") * 15 / (pl.col("o1_0") * 100) * 100).median()).item()
                o3 = Z["o3_0"].median(); o3t = Z["o3_th"].drop_nulls().median()
                o3p = Z.select((-pl.col("o3_th") * 15 / (pl.col("o3_0") * 100) * 100).median()).item()
                Sx = Z.filter((pl.col("ret").abs() <= STALL) & pl.col("str1").is_not_null())
                sa = Sx.select(((pl.col("str1") / pl.col("str0") - 1) * 100).median()).item() if Sx.height >= 10 else None
                s1 = Sx.drop_nulls(["o1_1"]).select(((pl.col("o1_1") / pl.col("o1_0") - 1) * 100).median()).item() if Sx.height >= 10 else None
                s3 = Sx.drop_nulls(["o3_1"]).select(((pl.col("o3_1") / pl.col("o3_0") - 1) * 100).median()).item() if Sx.height >= 10 else None
                V = Z.drop_nulls(["rv15", "iv15"])
                vr = V["rv15"].sum() / V["iv15"].sum()
                arr = V.select("rv15", "iv15").to_numpy()
                lo, hi = ci(arr, V["d"].to_numpy(), lambda a: a[:, 0].sum() / a[:, 1].sum())
                C = Z.drop_nulls(["rvc", "ivc"])
                vrc = C["rvc"].sum() / C["ivc"].sum()
                f = lambda v, n=6, p=2: f"{v:{n}.{p}f}" if v is not None else " " * (n - 1) + "-"   # noqa: E731
                print(f"{(hm(k) if kind == 'clock' else '+' + str(k)):>8} {Z.height:>4} | {f(st, 8)} {f(ext, 6)} {f(th, 11, 3)} "
                      f"{f(thp, 6, 1)} | {f(o1)} {f(o1t, 6, 3)} {f(o1p, 6, 1)} | {f(o3)} {f(o3t, 6, 3)} {f(o3p, 6, 1)} | "
                      f"{Sx.height:>7} {f(sa, 7, 1)} {f(s1, 7, 1)} {f(s3, 7, 1)} | {vr:5.2f} [{lo:5.2f},{hi:5.2f}] {vrc:7.2f}")
    print("\nstraddle / ext / OTM $ = median mid per share (x100 per contract); theta $/min = per contract (straddle = both legs;"
          "\nOTM = mean of the call K+k and put K-k); %/15m = theta x 15 as % of the price; STALL = windows where the underlying"
          "\nmoved <= 0.05%: median % change in the same contracts' mid. VR15 pooled realized / implied for the window with a"
          "\nday-block 95% interval; VRclose = from the window start to 16:00 (< 1 = buying the ATM straddle then lost on average).")


if __name__ == "__main__":
    main()
