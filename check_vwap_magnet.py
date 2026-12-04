"""
check_vwap_magnet.py -- PRE-REGISTERED 2026-12-04 (user: "Yes, lock and run it with overnight VWAP"), committed BEFORE the
even months are read for any VWAP-touch question.

CLAIM (explore_vwap_gamma.py, odd months, seen): VWAP is NOT a bounce level -- when price comes back to the session VWAP,
it bounces back the way it came LESS often than at a fake VWAP (a level that moves with VWAP but is not it), and the
deficit is larger in positive gamma. Odd months (fake at +-0.25%): GEX+ -9.6 pts, GEX- -4.8 pts.

DEFINITIONS (explore_vwap_gamma's touch rule, unchanged)
  path     15-second last-price bars of underlying_price on option prints (lake trades-core), trailing median of 3
           (explore_breach_patterns.path / smooth)
  VWAP     the ETF's session VWAP from 09:30 on minute bars (close x volume, historical/{T}), through the previous minute
  TOUCH    the path comes within 2 bp of the level after having been >= 15 bp away on one side since its last touch of
           that level; 09:45-15:30. BOUNCE = back 15 bp on the side it came from first, BREAK = 15 bp through first,
           within 30 min (else NEITHER).
  FAKES    the same rule against VWAP x (1 + 0.005) and VWAP x (1 - 0.005), pooled (FARTHER than the exploration's 0.25%,
           so the fakes sit outside VWAP's immediate pull).
  REGIME   DAILY = sign of the prior session's net GEX (historical/GEX{T}, refreshed 2026-12-03);
           INTRADAY = sign of UW dealer gamma (lake spot-exposures-1m gamma_per_one_percent_move_oi) at the touch minute.
  OVERNIGHT VWAP  the future's (ES for SPY, NQ for QQQ, RTY for IWM; Databento 1-min, session from 18:00, no roll inside)
           VWAP, carried onto the ETF as ETF minute close x (future VWAP / future close) -- the same normalisation as the
           12-03 comparison; touches by the same rule, its own fakes at +-0.5%.
SAMPLE   SPY, QQQ, IWM; EVEN calendar months 2023-12 .. 2026-10; read ONCE.
PRIMARY  BOUNCE% (real VWAP) - BOUNCE% (fakes), all regimes pooled. 95% interval by resampling SESSIONS (2,000).
         PASS = the whole interval below 0 (VWAP is not a bounce level).
SECONDARY
  S1  [real - fake bounce gap in prior-day GEX+] - [the same in GEX-]  (claim: < 0, a bigger deficit in positive gamma)
  S2  the same with intraday dealer gamma (2024-08-20 on)
  S3  the OVERNIGHT futures VWAP: real - fake bounce (does the overnight-session VWAP act the same way?)
  Reported: BREAK% and NEITHER% gaps alongside (what replaces the bounce).
MACHINERY (first; a failure stops the run) M1 the odd-month exploration reproduces through this code at the old 0.25% fakes:
  prior-day GEX+ real VWAP n 941, bounce 33.7% (+-0.5 pt).
DISCLOSED: before locking, the code was smoke-tested on ONE even-month day (2025-02-12) -- its touch counts per level only,
  no real-vs-fake comparison was computed.
WHAT A PASS BUYS: a viewer note on the VWAP line ("magnet, not a wall" -- and, if S1 holds, "more so in positive gamma").

RESULT (run once, 2026-12-04): M1 OK. Even months 378 sessions; touches VWAP 3,556 / fakes 2,617 / overnight VWAP 2,859 /
  its fakes 2,919. PRIMARY: bounce 38.3% at the real VWAP vs 46.4% at the fakes -> -8.0 pts [-10.8, -5.3] -> PASS (VWAP is
  not a bounce level). What replaces the bounce: NEITHER +9.4 [+6.9, +12.0] (price lingers / chops at VWAP), BREAK -1.4
  [-4.2, +1.6]. S1 prior-day GEX: gap GEX+ -16.9, GEX- -5.6 -> -11.3 [-18.9, -4.3] -> CONFIRMED, much stronger in positive
  gamma. S2 intraday gamma: -10.7 vs -7.1 -> -3.6 [-12.4, +5.2] not shown. S3 overnight futures VWAP: 38.8% vs 43.5% -> -4.7
  [-7.5, -2.0] -- the same, weaker, mostly SPY (-16.0; QQQ -0.6, IWM -1.3). By ticker (session VWAP): SPY -12.5, QQQ -6.5,
  IWM -6.0.
    python check_vwap_magnet.py      (writes _cue_cache/vwap_magnet_RESULT.txt; refuses to run twice)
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
import explore_breach_patterns as E      # noqa: E402

RESULT = os.path.join("_cue_cache", "vwap_magnet_RESULT.txt")
TOUCH, AWAY = 0.0002, 0.0015
FUT = {"SPY": "ES", "QQQ": "NQ", "IWM": "RTY"}
N_BOOT, SEED = 2000, 20261204


def touches(s, ref, sec0=34200):
    """[(bar, side, outcome)] for one reference level series (per 15-s bar)."""
    out, side = [], 0
    for i in range(len(s)):
        if not np.isfinite(ref[i]):
            continue
        dv = (s[i] - ref[i]) / ref[i]
        if dv >= AWAY:
            side = 1
        elif dv <= -AWAY:
            side = -1
        sec = sec0 + i * E.BAR
        if side and abs(dv) <= TOUCH and E.T0 <= sec <= E.T1:
            res = "NEITHER"
            for j in range(i + 1, min(i + 1 + E.WIN, len(s))):
                if not np.isfinite(ref[j]):
                    continue
                dj = (s[j] - ref[j]) / ref[j]
                if dj * side >= AWAY:
                    res = "BOUNCE"; break
                if dj * side <= -AWAY:
                    res = "BREAK"; break
            out.append((i, side, res))
            side = 0
    return out


def fut_session(prod, day):
    import polars as pl
    f = (pl.scan_parquet(f"lake/silver/futures-ohlcv-1m/{prod}.parquet")
         .with_columns(m=pl.col("ts_et").dt.hour().cast(pl.Int32) * 60 + pl.col("ts_et").dt.minute().cast(pl.Int32))
         .with_columns(sess=pl.when(pl.col("m") >= 1080).then(pl.col("ts_et").dt.date() + pl.duration(days=1))
                       .otherwise(pl.col("ts_et").dt.date()))
         .filter(pl.col("sess") == pl.lit(day)).select("m", "close", "volume", "instrument_id").collect().to_pandas())
    if f.empty or f.instrument_id.nunique() > 1:
        return None
    f["o"] = np.where(f.m >= 1080, f.m - 1080, f.m + 360)
    f = f.sort_values("o")
    f["vw"] = np.cumsum(f.close * f.volume) / np.cumsum(f.volume)
    # {minute: (close, VWAP through that minute)}; a 15-s bar in minute mm reads minute mm - 1 (known at its start)
    return {int(m): (c, v) for m, c, v in zip(f.m, f.close, f.vw) if m < 1080 and np.isfinite(v)}


def one_day(args):
    day, fake = args
    import polars as pl
    P = E.path(day)
    out = []
    for tk, c in P.items():
        h = (pl.scan_parquet(f"historical/{tk}.parquet").filter(pl.col("date").cast(pl.Utf8).str.slice(0, 10) == day.isoformat())
             .with_columns(sec=pl.col("minute_et").dt.hour().cast(pl.Int64) * 3600 + pl.col("minute_et").dt.minute().cast(pl.Int64) * 60)
             .filter((pl.col("sec") >= 34200) & (pl.col("sec") < E.T_END)).sort("sec").select("sec", "close", "volume").collect())
        if not h.height:
            continue
        secs = h["sec"].to_list(); cl = h["close"].to_numpy(); vo = h["volume"].to_numpy()
        pv, vv = np.cumsum(cl * vo), np.cumsum(vo)
        vwap = {s_: (a / b) for s_, a, b in zip(secs, np.r_[np.nan, pv[:-1]], np.r_[np.nan, vv[:-1]]) if b and b > 0}
        etf_close_prev = dict(zip(secs, np.r_[np.nan, cl[:-1]]))
        gam = {}
        sp = f"lake/silver/spot-exposures-1m/date={day}/{tk}.parquet"
        if os.path.exists(sp):
            g = (pl.read_parquet(sp).with_columns(sec=pl.col("minute_et").dt.hour().cast(pl.Int64) * 3600
                                                  + pl.col("minute_et").dt.minute().cast(pl.Int64) * 60)
                 .select("sec", "gamma_per_one_percent_move_oi"))
            gam = dict(zip(g["sec"].to_list(), g["gamma_per_one_percent_move_oi"].to_list()))
        s = E.smooth(c)
        mins = [(34200 + i * E.BAR) // 60 * 60 for i in range(len(s))]
        vw_bar = np.array([vwap.get(m, np.nan) for m in mins])
        levels = {"VWAP": vw_bar, "FAKE+": vw_bar * (1 + fake), "FAKE-": vw_bar * (1 - fake)}
        fs = fut_session(FUT[tk], day)
        if fs:
            on = np.array([(etf_close_prev.get(m, np.nan) * (fs[m // 60 - 1][1] / fs[m // 60 - 1][0]))
                           if (m // 60 - 1) in fs else np.nan for m in mins])
            levels.update({"ON": on, "ON_FAKE+": on * (1 + fake), "ON_FAKE-": on * (1 - fake)})
        for lab, ref in levels.items():
            for i, side, res in touches(s, ref):
                m = (34200 + i * E.BAR) // 60 * 60
                out.append(dict(tk=tk, day=day, grid=lab, side=side, out=res, igam=gam.get(m)))
    return out


def run(days, fake):
    rows = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for r in ex.map(one_day, [(d, fake) for d in days], chunksize=2):
            rows += r
    return pd.DataFrame(rows)


def add_regime(df):
    import polars as pl
    gex = {}
    for tk in ("SPY", "QQQ", "IWM"):
        g = pl.read_parquet(f"historical/GEX{tk}.parquet").select("date", "net_gex").drop_nulls().sort("date")
        gex[tk] = ([dt.date.fromisoformat(str(x)[:10]) for x in g["date"].to_list()], g["net_gex"].to_list())

    def ps(tk, d):
        ds, vs = gex[tk]; i = int(np.searchsorted(ds, d)) - 1
        return (1 if vs[i] > 0 else -1) if i >= 0 else 0
    df["dg"] = [ps(a, b) for a, b in zip(df.tk, df.day)]
    df["ig"] = np.where(df.igam.isna(), 0, np.sign(df.igam.astype(float)))
    return df


def gap(g, real, fakes, out, col=None, sg=None):
    if col:
        g = g[g[col] == sg]
    r, f = g[g.grid == real], g[g.grid.isin(fakes)]
    if not len(r) or not len(f):
        return np.nan
    return ((r.out == out).mean() - (f.out == out).mean()) * 100


def boot(df, fn, rng):
    days = np.array(sorted(df.day.unique())); by = {d: g for d, g in df.groupby("day")}
    v0 = fn(df)
    bs = [fn(pd.concat([by[d] for d in rng.choice(days, len(days))])) for _ in range(N_BOOT)]
    bs = np.array([b for b in bs if np.isfinite(b)])
    return v0, float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))


def main():
    if os.path.exists(RESULT):
        sys.exit(f"already run -- see {RESULT}")
    rng = np.random.default_rng(SEED)
    all_days = sorted(dt.date.fromisoformat(p.split("date=")[1][:10]) for p in glob.glob("lake/silver/trades-core/date=*"))
    all_days = [d for d in all_days if d <= dt.date(2026, 11, 13)]
    lines = []
    odd = add_regime(run([d for d in all_days if d.month % 2 == 1], 0.0025))
    r = odd[(odd.grid == "VWAP") & (odd.dg == 1)]
    n1, b1 = len(r), (r.out == "BOUNCE").mean() * 100
    ok = abs(n1 - 941) <= 5 and abs(b1 - 33.7) <= 0.5
    lines.append(f"M1 odd months (0.25% fakes): prior-day GEX+ real VWAP n {n1}, bounce {b1:.1f}% (expect 941 / 33.7) -> {'OK' if ok else 'FAIL'}")
    print(lines[-1], flush=True)
    if not ok:
        sys.exit("machinery M1 failed -- stop")
    ev = add_regime(run([d for d in all_days if d.month % 2 == 0], 0.005))
    VF = ["FAKE+", "FAKE-"]; OF = ["ON_FAKE+", "ON_FAKE-"]
    lines.append(f"HOLDOUT even months: {ev.day.nunique()} sessions; touches VWAP {(ev.grid == 'VWAP').sum()}, fakes "
                 f"{ev.grid.isin(VF).sum()}, overnight VWAP {(ev.grid == 'ON').sum()}, its fakes {ev.grid.isin(OF).sum()}")
    d, lo, hi = boot(ev, lambda g: gap(g, "VWAP", VF, "BOUNCE"), rng)
    rb = (ev[ev.grid == "VWAP"].out == "BOUNCE").mean() * 100; fb = (ev[ev.grid.isin(VF)].out == "BOUNCE").mean() * 100
    lines.append(f"PRIMARY bounce real VWAP {rb:.1f}% vs fakes {fb:.1f}% -> {d:+.1f} pts [{lo:+.1f}, {hi:+.1f}] -> "
                 f"{'PASS (not a bounce level)' if hi < 0 else 'FAIL'}")
    for out in ("BREAK", "NEITHER"):
        d2, l2, h2 = boot(ev, lambda g, o=out: gap(g, "VWAP", VF, o), rng)
        lines.append(f"   {out} gap real - fake {d2:+.1f} [{l2:+.1f}, {h2:+.1f}]")
    for lab, col, sub in (("S1 prior-day GEX", "dg", ev), ("S2 intraday gamma", "ig", ev[ev.day >= dt.date(2024, 8, 20)])):
        fn = lambda g, c=col: gap(g, "VWAP", VF, "BOUNCE", c, 1) - gap(g, "VWAP", VF, "BOUNCE", c, -1)   # noqa: E731
        d3, l3, h3 = boot(sub, fn, rng)
        gp, gm = gap(sub, "VWAP", VF, "BOUNCE", col, 1), gap(sub, "VWAP", VF, "BOUNCE", col, -1)
        lines.append(f"{lab}: bounce gap GEX+ {gp:+.1f}, GEX- {gm:+.1f}; GEX+ minus GEX- {d3:+.1f} [{l3:+.1f}, {h3:+.1f}] "
                     f"(claim < 0: {'yes' if h3 < 0 else 'not shown'})")
    d4, l4, h4 = boot(ev, lambda g: gap(g, "ON", OF, "BOUNCE"), rng)
    ro = (ev[ev.grid == "ON"].out == "BOUNCE").mean() * 100; fo = (ev[ev.grid.isin(OF)].out == "BOUNCE").mean() * 100
    lines.append(f"S3 overnight futures VWAP: bounce {ro:.1f}% vs its fakes {fo:.1f}% -> {d4:+.1f} [{l4:+.1f}, {h4:+.1f}]")
    for tk in ("SPY", "QQQ", "IWM"):
        g = ev[ev.tk == tk]
        lines.append(f"   {tk}: VWAP bounce gap {gap(g, 'VWAP', VF, 'BOUNCE'):+.1f} | overnight VWAP {gap(g, 'ON', OF, 'BOUNCE'):+.1f}")
    txt = "\n".join(lines)
    print(txt)
    open(RESULT, "w").write(f"run {dt.datetime.now():%Y-%m-%d %H:%M}\n" + txt + "\n")


if __name__ == "__main__":
    main()
