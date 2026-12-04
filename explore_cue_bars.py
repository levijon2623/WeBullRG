"""
explore_cue_bars.py -- EXPLORATORY (user, 2026-12-03): THRUSTRIKE's cumulative flow cues drawn as BARS and read like price
-- "net x-time-frame bars, breaks up bullish and down bearish" -- with NEXTLEG (structure) and TIEBREAK (which of two
disagreeing reads wins) in the conversation. ODD calendar months only; even months stay unread for a pre-registration.

STAGE 1 (--build): per ticker, per session minute 09:30-15:59 (2023-10-26 .. 2026-11-13):
  flow0   aggressive signed premium of SAME-DAY (0DTE) options that minute: a print at / above the ask +, at / below the
          bid -, premium = size x price x 100, calls +1 / puts -1 (bullish positive)        (lake trades-core)
  flowA   the same over ALL expiries
  price   the underlying's minute high / low / close (historical/{T}.parquet RTH bars; lake underlying_close after 11-14
          is not needed -- the sample ends 2026-11-13)
  -> _cue_cache/minutes.parquet. Cumulative cues and bars are built from it in stage 2.
STAGE 2 (--explore): bar signals on the cumulative cues vs the same signals on price, outcomes, splits (written after
  stage 1 is checked).
RESULT 2026-12-03 (odd months, 385 sessions 2023-11..2026-11; signed move in straddles over the next 15 / 30 min):
  every category ~0 -- flow LEADS (cue breaks, price doesn't) +0.003 / -0.002 at +30m, BOTH +0.008 / -0.003, PRICE ONLY
  (the divergence) +0.008 / -0.008, OPPOSE (cue and price break opposite ways, TIEBREAK-like; n ~90-460) -0.03..+0.05
  with CIs spanning 0; 5- or 15-minute bars, 0DTE or all-expiry flow alike. "Went the cue's way" 52-54% up / 44-49% down
  = the market's drift. Same-day: day flow vs day return +0.24 (SPY 0DTE), +0.38 (QQQ all-expiry) -- flow moves WITH
  price, it does not lead it. Even months not read.
"""
from __future__ import annotations

import datetime as dt
import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
NY = ZoneInfo("America/New_York")
TICKERS = ("SPY", "QQQ", "IWM")
START, END = dt.date(2023, 10, 26), dt.date(2026, 11, 13)
OUT = os.path.join("_cue_cache", "minutes.parquet")


def one_day(path):
    import polars as pl
    day = dt.date.fromisoformat(path.split("date=")[1][:10])
    t0 = dt.datetime.combine(day, dt.time(9, 30), NY).astimezone(dt.timezone.utc)
    t1 = dt.datetime.combine(day, dt.time(16, 0), NY).astimezone(dt.timezone.utc)
    x = (pl.scan_parquet(path)
         .filter(pl.col("underlying_symbol").is_in(list(TICKERS)) & (pl.col("executed_at") >= t0) & (pl.col("executed_at") < t1))
         .select("underlying_symbol", "executed_at", "option_type", "expiry", "size", "price", "nbbo_bid", "nbbo_ask", "canceled")
         .collect())
    x = x.filter(~pl.col("canceled").fill_null("").str.to_lowercase().is_in(["true", "t", "1", "yes"]))
    x = x.with_columns(
        side=pl.when(pl.col("price") >= pl.col("nbbo_ask")).then(1).when(pl.col("price") <= pl.col("nbbo_bid")).then(-1).otherwise(0),
        cp=pl.when(pl.col("option_type").str.to_lowercase().str.starts_with("c")).then(1.0).otherwise(-1.0),
        m=(pl.col("executed_at").dt.convert_time_zone("America/New_York").dt.hour().cast(pl.Int32) * 60
           + pl.col("executed_at").dt.convert_time_zone("America/New_York").dt.minute().cast(pl.Int32)))
    x = x.with_columns(v=pl.col("side") * pl.col("cp") * pl.col("size").cast(pl.Float64) * pl.col("price") * 100.0,
                       z=(pl.col("expiry") == day))
    g = x.group_by("underlying_symbol", "m").agg(flowA=pl.col("v").sum(), flow0=pl.col("v").filter(pl.col("z")).sum(),
                                                n0=pl.col("z").sum())
    return g.with_columns(day=pl.lit(day)).to_pandas()


def build():
    import polars as pl
    paths = [p for p in sorted(glob.glob("lake/silver/trades-core/date=*/trades.parquet"))
             if START <= dt.date.fromisoformat(p.split("date=")[1][:10]) <= END]
    raw = os.path.join("_cue_cache", "flow_raw.parquet")
    if os.path.exists(raw):
        fl = pd.read_parquet(raw)
    else:
        print(f"building: {len(paths)} sessions", flush=True)
        parts = []
        with ProcessPoolExecutor(max_workers=6) as ex:
            for i, r in enumerate(ex.map(one_day, paths, chunksize=4), 1):
                parts.append(r)
                if i % 150 == 0:
                    print(f"  {i}/{len(paths)}", flush=True)
        fl = pd.concat(parts).rename(columns={"underlying_symbol": "tk"})
        os.makedirs("_cue_cache", exist_ok=True)
        fl.to_parquet(raw)
    fl["day"] = pd.to_datetime(fl["day"]).dt.date
    px = []
    for tk in TICKERS:
        b = (pl.read_parquet(f"historical/{tk}.parquet")
             .with_columns(m=pl.col("minute_et").dt.hour().cast(pl.Int32) * 60 + pl.col("minute_et").dt.minute().cast(pl.Int32))
             .filter((pl.col("m") >= 570) & (pl.col("m") <= 959))
             .select("date", "m", "high", "low", "close").to_pandas())
        b["tk"] = tk
        b["day"] = pd.to_datetime(b["date"]).dt.date
        px.append(b.drop(columns="date"))
    px = pd.concat(px)
    df = px.merge(fl, on=["tk", "day", "m"], how="left").fillna({"flowA": 0.0, "flow0": 0.0, "n0": 0})
    df = df[(df.day >= START) & (df.day <= END)].sort_values(["tk", "day", "m"]).reset_index(drop=True)
    os.makedirs("_cue_cache", exist_ok=True)
    df.to_parquet(OUT)
    by = df.groupby(["tk", "day"]).agg(n=("m", "size"), f0=("flow0", lambda s: s.abs().sum()), z=("n0", "sum"))
    print(f"wrote {OUT}: {len(df):,} minute rows, {by.index.get_level_values(1).nunique()} sessions; "
          f"sessions with no 0DTE prints: " + ", ".join(f"{tk} {int((by.loc[tk].z == 0).sum())}" for tk in TICKERS))
    return df


# ------------------------------------------------------------------ stage 2
def bars(v_hi, v_lo, v_cl, B):
    """minute series -> bar high / low / close arrays of B minutes (bar k = minutes k*B .. k*B+B-1)."""
    n = len(v_cl) // B
    H = np.array([v_hi[k * B:(k + 1) * B].max() for k in range(n)])
    L = np.array([v_lo[k * B:(k + 1) * B].min() for k in range(n)])
    C = np.array([v_cl[(k + 1) * B - 1] for k in range(n)])
    return H, L, C


def events(df, strad, B, N=6, cue="flow0"):
    """bar-close breakout events of the cumulative cue and of price, categorised; outcomes 15 / 30 min ahead."""
    out = []
    for (tk, day), g in df.groupby(["tk", "day"], sort=False):
        S = strad.get((tk, day))
        if not S or len(g) < 380:
            continue
        g = g.sort_values("m")
        m = g.m.to_numpy(); hi, lo, cl = g.high.to_numpy(), g.low.to_numpy(), g.close.to_numpy()
        if m[0] != 570:
            continue
        c = np.cumsum(g[cue].to_numpy())
        pH, pL, pC = bars(hi, lo, cl, B)
        cH, cL, cC = bars(c, c, c, B)
        last = {}
        for k in range(N, len(pC)):
            end = 570 + (k + 1) * B - 1                    # the bar's last minute
            if end < 600 or end > 900:
                continue
            cu, cd = cC[k] > cH[k - N:k].max(), cC[k] < cL[k - N:k].min()
            pu, pd_ = pC[k] > pH[k - N:k].max(), pC[k] < pL[k - N:k].min()
            for cat, d in (("LEAD", 1 if cu and not (pu or pd_) else (-1 if cd and not (pu or pd_) else 0)),
                           ("BOTH", 1 if cu and pu else (-1 if cd and pd_ else 0)),
                           ("PONLY", 1 if pu and not (cu or cd) else (-1 if pd_ and not (cu or cd) else 0)),
                           ("OPPOSE", 1 if cu and pd_ else (-1 if cd and pu else 0))):
                if not d or end - last.get((cat, d), -999) < 30:
                    continue
                last[(cat, d)] = end
                i = int(np.searchsorted(m, end))
                f15 = cl[min(i + 15, len(cl) - 1)] - cl[i]; f30 = cl[min(i + 30, len(cl) - 1)] - cl[i]
                out.append(dict(tk=tk, day=day, cat=cat, d=d, end=end, f15=d * f15 / S, f30=d * f30 / S))
    return pd.DataFrame(out)


def explore():
    import polars as pl
    import check_band_followups as BF
    df = pd.read_parquet(OUT)
    df = df[pd.to_datetime(df.day).dt.month % 2 == 1]                # ODD months only
    st = pl.concat([pl.read_parquet(f) for f in glob.glob("_implied_move_cache/*.parquet")
                    if pl.read_parquet_schema(f).get("win") is not None], how="diagonal")
    st = st.filter((pl.col("win") == "am") & (pl.col("expiry") == pl.col("date")))
    strad = {(r["root"], r["date"]): float(r["strad"]) for r in st.iter_rows(named=True) if r["strad"]}
    rng = np.random.default_rng(20261203)
    print(f"ODD months: {df.day.nunique()} sessions {df.day.min()}..{df.day.max()}; outcomes = signed move in straddles (+ = the cue's way)")
    for cue in ("flow0", "flowA"):
        for B in (5, 15):
            ev = events(df, strad, B, cue=cue)
            print()
            print(f"== cue {cue}, {B}-minute bars, breakout of the prior 6 bars ({6 * B} min), 10:00-15:00, 30-min cooldown")
            for cat in ("LEAD", "BOTH", "PONLY", "OPPOSE"):
                for d in (1, -1):
                    g = ev[(ev.cat == cat) & (ev.d == d)]
                    if len(g) < 40:
                        continue
                    m15, l15, h15 = BF.boot(g.f15, g.day, rng); m30, l30, h30 = BF.boot(g.f30, g.day, rng)
                    print(f"  {cat:6} {'up' if d > 0 else 'down':4} n {len(g):5d} | +15m {m15:+.3f} [{l15:+.3f},{h15:+.3f}] "
                          f"| +30m {m30:+.3f} [{l30:+.3f},{h30:+.3f}] | went the cue's way at +30m {(g.f30 > 0).mean() * 100:.0f}%")


if __name__ == "__main__":
    if "--build" in sys.argv:
        build()
    if "--explore" in sys.argv:
        explore()
