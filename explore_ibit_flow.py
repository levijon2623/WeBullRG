"""
explore_ibit_flow.py -- IBIT options flow vs BTC spot, and 0DTE days (user, 2026-12-11). DISCOVERY: ODD months only
(even months: no BTC fetched, nothing computed).

FLOW   lake option-contracts-1m, underlying IBIT (listed 2024-11-19): per minute (09:30-15:59 ET) net DIRECTIONAL delta
       flow in $ = sum over contracts of (ask volume - bid volume) x delta x 100 x IBIT price, three versions:
       ALL (every expiry), ZERO (same-day expiry only), SL (all expiries x (1 - multi / volume): multi-leg netted out).
       0DTE DAY = IBIT had a same-day expiry (Fridays to ~2026-01, then Mon / Wed / Fri and more).
BTC    Coinbase BTC-USD 1-min candles (true closes), minute returns aligned to the ET minute.
T1     LEAD / LAG: correlation of day-standardised flow at minute t with the BTC return at t + k, k = -5..+5, pooled over
       days with a day-block bootstrap. k < 0 = BTC moved first (flow follows), k > 0 = flow leads.
T2     BURSTS: minutes with |flow z| >= 3 (day-standardised); BTC log move from t-10 to t+30 min, signed by the burst's
       direction, vs the same statistic at random minutes of the same days (matched null). bp.
SPLITS 0DTE days vs other days; ALL vs ZERO vs SL flow.

RESULT (2026-12-11, odd months: 246 IBIT days 2024-11-19..2026-11-25, 95 0DTE days; _ibit_flow_odd.txt):
  T1 flow FOLLOWS BTC: corr with BTC returns BEFORE the flow minute +0.02..+0.12 (k-5..k-1, all *), same minute +0.16
     (single-leg +0.22; 0DTE days a little higher +0.18 / +0.25), AFTER ~0 (k+1..k+4 within +-0.01; k+5 -0.01*).
  T2 bursts (|z| >= 3, 1,448 all-expiry / 567 0DTE-only): BTC had already moved +8..+12 bp the burst's way in the prior
     10 min, +3..+5 bp in the burst minute, then nothing more (+1..+30 min flat vs random minutes; 0DTE-only bursts give
     back to ~0 by +30 min).
  READ: IBIT options traders react to BTC within minutes; no lead, on 0DTE days or otherwise. Even months unread.

    python -X utf8 explore_ibit_flow.py           (builds _ibit_cache/{flow,btc}_odd.parquet first)
"""
from __future__ import annotations

import datetime as dt
import glob
import os
import time
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import polars as pl
import requests

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
CACHE = "_ibit_cache"
NY = ZoneInfo("America/New_York")
H = {"User-Agent": "research-client/1.0", "Accept": "application/json"}
rng = np.random.default_rng(20261211)


def odd_days():
    out = []
    for f in sorted(glob.glob("lake/silver/option-contracts-1m/date=*/bars.parquet")):
        d = dt.date.fromisoformat(f.split("date=")[1][:10])
        if d >= dt.date(2024, 11, 19) and d.month % 2 == 1:
            out.append((d, f))
    return out


def build_flow():
    p = f"{CACHE}/flow_odd.parquet"
    if os.path.exists(p):
        return pl.read_parquet(p)
    rows = []
    for d, f in odd_days():
        x = (pl.scan_parquet(f).filter(pl.col("underlying_symbol") == "IBIT")
             .select("minute_et", "expiry", "volume", "ask_volume", "bid_volume", "multi_volume", "delta_close", "underlying_close")
             .collect())
        if x.height == 0:
            continue
        x = (x.with_columns((pl.col("minute_et").dt.hour().cast(pl.Int32) * 60 + pl.col("minute_et").dt.minute().cast(pl.Int32)).alias("mod"))
             .filter((pl.col("mod") >= 570) & (pl.col("mod") < 960) & (pl.col("volume") > 0))
             .with_columns(((pl.col("ask_volume") - pl.col("bid_volume")) * pl.col("delta_close").fill_null(0) * 100).alias("sd"),
                           (1 - pl.col("multi_volume") / pl.col("volume")).clip(0, 1).alias("sl")))
        zero = d in set(x["expiry"].to_list())
        g = x.group_by("mod").agg(pl.col("sd").sum().alias("all_sh"),
                                  (pl.col("sd") * pl.col("sl")).sum().alias("sl_sh"),
                                  pl.col("sd").filter(pl.col("expiry") == d).sum().alias("zero_sh"),
                                  pl.col("underlying_close").median().alias("ibit"),
                                  pl.col("volume").sum().alias("vol"))
        rows.append(g.with_columns(pl.lit(d).alias("day"), pl.lit(zero).alias("zdte")))
    df = pl.concat(rows).with_columns(pl.col("ibit").fill_null(strategy="forward").over("day"))
    df = df.with_columns([(pl.col(c) * pl.col("ibit")).alias(c.replace("_sh", "")) for c in ("all_sh", "sl_sh", "zero_sh")])
    os.makedirs(CACHE, exist_ok=True)
    df.write_parquet(p)
    return df


def build_btc(days):
    p = f"{CACHE}/btc_odd.parquet"
    have = pl.read_parquet(p) if os.path.exists(p) else None
    done = set(have["day"].unique().to_list()) if have is not None else set()
    s = requests.Session(); s.headers.update(H)
    rows = []
    for d in days:
        if d in done:
            continue
        t0 = int(dt.datetime(d.year, d.month, d.day, 9, 20, tzinfo=NY).timestamp())
        for a in (t0, t0 + 290 * 60):
            b = a + 290 * 60
            for k in range(4):
                try:
                    r = s.get("https://api.exchange.coinbase.com/products/BTC-USD/candles", timeout=20,
                              params={"granularity": 60, "start": dt.datetime.fromtimestamp(a, dt.timezone.utc).isoformat(),
                                      "end": dt.datetime.fromtimestamp(b, dt.timezone.utc).isoformat()})
                    if r.status_code == 200:
                        rows += [(d, int(c[0]), float(c[4])) for c in r.json()]
                        break
                except requests.RequestException:
                    pass
                time.sleep(1 + 2 * k)
            time.sleep(0.25)
    if rows:
        new = pl.DataFrame(rows, schema=["day", "t", "close"], orient="row")
        have = new if have is None else pl.concat([have, new])
        have = have.unique(["t"]).sort("t")
        have.write_parquet(p)
    return have


def daily(flow, btc):
    """per day: arrays over RTH minutes 09:31..15:59 -> flow (3 kinds) and BTC 1-min log return of the same minute."""
    b = btc.to_pandas()
    b["et"] = pd.to_datetime(b.t, unit="s", utc=True).dt.tz_convert(NY)
    b["mod"] = b.et.dt.hour * 60 + b.et.dt.minute                     # candle start minute
    b = b.sort_values("t")
    b["r"] = np.log(b.close).diff()
    b.loc[b.t.diff() != 60, "r"] = np.nan
    F = flow.to_pandas()
    out = {}
    for d, g in F.groupby("day"):
        bb = b[b.day == d].set_index("mod")
        if len(bb) < 300:
            continue
        mods = np.arange(570, 960)
        gg = g.set_index("mod").reindex(mods)
        rr = bb.r.reindex(mods).to_numpy()
        out[d] = dict(zdte=bool(g.zdte.iloc[0]), r=rr, cum=np.nancumsum(np.nan_to_num(rr)),
                      **{k: gg[k].fillna(0).to_numpy() for k in ("all", "zero", "sl")})
    return out


def z(x):
    s = x.std()
    return (x - x.mean()) / s if s > 0 else x * 0


def leadlag(D, kind, which):
    days = [d for d, v in D.items() if (which == "all days") or (v["zdte"] == (which == "0DTE days"))]
    if kind == "zero":
        days = [d for d in days if D[d]["zdte"]]
    ks = range(-5, 6)
    per = {k: [] for k in ks}
    for d in days:
        f, r = z(D[d][kind]), D[d]["r"]
        for k in ks:
            if k >= 0:
                a, b_ = f[:len(f) - k], r[k:]
            else:
                a, b_ = f[-k:], r[:len(r) + k]
            m = np.isfinite(a) & np.isfinite(b_)
            per[k].append((np.sum(a[m] * (b_[m] - np.nanmean(b_[m]))), np.sqrt(np.sum(a[m] ** 2) * np.sum((b_[m] - np.nanmean(b_[m])) ** 2)), m.sum()))
    row = {}
    for k in ks:
        arr = np.array(per[k])
        if not len(arr):
            continue
        est = arr[:, 0].sum() / arr[:, 1].sum()
        idx = rng.integers(0, len(arr), (1000, len(arr)))
        bs = arr[idx, 0].sum(1) / arr[idx, 1].sum(1)
        row[k] = f"{est:+.3f}{'*' if np.percentile(bs, 2.5) > 0 or np.percentile(bs, 97.5) < 0 else ' '}"
    return len(days), row


def bursts(D, kind, which):
    days = [d for d, v in D.items() if (which == "all days") or (v["zdte"] == (which == "0DTE days"))]
    if kind == "zero":
        days = [d for d in days if D[d]["zdte"]]
    lags = (-10, -5, -1, 0, 1, 5, 10, 30)
    ev, nul = [], []
    for d in days:
        f, cum = z(D[d][kind]), D[d]["cum"]
        n = len(f)
        hits = [i for i in range(10, n - 30) if abs(f[i]) >= 3]
        rnd = rng.integers(10, n - 30, max(len(hits), 1) * 5)
        for i, lst in [(i, ev) for i in hits] + [(i, nul) for i in rnd]:
            sg = np.sign(f[i]) if lst is ev else rng.choice([-1, 1])
            base = cum[i - 1] if i >= 1 else 0.0                     # BTC before the burst minute
            lst.append((d, [sg * (cum[i + l] - base) * 1e4 if l >= 0 else sg * (base - cum[i - 1 + l]) * 1e4 for l in lags]))
    if not ev:
        return 0, {}
    E = np.array([x[1] for x in ev]); N = np.array([x[1] for x in nul])
    dE = np.array([x[0] for x in ev])
    ud = np.unique(dE)
    idx = {d: np.flatnonzero(dE == d) for d in ud}
    res = {}
    for j, l in enumerate(lags):
        m = E[:, j].mean() - N[:, j].mean()
        pick = rng.integers(0, len(ud), (1000, len(ud)))
        bs = [np.concatenate([E[idx[ud[p]], j] for p in pk]).mean() - N[:, j].mean() for pk in pick[:300]]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        res[l] = f"{m:+.1f}{'*' if lo > 0 or hi < 0 else ' '}"
    return len(E), res


def main():
    pd.set_option("display.width", 220)
    flow = build_flow()
    days = sorted(flow["day"].unique().to_list())
    btc = build_btc(days)
    D = daily(flow, btc)
    nz = sum(v["zdte"] for v in D.values())
    print(f"{len(D)} odd-month IBIT days with BTC ({nz} 0DTE days), {min(D)}..{max(D)}")
    tot = pd.DataFrame({"all": [np.abs(v['all']).sum() for v in D.values()], "zero": [np.abs(v['zero']).sum() for v in D.values()]})
    print(f"median daily gross |net delta flow| per minute summed: all ${tot['all'].median() / 1e6:.0f}M, 0DTE-only "
          f"${tot['zero'][tot['zero'] > 0].median() / 1e6:.0f}M (0DTE days)")
    print("\n-- T1 LEAD/LAG: corr(flow z at t, BTC return at t+k); k<0 = BTC moved first, k>0 = flow leads (* = CI excludes 0)")
    rows = []
    for kind in ("all", "sl", "zero"):
        for which in ("all days", "0DTE days", "other days"):
            if kind == "zero" and which == "other days":
                continue
            n, r = leadlag(D, kind, which)
            rows.append(dict(flow=kind, days=f"{which} ({n})", **{f"k{k:+d}": v for k, v in r.items()}))
    print(pd.DataFrame(rows).to_string(index=False))
    print("\n-- T2 BURSTS |z|>=3: BTC move in bp signed by the burst, minus random same-day minutes (cols = minutes from the burst; "
          "negative lags = the move BEFORE the burst)")
    rows = []
    for kind in ("all", "sl", "zero"):
        for which in ("all days", "0DTE days", "other days"):
            if kind == "zero" and which == "other days":
                continue
            n, r = bursts(D, kind, which)
            rows.append(dict(flow=kind, days=which, bursts=n, **{f"{l:+d}m": v for l, v in r.items()}))
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
