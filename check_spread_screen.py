"""
check_spread_screen.py -- PRE-REGISTERED 2026-12-03 (user: "credit spreads, though technically directional, profit from
price action that the bare longs don't" ... "IC + Lasso screen, per usual" ... "add market tide, cum net options flow";
"please proceed"). Committed BEFORE any outcome of this screen is computed.

QUESTION  Do inputs known at 09:36 make ONE side's tail less likely (which credit spread to sell) or BOTH tails less
          likely (whether to sell)? A credit spread with no directional edge earns ~a coin flip (check_vertical_sides
          after the exit-quote fix: put +$2.00, call +$1.31, random side +$1.73 per $3 spread at the 65% band, none clearly
          above 0). A signal does not need to predict the mean move -- only the adverse tail.

SAMPLE    SPY, QQQ, IWM; every lake session 2024-08-20 .. 2026-11-13 (Market Tide and dealer gamma start 2024-08-20; net
          flow, Tide, dealer gamma and the minute bars end 2026-11-13). DISCOVERY = odd calendar months, HOLDOUT = even
          months, read ONCE. Pooled over tickers; resampling is by DAY (keeps the three tickers of a day together).
BAND      the live am implied-move band (implied_move.RATIOS["am"][0.65]) on the 09:35 same-day ATM straddle S and spot A
          (_implied_move_cache): hi = A + up x S, lo = A - dn x S.
TARGETS   (underlying 1-minute closes from the option lake, check_band_followups.upaths)
  SIDE    T_close  +1 if the 15:59 close > hi, -1 if < lo, 0 inside                                   (PRIMARY)
          T_touch  +1 if only hi was crossed 09:36-15:30, -1 if only lo, 0 neither / both            (secondary, reported)
  WHETHER T_beyond 1 if the close is beyond either edge, else 0                                       (PRIMARY)
INPUTS    (all known by 09:36; "scaled" = / the ticker's median |value| over its previous 20 sessions, >= 10 needed)
  DIRECTIONAL (positive = bullish)
    D1  gap: (09:30 minute close - prior 15:59 close) / S
    D2  opening drive: (A - 09:30 minute close) / S
    D3  pre-market drift: (last extended-hours close <= 09:29 - close at 08:00) / S        (lake ext-1m)
    D4  where the future sits in its overnight range at 09:29 (0 = low, 1 = high): ES for SPY, NQ for QQQ, RTY for IWM
        (Databento 1-min, explore_sessions: 18:00 .. 09:29; roll sessions missing)
    D5  London extreme side: +1 if London (02:00-04:59) set the overnight low (to 09:29) but not the high, -1 the
        reverse, 0 otherwise
    D6  prior-day return: (prior close - the close before it) / S
    D7  0DTE aggressive net premium 09:30-09:35: on the trade tape (lake trades-core, same-day expiry, not canceled) a print
        at / above the ask is +, at / below the bid -, premium = size x price x 100; calls - puts; scaled
    D8  skew: ln(put-spread credit / call-spread credit), 65% band $3 spreads at 09:36 (check_vertical_sides cache)
    D9  position in the prior session's range: (A - prior low) / (prior high - prior low) (minute closes)
    D10 Market Tide change: (net call - net put premium) at 09:36 minus at 09:30 (UW market-tide, _breach_cache/tide); scaled
    D11 prior-day Tide close: the prior session's last (net call - net put premium); scaled
    D12 cumulative net options flow 09:30-09:35: sum of (net_call_premium - net_put_premium) (historical/NETPREM{T}); scaled
    D13 prior-day cumulative net options flow (whole session); scaled
  VOLATILITY
    V1  moved-vs-priced regime: mean of |15:59 close - A| / S over the previous 10 sessions (>= 5)
    V2  straddle vs its norm: (S / A) / median of (S / A) over the previous 20 sessions
    V3  overnight futures range / price / (S / A)
    V4  |D1|          V5 |D2|
    V6  prior-session 30-day implied vol (UW /stock/{T}/volatility/realized; VIX prices are no longer served)
    V7  its change over the previous 5 sessions
    V8  sign of the prior session's net GEX (historical/GEX{T}, refreshed 12-03)
    V9  jobs (NFP) or FOMC day (macro_calendar)
    V10 dealer gamma at 09:35 (lake spot-exposures-1m gamma_per_one_percent_move_oi), scaled with its sign
    V11 CPI day (macro_calendar; PCE dates stop at 2026-07, so PCE is left out)
STATISTICS (discovery)
  S1  Spearman IC of each input vs its family's primary target, pooled; 95% CI and two-sided p by day-block bootstrap
      (2,000); Benjamini-Hochberg at q = 0.10 within each family. T_touch ICs reported alongside (secondary).
  S2  LASSO per family: LassoCV (GroupKFold by ISO week, 5 folds, 60 alphas) on the inputs' discovery RANKS (missing ->
      0.5) -> the primary target. A family "keeps" if >= 1 input has a non-zero coefficient.
  M   MACHINERY (before reading S1): each target shuffled across days within ticker 200 times; the MEAN IC of every input
      must lie within +-0.01 of 0 (the mean, not the largest draw); a failure stops the run.
HOLDOUT (even months, ONCE, after discovery is reported)
  PASS (per family) = the Lasso composite (discovery fit, applied to holdout ranks computed with the DISCOVERY rank maps)
  has holdout IC > 0 with its 95% day-block CI above 0. Discovery BH survivors get their holdout IC reported (descriptive).
  MONEY (descriptive, holdout): SIDE -- sell the put spread when the composite is above its discovery median, else the
  call spread (65% band, $3, user fills, check_vertical_sides cache); compare with a random side and with always-put on
  the same days. WHETHER -- the 65% $3 condor (check_condor_band cache) on the half of days the composite rates
  quietest vs all days.
WHAT A PASS BUYS: a forward-tested side/skip rule for the practice tracker, not a trading rule.

DEVIATION 1 (2026-12-03, BEFORE any real IC was computed -- the first discovery run stopped at M): the machinery check
  FAILED (largest |mean shuffled IC| 0.033 > 0.01). Cause: shuffling within ticker keeps BETWEEN-ticker differences
  (e.g. QQQ's higher IV30, each ticker's own tail base rate), so a POOLED IC partly measures "which ticker". Fix: every
  input and target is converted to its percentile rank WITHIN its ticker (per half) before pooling -- for S1, M and the
  Lasso target; the Lasso's input rank maps are built per ticker on discovery and applied per ticker to the holdout.
  Everything else unchanged; M re-run and must pass before S1 is read.
DEVIATION 2 (2026-12-03, still BEFORE any real IC -- the second run also stopped at M: D5 -0.097, V8 -0.071): tied values
  of a 3- or 2-valued input get slightly different within-ticker percentile ranks per ticker, and re-ranking the pool
  turns those tiny gaps into a ticker ordering inside every tie group (a numpy permutation shows the same -0.09: the
  statistic, not the shuffle). The IC is now the POOLED WITHIN-TICKER RANK CORRELATION: on the rows where both are
  present, each variable ranked within its ticker, minus that ticker's mean rank, then Pearson over the pool (no
  re-ranking). Used for M, S1 and the holdout composite. The Lasso is unchanged (per-ticker rank maps, ticker-ranked
  target).
RUN LOG
  2026-12-03 DISCOVERY (odd months, 819 ticker-days / 273 sessions; after Deviations 1-2 and an API-only fix -- the week
    folds passed to LassoCV explicitly): machinery OK (largest mean shuffled IC 0.009). SIDE: no input survives BH (all
    p >= 0.14; largest D5 London +0.061, D8 skew -0.061, D2 drive +0.052); LASSO keeps NONE. WHETHER: no BH survivor (all
    p >= 0.14; V7 IV30 5-day change +0.076); LASSO keeps NONE. Under the pre-registered rule a family whose Lasso keeps
    nothing cannot PASS, so the HOLDOUT (even months) was NOT read -- left unspent for a future question.

    python check_spread_screen.py --build        (inputs + targets -> _ic_cache/spread_screen.pkl)
    python check_spread_screen.py --discovery
    python check_spread_screen.py --holdout      (refuses to run twice: _ic_cache/spread_screen_HOLDOUT.txt)
"""
from __future__ import annotations

import datetime as dt
import glob
import json
import math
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
START, END = dt.date(2024, 8, 20), dt.date(2026, 11, 13)
TICKERS = ("SPY", "QQQ", "IWM")
FUT = {"SPY": "ES", "QQQ": "NQ", "IWM": "RTY"}
CACHE = os.path.join("_ic_cache", "spread_screen.pkl")
HOLD_FILE = os.path.join("_ic_cache", "spread_screen_HOLDOUT.txt")
DIR_IN = ["D1_gap", "D2_drive", "D3_premkt", "D4_on_pos", "D5_london", "D6_prev_ret", "D7_0dte_flow", "D8_skew",
          "D9_prev_rng_pos", "D10_tide_chg", "D11_prev_tide", "D12_netflow", "D13_prev_netflow"]
VOL_IN = ["V1_regime", "V2_strad_rel", "V3_on_range", "V4_abs_gap", "V5_abs_drive", "V6_iv30", "V7_iv30_chg5",
          "V8_prev_gex_sign", "V9_nfp_fomc", "V10_dealer_gamma", "V11_cpi"]
N_BOOT, N_SHUF, SEED = 2000, 200, 20261203


# ------------------------------------------------------------------ per-day build
def _last_le(d, m):
    ks = [k for k in d if k <= m]
    return d[max(ks)] if ks else None


def one_day(args):
    day, strads, P = args
    import polars as pl
    import check_band_followups as BF
    import implied_move as IM
    U = BF.upaths(P["opt"], day)
    # 0DTE aggressive premium 09:30-09:35 from the tape
    flow7 = {}
    if P.get("tc"):
        t0 = dt.datetime.combine(day, dt.time(9, 30), NY).astimezone(dt.timezone.utc)
        t1 = dt.datetime.combine(day, dt.time(9, 36), NY).astimezone(dt.timezone.utc)
        x = (pl.scan_parquet(P["tc"])
             .filter(pl.col("underlying_symbol").is_in(list(TICKERS)) & (pl.col("expiry") == day)
                     & (pl.col("executed_at") >= t0) & (pl.col("executed_at") < t1))
             .select("underlying_symbol", "option_type", "size", "price", "nbbo_bid", "nbbo_ask", "canceled").collect())
        x = x.filter(~pl.col("canceled").fill_null("").str.to_lowercase().is_in(["true", "t", "1", "yes"]))
        x = x.with_columns(side=pl.when(pl.col("price") >= pl.col("nbbo_ask")).then(1)
                           .when(pl.col("price") <= pl.col("nbbo_bid")).then(-1).otherwise(0))
        x = x.with_columns(v=(pl.col("side") * pl.col("size") * pl.col("price") * 100.0)
                           * pl.when(pl.col("option_type").str.to_lowercase().str.starts_with("c")).then(1.0).otherwise(-1.0))
        for (tk,), g in x.group_by(["underlying_symbol"]):
            flow7[tk] = float(g["v"].sum())
    # Market Tide (market-wide)
    tide = None
    if P.get("tide"):
        rows = json.load(open(P["tide"]))
        tide = {}
        for r in rows:
            try:
                t = dt.datetime.fromisoformat(r["timestamp"]).astimezone(NY)
                tide[t.hour * 60 + t.minute] = float(r["net_call_premium"]) - float(r["net_put_premium"])
            except (KeyError, TypeError, ValueError):
                continue
    out = []
    for tk, (A, S) in strads.items():
        up = U.get(tk)
        if not up or not S or S <= 0:
            continue
        mods = sorted(up)
        if mods[-1] < 15 * 60 + 50 or mods[0] > 9 * 60 + 35:
            continue
        u_, d_ = IM.RATIOS[tk]["am"][0.65]
        hi, lo = A + u_ * S, A - d_ * S
        close = up[mods[-1]]
        rth = [up[m] for m in mods if 570 <= m <= 959]
        o930 = _last_le(up, 570) if 570 in up else up[min(m for m in mods if m >= 570)]
        seg = [up[m] for m in mods if 576 <= m <= 930]
        tu, td = any(v > hi for v in seg), any(v < lo for v in seg)
        rec = dict(tk=tk, day=day, A=A, S=S, o930=o930, close=close, rth_hi=max(rth), rth_lo=min(rth),
                   T_close=1 if close > hi else (-1 if close < lo else 0),
                   T_touch=1 if (tu and not td) else (-1 if (td and not tu) else 0),
                   T_beyond=int(close > hi or close < lo), ratio=abs(close - A) / S,
                   d7_raw=flow7.get(tk, 0.0) if P.get("tc") else np.nan)
        # pre-market drift
        ep = os.path.join(P["ext"], f"{tk}.parquet") if P.get("ext") else None
        if ep and os.path.exists(ep):
            e = pl.read_parquet(ep).with_columns(m=pl.col("minute").dt.hour().cast(pl.Int32) * 60 + pl.col("minute").dt.minute().cast(pl.Int32))
            a8 = e.filter(pl.col("m") <= 480)["close"]
            a9 = e.filter(pl.col("m") <= 569)["close"]
            rec["D3_premkt"] = (float(a9[-1]) - float(a8[-1])) / S if len(a8) and len(a9) else np.nan
        # dealer gamma at 09:35
        sp = os.path.join(P["sx"], f"{tk}.parquet") if P.get("sx") else None
        if sp and os.path.exists(sp):
            s = pl.read_parquet(sp).with_columns(m=pl.col("minute_et").dt.hour().cast(pl.Int32) * 60 + pl.col("minute_et").dt.minute().cast(pl.Int32))
            g = s.filter(pl.col("m") <= 575).sort("m")["gamma_per_one_percent_move_oi"]
            rec["v10_raw"] = float(g[-1]) if len(g) else np.nan
        if tide:
            a, b = _last_le(tide, 570), _last_le(tide, 576)
            rec["d10_raw"] = (b - a) if (a is not None and b is not None) else np.nan
            rec["tide_close"] = tide[max(tide)]
        out.append(rec)
    return out


def futures_inputs():
    """{(prod, session date): (pos at 09:29 in the ON range, London side, ON range / price)}."""
    import explore_sessions as X
    out = {}
    for prod in ("ES", "NQ", "RTY"):
        for s, (O, H, L, C, V) in X.sessions(prod).items():
            h, l, c = H[:930], L[:930], C[:930]
            if not np.isfinite(h).any():
                continue
            onh, onl = np.nanmax(h), np.nanmin(l)
            fin = np.flatnonzero(np.isfinite(c))
            if not len(fin) or onh <= onl:
                continue
            c929 = c[fin[-1]]
            lh, ll = np.nanmax(H[X.LON[0]:X.LON[1]]), np.nanmin(L[X.LON[0]:X.LON[1]])
            side = 1 if (ll <= onl and lh < onh) else (-1 if (lh >= onh and ll > onl) else 0)
            out[(prod, s)] = ((c929 - onl) / (onh - onl), side, (onh - onl) / c929)
    return out


def netflow():
    """{(tk, day): (09:30-09:35 sum, whole-session sum)} of (net call - net put premium)."""
    import polars as pl
    out = {}
    for tk in TICKERS:
        x = pl.read_parquet(f"historical/NETPREM{tk}.parquet", columns=["date", "minute_et", "net_call_premium", "net_put_premium"])
        x = x.with_columns(m=pl.col("minute_et").dt.hour().cast(pl.Int32) * 60 + pl.col("minute_et").dt.minute().cast(pl.Int32),
                           v=pl.col("net_call_premium").cast(pl.Float64) - pl.col("net_put_premium").cast(pl.Float64))
        g = x.group_by("date").agg(o=pl.col("v").filter((pl.col("m") >= 570) & (pl.col("m") <= 575)).sum(),
                                   t=pl.col("v").filter((pl.col("m") >= 570) & (pl.col("m") <= 959)).sum())
        for d, o, t in g.iter_rows():
            out[(tk, dt.date.fromisoformat(str(d)[:10]))] = (float(o), float(t))
    return out


def build():
    import polars as pl
    st = pl.concat([pl.read_parquet(f) for f in glob.glob("_implied_move_cache/*.parquet")
                    if pl.read_parquet_schema(f).get("win") is not None], how="diagonal")
    st = st.filter((pl.col("win") == "am") & (pl.col("expiry") == pl.col("date")) & pl.col("root").is_in(list(TICKERS)))
    by = {}
    for r in st.iter_rows(named=True):
        if START <= r["date"] <= END and r["strad"]:
            by.setdefault(r["date"], {})[r["root"]] = (float(r["spot"]), float(r["strad"]))

    def part(base, d, name=None):
        p = f"lake/silver/{base}/date={d}" + (f"/{name}" if name else "")
        return p if os.path.exists(p) else None
    jobs = []
    for d, s in sorted(by.items()):
        P = dict(opt=part("option-contracts-1m", d, "bars.parquet"), tc=part("trades-core", d, "trades.parquet"),
                 ext=part("ext-1m", d), sx=part("spot-exposures-1m", d),
                 tide=f"_breach_cache/tide/{d}.json" if os.path.exists(f"_breach_cache/tide/{d}.json") else None)
        if P["opt"]:
            jobs.append((d, s, P))
    print(f"building: {len(jobs)} sessions {jobs[0][0]}..{jobs[-1][0]}", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for i, r in enumerate(ex.map(one_day, jobs, chunksize=3), 1):
            rows += r
            if i % 100 == 0:
                print(f"  {i}/{len(jobs)}", flush=True)
    df = pd.DataFrame(rows).sort_values(["tk", "day"]).reset_index(drop=True)
    print("futures / net flow / skew / GEX / IV30 ...", flush=True)
    fu, nf = futures_inputs(), netflow()
    vs = pd.read_pickle("_ic_cache/vertical_sides.pkl")
    vs = vs[(vs.band == "65") & (vs.W == 3.0)].pivot_table(index=["tk", "day"], columns="side", values="credit")
    iv = json.load(open("_spread_screen_iv30.json"))
    gex = {tk: pl.read_parquet(f"historical/GEX{tk}.parquet").select("date", "net_gex").drop_nulls().sort("date") for tk in TICKERS}
    import macro_calendar as MC
    feats = []
    for tk, g in df.groupby("tk", sort=False):
        g = g.sort_values("day").copy()
        prev_close, prev2 = g.close.shift(1), g.close.shift(2)
        g["D1_gap"] = (g.o930 - prev_close) / g.S
        g["D2_drive"] = (g.A - g.o930) / g.S
        g["D6_prev_ret"] = (prev_close - prev2) / g.S
        g["D9_prev_rng_pos"] = (g.A - g.rth_lo.shift(1)) / (g.rth_hi.shift(1) - g.rth_lo.shift(1))
        fi = [fu.get((FUT[tk], d)) for d in g.day]
        g["D4_on_pos"] = [f[0] if f else np.nan for f in fi]
        g["D5_london"] = [f[1] if f else np.nan for f in fi]
        g["V3_on_range"] = [f[2] / (s / a) if f else np.nan for f, s, a in zip(fi, g.S, g.A)]
        n = [nf.get((tk, d)) for d in g.day]
        g["d12_raw"] = [x[0] if x else np.nan for x in n]
        g["d13_raw"] = pd.Series([x[1] if x else np.nan for x in n], index=g.index).shift(1)
        g["d11_raw"] = g["tide_close"].shift(1) if "tide_close" in g else np.nan

        def scaled(col):
            med = g[col].abs().shift(1).rolling(20, min_periods=10).median()
            return g[col] / med
        for raw, name in (("d7_raw", "D7_0dte_flow"), ("d10_raw", "D10_tide_chg"), ("d11_raw", "D11_prev_tide"),
                          ("d12_raw", "D12_netflow"), ("d13_raw", "D13_prev_netflow"), ("v10_raw", "V10_dealer_gamma")):
            g[name] = scaled(raw) if raw in g else np.nan
        g["D8_skew"] = [math.log(vs.loc[(tk, d), "P"] / vs.loc[(tk, d), "C"]) if (tk, d) in vs.index
                        and np.isfinite(vs.loc[(tk, d)]).all() and (vs.loc[(tk, d)] > 0).all() else np.nan for d in g.day]
        g["V1_regime"] = g.ratio.shift(1).rolling(10, min_periods=5).mean()
        sa = g.S / g.A
        g["V2_strad_rel"] = sa / sa.shift(1).rolling(20, min_periods=10).median()
        g["V4_abs_gap"], g["V5_abs_drive"] = g.D1_gap.abs(), g.D2_drive.abs()
        ivs = sorted((dt.date.fromisoformat(k), v) for k, v in iv[tk].items())
        ivd = [x[0] for x in ivs]

        def iv_prev(d, back=0):
            i = np.searchsorted(ivd, d) - 1 - back
            return ivs[i][1] if i >= 0 else np.nan
        g["V6_iv30"] = [iv_prev(d) for d in g.day]
        g["V7_iv30_chg5"] = [iv_prev(d) - iv_prev(d, 5) for d in g.day]
        gd = gex[tk]["date"].to_list(); gv = gex[tk]["net_gex"].to_list()
        gd = [dt.date.fromisoformat(str(x)[:10]) for x in gd]

        def gex_prev(d):
            i = np.searchsorted(gd, d) - 1
            return float(np.sign(gv[i])) if i >= 0 else np.nan
        g["V8_prev_gex_sign"] = [gex_prev(d) for d in g.day]
        g["V9_nfp_fomc"] = [float(MC.is_nfp_day(d) or MC.is_fomc_day(d)) for d in g.day]
        g["V11_cpi"] = [float(d.isoformat() in MC.CPI) for d in g.day]
        feats.append(g)
    df = pd.concat(feats).reset_index(drop=True)
    df["half"] = np.where(pd.to_datetime(df.day).dt.month % 2 == 1, "disc", "hold")
    df.to_pickle(CACHE)
    print(f"built {len(df)} ticker-days; inputs present: " + ", ".join(f"{c} {df[c].notna().mean() * 100:.0f}%" for c in DIR_IN + VOL_IN))
    return df


# ------------------------------------------------------------------ statistics
def wic(df, x, y):
    """DEVIATION 2: pooled within-ticker rank correlation -- rank each variable within its ticker (rows with both present),
    centre by the ticker's mean rank, Pearson over the pool."""
    k = df[x].notna() & df[y].notna() if isinstance(x, str) else None
    d = df.loc[k, ["tk", x, y]] if k is not None else df
    if len(d) < 30:
        return np.nan
    rx = d.groupby("tk")[x].rank(pct=True); ry = d.groupby("tk")[y].rank(pct=True)
    rx = rx - rx.groupby(d["tk"]).transform("mean"); ry = ry - ry.groupby(d["tk"]).transform("mean")
    den = math.sqrt(float((rx ** 2).sum()) * float((ry ** 2).sum()))
    return float((rx * ry).sum()) / den if den > 0 else np.nan


def spearman(a, b):
    a, b = pd.Series(a), pd.Series(b)
    k = a.notna() & b.notna()
    if k.sum() < 30:
        return np.nan
    return float(np.corrcoef(a[k].rank(), b[k].rank())[0, 1])


def boot_ic(df, x, y, rng, n=N_BOOT):
    days = df.day.to_numpy()
    ud, inv = np.unique(days, return_inverse=True)
    idx = [np.flatnonzero(inv == j) for j in range(len(ud))]
    ic = wic(df, x, y)
    bs = []
    for _ in range(n):
        pick = np.concatenate([idx[j] for j in rng.integers(0, len(ud), len(ud))])
        s = df.iloc[pick]
        bs.append(wic(s, x, y))
    bs = np.array([b for b in bs if np.isfinite(b)])
    p = 2 * min((bs <= 0).mean(), (bs >= 0).mean()) if len(bs) else np.nan
    return ic, float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975)), p


def bh(ps, q=0.10):
    ps = np.asarray(ps, float)
    o = np.argsort(ps)
    m = len(ps)
    ok = np.zeros(m, bool)
    for r, i in enumerate(o, 1):
        if ps[i] <= q * r / m:
            ok[o[:r]] = True
    return ok


def within(d, cols):
    """DEVIATION 1: percentile ranks WITHIN each ticker (NaN kept), so pooling cannot mix in between-ticker levels."""
    r = d.copy()
    for c in cols:
        r[c] = d.groupby("tk")[c].rank(pct=True)
    return r


def rank_maps(d, cols):
    return {(tk, c): np.sort(g[c].dropna().to_numpy()) for tk, g in d.groupby("tk") for c in cols}


def to_ranks(d, cols, maps):
    X = np.full((len(d), len(cols)), 0.5)
    tks = d["tk"].to_numpy()
    for j, c in enumerate(cols):
        v = d[c].to_numpy(float)
        for tk in np.unique(tks):
            ref = maps.get((tk, c), np.array([]))
            k = (tks == tk) & np.isfinite(v)
            if len(ref):
                X[k, j] = np.searchsorted(ref, v[k], side="right") / len(ref)
    return X


def lasso(d, cols, y):
    from sklearn.linear_model import LassoCV
    from sklearn.model_selection import GroupKFold
    maps = rank_maps(d, cols)
    X = to_ranks(d, cols, maps)
    wk = pd.to_datetime(d.day).dt.isocalendar()
    groups = (wk.year * 100 + wk.week).to_numpy()
    yr = d.groupby("tk")[y].rank(pct=True).to_numpy(float)                 # DEVIATION 1: target ranked within ticker
    # the week groups are passed as explicit folds (scikit-learn 1.9 refuses fit(groups=...) without metadata routing)
    folds = list(GroupKFold(n_splits=5).split(X, yr, groups))
    m = LassoCV(cv=folds, random_state=0, alphas=60, max_iter=20000).fit(X, yr)
    return m, maps


def discovery(df):
    rng = np.random.default_rng(SEED)
    d = df[df.half == "disc"].copy()
    print(f"DISCOVERY: {len(d)} ticker-days, {d.day.nunique()} sessions (odd months {d.day.min()}..{d.day.max()})")
    print(f"targets: T_close up {(d.T_close == 1).mean() * 100:.0f}% / down {(d.T_close == -1).mean() * 100:.0f}%; "
          f"T_beyond {d.T_beyond.mean() * 100:.0f}%")
    raw = d
    # M -- machinery
    worst, mus = 0.0, {}
    for fam, cols, y in (("SIDE", DIR_IN, "T_close"), ("WHETHER", VOL_IN, "T_beyond")):
        for c in cols:
            ics = []
            for _ in range(N_SHUF):
                sh = d[y].to_numpy().copy()
                for tk in d.tk.unique():
                    kk = np.flatnonzero(d.tk.to_numpy() == tk)
                    sh[kk] = rng.permutation(sh[kk])
                ics.append(wic(d.assign(_sh=sh), c, "_sh"))
            mu = np.nanmean(ics)
            mus[c] = mu
            worst = max(worst, abs(mu))
    top = sorted(mus.items(), key=lambda kv: -abs(kv[1]))[:3]
    print(f"M machinery: largest |mean shuffled IC| over all inputs = {worst:.4f} (must be < 0.01) -> {'OK' if worst < 0.01 else 'FAIL'}"
          f"  [largest: {', '.join(f'{c} {v:+.4f}' for c, v in top)}]")
    if worst >= 0.01:
        sys.exit("machinery failed -- stop")
    for fam, cols, y, y2 in (("SIDE", DIR_IN, "T_close", "T_touch"), ("WHETHER", VOL_IN, "T_beyond", None)):
        print(f"\n== {fam} family vs {y}" + (f" (and {y2})" if y2 else ""))
        res = [(c,) + boot_ic(d, c, y, rng) for c in cols]
        ok = bh([r[4] for r in res])
        for (c, ic, lo, hi, p), keep in zip(res, ok):
            ic2 = wic(d, c, y2) if y2 else np.nan
            print(f"  {c:18} n {d[c].notna().sum():4d} IC {ic:+.3f} [{lo:+.3f},{hi:+.3f}] p {p:.3f} {'BH-SURVIVES' if keep else ''}"
                  + (f" | {y2} IC {ic2:+.3f}" if y2 else ""))
        m, _maps = lasso(raw, cols, y)
        kept = [(c, w) for c, w in zip(cols, m.coef_) if abs(w) > 1e-9]
        print(f"  LASSO alpha {m.alpha_:.5f}: kept {len(kept)} -> " + (", ".join(f"{c} {w:+.3f}" for c, w in kept) if kept else "none"))


def holdout(df):
    if os.path.exists(HOLD_FILE):
        sys.exit(f"holdout already read -- see {HOLD_FILE}")
    rng = np.random.default_rng(SEED + 1)
    d, h = df[df.half == "disc"].copy(), df[df.half == "hold"].copy()
    lines = [f"HOLDOUT read {dt.datetime.now(NY):%Y-%m-%d %H:%M} ET: {len(h)} ticker-days, {h.day.nunique()} sessions"]
    vs = pd.read_pickle("_ic_cache/vertical_sides.pkl")
    vs = vs[(vs.band == "65") & (vs.W == 3.0)].pivot_table(index=["tk", "day"], columns="side", values="pnl")
    cb = pd.read_pickle("_ic_cache/condor_band.pkl")
    cb = cb[(cb.fill == "user") & (cb.tau == 0.65) & (cb.W == 3.0)].set_index(["tk", "day"])["pnl"]
    for fam, cols, y in (("SIDE", DIR_IN, "T_close"), ("WHETHER", VOL_IN, "T_beyond")):
        m, maps = lasso(d, cols, y)
        kept = [c for c, w in zip(cols, m.coef_) if abs(w) > 1e-9]
        h["comp"] = m.predict(to_ranks(h, cols, maps))
        med = float(np.median(m.predict(to_ranks(d, cols, maps))))
        ic, lo, hi, p = boot_ic(h, "comp", y, rng)                       # DEVIATION 2: wic inside
        verdict = "PASS" if (kept and lo > 0) else "FAIL"
        lines.append(f"{fam}: Lasso kept {kept or 'none'}; holdout composite IC {ic:+.3f} [{lo:+.3f},{hi:+.3f}] -> {verdict}")
        if fam == "SIDE":
            pv = [(r.comp, vs.loc[(r.tk, r.day)]) for r in h.itertuples() if (r.tk, r.day) in vs.index]
            fav = [x["P"] if c > med else x["C"] for c, x in pv if np.isfinite(x).all()]
            allp = [x["P"] for c, x in pv if np.isfinite(x).all()]
            rnd = [(x["P"] + x["C"]) / 2 for c, x in pv if np.isfinite(x).all()]
            lines.append(f"  MONEY: favored-side $3 spread {np.mean(fav):+.2f} (n {len(fav)}) | random side {np.mean(rnd):+.2f} | always put {np.mean(allp):+.2f}")
        else:
            q = [(r.comp, cb.get((r.tk, r.day))) for r in h.itertuples()]
            q = [(c, v) for c, v in q if v is not None and np.isfinite(v)]
            quiet = [v for c, v in q if c <= med]
            lines.append(f"  MONEY: condor on the quieter half {np.mean(quiet):+.2f} (n {len(quiet)}) vs all days {np.mean([v for _, v in q]):+.2f}")
    txt = "\n".join(lines)
    print(txt)
    open(HOLD_FILE, "w").write(txt + "\n")


if __name__ == "__main__":
    if "--build" in sys.argv or not os.path.exists(CACHE):
        df = build()
    else:
        df = pd.read_pickle(CACHE)
    if "--discovery" in sys.argv:
        discovery(df)
    elif "--holdout" in sys.argv:
        holdout(df)
