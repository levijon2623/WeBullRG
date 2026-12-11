"""
explore_btc_updown_vol.py -- VOLATILITY over a BTC Up/Down window's life (user, 2026-12-11: "I imagine it behaves like gamma:
as the contract's time runs out, volatility shrinks toward spot and the implied probability shrinks with it"). ODD months,
the windows collect_btc_updown.py sampled. LOCAL ONLY (Polymarket).

A  PRICE VOLATILITY by elapsed time: RMS of 10-second changes in the Up price (cents), per tenth of the window, split by how
   close the market is to 50/50 at the start of the 10 s (|p - .5| < .1 near / .1-.3 mid / > .3 far). A digital option's
   gamma predicts: near-50/50 prices get JUMPIER toward the end, lopsided ones go quiet.
B  CONVERGENCE: per tenth, median |p - .5| and the share of windows already priced < 10c or > 90c.
C  MARKET vs A BTC MODEL (Coinbase BTC-USD 1-min candles, fetch_btc_1m.py): at each interior minute mark T,
     S0 = open of the window's first minute (~ the start; the contract uses a 60-s Chainlink TWAP), S_T = close of the minute
     ending at T, sigma = std of the prior 60 1-min log returns / sqrt(60 s), tau = seconds left;
     model p = Phi( ln(S_T / S0) / (sigma sqrt(tau)) ).
   C1 IMPLIED VOL: sigma_implied = ln(S_T/S0) / (Phi^-1(p_market) sqrt(tau)), kept when |Phi^-1(p)| >= 0.25 and |ln(S_T/S0)|
      >= 1 bp; median sigma_implied / sigma_realised by minute mark (1 = the market prices BTC's own recent vol).
      Second yardstick (user asked: highs / lows): Parkinson range vol of the prior hour, sqrt(mean(ln(H/L)^2) / 4 ln 2)
      per minute -- catches movement inside each minute that close-to-close misses.
   C2 EXCESS MOVES: per minute, mean square of the market's change vs the model's change (ratio > 1 = the market moves more
      than BTC's move justifies).
   C3 WHO FORECASTS BETTER: Brier score of market vs model vs the outcome, by minute mark.

RESULT (2026-12-11, odd months, 747 5m / 1,057 15m windows; _btc_updown_vol_odd.txt):
  A near-50/50 prices get JUMPIER toward the end (RMS 10-s change 5m 8.0c -> 21.4c, 15m 4.6c -> 17.2c), lopsided ones go quiet
    (~5c / ~3c) -- digital-option gamma, like 0DTE ATM options into the close. The first 30 s of a 5m window (7.8c) is no
    jumpier than minutes 1-3.
  B prices polarise: median |p - 50| 6c -> 49c; share already < 10c or > 90c 0% -> 76% (5m) / 78% (15m) by the last tenth.
  C implied BTC vol ~ BTC's own recent vol all window: implied / close-to-close 0.87-0.96, implied / high-low range 1.0-1.1,
    flat across the life (15m last minute 1.11 / 1.30, where the 60-s TWAP end reference matters); market moves / model moves
    0.89-1.18 (a touch more late); the MARKET beats the BTC model's Brier score at every minute mark (it sees sub-minute
    BTC, the Chainlink feed and order flow). No sign of an irrational first minute.

    python -X utf8 explore_btc_updown_vol.py
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import polars as pl
from scipy.special import ndtr, ndtri

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
C = "_btc_updown_cache"


def load(kind):
    M = {}
    for l in open(f"{C}/{kind}_odd_markets.jsonl"):
        m = json.loads(l)
        if m.get("status") == "ok":
            M[m["slug"]] = m
    T = (pl.read_parquet(f"{C}/{kind}_odd_trades.parquet").filter(pl.col("slug").is_in(list(M)))
         .with_columns(pl.when(pl.col("outcome_index") == 0).then(pl.col("price")).otherwise(1 - pl.col("price")).alias("up"))
         .sort(["slug", "ts"]))
    P = {}
    for (slug,), g in T.group_by(["slug"]):
        m = M[slug]
        L = m["end"] - m["start"]
        s = g["ts"].to_numpy() - m["start"]
        u = g["up"].to_numpy()
        k = (s >= 0) & (s <= L)
        if k.sum() < 20:
            continue
        s, u = s[k], u[k]
        grid = np.full(L + 1, np.nan)
        last = np.r_[s[1:] != s[:-1], True]
        grid[s[last]] = u[last]
        grid = pd.Series(grid).ffill().to_numpy()
        P[slug] = grid                                   # Up price per second (NaN before the first trade)
    return M, P


def part_ab(M, P, kind, L):
    rows = []
    for slug, g in P.items():
        for t in range(0, L - 10, 10):
            a, b = g[t], g[t + 10]
            if a == a and b == b:
                rows.append((t / L, abs(a - 0.5), (b - a) * 100))
    D = pd.DataFrame(rows, columns=["f", "dist", "dp"])
    D["tenth"] = np.minimum((D.f * 10).astype(int), 9)
    D["lvl"] = pd.cut(D.dist, [-0.001, 0.1, 0.3, 0.5001], labels=["near 50/50", "mid", "far (<20/>80)"])
    print(f"\n-- A {kind}: RMS of 10-s price changes (cents), by tenth of the window and how close to 50/50")
    tab = D.groupby(["tenth", "lvl"], observed=True).dp.apply(lambda x: np.sqrt(np.mean(x ** 2))).unstack()
    tab["all"] = D.groupby("tenth").dp.apply(lambda x: np.sqrt(np.mean(x ** 2)))
    tab.index = [f"{int(i * L / 10)}-{int((i + 1) * L / 10)}s" for i in tab.index]
    print(tab.round(2).to_string())
    print(f"\n-- B {kind}: convergence by tenth (median |p - 50| in cents; share priced <10c or >90c)")
    Q = D.groupby("tenth").dist.agg(median=lambda x: x.median() * 100, decided=lambda x: (x > 0.4).mean() * 100)
    Q.index = tab.index
    print(Q.round(1).T.to_string())


def part_c(M, P, kind, L, btc):
    close = btc.set_index("t")["close"]
    hl = np.log(btc.set_index("t")["high"] / btc.set_index("t")["low"])
    opn = btc.set_index("t")["open"]
    rows = []
    for slug, g in P.items():
        m = M[slug]
        st = m["start"]
        if st not in opn.index:
            continue
        S0 = opn.loc[st]
        hist = close.loc[st - 3600: st - 60]
        if len(hist) < 45:
            continue
        lr = np.diff(np.log(hist.to_numpy()))
        sig = lr.std() / np.sqrt(60)                     # per sqrt(second)
        if not sig > 0:
            continue
        h = hl.loc[st - 3600: st - 60]
        sig_pk = np.sqrt((h ** 2).mean() / (4 * np.log(2))) / np.sqrt(60) if len(h) >= 45 else np.nan
        up = m["winner"] == "Up"
        prev_mkt = prev_mod = None
        for j in range(1, L // 60):
            T = j * 60
            key = st + T - 60                            # candle starting T-60 ends at T
            if key not in close.index or not g[T] == g[T]:
                prev_mkt = prev_mod = None
                continue
            x = np.log(close.loc[key] / S0)
            tau = L - T
            pm = float(ndtr(x / (sig * np.sqrt(tau))))
            pk = float(np.clip(g[T], 0.001, 0.999))
            z = ndtri(pk)
            simp = x / (z * np.sqrt(tau)) if abs(z) >= 0.25 and abs(x) >= 1e-4 and np.sign(x) == np.sign(z) else np.nan
            rows.append(dict(j=j, mkt=pk, model=pm, won=float(up), ratio=simp / sig if simp == simp else np.nan,
                             ratio_pk=simp / sig_pk if simp == simp and sig_pk > 0 else np.nan, pk_over_cc=sig_pk / sig,
                             d_mkt=(pk - prev_mkt) if prev_mkt is not None else np.nan,
                             d_mod=(pm - prev_mod) if prev_mod is not None else np.nan))
            prev_mkt, prev_mod = pk, pm
    D = pd.DataFrame(rows)
    if D.empty:
        print(f"\n-- C {kind}: no BTC candles matched"); return
    out = []
    for j, g in D.groupby("j"):
        r = g.ratio.dropna()
        dd = g.dropna(subset=["d_mkt", "d_mod"])
        out.append({"minute": f"{j}:00", "n": len(g),
                    "implied/realised vol (median)": round(r.median(), 2) if len(r) >= 20 else None,
                    "n_iv": len(r),
                    "implied/range vol": round(g.ratio_pk.dropna().median(), 2) if len(r) >= 20 else None,
                    "excess moves (mkt/model var)": round((dd.d_mkt ** 2).mean() / (dd.d_mod ** 2).mean(), 2) if len(dd) >= 20 else None,
                    "Brier market": round(((g.mkt - g.won) ** 2).mean(), 4),
                    "Brier model": round(((g["model"] - g.won) ** 2).mean(), 4),
                    "mean |mkt - model| c": round((g.mkt - g["model"]).abs().mean() * 100, 1)})
    print(f"\n-- C {kind}: market vs the BTC model, by minute mark ({D.j.max() + 1} minutes)")
    print(pd.DataFrame(out).to_string(index=False))
    print(f"   range (high-low) vol / close-to-close vol, prior hour: median {D.drop_duplicates('pk_over_cc').pk_over_cc.median():.2f}")


def main():
    pd.set_option("display.width", 220)
    bp = f"{C}/coinbase_btc_1m_odd.parquet"
    btc = pl.read_parquet(bp).to_pandas() if os.path.exists(bp) else None
    for kind, L in (("5m", 300), ("15m", 900)):
        M, P = load(kind)
        print(f"\n{'=' * 100}\n{kind}: {len(P)} windows")
        part_ab(M, P, kind, L)
        if btc is not None:
            part_c(M, P, kind, L, btc)


if __name__ == "__main__":
    main()
