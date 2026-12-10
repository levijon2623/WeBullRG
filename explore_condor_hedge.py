"""
explore_condor_hedge.py -- DELTA-HEDGING the 0DTE band iron condor (user, 2026-12-10). DISCOVERY: ODD months only.

USER'S IDEA: as one wing is challenged the condor goes delta-imbalanced; hedge it in real time with the underlying
(or the SP500 perp) by the share-equivalent imbalance. Worry: whipsaw (buy high / sell low when price comes back) + fees.
THEORY: hedging a short-gamma position does not create edge -- it swaps the END-POINT bet (where price closes vs the
strikes) for a PATH bet (realized vs implied variance), costs = trading fees + discrete-hedge whipsaw. Expected: mean about
unchanged before costs, the day-to-day spread smaller. User's guess: H3 (hedge only while challenged) will be the worst.

CONDOR   exactly the corrected band condor (check_band_followups / check_condor_band): 65% am band, short = first listed
         strike at / beyond the band edge, $3 wings, same-day expiry, entry 09:36 quotes, exit 15:55 (xquote: intrinsic +
         $0.01 when a leg has no quote), the user's real fills (mid -$0.0008 sell / +$0.0006 buy, $0.36 fees per condor).
         SPY, QQQ, IWM; one condor (100 shares) each.
DELTA    each minute 09:36..15:55, every leg: implied vol from its own mid (last quote within 3 min) at that minute's spot
         (Black-Scholes, r = q = 0, time to 16:00), the last solved vol carried forward when the leg is quiet; condor delta
         = 100 x (-dC(kc) - dP(kp) + dC(kc+W) + dP(kp-W)). Hedge target T = -condor delta (shares).
HEDGE    shares h held from minute m's close to m+1's, on the TRUE 1-min closes (lake ext-1m). NOT the option bars'
         median underlying_close: that is a within-minute AVERAGE and its 1-min changes show +0.15 lag-1 autocorrelation
         (Working effect; true closes -0.01) -- the first run used it and every-minute hedging "earned" +8/condor from it;
         unwound at 15:55. Policies (all fire on the minute close):
           H0        none (control)
           H1        rehedge to T every minute
           H2_N      rehedge to T when |h - T| > N shares (N = 10, 25, 50)
           H3_band   USER: hedged to T every minute while spot is beyond a 65% band edge (= at the short strikes), flat
                     (h = 0) when back inside
           H3_delta  USER, delta trigger: switch on when |T| > 20, off when |T| < 10; while on, h = T every minute
           H4_15/30  rehedge to T every 15 / 30 minutes
COSTS    free    none (the pure hedging effect)
         shares  half of a 1-cent spread per share traded, no commission
         micro   whole micro-future lots (SPY 50 / QQQ 82 / IWM 50 share-equivalents: MES, MNQ, M2K); target rounded to
                 lots; $1.50 per lot per side (commission + exchange + half a tick, an assumption)
         perp    4.5 bp of notional per side (Hyperliquid base taker; an assumption) + funding 0.125 bp/hour on the
                 notional held (the 0.01%/8h baseline), always charged
SCORE    $ per condor: mean, sd, 5th percentile, worst, share of condors losing > $150 / book-days (SPY+QQQ) < -$300;
         paired difference vs H0 with a day-block bootstrap; shares traded / hedge trades.

RESULT (2026-12-10, DISCOVERY, odd months 2023-11..2026-11: 1,074 condors, 383 days; printout _condor_hedge.txt)
  H0 unhedged +7.63/condor, sd 76, worst -446, SPY+QQQ book-days < -$300 7.1%.
  Hedging with SHARES gives up mean and removes most of the swing (vs H0, day-block CI):
    H1 every min   +1.14 (-6.49 [-12.3,-0.5])  sd 22  worst -255  book<-300 0.0%  ~520 sh traded
    H2_10          +4.54 (-3.09 [-8.7,+2.7])   sd 30  worst -356  0.3%   mean/sd 0.15 (H0 0.10) -- best risk-adjusted
    H4_15          +4.02 (-3.61 [-9.6,+2.1])   sd 31  worst -162  0.3%   0.13
    H2_50          +6.38 (-1.25)               sd 66                      0.10
    H3_band (user) +2.98 (-4.65 [-9.4,+0.4])   sd 49  worst -284  0.5%   0.06;  H3_delta +2.70, sd 40, 0.07
  Frictionless: H1 -3.90 [-9.9,+2.4] -> before costs the mean is ~unchanged, as theory says; costs decide.
  BY DAY TYPE (shares): closed beyond a short (24%) H0 -101 -> H1 -10, H3_band -48; touched and came BACK (40%) H0 +41 ->
  H3_band -2.5, H3_delta -1.7, H1 +1.0 (the whipsaw the user expected); untouched (36%) H0 +43 -> H1 +9 (hedging noise).
  H3 is not the worst on mean (H1 is, by trading cost) but is the worst risk-adjusted: it hedges exactly where price
  chops at the short strikes and pays it all back on the come-back days.
  MICRO futures: 1-lot condor delta (median max 35 sh) is below one lot (50 / 82 / 50) -> lumpy, -13..-15 vs H0 for
  H1/H2_10/H3; only H2_50 / H4 ~-2..-4. Needs several condors per micro lot.
  PERP at 4.5 bp/side: every policy loses (-8 H2_50 .. -114 H1 per condor) -- ~$300k notional traded per condor at H1.
  ARTIFACT caught: the option-bar spot (median underlying_close) made H1 look +8 BETTER than H0 (fake 1-min momentum).
  READ: hedging is a RISK tool here, not an edge: a light band / 15-min share hedge keeps ~55-60% of the (unproven)
  condor mean with ~40% of the swing and almost no -$300 book days. Even months unread.

    python -X utf8 explore_condor_hedge.py            (builds _ic_cache/condor_hedge.pkl, odd months only)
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

CACHE = os.path.join("_ic_cache", "condor_hedge.pkl")
M_IN, M_OUT = 9 * 60 + 36, 15 * 60 + 55
W = 3.0
SELL_C, BUY_C, FEE = 0.0008, 0.0006, 0.0036
LOT = {"SPY": 50.0, "QQQ": 82.0, "IWM": 50.0}
MICRO_SIDE = 1.50
PERP_BP, FUND_BP_H = 4.5, 0.125
POLICIES = ["H0", "H1", "H2_10", "H2_25", "H2_50", "H3_band", "H3_delta", "H4_15", "H4_30"]
COSTS = ["free", "shares", "micro", "perp"]
N_BOOT, SEED = 2000, 20261210


def odd(d):
    return d.month % 2 == 1


# ------------------------------------------------------------------ Black-Scholes (vectorised)
def bs(S, K, T, v, call):
    from scipy.special import ndtr
    sq = v * np.sqrt(T)
    d1 = (np.log(S / K) + 0.5 * v * v * T) / sq
    d2 = d1 - sq
    if call:
        return S * ndtr(d1) - K * ndtr(d2), ndtr(d1)
    return K * ndtr(-d2) - S * ndtr(-d1), ndtr(d1) - 1.0


def solve_iv(price, S, K, T, call):
    lo, hi = np.full_like(price, 0.01), np.full_like(price, 6.0)
    for _ in range(60):
        mid = (lo + hi) / 2
        p, _d = bs(S, K, T, mid, call)
        up = p > price
        hi = np.where(up, mid, hi)
        lo = np.where(up, lo, mid)
    return (lo + hi) / 2


def leg_delta(bk, key, mins, spot, Tm, VT):
    K, call = key[2], key[1] == "call"
    mid = np.array([np.nan if (q := VT.quote(bk, key, m, 3)) is None else (q[0] + q[1]) / 2 for m in mins])
    intr = np.maximum(spot - K, 0) if call else np.maximum(K - spot, 0)
    ok = np.isfinite(mid) & np.isfinite(spot) & (mid > intr + 0.005)
    iv = np.full(len(mins), np.nan)
    if ok.any():
        iv[ok] = solve_iv(mid[ok], spot[ok], K, Tm[ok], call)
    s = pd.Series(iv).ffill().bfill()
    iv = s.fillna(0.25).to_numpy()
    return bs(spot, K, Tm, iv, call)[1]


# ------------------------------------------------------------------ hedge policies
def run_policy(pol, T, spot, band_out, lot):
    """-> held shares h[m] (from close m to close m+1); target quantised to `lot` (0 = fractional)."""
    n = len(T)
    q = (lambda x: lot * np.round(x / lot)) if lot else (lambda x: x)
    h = np.zeros(n)
    cur, on = 0.0, False
    for i in range(n):
        t = T[i]
        if pol == "H0":
            new = 0.0
        elif pol == "H1":
            new = q(t)
        elif pol.startswith("H2_"):
            N = float(pol[3:])
            new = q(t) if abs(cur - t) > max(N, (lot or 0) / 2) else cur
        elif pol == "H3_band":
            new = q(t) if band_out[i] else 0.0
        elif pol == "H3_delta":
            if not on and abs(t) > 20:
                on = True
            elif on and abs(t) < 10:
                on = False
            new = q(t) if on else 0.0
        else:                                                    # H4_15 / H4_30
            every = int(pol[3:])
            new = q(t) if i % every == 0 else cur
        cur = new
        h[i] = cur
    return h


def hedge_pnl(h, spot, cost, tk):
    """hedge P&L in $ over minutes, unwound at the last minute; cost model applied to every change in h."""
    dS = np.diff(spot)
    gross = float(np.sum(h[:-1] * dS))
    trades = np.diff(np.concatenate([[0.0], h[:-1], [0.0]]))      # last position unwound at the final minute
    px = np.concatenate([spot[:-1], [spot[-1]]])
    traded = np.abs(trades)
    if cost == "free":
        c = 0.0
    elif cost == "shares":
        c = 0.005 * traded.sum()
    elif cost == "micro":
        c = MICRO_SIDE * (traded / LOT[tk]).sum()
    else:
        c = (traded * px).sum() * PERP_BP / 1e4 + float(np.sum(np.abs(h[:-1]) * spot[:-1])) * FUND_BP_H / 1e4 / 60
    return gross - c, traded.sum(), int((traded > 1e-9).sum())


# ------------------------------------------------------------------ one day
def one_day(args):
    path, day, strads = args
    import check_ic_vol_trade as VT
    import implied_move as IM
    import check_band_followups as BF
    book = VT.day_book(path, day)
    U = BF.upaths(path, day)
    out = []
    for tk, (A, S) in strads.items():
        bk, up = book.get(tk), U.get(tk)
        if not bk or not up or not S or S <= 0 or day not in {k[0] for k in bk}:
            continue
        ex = day
        strikes = sorted({k[2] for k in bk if k[0] == ex and VT.quote(bk, k, M_IN, 3) is not None})
        u_, d_ = IM.RATIOS[tk]["am"][0.65]
        hi, lo = A + u_ * S, A - d_ * S
        kc = next((k for k in strikes if k >= hi), None)
        kp = next((k for k in reversed(strikes) if k <= lo), None)
        if kc is None or kp is None:
            continue
        keys = [(ex, "call", kc), (ex, "put", kp), (ex, "call", kc + W), (ex, "put", kp - W)]
        qi = [VT.quote(bk, k, M_IN, 3) for k in keys]
        qo = [BF.xquote(VT, bk, k, M_OUT, up) for k in keys]
        if any(q is None for q in qi + qo):
            continue
        mid = lambda q: (q[0] + q[1]) / 2                                   # noqa: E731
        cred = (mid(qi[0]) - SELL_C) + (mid(qi[1]) - SELL_C) - (mid(qi[2]) + BUY_C) - (mid(qi[3]) + BUY_C)
        if cred <= 0 or W - cred <= 0:
            continue
        debit = (mid(qo[0]) + BUY_C) + (mid(qo[1]) + BUY_C) - max(mid(qo[2]) - SELL_C, 0) - max(mid(qo[3]) - SELL_C, 0)
        base = (cred - debit - FEE) * 100
        mins = np.arange(M_IN, M_OUT + 1)
        fx = f"lake/silver/ext-1m/date={day}/{tk}.parquet"
        if not os.path.exists(fx):
            continue
        import polars as pl
        e = pl.read_parquet(fx, columns=["minute", "close"])
        em = {m.hour * 60 + m.minute: c for m, c in zip(e["minute"].to_list(), e["close"].to_list())}
        sp = pd.Series([em.get(int(m), np.nan) for m in mins]).ffill().bfill().to_numpy()
        if not np.isfinite(sp).all():
            continue
        Tm = (16 * 60 - mins) / (60 * 24 * 365.0)
        d = [leg_delta(bk, k, mins, sp, Tm, VT) for k in keys]
        cdelta = 100 * (-d[0] - d[1] + d[2] + d[3])
        T = -cdelta
        band_out = (sp >= hi) | (sp <= lo)
        r = dict(tk=tk, day=day, credit=cred * 100, risk=(W - cred) * 100, H0=base, kc=kc, kp=kp,
                 max_abs_delta=float(np.max(np.abs(cdelta))), touched=bool(band_out.any()),
                 close_out=bool((sp[-1] >= kc) or (sp[-1] <= kp)))
        for pol in POLICIES[1:]:
            for cost in COSTS:
                h = run_policy(pol, T, sp, band_out, LOT[tk] if cost == "micro" else 0)
                pnl, sh, nt = hedge_pnl(h, sp, cost, tk)
                r[f"{pol}|{cost}"] = base + pnl
                if cost in ("free", "micro"):
                    r[f"{pol}|{cost}|sh"] = sh
                    r[f"{pol}|{cost}|n"] = nt
        out.append(r)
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
    jobs = [(paths[d], d, s) for d, s in sorted(by_day.items()) if d in paths and odd(d)]
    print(f"building: {len(jobs)} odd-month days", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for i, r in enumerate(ex.map(one_day, jobs, chunksize=4), 1):
            rows += r
            if i % 50 == 0:
                print(f"  {i}/{len(jobs)} days, {len(rows)} condors", flush=True)
    df = pd.DataFrame(rows)
    assert all(odd(d) for d in df.day)
    df.to_pickle(CACHE)
    return df


# ------------------------------------------------------------------ report
def boot_diff(D, a, b, rng):
    g = D.groupby("day")[[a, b]].sum()
    n = D.groupby("day").size().reindex(g.index).to_numpy()
    x = (g[a] - g[b]).to_numpy()
    idx = rng.integers(0, len(g), (N_BOOT, len(g)))
    bs_ = x[idx].sum(1) / n[idx].sum(1)
    return x.sum() / n.sum(), np.percentile(bs_, 2.5), np.percentile(bs_, 97.5)


def summary(D, rng, label):
    print(f"\n{'=' * 118}\n{label}: {len(D)} condors on {D.day.nunique()} days ({D.day.min()}..{D.day.max()})\n{'=' * 118}")
    book = D[D.tk.isin(["SPY", "QQQ"])]
    rows = []
    for cost in COSTS:
        for pol in POLICIES:
            col = "H0" if pol == "H0" else f"{pol}|{cost}"
            if pol == "H0" and cost != "free":
                continue
            x = D[col]
            e, l, u = (np.nan, np.nan, np.nan) if pol == "H0" else boot_diff(D, col, "H0", rng)
            bd = book.groupby("day")[col].sum()
            rows.append(dict(cost="-" if pol == "H0" else cost, policy=pol, mean=x.mean(), vs_H0=e, lo=l, hi=u, sd=x.std(),
                             p5=np.percentile(x, 5), worst=x.min(), lose150=(x < -150).mean() * 100,
                             book_sd=bd.std(), book_m300=(bd < -300).mean() * 100,
                             sh=D.get(f"{pol}|{'micro' if cost == 'micro' else 'free'}|sh", pd.Series([0])).mean(),
                             trades=D.get(f"{pol}|{'micro' if cost == 'micro' else 'free'}|n", pd.Series([0])).mean()))
    R = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    print(R.round(2).to_string(index=False))
    return R


def main():
    D = pd.read_pickle(CACHE) if os.path.exists(CACHE) and "--rebuild" not in sys.argv else build()
    rng = np.random.default_rng(SEED)
    print("credit $%.1f, risk $%.1f; touched a band edge %.0f%%; closed beyond a short strike %.0f%%; max |condor delta| "
          "median %.0f sh" % (D.credit.mean(), D.risk.mean(), D.touched.mean() * 100, D.close_out.mean() * 100,
                              D.max_abs_delta.median()))
    summary(D, rng, "ALL TICKERS")
    for tk in ("SPY", "QQQ", "IWM"):
        summary(D[D.tk == tk], rng, tk)
    # by day type (paired, free + shares)
    print("\nBY DAY TYPE (mean $ per condor): untouched / touched-back-inside / closed beyond a short")
    D["type"] = np.where(~D.touched, "untouched", np.where(D.close_out, "closed beyond", "touched, back inside"))
    cols = ["H0"] + [f"{p}|shares" for p in POLICIES[1:]]
    print(D.groupby("type")[cols].mean().round(1).T.to_string())
    print(D.type.value_counts().to_string())


if __name__ == "__main__":
    main()
