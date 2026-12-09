"""
explore_bbands.py -- Bollinger Bands, and whether the deviation MULTIPLIER should be dynamic (user, 2026-12-09).
EXPLORATORY, ODD calendar months only; the even months stay unread.

A Bollinger band at k sigma is the line where price sits k standard deviations from its 20-bar mean. So instead of one
fixed k, measure the whole curve: z = (close - SMA20) / SD20 at every bar, and what price does next at each |z|.
If the |z| where "keeps going" turns into "snaps back" MOVES with conditions, the right multiplier is dynamic -- and
the curve per regime says where it sits.

DATA    ES (lake futures 1-min, regular hours 09:30-15:30 scored, bands warm up from 18:00) and SPY (1-min, 08:00 warm-up,
        09:30-15:30 scored); bars of 1, 3 and 5 minutes; SMA / SD over 20 bars of that timeframe (population SD).
TRUTH   from the bar close, 1-minute path, 1-sigma barriers x sqrt(H) (H = 5, 15, 30): CONT = the barrier on the side
        price is stretched toward (sign of z) is hit first -- the band "walks"; REV = the other first -- it snaps back.
        A random walk gives 50%. NULL: 2 sign-flipped paths per session through the same machinery.
CURVE   CONT share real minus null by |z| bucket: 0-0.5, 0.5-1, 1-1.5, 1.5-2, 2-2.5, 2.5-3, 3+.
DYNAMIC the same curve inside each regime: prior-20-session vol tercile; time of day (09:30-10:30 / 10:30-14:30 /
        14:30-15:30); the 5/9/21 stack aligned WITH the stretch or not; RSI14 extreme (>70 / <30) on the stretch side;
        squeeze (bandwidth in the lowest 10% of its last 60 bars) recently or not; ES: prior-day SPY GEX sign.
EVENTS  first close beyond k (k = 1.5, 2, 2.5, 3) -- walk or snap back; squeeze -> first close beyond 2 within 10 bars.

RESULT (2026-12-09, odd months; ES 948 days, SPY 373; printout _bbands_odd.txt) -- small effects, a coherent shape:
  CURVE (H15): ~0 inside 2 sigma; a mild SNAP-BACK zone at 2-2.5 (ES 1m -1.5 [-2.6,-0.3], SPY 1m -3.0 [-5.0,-1.0]); a WALK
  zone at 3+ (ES 1m +3.1 [+0.5,+6.4], ES 3m +4.0, SPY 3m +6.1, CIs wider). First close beyond 1.5 / 2 sigma snaps back
  (ES 1m -1.5 / -1.6, SPY 1m -1.3 / -2.1); beyond 2.5-3 tends to walk (ES 3m k2.5 +4.4 [+1.4,+7.2]).
  DYNAMIC MULTIPLIER: the turn point DOES move with regime --
    prior-day GEX+: snap-back at every distance, no walk zone even at 3+ (ES 1m 3+ -0.8; GEX- +3.5)
    RSI14 extreme on the stretch side: walks (ES 1m +0.9..+6.2); not extreme: snaps back (-0.8..-2.5)
    a SQUEEZE in the last 10 bars: snaps back (ES 1m -1.5..-3.1 from 0.5 sigma out)
    vol tercile: no consistent shift; opening hour walks more on ES 1m.
  SQUEEZE -> first close beyond 2 (the classic breakout) FAILS more than chance on 1-min: ES -3.7 [-5.5,-1.6], SPY -4.6
  [-7.3,-2.1], both instruments; and it is followed by MORE stalling (timeout 44.6% vs 40.6%), not expansion. 3/5-min ~0.
  CAUTION: ~550 cells; effects 2-5 pts on a 50/50 race (~0.1 sigma), below MES costs on their own. Holdout candidates:
  1-min squeeze-breakout failure; GEX sign shifting the curve; RSI-confirmed stretch walks.

    python -X utf8 explore_bbands.py
"""
from __future__ import annotations

import datetime as dt
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import explore_sessions as X                                       # noqa: E402
import explore_ema_stack as E                                      # noqa: E402
from explore_trend_engine_a import rsi                             # noqa: E402

CACHE = os.path.join(ROOT, "_ema_stack_cache")
HS = (5, 15, 30)
TFS = (1, 3, 5)
ZB = [0, 0.5, 1, 1.5, 2, 2.5, 3, 99]
ZL = ["0-0.5", "0.5-1", "1-1.5", "1.5-2", "2-2.5", "2.5-3", "3+"]
E.rng = np.random.default_rng(20261213)
rng = np.random.default_rng(20261214)


def bars(o, h, l, c, v, tf, r0, last, mod0):
    n1 = len(c)
    sig1 = E.rstd(np.r_[np.nan, np.diff(np.log(c))], 60, 20)
    O, Hh, Ll, C, V = E.bars_tf(o, h, l, c, v, tf)
    s = pd.Series(C)
    sma = s.rolling(20).mean().to_numpy()
    sd = s.rolling(20).std(ddof=0).to_numpy()
    z = (C - sma) / np.where(sd > 0, sd, np.nan)
    bw = sd / sma
    bwp = pd.Series(bw).rolling(60, min_periods=30).apply(lambda x: (x[:-1] < x[-1]).mean(), raw=True).to_numpy()
    sq = bwp <= 0.10
    sq_recent = pd.Series(sq.astype(float)).rolling(10, min_periods=1).max().to_numpy() > 0
    e5, e9, e21 = E.ema(C, 5), E.ema(C, 9), E.ema(C, 21)
    r14 = rsi(C, 14)
    j = np.arange(len(C))
    t1 = j * tf + tf - 1
    keep = (t1 >= r0) & (t1 < last) & np.isfinite(z) & (t1 + 30 < n1) & np.isfinite(sig1[np.minimum(t1, n1 - 1)])
    idx = np.where(keep)[0]
    tt = t1[idx]
    P = c[tt]
    sgn = np.sign(z[idx])
    al = (sgn * (e5[idx] - e9[idx]) > 0) & (sgn * (e9[idx] - e21[idx]) > 0)
    zp = np.r_[np.nan, z[:-1]][idx]
    out = dict(mod=(tt + mod0) % 1440, z=z[idx].astype(np.float32), aligned=al, rsi=r14[idx].astype(np.float32),
               sqr=sq_recent[idx], zprev=zp.astype(np.float32))
    for H in HS:
        b = sig1[tt] * np.sqrt(H)
        res, val = E.first_hits(h, l, tt, P, b, H)
        r = np.where(res == 2, 9, res * sgn).astype(np.int8)
        out[f"r{H}"] = np.where(val, r, 9).astype(np.int8)
    return out


def collect():
    frames = []
    odd = lambda d: d.month % 2 == 1 and d < dt.date(2026, 12, 7)     # noqa: E731
    for inst in ("ES", "SPY"):
        S = X.sessions("ES") if inst == "ES" else E.spy_days()
        fill = X.fill if inst == "ES" else E.fill
        r0, last, mod0 = (930, 1290, 1080) if inst == "ES" else (90, 450, 480)
        rth = (930, 1320) if inst == "ES" else (90, 480)
        sigs = []
        print(f"  {inst}: {len(S)} sessions", flush=True)
        for k, (day, (O, H, L, C, V)) in enumerate(S.items()):
            o, h, l, c = fill(O, H, L, C)
            sigs.append(float(np.std(np.diff(np.log(c[rth[0]:rth[1]])))))
            if not odd(day) or k < 21:
                continue
            rv20 = float(np.mean(sigs[-21:-1]))
            paths = [("real", (o, h, l, c))] + [("null", E.flip(o, h, l, c)) for _ in range(2)]
            for kind, p in paths:
                for tf in TFS:
                    r = bars(*p, V, tf, r0, last, mod0)
                    if not len(r["z"]):
                        continue
                    df = pd.DataFrame(r)
                    df["inst"], df["day"], df["kind"], df["tf"], df["rv20"] = inst, day, kind, tf, rv20
                    frames.append(df)
            if k % 300 == 0:
                print(f"    {k}", flush=True)
    D = pd.concat(frames, ignore_index=True)
    D["inst"] = D["inst"].astype("category")
    D["kind"] = D["kind"].astype("category")
    D.to_pickle(os.path.join(CACHE, "bbands_odd.pkl"))
    return D


def excess(S, H=15, nb=300):
    """CONT share real - null (pts) and a day-bootstrap interval; S has kind / day / r{H}."""
    col = f"r{H}"
    x = S[S[col].isin([1, -1])]
    if (x.kind == "real").sum() < 200:
        return np.nan, np.nan, np.nan, 0
    g = x.assign(c=(x[col] == 1)).groupby(["day", "kind"], observed=True).c.agg(["sum", "size"]).unstack("kind").fillna(0)
    a = g.to_numpy(float)                                   # columns: (sum null, sum real, size null, size real) order varies
    cols = list(g.columns)
    i_sr, i_nr = cols.index(("sum", "real")), cols.index(("size", "real"))
    i_sn, i_nn = cols.index(("sum", "null")), cols.index(("size", "null"))
    f = lambda s: 100 * (s[..., i_sr] / s[..., i_nr] - s[..., i_sn] / s[..., i_nn])   # noqa: E731
    est = f(a.sum(0))
    idx = rng.integers(0, len(a), (nb, len(a)))
    bs = f(a[idx].sum(1))
    return est, np.percentile(bs, 2.5), np.percentile(bs, 97.5), int(a[:, i_nr].sum())


def curve(S, H=15, ci=False):
    out = {}
    for lab, (lo, hi) in zip(ZL, zip(ZB[:-1], ZB[1:])):
        sub = S[(S.az >= lo) & (S.az < hi)]
        e, l, u, n = excess(sub, H, 300 if ci else 1)
        out[lab] = (e, l, u, n)
    return out


def fmt_curve(cv, ci=False):
    return " | ".join(f"{k} {v[0]:+5.1f}" + (f" [{v[1]:+.1f},{v[2]:+.1f}]" if ci else "") for k, v in cv.items() if np.isfinite(v[0]))


def report(D):
    D = D.copy()
    D["az"] = D.z.abs()
    import polars as pl
    g = pl.read_parquet("historical/GEXSPY.parquet", columns=["date", "net_gex_prior"]).to_pandas()
    gex = dict(zip(g.date, np.sign(g.net_gex_prior)))
    for inst in ("ES", "SPY"):
        A = D[D.inst == inst]
        terc = A[A.kind == "real"].groupby("day").rv20.first().quantile([1 / 3, 2 / 3]).to_numpy()
        A = A.assign(volT=np.where(A.rv20 <= terc[0], "low vol", np.where(A.rv20 <= terc[1], "mid vol", "high vol")),
                     tod=np.where(A["mod"] < 630, "09:30-10:30", np.where(A["mod"] < 870, "10:30-14:30", "14:30-15:30")),
                     stack=np.where(A.aligned, "stack WITH stretch", "stack not aligned"),
                     rsiX=np.where((np.sign(A.z) * (A.rsi - 50)) > 20, "RSI14 extreme on stretch side", "RSI14 not extreme"),
                     sq=np.where(A.sqr, "squeeze in last 10 bars", "no recent squeeze"),
                     gex=A.day.map(gex))
        for tf in TFS:
            T = A[A.tf == tf]
            print(f"\n{'=' * 110}\n{inst} {tf}-min bars, odd months ({T[T.kind == 'real'].day.nunique()} days): CONT share real "
                  f"minus random walk (pts) by |z| (k of the band)\n{'=' * 110}")
            for H in HS:
                print(f"  H{H:>2}: {fmt_curve(curve(T, H, ci=(H == 15)), ci=(H == 15))}")
            print("  -- regimes (H15): where does 'walk' turn into 'snap back'?")
            for col in ("volT", "tod", "stack", "rsiX", "sq") + (("gex",) if inst in ("ES", "SPY") else ()):
                for val, sub in T.groupby(col, observed=True):
                    if col == "gex":
                        val = {1.0: "GEX+ prior day", -1.0: "GEX- prior day"}.get(val, val)
                    print(f"     {str(val):32} {fmt_curve(curve(sub, 15))}")
            # events: first close beyond k
            ev = []
            for k in (1.5, 2.0, 2.5, 3.0):
                sub = T[(T.az >= k) & (T.zprev.abs() < k)]
                e, l, u, n = excess(sub, 15, 300)
                ev.append(f"k {k}: {e:+.1f} [{l:+.1f},{u:+.1f}] n{n}")
            print("  -- first close beyond k (H15): " + " | ".join(ev))
            sub = T[(T.az >= 2) & (T.zprev.abs() < 2) & T.sqr]
            e, l, u, n = excess(sub, 15, 300)
            x = sub[sub.kind == "real"]
            xn = sub[sub.kind == "null"]
            print(f"  -- squeeze then first close beyond 2: {e:+.1f} [{l:+.1f},{u:+.1f}] n{n}; timeout real "
                  f"{100 * (x.r15 == 0).mean():.1f}% vs null {100 * (xn.r15 == 0).mean():.1f}%")


def main():
    p = os.path.join(CACHE, "bbands_odd.pkl")
    D = pd.read_pickle(p) if os.path.exists(p) and "--rebuild" not in sys.argv else collect()
    report(D)


if __name__ == "__main__":
    main()
