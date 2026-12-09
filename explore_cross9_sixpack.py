"""
explore_cross9_sixpack.py -- the 0DTE SIX-PACK at the 5x9 counter-cross, SPY and SPX (user, 2026-12-08: "when in a bullish
or bearish stack and the 5x9 cross, it's going to be at or close to a whole-dollar strike -- how might the 6-pack 0-1DTE
surge apply, not only on SPY but also SPXW"). EXPLORATORY, ODD calendar months only; the even months stay unread (SPY's
5x9 even months were never read -- check_cross9_holdout used ES / NQ / RTY; SPX is fresh).

EVENTS  explore_ema_cross9.events (1-min 5x9 counter-cross inside an aligned 5/9/21 leg, first and later), RTH.
        SPY: historical/SPY.parquet 1-min bars (08:00 warm-up), 2023-10-12..2026-11-14.
        SPX: 1-min close = median underlying_close stamped on that minute's SPX option bars in the lake (no high / low:
        high = low = close), 09:30-16:00, 2023-10-12..2026-11-25.
TRUTH   as before: FALSE break = the trend-side 1-sigma barrier first within 15 min (decided events); HOLD (bp).
SIX-PACK at the cross minute m0 (lake silver option-contracts-1m, expiries = that day + the next listed one, 0-1DTE):
        K = the strike nearest the price at the cross (SPY $1, SPX $5); AHEAD = K + step in the TREND direction, BEHIND =
        K - step. Roles: trend-side contracts (calls in an up trend) and counter-side (puts), at AHEAD / K / BEHIND.
        AGG   (ask - bid) / (ask + bid) volume over the window, 0 if < 20 contracts sided   (+ = that contract BOUGHT)
        SURGE window volume per minute / mean per minute over m0-20..m0-5 (+1)           (six = all six summed)
        windows: pre2 = m0-1..m0, pre5 = m0-4..m0.  DISTK = |price - K| / step (how close to the strike).
        12 role inputs x 2 windows + SIX surge x 2 + DISTK = 27 inputs.
SCREEN  the project's standard IC + BH + Lasso (explore_cross9_ic: memberships vs prior 250 sessions; BH q < 0.10 and
        sign in >= 5 of 6 slices; Lasso walk-forward L1-L3), target HOLD; FALSE-break IC beside it. Plus the
        six-pack's known effect checked first: does a SIX surge mean a more decided (less timeout) outcome?

RESULT (2026-12-08, odd months; printout _cross9_sixpack_odd.txt): NOTHING PASSES.
  SPY (6,133 crosses / 377 days): six-pack known effect holds (a SIX surge = fewer timeouts, 47.6% -> 38.5%, i.e. a
  volatility read) but no input survives BH (best pre2 SIX surge IC +0.027 p .05); Lasso FAIL (keeps ~0 inputs).
  SPX (precise-spot days 2025-03 on, 3,141 / 215 days): none (best pre2 counter-behind surge +0.045 p .03); Lasso FAIL.
  TRAP: a first SPX run showed DISTK IC +0.12 -- an artifact of the lake's SPXW underlying_close rounded to 5 points
  2024-02..2025-02 (31% of event prices sat exactly on a strike). SPX close-only path (no high / low) also under-counts
  barrier touches (timeout 52% vs SPY 44%).

    python -X utf8 explore_cross9_sixpack.py --build     (lake pass, both halves cached, nothing printed)
    python -X utf8 explore_cross9_sixpack.py             (odd months only)
"""
from __future__ import annotations

import datetime as dt
import glob
import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

CACHE = os.path.join(ROOT, "_ema_stack_cache")
LAKE = os.path.join(ROOT, "lake", "silver", "option-contracts-1m")
STEP = {"SPY": 1.0, "SPX": 5.0}
ROLES = [(side, where) for side in ("trend", "counter") for where in ("ahead", "atK", "behind")]
WINS = {"pre2": 2, "pre5": 5}
MIN_SIDED = 20


def lake_day(d):
    """SPY + SPX 0-1DTE per-contract minute flow and the SPX 1-min spot for one lake date."""
    import polars as pl
    f = os.path.join(LAKE, f"date={d}", "bars.parquet")
    x = (pl.scan_parquet(f).filter(pl.col("underlying_symbol").is_in(["SPY", "SPXW"]))
         .select("underlying_symbol", "expiry", "option_type", "strike", "minute_et", "ask_volume", "bid_volume",
                 "mid_volume", "no_side_volume", "underlying_close").collect())
    if x.is_empty():
        return d, None
    day = dt.date.fromisoformat(d)
    x = x.with_columns(mod=pl.col("minute_et").dt.hour().cast(pl.Int32) * 60 + pl.col("minute_et").dt.minute().cast(pl.Int32))
    out = {}
    for tk in ("SPY", "SPX"):
        t = x.filter(pl.col("underlying_symbol") == {"SPY": "SPY", "SPX": "SPXW"}[tk])     # SPX dailies are root SPXW
        exps = sorted(e for e in t["expiry"].unique().to_list() if e is not None and e >= day)
        keep = exps[:2]
        flow = defaultdict(dict)
        tt = t.filter(pl.col("expiry").is_in(keep))
        for ot, k, m, a, b, mid, ns in tt.select("option_type", "strike", "mod", "ask_volume", "bid_volume", "mid_volume",
                                                  "no_side_volume").iter_rows():
            if k is None:
                continue
            a, b, mid, ns = (v or 0 for v in (a, b, mid, ns))
            key = ("C" if str(ot).lower().startswith("c") else "P", float(k))
            prev = flow[key].get(m, (0, 0, 0))
            flow[key][m] = (prev[0] + a, prev[1] + b, prev[2] + a + b + mid + ns)
        spot = None
        if tk == "SPX":
            s = (t.filter((pl.col("mod") >= 570) & (pl.col("mod") < 960) & pl.col("underlying_close").is_not_null()
                          & (pl.col("expiry").is_in(exps[:5])))
                 .group_by("mod").agg(pl.col("underlying_close").median().alias("u")).sort("mod"))
            spot = dict(zip(s["mod"].to_list(), s["u"].to_list()))
        out[tk] = (dict(flow), spot, keep)
    return d, out


def sixpack(flow, m0, K, step, sgn):
    feats = {}
    tot = {w: [0.0, 0.0] for w in WINS}
    for side, where in ROLES:
        right = ("C" if sgn > 0 else "P") if side == "trend" else ("P" if sgn > 0 else "C")
        k = K + {"ahead": sgn * step, "atK": 0.0, "behind": -sgn * step}[where]
        c = flow.get((right, float(k)), {})
        base = sum(c.get(m, (0, 0, 0))[2] for m in range(m0 - 20, m0 - 5)) / 15
        for w, n in WINS.items():
            a = b = v = 0.0
            for m in range(m0 - n + 1, m0 + 1):
                q = c.get(m)
                if q:
                    a += q[0]
                    b += q[1]
                    v += q[2]
            feats[f"{w}_{side}_{where}_AGG"] = (a - b) / (a + b) if a + b >= MIN_SIDED else 0.0
            feats[f"{w}_{side}_{where}_SURGE"] = (v / n) / (base + 1)
            tot[w][0] += v / n
            tot[w][1] += base
    for w in WINS:
        feats[f"{w}_SIX_SURGE"] = tot[w][0] / (tot[w][1] + 1)
    return feats


def build():
    import explore_ema_stack as E
    import explore_sessions as X
    from explore_ema_cross9 import events
    days = sorted(os.path.basename(p)[5:] for p in glob.glob(os.path.join(LAKE, "date=*")))
    days = [d for d in days if d < "2026-12-07"]
    SP = E.spy_days()
    rows = []
    with ProcessPoolExecutor(6) as ex:
        for i, (d, res) in enumerate(ex.map(lake_day, days, chunksize=4)):
            if res is None:
                continue
            day = dt.date.fromisoformat(d)
            for tk in ("SPY", "SPX"):
                flow, spot, keep = res[tk]
                if tk == "SPY":
                    if day not in SP:
                        continue
                    O, H, L, C, V = SP[day]
                    o, h, l, c = E.fill(O, H, L, C)
                    evs = events(o, h, l, c, V, 1, 90, 450, 450, 1.0, None)
                    to_mod = lambda t: t + 480                        # noqa: E731  (SPY index 0 = 08:00)
                else:
                    if not spot or len(spot) < 300:
                        continue
                    C = np.full(390, np.nan)
                    for m, u in spot.items():
                        C[m - 570] = u
                    if np.isnan(C).mean() > 0.2:
                        continue
                    o, h, l, c = E.fill(C.copy(), C.copy(), C.copy(), C.copy())
                    evs = events(o, c.copy(), c.copy(), c, np.zeros(390), 1, 21, 360, 360, 1.0, None)
                    to_mod = lambda t: t + 570                        # noqa: E731
                for r in evs:
                    if r.get("r15") is None or not np.isfinite(r.get("r15", np.nan)) or r["r15"] == 2:
                        continue
                    m0 = to_mod(r["t"])
                    step = STEP[tk]
                    K = round(r["P"] / step) * step
                    f = sixpack(flow, m0, K, step, r["sgn"])
                    f.update(inst=tk, day=day, mod=m0, sgn=r["sgn"], NTH=r["NTH"], r15=r["r15"], hold=r["hold"], P=r["P"],
                             DISTK=abs(r["P"] - K) / step)
                    rows.append(f)
            if i % 100 == 0:
                print(f"  {i}/{len(days)} lake days", flush=True)
    D = pd.DataFrame(rows)
    D.to_pickle(os.path.join(CACHE, "cross9_sixpack_all.pkl"))
    return D


def screen(S, label):
    from check_ic_screen import bh, day_boot_ic
    from explore_cross9_ic import lasso_walk, memberships
    feats = [c for c in S.columns if c.endswith(("_AGG", "_SURGE"))] + ["DISTK"]
    S = S.sort_values(["day", "mod"]).reset_index(drop=True)
    y = 1e4 * S.hold.to_numpy() / S.P.to_numpy()
    fb = np.where(S.r15.isin([1, -1]), (S.r15 == 1).astype(float), np.nan)
    days = S.day.to_numpy()
    ud = sorted(set(days))
    cut = {d: min(5, i * 6 // len(ud)) for i, d in enumerate(ud)}
    seg = np.array([cut[d] for d in days])
    M = memberships(S, feats)
    dec = S.r15.isin([1, -1])
    print(f"\n{'=' * 100}\n{label}: {len(S)} 5x9 counter-crosses, {len(ud)} odd-month days; FALSE-break "
          f"{100 * (S.r15[dec] == 1).mean():.1f}% of decided, timeout {100 * (S.r15 == 0).mean():.1f}%\n{'=' * 100}")
    for w in WINS:
        q = pd.qcut(S[f"{w}_SIX_SURGE"].rank(method="first"), 3, labels=["low", "mid", "high"])
        t = S.assign(q=q).groupby("q", observed=True).apply(lambda g: pd.Series(dict(
            n=len(g), timeout=100 * (g.r15 == 0).mean(), false_break=100 * (g.r15[g.r15.isin([1, -1])] == 1).mean())),
            include_groups=False)
        print(f"  six-pack check ({w} SIX surge tercile): " + " | ".join(
            f"{k}: timeout {r.timeout:.1f}%, false-break {r.false_break:.1f}%" for k, r in t.iterrows()))
    res = []
    for j, f in enumerate(feats):
        ic, lo, hi, p = day_boot_ic(M[:, j], y, list(days))
        per = []
        for s in range(6):
            m = seg == s
            a, b = M[m, j], y[m]
            per.append(np.corrcoef(pd.Series(a).rank(), pd.Series(b).rank())[0, 1] if a.std() else 0.0)
        ok = np.isfinite(fb)
        icb = np.corrcoef(pd.Series(M[ok, j]).rank(), pd.Series(fb[ok]).rank())[0, 1] if M[ok, j].std() else 0.0
        res.append(dict(input=f, IC=ic, lo=lo, hi=hi, p=p, slices_same=sum(np.sign(x) == np.sign(ic) for x in per),
                        IC_false=icb))
    R = pd.DataFrame(res)
    R["bh"] = bh(R.p.to_numpy(), q=0.10)
    R["PASS"] = R.bh & (R.slices_same >= 5)
    print("PART 1 -- single-factor IC vs HOLD (top 12 by p)")
    print(R.sort_values("p").head(12).round(4).to_string(index=False))
    print(f"  passing the screen: {', '.join(R[R.PASS].input) or 'NONE'}  ({len(feats)} inputs)")
    X = M - 0.5
    rows, _coefs, nnz = lasso_walk(X, y, seg)
    xs, ys = [r[1] for r in rows], [y[r[0]] for r in rows]
    ic, lo, hi, _p = day_boot_ic(xs, ys, [days[r[0]] for r in rows])
    per = []
    for k in range(1, 6):
        rk = [r for r in rows if r[2] == k]
        a, b = [r[1] for r in rk], [y[r[0]] for r in rk]
        per.append(np.corrcoef(pd.Series(a).rank(), pd.Series(b).rank())[0, 1] if np.std(a) else 0.0)
    rng = np.random.default_rng(7)
    plac = []
    for _ in range(20):
        rp, _c, _n = lasso_walk(X[rng.permutation(len(X))], y, seg)
        a, b = [r[1] for r in rp], [y[r[0]] for r in rp]
        plac.append(np.corrcoef(pd.Series(a).rank(), pd.Series(b).rank())[0, 1] if np.std(a) else 0.0)
    L1, L2, L3 = lo > 0, ic > np.percentile(plac, 95), sum(x > 0 for x in per) >= 4
    print(f"PART 2 -- LASSO walk-forward: chained IC {ic:+.4f} [{lo:+.4f}, {hi:+.4f}]  placebo p95 "
          f"{np.percentile(plac, 95):+.4f}  per-slice {', '.join(f'{x:+.3f}' for x in per)}  -> "
          f"{'PASS' if L1 and L2 and L3 else 'FAIL'}; inputs kept per slice {list(nnz.values())}")


def main():
    p = os.path.join(CACHE, "cross9_sixpack_all.pkl")
    D = pd.read_pickle(p) if os.path.exists(p) and "--build" not in sys.argv else build()
    if "--build" in sys.argv:
        print(f"built {len(D)} events (both halves cached; nothing scored)")
        return
    O = D[D.day.map(lambda d: d.month % 2 == 1)]
    # LAKE TRAP (found 12-08): SPXW underlying_close is ROUNDED TO 5 POINTS 2024-02..2025-02 (and missing before) --
    # SPX's 1-min stack and strike distance are meaningless there. SPX uses only 2025-03-01 on.
    O = O[(O.inst == "SPY") | (O.day >= dt.date(2025, 3, 1))]
    for tk in ("SPY", "SPX"):
        screen(O[O.inst == tk], f"{tk} 1-min" + (" (precise-spot days 2025-03 on)" if tk == "SPX" else ""))


if __name__ == "__main__":
    main()
