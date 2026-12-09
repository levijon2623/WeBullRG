"""
explore_phase2_rungs.py -- Phase 2 re-asked on the GENERIC flow crossover, rung by rung (user, 2026-12-08). EXPLORATORY,
ODD calendar months only; the even months are the holdout for whatever this finds.

WHY   check_ema_phase (09-17) found the bot's flow-trigger candidates that fire in EMA PHASE 2 (CALL: 9 < 21 < 5, the fast
      line through the slow trend; PUT mirrored) best on every metric -- but on 76 candidates, already read in both
      halves, and no clean bot-trigger data is left. User: test it on EVERY flow crossover, at RUNGS of flow strength,
      and see whether the effect fades at the lower rungs (if Phase 2 helps the FLOW signal, the gap should grow with
      flow strength; if it is as large on weak crossovers, it is the EMA alone -- which explore_ema_stack says is a
      coin flip).
EVENTS  every crossover of the 5-EMA of cumulative net premium (directional_flow_backtester.triggers_for: CALL = cum
        crosses above its EMA, PUT = below), tickers SPY QQQ IWM META NVDA MSFT AVGO GLD SMH (historical NETPREM, flow
        cache 2023-10-12..2026-08-21), 09:35-15:00 ET, sessions 2024-08-20..2026-08-21.
RUNG    the crossover's |cum flow| as a percentile of the same ticker's crossovers over the trailing 60 calendar days,
        STRICTLY earlier days, >= 30 of them (the bot's gate, annotate_flow_pct): < p50, p50-65, p65-80, p80-90,
        p90-95, >= p95.
PHASE   check_ema_phase.ema_map + mirror (RTH 1-min closes, warm-up 21): 0 KNIFE, 1 EARLY TURN, 2 BREAKOUT,
        3 LATE CONFIRM, 4 other, at the crossover minute.
TRUTH   the underlying's 1-min path from the crossover minute's close: 1-sigma barriers x sqrt(H) (sigma = std of 1-min
        log returns over the prior 60 RTH minutes), H = 15 and 30; CONT = the barrier in the trigger's direction first
        (a random walk gives 50%). MOVE = the signed H-minute return in bp (descriptive).
MEASURE per rung: CONT share of Phase 2 minus every other phase (pts), interval by resampling days. CONTROL: phase
        labels shuffled among the crossovers of the same ticker-day (200 x) -- the gap must beat it. TREND: the
        Phase-2 gap regressed on the rung (1..6), weighted; the dose-response the user asked about.
SEEN    the 76 check_ema_phase Phase-2 candidates sit in both halves; ticker-days carrying one are flagged SEEN and
        reported with and without (the even-month holdout will drop them).

RESULT (2026-12-08, odd months; 126,938 crossovers, 248 days; printout _phase2_rungs_odd.txt): PHASE 2 DOES NOT HELP.
  Phase 2 = 3.5% of crossovers. Gap vs the other phases (c15): <p50 -0.9, p50-65 +2.0, p65-80 -3.4, p80-90 -2.3,
  p90-95 -7.0, >=p95 -3.2 pts; dose-response slope -0.83 pts per rung (the gap SHRINKS / turns negative as flow grows).
  Rungs >= p65 (the bot's gates): -3.47 [-7.00, +0.53] (c15), -4.33 [-7.89, -0.63] (c30); without the seen ticker-days
  -3.8 / -4.9. Index ETFs -5.3, single names -2.6. Only p50-65 at c30 beats its shuffles (+5.8, one cell of 12).
  READ: the 09-17 Phase-2 result (76 bot candidates, option ROE) does not carry to the underlying on the generic
  crossover; if anything Phase 2 is a WORSE moment for strong flow. No holdout warranted.

    python -X utf8 explore_phase2_rungs.py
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
from check_ema_phase import ema_map, mirror                        # noqa: E402
from directional_flow_backtester import triggers_for                # noqa: E402

CACHE = os.path.join(ROOT, "_ema_stack_cache")
TICKERS = ["SPY", "QQQ", "IWM", "META", "NVDA", "MSFT", "AVGO", "GLD", "SMH"]
START, END = dt.date(2024, 8, 20), dt.date(2026, 8, 21)
RUNGS = [0, 50, 65, 80, 90, 95, 101]
RUNG_LAB = ["<p50", "p50-65", "p65-80", "p80-90", "p90-95", ">=p95"]
HS = (15, 30)
rng = np.random.default_rng(20261210)
RULE_TK = {"META LOWVOL PUT": "META", "MSFT CHOP PUT": "MSFT", "NVDA LOWVOL PUT": "NVDA", "SPY CHOP CALL": "SPY",
           "QQQ HIVOL CALL": "QQQ", "IWM HIVOL CALL": "IWM", "AVGO HIVOL PUT": "AVGO", "GLD amp1 CALL": "GLD",
           "SMH LOWVOL PUT": "SMH"}


def bars(tk):
    import polars as pl
    d = pl.read_parquet(f"historical/{tk}.parquet", columns=["start_time", "high", "low", "close"]).to_pandas()
    et = pd.to_datetime(d["start_time"], utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None)
    d["date"] = et.dt.date
    d["mod"] = (et.dt.hour * 60 + et.dt.minute).astype(int)
    d = d[(d["mod"] >= 570) & (d["mod"] < 960)]
    out = {}
    for day, g in d.groupby("date"):
        g = g.sort_values("mod")
        out[day] = (g["mod"].to_numpy(), g["high"].to_numpy(float), g["low"].to_numpy(float), g["close"].to_numpy(float))
    return out


def rung_pct(trigs):
    """percentile of |cum flow| among the ticker's crossovers in the trailing 60 calendar days, strictly earlier days."""
    trigs = sorted(trigs, key=lambda t: t["ts"])
    days = np.array([pd.Timestamp(t["date"]).value for t in trigs])
    flows = np.array([t["abs_flow"] for t in trigs])
    win = 60 * 86_400_000_000_000
    for i, t in enumerate(trigs):
        lo = np.searchsorted(days, days[i] - win, side="left")
        hi = np.searchsorted(days, days[i], side="left")
        hist = flows[lo:hi]
        t["pct"] = 100 * float((hist <= flows[i]).mean()) if len(hist) >= 30 and days[i] - days[0] >= win else np.nan
    return trigs


def build():
    flow = pd.read_parquet("flow_1m_netprem.parquet")
    flow = flow[flow.underlying_symbol.isin(TICKERS) & (flow.date >= START - dt.timedelta(days=90)) & (flow.date <= END)]
    seen = pd.read_parquet("_ema_phase.parquet")
    seen = seen[seen.phase == 2]
    seen_keys = {(RULE_TK[r], pd.Timestamp(d).date()) for r, d in zip(seen.rule, seen.date)}
    rows = []
    for tk in TICKERS:
        print(f"  {tk} ...", flush=True)
        trigs = rung_pct(triggers_for(flow, tk))
        B = bars(tk)
        E = ema_map(tk)
        for t in trigs:
            day = t["date"]
            if not (START <= day <= END) or not np.isfinite(t["pct"]):
                continue
            ts = pd.Timestamp(t["ts"])
            mod = ts.hour * 60 + ts.minute
            if not (9 * 60 + 35 <= mod <= 15 * 60) or day not in B or day not in E:
                continue
            mods, hi, lo, cl = B[day]
            i = np.searchsorted(mods, mod)
            if i >= len(mods) or mods[i] != mod or i < 20:
                continue
            emods, codes = E[day]
            k = np.searchsorted(emods, mod)
            if k >= len(emods) or emods[k] != mod:
                continue
            up = t["dir"] == "CALL"
            ph = mirror(int(codes[k]), up)
            if ph < 0:
                continue
            r = np.diff(np.log(cl[max(0, i - 60):i + 1]))
            sg = float(np.std(r)) if len(r) >= 20 else np.nan
            if not np.isfinite(sg) or sg <= 0:
                continue
            P = cl[i]
            s = 1 if up else -1
            row = dict(tk=tk, day=day, mod=mod, dir=t["dir"], pct=t["pct"], phase=ph, seen=(tk, day) in seen_keys)
            for H in HS:
                b = sg * np.sqrt(H)
                j1 = min(len(mods), i + 1 + H)
                if mods[min(j1, len(mods)) - 1] < mod + H - 1 or j1 - (i + 1) < H * 0.8:
                    row[f"c{H}"] = np.nan
                    continue
                hu = np.where(hi[i + 1:j1] >= P * np.exp(b))[0]
                hd = np.where(lo[i + 1:j1] <= P * np.exp(-b))[0]
                fu = hu[0] if len(hu) else 10**6
                fd = hd[0] if len(hd) else 10**6
                if fu == fd:
                    row[f"c{H}"] = np.nan                           # neither (timeout) or both in one minute
                else:
                    row[f"c{H}"] = float((fu < fd) == up)
                row[f"m{H}"] = 1e4 * s * np.log(cl[j1 - 1] / P)
            rows.append(row)
    D = pd.DataFrame(rows)
    D["rung"] = pd.cut(D.pct, RUNGS, right=False, labels=RUNG_LAB)
    D.to_pickle(os.path.join(CACHE, "phase2_rungs_all.pkl"))       # BOTH halves on disk; only odd months are read here
    return D


def gap(S, col):
    """CONT share of phase 2 minus the other phases, pts (decided events)."""
    x = S.dropna(subset=[col])
    a, b = x[x.phase == 2][col], x[x.phase != 2][col]
    if len(a) < 10 or len(b) < 10:
        return np.nan
    return 100 * (a.mean() - b.mean())


def boot_gap(S, col, n=1000):
    x = S.dropna(subset=[col])
    g = {d: v for d, v in x.groupby("day")}
    days = list(g)
    out = []
    for _ in range(n):
        pick = pd.concat([g[days[j]] for j in rng.integers(0, len(days), len(days))])
        out.append(gap(pick, col))
    return np.nanpercentile(out, [2.5, 97.5])


def shuffle_gap(S, col, n=200):
    x = S.dropna(subset=[col]).copy()
    keys = x.groupby(["tk", "day"]).indices
    out = []
    ph = x.phase.to_numpy()
    for _ in range(n):
        p2 = ph.copy()
        for idx in keys.values():
            p2[idx] = rng.permutation(p2[idx])
        out.append(100 * (x[col].to_numpy()[p2 == 2].mean() - x[col].to_numpy()[p2 != 2].mean()))
    return np.array(out)


def report(D):
    O = D[D.day.map(lambda d: d.month % 2 == 1)]
    print(f"ODD months: {len(O)} flow crossovers, {O.day.nunique()} days, {O.tk.nunique()} tickers; Phase 2 "
          f"{100 * (O.phase == 2).mean():.1f}% of them; SEEN ticker-days {O.seen.mean() * 100:.1f}%")
    print("phase mix (%): " + ", ".join(f"{p}: {100 * (O.phase == p).mean():.1f}" for p in range(5)))
    for col in ("c15", "c30"):
        print(f"\n{'=' * 104}\nTRUTH {col} (CONT share of decided, %): Phase 2 vs the other phases, by flow rung\n{'=' * 104}")
        rows = []
        for lab in RUNG_LAB:
            S = O[O.rung == lab]
            x = S.dropna(subset=[col])
            g = gap(S, col)
            lo, hi = boot_gap(S, col, 500)
            sh = shuffle_gap(S, col, 200)
            rows.append(dict(rung=lab, n=len(x), n_p2=int((x.phase == 2).sum()), cont_all=100 * x[col].mean(),
                             cont_p2=100 * x[x.phase == 2][col].mean(), gap=g, lo=lo, hi=hi,
                             shuffle95=np.percentile(sh, 95), shuffle5=np.percentile(sh, 5),
                             p_vs_shuffle=float(np.mean(sh >= g))))
        T = pd.DataFrame(rows)
        print(T.round(2).to_string(index=False))
        ok = T.dropna(subset=["gap"])
        w = ok.n_p2.to_numpy()
        xr = np.arange(len(ok))
        slope = np.polyfit(xr, ok.gap.to_numpy(), 1, w=np.sqrt(w))[0] if len(ok) >= 3 else np.nan
        print(f"  dose-response: Phase-2 gap vs rung, weighted slope {slope:+.2f} pts per rung "
              f"(+ = the gap grows with flow strength)")
        for lab, m in (("rungs >= p65 (the bot's gates)", O.pct >= 65), ("rungs < p65", O.pct < 65)):
            S = O[m]
            lo, hi = boot_gap(S, col, 500)
            sh = shuffle_gap(S, col, 200)
            g = gap(S, col)
            print(f"  {lab}: gap {g:+.2f} [{lo:+.2f}, {hi:+.2f}], shuffle 95th {np.percentile(sh, 95):+.2f} "
                  f"(p {np.mean(sh >= g):.3f})")
        S = O[(O.pct >= 65) & ~O.seen]
        print(f"  rungs >= p65 WITHOUT the seen ticker-days: gap {gap(S, col):+.2f} (n {S[col].notna().sum()}, "
              f"Phase 2 {int(((S.phase == 2) & S[col].notna()).sum())})")
        for lab in (">=p95", "p90-95"):
            S = O[O.rung == lab]
            per = S.dropna(subset=[col]).groupby("phase")[col].agg(["mean", "size"])
            print(f"  {lab} by phase: " + ", ".join(f"P{p} {100 * r['mean']:.1f}% (n {int(r['size'])})" for p, r in per.iterrows()))
    print("\n-- by ticker group, rungs >= p65, c15 gap: " + ", ".join(
        f"{g}: {gap(O[(O.pct >= 65) & O.tk.isin(t)], 'c15'):+.1f}" for g, t in
        (("index ETFs", ["SPY", "QQQ", "IWM"]), ("single names + GLD/SMH", ["META", "NVDA", "MSFT", "AVGO", "GLD", "SMH"]))))


def main():
    os.makedirs(CACHE, exist_ok=True)
    p = os.path.join(CACHE, "phase2_rungs_all.pkl")
    D = pd.read_pickle(p) if os.path.exists(p) and "--rebuild" not in sys.argv else build()
    report(D)


if __name__ == "__main__":
    main()
