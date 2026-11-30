"""
check_signed_clusters_forward.py -- FORWARD TEST, LOCKED 2026-11-29 (user: "Yes, lock the forward signed-cluster test").
Never retune; any changed parameter = a new test with a new start date.

CLAIM (explore_signed_clusters, 11-29, exploratory on SEEN events): rejection-setup levels (check_rejection_levels:
Trader Dale's strong move -> sharp reversal -> the calendar-week volume node at the turn -> level at the zone's start)
behave differently by the TRUE aggressor delta traded inside the zone during the turn:
  ABSORPTION (delta AGAINST the reversal: aggressors absorbed by passive orders) held at touch 1 73% vs a random walk's
  65% (n 33); INITIATIVE (delta WITH the reversal) 44% vs 57% (n 45). User's reading: positions opened in an absorbed turn
  are defended on the return; aggressors' positions in an initiative turn bail out.

DATA (Databento can't be refreshed -- account locked 11-29 -- so bars come from the UW tape the box collects daily):
  1-minute bars per product rebuilt from UW's futures tape: RTH 09:25-16:00 from lake/silver/futures-1s (per second:
  open / high / low / close of the last price, volume = buy + sell + other), the rest from lake/silver/futures-overnight-1m
  (per minute OHLC, buy, sell, other). Front contract as UW tags it (sym); blocks excluded (as the tape). Sync the box's
  lake/silver/futures-1s + futures-overnight-1m to the PC before scoring.
  Every other definition is check_rejection_levels' (turns, ADR, turn RVOL, calendar-week profile node with the 70% zone,
  level / far edge, touches 1 and 2 over a calendar week, D = 0.10 ADR, B = 0.02 ADR, the 50-path random walk) and
  explore_signed_clusters' cluster delta (RTH: seconds whose last price is in the zone band; other minutes: the minute's
  delta x the share of its range in the band; signed by the turn; kept if true data covers >= 80% of the window).
EVENTS: ES, NQ, RTY levels with t_r on or after 2026-11-30 00:00 ET whose calendar week is complete in the data.
  (Turn-volume baselines and ADR use the tape bars from 2026-07-27 on.)
F1 PRIMARY  touch 1: (ABSORPTION HOLD - its random walk) - (INITIATIVE HOLD - its random walk) > 0.
F2 / F3     ABSORPTION HOLD - random walk > 0;  INITIATIVE HOLD - random walk < 0  (reported with F1).
STATS  pooled over the three products; 95% CI by resampling CALENDAR WEEKS of t_r (2,000).
READS  --status any time (counts only). INTERIM at >= 60 signed levels with touch 1 resolved: descriptive, no stopping.
  FINAL at >= 150 resolved, or 2027-09-30 whichever comes first: PASS = F1 > 0 with its CI above 0.
  A PASS earns a viewer display (signed level lines), not a trading rule.
PARITY (at lock, on the 2026-07-28 .. 11-25 overlap): the tape bars vs Databento's -- printed by --parity and recorded
  in the RUN LOG below; the forward test does not depend on it, it documents the bar source.

RUN LOG
  2026-11-29 LOCK, parity (2026-07-28 .. 11-25): tape bars vs Databento -- ES / NQ / RTY ~119k common minutes, close
    diff median 0.00 bp, volume ratio 1.01; the only mismatches (1.6% of ES minutes, > 5 bp) are 09-14 / 09-15, the
    September roll (UW switched contract on a different day; the tape's contract change is a segment boundary, so
    nothing spans it). Signed levels from tape bars: ES 30, NQ 23, RTY 40 (Databento-bar exploratory: 35 / 28 / 38).

    python check_signed_clusters_forward.py --parity
    python check_signed_clusters_forward.py --status
    python check_signed_clusters_forward.py --score
"""
from __future__ import annotations

import datetime as dt
import glob
import os
import sys

import numpy as np
import polars as pl

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import check_rejection_levels as R                                # noqa: E402
import explore_signed_clusters as X                               # noqa: E402

START = "2026-11-30"
BASE_FROM = "2026-07-27"
INTERIM_N, FINAL_N, FINAL_DATE = 60, 150, "2027-09-30"


def tape_bars(prod):
    """1-minute bars from the UW tape (RTH per second + overnight per minute), as check_rejection_levels.load's dict."""
    parts = []
    for p in sorted(glob.glob(f"lake/silver/futures-1s/date=*/{prod}.parquet")):
        d = p.split("date=")[1][:10]
        if d < BASE_FROM:
            continue
        x = pl.read_parquet(p).filter(pl.col("last").is_not_null()).with_columns(m=pl.col("sec") // 60)
        g = (x.sort("sec").group_by("m", maintain_order=True)
             .agg(o=pl.col("last").first(), h=pl.col("last").max(), l=pl.col("last").min(), c=pl.col("last").last(),
                  v=(pl.col("buy") + pl.col("sell") + pl.col("other")).sum(), sym=pl.col("sym").last()))
        base = int(np.datetime64(d, "m").astype(int))
        parts.append(g.with_columns(t=pl.col("m") + base).select("t", "o", "h", "l", "c", "v", "sym"))
    for p in sorted(glob.glob(f"lake/silver/futures-overnight-1m/date=*/{prod}.parquet")):
        if p.split("date=")[1][:10] < BASE_FROM:
            continue
        x = pl.read_parquet(p)
        ts = x["minute"]
        if getattr(ts.dtype, "time_zone", None):
            ts = ts.dt.convert_time_zone("America/New_York").dt.replace_time_zone(None)
        t = ts.cast(pl.Int64) // 60_000_000 if ts.dtype == pl.Datetime("us") else ts.dt.epoch("ms") // 60_000
        parts.append(pl.DataFrame({"t": t, "o": x["open"], "h": x["high"], "l": x["low"], "c": x["close"],
                                   "v": (x["buy"].fill_null(0) + x["sell"].fill_null(0) + x["other"].fill_null(0)).cast(pl.Float64),
                                   "sym": x["sym"]}))
    y = pl.concat([q.with_columns(pl.col("v").cast(pl.Float64), pl.col("t").cast(pl.Int64)) for q in parts])
    y = y.unique(subset=["t"], keep="first").sort("t").filter(pl.col("h") >= pl.col("l"))
    syms = {s: i for i, s in enumerate(sorted(set(y["sym"].to_list())))}
    return dict(t=y["t"].to_numpy(), o=y["o"].to_numpy(), h=y["h"].to_numpy(), l=y["l"].to_numpy(), c=y["c"].to_numpy(),
                v=y["v"].to_numpy(), iid=np.array([syms[s] for s in y["sym"].to_list()]))


def events(prod, D, since, until=None, rng=None):
    seg, adr, B = R.prepare(D)
    tape = X.Tape(prod)
    out = []
    last_t = int(D["t"][-1])
    for p, r, side, A in R.turns(B, adr):
        lv = R.level_for(D, seg, B, p, r, side, A)
        if lv is None:
            continue
        L, F, rv, end, t_r = lv
        d = X.day_of(t_r)
        if d < since or (until and d > until) or t_r + R.WEEK > last_t:
            continue
        i0, i1 = B["a"][max(p - 2, 0)], B["b"][min(p + 2, r)]
        dl, cov = X.cluster_delta(tape, D, i0, i1, min(L, F), max(L, F))
        if cov < 0.8:
            continue
        j0 = end
        j1 = min(int(np.searchsorted(D["t"], t_r + R.WEEK, side="right")), int(np.searchsorted(seg, seg[end - 1], side="right")))
        if j1 - j0 < 60:
            continue
        r1, r2 = R.touch_outcomes(D["h"][j0:j1][None, :], D["l"][j0:j1][None, :], L, F, side, 0.10 * A, 0.02 * A)
        nh, nl = R.null_paths(D, j0, j1, rng)
        n1, n2 = R.touch_outcomes(nh, nl, L, F, side, 0.10 * A, 0.02 * A)
        out.append(dict(prod=prod, d=d, week=int(t_r // (7 * 1440)), sd=dl * side, rv=rv, r1=int(r1[0]), r2=int(r2[0]), n1=n1, n2=n2))
    return out


def rate(v):
    v = [x for x in v if x >= 0]
    return sum(v), len(v)


def f_stats(E, idx=None):
    EE = E if idx is None else [E[i] for i in idx]
    def ex(g):
        rh, rn = rate([e["r1"] for e in g]); nh, nn = rate([x for e in g for x in e["n1"]])
        return (rh / rn - nh / nn) * 100 if rn and nn else np.nan
    a = ex([e for e in EE if e["sd"] < 0]); i = ex([e for e in EE if e["sd"] > 0])
    return dict(F1=a - i, F2=a, F3=i)


def main():
    rng = np.random.default_rng(20261130)
    if "--parity" in sys.argv:
        for prod in ("ES", "NQ", "RTY"):
            T = tape_bars(prod)
            Dd = R.load(prod)
            lo = int(np.datetime64("2026-07-28", "m").astype(int)); hi = int(np.datetime64("2026-11-26", "m").astype(int))
            k = np.isin(T["t"], Dd["t"]) & (T["t"] >= lo) & (T["t"] < hi)
            j = np.searchsorted(Dd["t"], T["t"][k])
            dc = np.abs(T["c"][k] - Dd["c"][j]) / Dd["c"][j] * 1e4
            vr = T["v"][k].sum() / Dd["v"][j].sum()
            ev_t = events(prod, T, "2026-07-28", "2026-11-25", rng)
            print(f"{prod}: {k.sum():,} common minutes | close diff median {np.median(dc):.2f} bp, p99 {np.percentile(dc, 99):.2f} bp | "
                  f"tape volume / Databento {vr:.2f} | signed levels from TAPE bars {len(ev_t)} "
                  f"(absorption {sum(e['sd'] < 0 for e in ev_t)})")
        return
    rows = []
    for prod in ("ES", "NQ", "RTY"):
        rows += events(prod, tape_bars(prod), START, None, rng)
    res = [e for e in rows if e["r1"] >= 0]
    print(f"forward since {START}: {len(rows)} signed levels, {len(res)} with touch 1 resolved "
          f"(absorption {sum(e['sd'] < 0 for e in res)}, initiative {sum(e['sd'] > 0 for e in res)}); interim at {INTERIM_N}, final at {FINAL_N} or {FINAL_DATE}")
    if "--score" not in sys.argv:
        return
    final = len(res) >= FINAL_N or dt.date.today().isoformat() >= FINAL_DATE
    if len(res) < INTERIM_N and not final:
        sys.exit(f"too early: {len(res)} resolved, the interim read is at {INTERIM_N}")
    s = f_stats(res)
    weeks = np.array([e["week"] for e in res]); uw = np.unique(weeks); by = {w: np.flatnonzero(weeks == w) for w in uw}
    bs = [f_stats(res, np.concatenate([by[w] for w in rng.choice(uw, len(uw))])) for _ in range(2000)]
    for k in ("F1", "F2", "F3"):
        lo, hi = np.nanpercentile([b[k] for b in bs], [2.5, 97.5])
        print(f"  {k} {s[k]:+.1f} pts [{lo:+.1f}, {hi:+.1f}]")
    lo1 = np.nanpercentile([b["F1"] for b in bs], 2.5)
    print(("FINAL: " + ("PASS" if s["F1"] > 0 and lo1 > 0 else "FAIL")) if final else "INTERIM (descriptive, no stopping)")


if __name__ == "__main__":
    main()
