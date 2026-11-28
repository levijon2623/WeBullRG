"""
check_stage2.py -- PRE-REGISTRATION (locked 2026-11-28, before any outcome below is computed): direction persistence,
opening-range pokes and pre-market levels in the morning stages (user, 2026-11-28: "lock the pre-registration as
drafted, anyway we can tie in overnight levels though?").

CONTEXT. explore_stage2.py: the opening's excess movement fades on a CLOCK-TIME curve (realized vs the ATM 0DTE's flat
rate ~1.8x SPY at 09:30 -> 1.0 by ~11:15; QQQ / IWM later); no per-day "Shootout end" marks a regime boundary
(explore_shootout_redef: confirmation FAIL). So every anchor here is CLOCK TIME. Already tested elsewhere and not
re-asked: plain ORB breakouts (drift only), volume-profile levels, gamma magnets, the overnight-extreme REVISIT
(check_overnight, 11-25).

DATA. lake/silver/ext-1m: SPY / QQQ / IWM 1-minute candles, RTH ('r') and pre-market ('pr'), 2023-11 .. ; prior close =
the prior session's 15:59 RTH close. Dealer gamma = spot-exposures-1m gamma_per_one_percent_move_oi at 09:50 (sign).
SAMPLES. DISCOVERY = odd calendar months, run first, may be read freely; HOLDOUT = even calendar months, scored ONCE
after the discovery read, no change in between except documented deviations written into this header BEFORE the
holdout. Sessions: full trading days only (no half days), ticker needs >= 380 RTH minutes and a pre-market range.
Inference: day-block bootstrap 95% intervals (2,000); nulls must centre on 0 (checked and printed); Benjamini-Hochberg
across all primary tests below (H4a, H4b, H5a, H5b, H5c, H6 x 3 tickers = 18) at q 0.10 on the holdout.

H4  DIRECTION PERSISTENCE (per ticker)
  H4a  stage-2 drift: Spearman IC of r(10:00 -> 11:15) vs r(11:15 -> 15:59) > 0.
  H4b  Gao-Han-Li-Zhou (2018) "market intraday momentum": IC of r(prior close -> 10:00) vs r(15:30 -> 15:59) > 0.
  (r = log return of 1-minute closes at those minutes; 15:59 = the RTH close.)
  NULL: the same IC on random walks -- each session's own 1-minute RTH returns SHUFFLED in time (keeps the day's
  volatility and fat tails, removes order), 200 shuffles per session -> null IC distribution; must centre on 0.
  PASS: discovery IC > 0 AND holdout IC > 0 with the 95% interval above 0 AND BH q < 0.10.

H5  OPENING-RANGE POKES (per ticker). OR = the high / low of the 1-minute CLOSES 09:30 - 09:44.
  EVENT: the first 1-minute close strictly beyond the OR between 09:50 and 10:15 (one event per session at most; side
  = up / down). FAIL = a 1-minute close back inside the OR within the next 10 minutes.
  H5a  FAIL rate exceeds the random-walk null: for each event session, the session's 09:30 - 10:30 1-minute returns
       shuffled (200x) rebuild a path from the 09:30 close; the null FAIL rate = mean over shuffles of (event and fail) /
       (event), pooled. Statistic = actual FAIL rate - null FAIL rate > 0.
  H5b  FAIL rate in POSITIVE dealer gamma (sign at 09:50) minus FAIL rate in negative > 0.
  H5c  PRE-MARKET SWEEP (added for the overnight levels): pre-market range = high / low of the 1-minute CLOSES 04:00 -
       09:29 (closes, not highs / lows: the first pre-market prints are wild). An up-poke SWEEPS when its event close is
       above the pre-market high (down-poke: below the pre-market low). FAIL rate of sweeping pokes minus non-sweeping
       pokes > 0.
  Secondary (descriptive, not in BH): OR = 09:30 - 09:59 with the event window 10:05 - 10:30; fails within 5 / 20 min.
  PASS (each): discovery > 0 AND holdout > 0 with the 95% interval above 0 AND BH q < 0.10.

H6  PRE-MARKET LEVELS IN STAGE 2 (per ticker). Levels = the pre-market high and low (closes, as H5c).
  At 10:00 note which side of each level the price is on. EVENT = the first 1-minute close on the OTHER side of a level
  between 10:00 and 11:15 (each level at most once per session). REJECT = a close back on the original side within 10
  minutes. Statistic = REJECT rate minus the random-walk null's (same shuffle construction, 10:00 - 11:30 returns,
  same levels, same rules), pooled over both levels > 0.
  PASS: discovery > 0 AND holdout > 0 with the 95% interval above 0 AND BH q < 0.10.

DISCOVERY READ 2026-11-28 (odd months, 384 sessions). NOTE before the holdout (no rule change): the H4a shuffle null
centres at -0.03 .. -0.05, not 0 -- shuffling keeps each day's total return, so a large 10:00-11:15 segment mechanically
leaves less for 11:15-close. The bias is in the null only; the registered PASS compares the IC with 0, as written.
H4b / H5a / H6 nulls and the H5b / H5c label shuffles centre within noise (printed).
Discovery > 0 (eligible on the holdout): SPY / QQQ / IWM H5B, QQQ H6, IWM H4A, IWM H4B. All others are out.

HOLDOUT RESULT (run once, 2026-11-28, even months, 371 sessions): ALL 18 FAIL. Eligible ones: H5B SPY +1.5 pts
[-10.6, +13.5], QQQ +8.9 [-2.7, +20.4] q 0.35, IWM +2.7 [-17.9, +22.6] (27 positive-gamma events); QQQ H6 -4.9; IWM H4A
+0.055 [-0.06, +0.16], H4B -0.033. The discovery REVERSALS: H4 flipped back to positive on the holdout (noise); H5C stayed
negative (-5.8 / -10.6 / -7.2) but a random walk shows the same gap (-8.7 / -9.7 / -6.6 pts, scratch sweep_geometry):
sweeping pokes are the ones that went further past the range -- geometry, not a lead. Spent; never retune.

What a PASS would mean: a measurable tendency, display / forward-paper only -- no live rule changes from this file.
ES overnight (futures-overnight-1m) is NOT used: ~4 months only; a futures version can be registered when it has a year.

    python check_stage2.py --discovery      (odd months; may be read and discussed)
    python check_stage2.py --holdout        (even months; ONCE)
"""
# =====================================================================================================================
# SCORING CODE (written 2026-11-28 AFTER the text above was committed in 6e9c25c, to that text; the text is unchanged).
# IMPLEMENTATION NOTES (choices the text left open, fixed here before any outcome was read):
#   * minute m = the 1-minute bar starting at m; "close at 10:00" = that bar's close. RTH bars 570 (09:30) .. 959 (15:59).
#   * prior close = the previous lake session's 15:59 close (the lake is continuous; a missing day drops the pair).
#   * H4 shuffle: the gap part (prior close -> 09:30 close) is kept; the RTH 1-minute returns 571 .. 959 are shuffled.
#   * p for BH = one-sided day-block bootstrap: (1 + #{boot <= 0}) / (B + 1) for every statistic.
#   * pooled null rates (H5a, H6): each session's null counts are summed over its 200 shuffles and pooled as a ratio of
#     sums (the same quantity in expectation as the mean over shuffles of the pooled rate; it lets the bootstrap resample
#     days). The H5a / H6 bootstraps use 1,000 resamples (the per-day loops are slow); the others 2,000.
#   * "back inside the OR" = a close with OR low <= close <= OR high. Level sides use strict inequalities; a close exactly
#     on a level is "not on the other side". Dealer gamma exists from 2024-08-20: H5b uses those sessions only.
#   * null-centre checks printed: H4 = mean IC of the shuffled sessions (and of the first 50 as pseudo-actuals);
#     H5a / H6 = one shuffled path per session scored as if real, minus the null rate; H5b / H5c = labels shuffled across
#     event sessions (mean of 200).
import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import polars as pl

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
LAKE = os.path.join(ROOT, "lake", "silver")
TKS = ("SPY", "QQQ", "IWM")
NSH, NB = 200, 2000


def mod(col):
    return pl.col(col).dt.hour().cast(pl.Int32) * 60 + pl.col(col).dt.minute().cast(pl.Int32)


def load(d, tk):
    p = os.path.join(LAKE, "ext-1m", f"date={d}", f"{tk}.parquet")
    if not os.path.exists(p):
        return None
    a = pl.read_parquet(p).with_columns(m=mod("minute"))
    r = a.filter(pl.col("market_time") == "r").sort("m")
    pr = a.filter(pl.col("market_time") == "pr")
    if r.height < 380 or pr.height < 30:
        return None
    c = np.full(390, np.nan)
    for m, v in zip(r["m"].to_list(), r["close"].to_list()):
        if 570 <= m <= 959:
            c[m - 570] = v
    if not np.isfinite(c[0]):
        return None
    for i in range(1, 390):                          # forward-fill the odd missing minute
        if not np.isfinite(c[i]):
            c[i] = c[i - 1]
    g = None
    ep = os.path.join(LAKE, "spot-exposures-1m", f"date={d}", f"{tk}.parquet")
    if os.path.exists(ep):
        e = (pl.read_parquet(ep).with_columns(t=pl.col("start_time").dt.convert_time_zone("America/New_York"))
             .with_columns(mm=mod("t")).filter(pl.col("mm") <= 590).sort("mm"))
        if e.height and e["gamma_per_one_percent_move_oi"][-1] is not None:
            g = float(e["gamma_per_one_percent_move_oi"][-1])
    return dict(c=c, pmh=float(pr["close"].max()), pml=float(pr["close"].min()), g=g)


def rank(x):
    return np.argsort(np.argsort(x)).astype(float)


def spearman(a, b):
    return float(np.corrcoef(rank(a), rank(b))[0, 1]) if len(a) > 5 else np.nan


def poke(c, or_end=584, w0=590, w1=615, within=10):
    """(side, fail, minute, close) of the first close beyond the 09:30 .. or_end close range in [w0, w1]; None if none."""
    hi, lo = c[:or_end - 569].max(), c[:or_end - 569].min()
    for m in range(w0, w1 + 1):
        x = c[m - 570]
        if x > hi or x < lo:
            nxt = c[m - 569:min(m - 569 + within, 390)]
            return (1 if x > hi else -1), bool(np.any((nxt >= lo) & (nxt <= hi))), m, x
    return None


def level_events(c, levels, w0=601, w1=675, within=10):
    """per level: (event, reject) -- the first close on the other side of the level (side taken at 10:00) in [w0, w1]."""
    out = []
    ref = c[600 - 570]
    for L in levels:
        if ref == L:
            continue
        above = ref > L
        ev = rej = False
        for m in range(w0, w1 + 1):
            x = c[m - 570]
            if (above and x < L) or (not above and x > L):
                ev = True
                nxt = c[m - 569:min(m - 569 + within, 390)]
                rej = bool(np.any(nxt > L)) if above else bool(np.any(nxt < L))
                break
        out.append((ev, rej))
    return out


def shuffled(c, i0, i1, rng, n):
    """n paths: c with the 1-minute log returns of indices (i0, i1] permuted, rebuilt from c[i0]; the rest unchanged."""
    r = np.diff(np.log(c[i0:i1 + 1]))
    P = rng.permuted(np.tile(r, (n, 1)), axis=1)
    out = np.tile(c, (n, 1))
    out[:, i0 + 1:i1 + 1] = c[i0] * np.exp(np.cumsum(P, axis=1))
    return out


def session(args):
    """everything one session-ticker contributes (actual + its own shuffles)."""
    d, tk, prev_close, seed = args
    x = load(d, tk)
    if x is None or prev_close is None:
        return None
    c = x["c"]
    rng = np.random.default_rng(seed)
    row = dict(d=d, tk=tk, g=x["g"])
    # H4: index = minute - 570 (10:00 -> 30, 11:15 -> 105, 15:30 -> 360, 15:59 -> 389)
    row["h4a"] = (np.log(c[105] / c[30]), np.log(c[389] / c[105]))
    row["h4b"] = (np.log(c[30] / prev_close), np.log(c[389] / c[360]))
    S = shuffled(c, 0, 389, rng, NSH)
    row["h4a_null"] = np.c_[np.log(S[:, 105] / S[:, 30]), np.log(S[:, 389] / S[:, 105])]
    row["h4b_null"] = np.c_[np.log(S[:, 30] / prev_close), np.log(S[:, 389] / S[:, 360])]
    # H5: OR 09:30-09:44, events 09:50-10:15; null shuffles 09:30-10:30 returns
    pk = poke(c)
    row["poke"] = None if pk is None else dict(side=pk[0], fail=pk[1], m=pk[2],
                                               sweep=bool(pk[3] > x["pmh"]) if pk[0] > 0 else bool(pk[3] < x["pml"]))
    S5 = shuffled(c, 0, 60, rng, NSH)
    ev = fl = 0
    for k in range(NSH):
        q = poke(S5[k])
        if q:
            ev += 1
            fl += q[1]
    row["poke_null"] = (ev, fl)
    q = poke(S5[0])
    row["poke_pseudo"] = None if q is None else q[1]
    row["poke_sec"] = {w: (lambda q2: None if q2 is None else q2[1])(poke(c, or_end=599, w0=605, w1=630, within=w))
                       for w in (5, 10, 20)}
    # H6: pre-market high / low, events 10:00-11:15; null shuffles 10:00-11:30 returns
    lv = (x["pmh"], x["pml"])
    row["lvl"] = level_events(c, lv)
    S6 = shuffled(c, 30, 120, rng, NSH)
    ev = rj = 0
    for k in range(NSH):
        for e_, r_ in level_events(S6[k], lv):
            ev += e_
            rj += bool(r_ and e_)
    row["lvl_null"] = (ev, rj)
    row["lvl_pseudo"] = level_events(S6[0], lv)
    return row


def boot(days, f, rng, nb=NB):
    """day-block bootstrap of f(index array) -> (point, lo, hi, one-sided p of <= 0)."""
    ud = np.unique(days)
    ix = {u: np.where(days == u)[0] for u in ud}
    b = []
    for _ in range(nb):
        v = f(np.concatenate([ix[u] for u in rng.choice(ud, len(ud))]))
        if np.isfinite(v):
            b.append(v)
    b = np.array(b)
    return f(np.arange(len(days))), np.percentile(b, 2.5), np.percentile(b, 97.5), (1 + np.sum(b <= 0)) / (len(b) + 1)


def bh(ps):
    ps = np.asarray(ps, float)
    o = np.argsort(ps)
    q = np.empty_like(ps)
    run = 1.0
    for k, i in reversed(list(enumerate(o, 1))):
        run = min(run, ps[i] * len(ps) / k)
        q[i] = run
    return q


def score(rows, label):
    rng = np.random.default_rng(2026)
    res = []
    print(f"######## {label}: {len({r['d'] for r in rows})} sessions ({min(r['d'] for r in rows)} .. {max(r['d'] for r in rows)})")
    for tk in TKS:
        R = [r for r in rows if r["tk"] == tk]
        days = np.array([r["d"] for r in R])
        print(f"\n== {tk}: {len(R)} sessions")
        for h in ("h4a", "h4b"):
            A = np.array([r[h] for r in R])
            NUL = np.stack([r[h + "_null"] for r in R])
            pt, lo, hi, p = boot(days, lambda i: spearman(A[i, 0], A[i, 1]), rng)
            nulls = [spearman(NUL[:, k, 0], NUL[:, k, 1]) for k in range(NSH)]
            print(f"  {h.upper()} IC {pt:+.3f} [{lo:+.3f}, {hi:+.3f}]  p {p:.3f} | shuffle-null IC mean {np.mean(nulls):+.3f} "
                  f"(sd {np.std(nulls):.3f})")
            res.append((f"{tk} {h.upper()}", pt, lo, hi, p))
        E = [r for r in R if r["poke"]]
        pos = {d: i for i, d in enumerate(days)}

        def counts(i):
            cnt = np.zeros(len(R))
            np.add.at(cnt, i, 1)
            return cnt
        ef = np.array([(1, r["poke"]["fail"]) if r["poke"] else (0, 0) for r in R], float)
        nn = np.array([r["poke_null"] for r in R], float)

        def h5a(i):
            w = counts(i)
            e_, f_ = (ef * w[:, None]).sum(0)
            ne, nf = (nn * w[:, None]).sum(0)
            return f_ / e_ - nf / ne if e_ and ne else np.nan
        pt, lo, hi, p = boot(days, h5a, rng, 1000)
        act = ef[:, 1].sum() / ef[:, 0].sum()
        nr = nn[:, 1].sum() / nn[:, 0].sum()
        ps = [r["poke_pseudo"] for r in R if r["poke_pseudo"] is not None]
        print(f"  H5A pokes {len(E)} ({len(E) / len(R) * 100:.0f}% of sessions): FAIL {act * 100:.1f}% vs random walk {nr * 100:.1f}% "
              f"-> {pt * 100:+.1f} pts [{lo * 100:+.1f}, {hi * 100:+.1f}]  p {p:.3f} | pseudo-actual {(np.mean(ps) - nr) * 100:+.1f} pts")
        res.append((f"{tk} H5A", pt, lo, hi, p))
        for h, lab_of, nm in (("H5B", lambda r: None if r["g"] is None else r["g"] > 0, "positive vs negative gamma"),
                              ("H5C", lambda r: r["poke"]["sweep"], "sweeping the pre-market extreme vs not")):
            EE = [r for r in E if lab_of(r) is not None]
            lab = np.array([lab_of(r) for r in EE], bool)
            fl = np.array([r["poke"]["fail"] for r in EE], float)
            dd = np.array([r["d"] for r in EE])

            def f(i, lab=lab, fl=fl):
                a, b = fl[i][lab[i]], fl[i][~lab[i]]
                return a.mean() - b.mean() if len(a) and len(b) else np.nan
            pt, lo, hi, p = boot(dd, f, rng)
            shuf = np.mean([(lambda L: fl[L].mean() - fl[~L].mean())(rng.permutation(lab)) for _ in range(200)])
            print(f"  {h} {nm}: n {lab.sum()} / {(~lab).sum()}, FAIL {fl[lab].mean() * 100:.1f}% vs {fl[~lab].mean() * 100:.1f}% "
                  f"-> {pt * 100:+.1f} pts [{lo * 100:+.1f}, {hi * 100:+.1f}]  p {p:.3f} | label-shuffle centre {shuf * 100:+.1f}")
            res.append((f"{tk} {h}", pt, lo, hi, p))
        sec = {w: [r["poke_sec"][w] for r in R if r["poke_sec"][w] is not None] for w in (5, 10, 20)}
        print(f"  (secondary, descriptive) OR 09:30-09:59, events 10:05-10:30: n {len(sec[10])}, FAIL within 5 / 10 / 20 min "
              f"{np.mean(sec[5]) * 100:.0f} / {np.mean(sec[10]) * 100:.0f} / {np.mean(sec[20]) * 100:.0f}%")
        le = np.array([(sum(e for e, _ in r["lvl"]), sum(bool(e and j) for e, j in r["lvl"])) for r in R], float)
        ln = np.array([r["lvl_null"] for r in R], float)

        def h6(i):
            w = counts(i)
            e_, j_ = (le * w[:, None]).sum(0)
            ne, nj = (ln * w[:, None]).sum(0)
            return j_ / e_ - nj / ne if e_ and ne else np.nan
        pt, lo, hi, p = boot(days, h6, rng, 1000)
        pe = sum(e for r in R for e, _ in r["lvl_pseudo"])
        pj = sum(bool(e and j) for r in R for e, j in r["lvl_pseudo"])
        print(f"  H6 pre-market high/low crossed 10:00-11:15: {int(le[:, 0].sum())} events, REJECT {le[:, 1].sum() / le[:, 0].sum() * 100:.1f}% "
              f"vs random walk {ln[:, 1].sum() / ln[:, 0].sum() * 100:.1f}% -> {pt * 100:+.1f} pts [{lo * 100:+.1f}, {hi * 100:+.1f}]  "
              f"p {p:.3f} | pseudo-actual {(pj / pe - ln[:, 1].sum() / ln[:, 0].sum()) * 100:+.1f} pts")
        res.append((f"{tk} H6", pt, lo, hi, p))
    q = bh([r[4] for r in res])
    print("\n== ALL 18 (BH over the 18; a PASS needs: discovery > 0, holdout > 0 with its interval above 0 and q < 0.10)")
    for (nm, pt, lo, hi, p), qq in zip(res, q):
        print(f"  {nm:<10} {pt:+.4f} [{lo:+.4f}, {hi:+.4f}]  p {p:.3f}  q {qq:.3f}" + ("   <- interval above 0" if lo > 0 else ""))
    return res, q


def main():
    mode = "--holdout" if "--holdout" in sys.argv else "--discovery" if "--discovery" in sys.argv else None
    if not mode:
        raise SystemExit("python check_stage2.py --discovery | --holdout (ONCE)")
    want = 0 if mode == "--holdout" else 1
    days = sorted(os.path.basename(p)[5:] for p in glob.glob(os.path.join(LAKE, "ext-1m", "date=*")))
    jobs, seed = [], 0
    for tk in TKS:
        prev = None
        for d in days:
            x = os.path.join(LAKE, "ext-1m", f"date={d}", f"{tk}.parquet")
            pc = None
            if os.path.exists(x):
                r = (pl.read_parquet(x).filter(pl.col("market_time") == "r").with_columns(m=mod("minute"))
                     .filter(pl.col("m") == 959))
                pc = float(r["close"][0]) if r.height else None
            if int(d[5:7]) % 2 == want and prev is not None:
                seed += 1
                jobs.append((d, tk, prev, seed))
            prev = pc
    with ProcessPoolExecutor(6) as ex:
        rows = [r for r in ex.map(session, jobs, chunksize=8) if r]
    score(rows, "DISCOVERY (odd months)" if want else "HOLDOUT (even months) -- ONCE")


if __name__ == "__main__":
    main()
