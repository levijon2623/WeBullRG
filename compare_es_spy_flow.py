"""
compare_es_spy_flow.py -- SPY order flow vs ES order flow (user, 2026-11-27: "comparing the SPY orderflow with ES
orderflow might be interesting"; 2026-11-28: "Can we compare the little bit of ES orderflow and SPY orderflow data we
have?"; the user now watches ES footprint in the Webull app). DESCRIPTIVE -- nothing fitted or tested, no holdout spent.

SOURCES
  ES tape    lake/silver/futures-1s/date=D/ES.parquet: UW's futures trade tape, every print with its AGGRESSOR side
             (buy / sell / other), per second (sec = seconds after ET midnight), front contract. From 2026-07-27.
  SPY FP     _footprint_cache/M1-D.json: Webull's 1-minute SPY footprint (buy_total / sell_total / delta / total) -- a
             partial, Nasdaq-like classification (cleanbot-orderflow-source-compare). 2026-10-02 .. with a gap 11-12..11-22.
  ES FP      _footprint_cache/FUT-M1-D.json: Webull's 1-minute ES footprint (what the app shows). From 2026-11-26.
  SPY price  lake/silver/ext-1m 1-minute RTH closes.
PARTS
  A  Webull's ES footprint vs the ES tape, minute by minute (volume, delta, how much volume each classifies).
  B  SPY footprint delta vs ES tape delta, per RTH minute: correlation, same-sign share, cross-correlation at lags of
     -3 .. +3 minutes, and which flow lines up better with SPY's own return in the same minute and the NEXT minute.
     Pooled Spearman with day-block bootstrap intervals.
  C  DIVERGENCE minutes: |z| >= 2 on both (z within the day) with opposite signs -- SPY's next 5 / 15-minute return in
     the ES-flow direction vs all minutes (bp). Few events: a description, not a finding.

    python compare_es_spy_flow.py
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np
import polars as pl

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
FP = os.path.join(ROOT, "_footprint_cache")
LAKE = os.path.join(ROOT, "lake", "silver")
rng = np.random.default_rng(17)


def rank(x):
    return np.argsort(np.argsort(x)).astype(float)


def sp(a, b):
    g = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(rank(a[g]), rank(b[g]))[0, 1]) if g.sum() > 10 else np.nan


def boot(days, f, nb=1000):
    ud = np.unique(days)
    ix = {u: np.where(days == u)[0] for u in ud}
    b = [f(np.concatenate([ix[u] for u in rng.choice(ud, len(ud))])) for _ in range(nb)]
    return np.nanpercentile(b, 2.5), np.nanpercentile(b, 97.5)


def mod_key(k):
    """'2026-11-27T10:30:00-05:00' -> minute of day 630."""
    return int(k[11:13]) * 60 + int(k[14:16])


def es_minutes(d):
    p = os.path.join(LAKE, "futures-1s", f"date={d}", "ES.parquet")
    if not os.path.exists(p):
        return None
    x = pl.read_parquet(p).with_columns(m=(pl.col("sec") // 60))
    g = x.group_by("m").agg(buy=pl.col("buy").sum(), sell=pl.col("sell").sum(), other=pl.col("other").sum(),
                            last=pl.col("last").last()).sort("m")
    return {int(m): (b, s, o, l_) for m, b, s, o, l_ in g.iter_rows()}


def fp_minutes(path, sym):
    if not os.path.exists(path):
        return None
    f = json.load(open(path)).get(sym) or {}
    out = {}
    for k, v in f.items():
        try:
            out[mod_key(k)] = (float(v["buy_total"]), float(v["sell_total"]), float(v["total"]))
        except (KeyError, TypeError, ValueError):
            pass
    return out


def spy_closes(d):
    p = os.path.join(LAKE, "ext-1m", f"date={d}", "SPY.parquet")
    if not os.path.exists(p):
        return None
    a = pl.read_parquet(p).filter(pl.col("market_time") == "r").with_columns(
        m=pl.col("minute").dt.hour().cast(pl.Int32) * 60 + pl.col("minute").dt.minute().cast(pl.Int32))
    return dict(zip(a["m"].to_list(), a["close"].to_list()))


def part_a():
    print("== A. Webull's ES footprint vs the ES trade tape (aggressor side), per minute")
    for p in sorted(glob.glob(os.path.join(FP, "FUT-M1-*.json"))):
        d = p[-15:-5]
        es = es_minutes(d)
        f = json.load(open(p))
        sym = next((s for s in f if s.startswith("ES")), None)
        wb = fp_minutes(p, sym) if sym else None
        if not es or not wb:
            print(f"  {d}: no ES tape for this date (UW's collector skips holidays)" if not es else f"  {d}: no ES footprint")
            continue
        ms = sorted(set(es) & set(wb) & set(range(570, 960)))
        A = np.array([(wb[m][0], wb[m][1], wb[m][2], es[m][0], es[m][1], es[m][2]) for m in ms], float)
        tv_w, tv_u = A[:, 2], A[:, 3] + A[:, 4] + A[:, 5]
        dw, du = A[:, 0] - A[:, 1], A[:, 3] - A[:, 4]
        print(f"  {d} RTH {len(ms)} min: volume Webull {tv_w.sum():,.0f} vs tape {tv_u.sum():,.0f} ({tv_w.sum() / tv_u.sum() * 100:.0f}%) | "
              f"Webull classifies {(A[:, 0] + A[:, 1]).sum() / tv_w.sum() * 100:.0f}% of its volume, tape {(A[:, 3] + A[:, 4]).sum() / tv_u.sum() * 100:.0f}%")
        print(f"     per-minute volume corr {np.corrcoef(tv_w, tv_u)[0, 1]:+.2f} | delta corr {np.corrcoef(dw, du)[0, 1]:+.2f}, Spearman "
              f"{sp(dw, du):+.2f}, same sign {np.mean(np.sign(dw) == np.sign(du)) * 100:.0f}% | session delta Webull {dw.sum():+,.0f} vs tape {du.sum():+,.0f}")
        big = np.argsort(-np.abs(du))[:5]
        print("     the tape's 5 biggest delta minutes (Webull alongside): " + ", ".join(
            f"{ms[i] // 60}:{ms[i] % 60:02d} {du[i]:+,.0f} / {dw[i]:+,.0f}" for i in sorted(big)))


def part_b_c():
    rows = []
    for p in sorted(glob.glob(os.path.join(FP, "M1-*.json"))):
        d = p[-15:-5]
        es, wb, px = es_minutes(d), fp_minutes(p, "SPY"), spy_closes(d)
        if not es or not wb or not px:
            continue
        ms = [m for m in range(570, 960) if m in es and m in wb and m in px and (m - 1) in px]
        if len(ms) < 200:
            continue
        du = np.array([es[m][0] - es[m][1] for m in ms], float)
        dw = np.array([wb[m][0] - wb[m][1] for m in ms], float)
        r = np.array([np.log(px[m] / px[m - 1]) for m in ms])
        nxt = np.array([np.log(px[m + 1] / px[m]) if (m + 1) in px else np.nan for m in ms])
        f5 = np.array([np.log(px[m + 5] / px[m]) if (m + 5) in px else np.nan for m in ms])
        f15 = np.array([np.log(px[m + 15] / px[m]) if (m + 15) in px else np.nan for m in ms])
        z = lambda v: (v - np.mean(v)) / (np.std(v) or 1)              # noqa: E731
        for i, m in enumerate(ms):
            rows.append((d, m, du[i], dw[i], z(du)[i], z(dw)[i], r[i], nxt[i], f5[i], f15[i]))
    X = np.array([r[1:] for r in rows], float)
    days = np.array([r[0] for r in rows])
    M, DU, DW, ZU, ZW, R, N1, F5, F15 = X.T
    print(f"\n== B. SPY footprint delta vs ES tape delta, per RTH minute: {len(np.unique(days))} sessions "
          f"({min(days)} .. {max(days)}), {len(days):,} minutes")
    for nm, a, b in (("SPY delta vs ES delta, same minute", ZW, ZU),
                     ("ES delta vs SPY return, same minute", ZU, R), ("SPY delta vs SPY return, same minute", ZW, R),
                     ("ES delta vs SPY return, NEXT minute", ZU, N1), ("SPY delta vs SPY return, NEXT minute", ZW, N1)):
        lo, hi = boot(days, lambda i, a=a, b=b: sp(a[i], b[i]))
        print(f"  {nm:<38} Spearman {sp(a, b):+.3f} [{lo:+.3f}, {hi:+.3f}]")
    print(f"  same sign (both nonzero): {np.mean(np.sign(DU[(DU != 0) & (DW != 0)]) == np.sign(DW[(DU != 0) & (DW != 0)])) * 100:.0f}% of minutes")
    lags = []
    for L in range(-3, 4):
        a, b = [], []
        for u in np.unique(days):
            i = np.where(days == u)[0]
            if L >= 0:
                a.append(ZU[i][:len(i) - L]); b.append(ZW[i][L:])
            else:
                a.append(ZU[i][-L:]); b.append(ZW[i][:len(i) + L])
        lags.append(f"{L:+d}: {sp(np.concatenate(a), np.concatenate(b)):+.3f}")
    print("  cross-correlation, ES delta at t vs SPY delta at t + lag: " + " | ".join(lags))
    by = []
    for u in np.unique(days):
        i = days == u
        by.append((u, sp(ZW[i], ZU[i])))
    by.sort(key=lambda t: t[1])
    print("  per session SPY-vs-ES delta Spearman: median {:+.2f}, lowest {} {:+.2f}, highest {} {:+.2f}".format(
        np.median([b for _, b in by]), by[0][0], by[0][1], by[-1][0], by[-1][1]))
    # C
    core = M < 950                                   # the last 10 minutes carry SPY's closing-cross prints, not flow
    div = core & (np.abs(ZU) >= 2) & (np.abs(ZW) >= 2) & (np.sign(ZU) != np.sign(ZW))
    agr = core & (np.abs(ZU) >= 2) & (np.abs(ZW) >= 2) & (np.sign(ZU) == np.sign(ZW))
    print(f"\n== C. minutes with both flows strong (|z| >= 2 within the day): agree {agr.sum()}, DISAGREE {div.sum()}")
    for nm, sel in (("disagree (signed by ES flow)", div), ("agree (signed by the shared flow)", agr),
                    ("ES alone strong |z|>=2 (signed by ES)", core & (np.abs(ZU) >= 2) & (np.abs(ZW) < 1)),
                    ("SPY alone strong |z|>=2 (signed by SPY)", core & (np.abs(ZW) >= 2) & (np.abs(ZU) < 1))):
        s = np.sign(ZU[sel]) if "SPY alone" not in nm else np.sign(ZW[sel])
        if sel.sum() < 5:
            print(f"  {nm}: n {sel.sum()}")
            continue
        print(f"  {nm:<40} n {sel.sum():4d} | SPY that minute {np.nanmean(R[sel] * s) * 1e4:+5.1f} bp | next 5 min "
              f"{np.nanmean(F5[sel] * s) * 1e4:+5.1f} bp (up {np.mean((F5[sel] * s)[np.isfinite(F5[sel])] > 0) * 100:.0f}%) | next 15 min {np.nanmean(F15[sel] * s) * 1e4:+5.1f} bp")
    print(f"  (all minutes: |next-5-min move| averages {np.nanmean(np.abs(F5)) * 1e4:.1f} bp, |next 15| {np.nanmean(np.abs(F15)) * 1e4:.1f} bp)")
    for d_, m_ in [(days[i], int(M[i])) for i in np.where(div)[0]][:12]:
        i = np.where((days == d_) & (M == m_))[0][0]
        print(f"     {d_} {m_ // 60}:{m_ % 60:02d}  ES {DU[i]:+8,.0f} (z {ZU[i]:+.1f})  SPY {DW[i]:+10,.0f} (z {ZW[i]:+.1f})  "
              f"SPY then {R[i] * 1e4:+.1f} bp, next 5 {F5[i] * 1e4:+.1f}, next 15 {F15[i] * 1e4:+.1f}")


if __name__ == "__main__":
    part_a()
    part_b_c()
