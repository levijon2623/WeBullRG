"""
explore_sp_alignment.py -- S&P FLOW ALIGNMENT: ES futures, SPY stock, SPY 0DTE and SPX 0DTE flow vs SPY's price (user,
2026-11-28: "Any anecdotal evidence of es, spy stock, and spy 0dte flow aligning. Shoot, SPX had been left out ... Once
they're aligned and price moving with, no matter which happened first, how long is the alignment usually? Which change
course first? What if a, b, d change, but price and c continue together? ... maybe something for collection will
surface"). DESCRIPTIVE -- nothing tested, no holdout spent; the QQQ version (11-07) found alignment ~4x chance but AFTER
the move, nothing after.

STREAMS per RTH minute (09:30 - 15:49; the last 10 minutes carry closing-cross prints):
  PX    SPY 1-minute close (lake ext-1m)
  ES    ES futures aggressor delta, buy - sell contracts (lake futures-1s: UW tape, front contract, blocks excluded)
  STK   SPY stock footprint delta (Webull M1, _footprint_cache) -- partial, Nasdaq-like; ~32 sessions only
  SPY0  SPY 0DTE option delta flow: sum over contracts of (ask volume - bid volume) x delta x 100 (calls bought / puts
        sold = +; lake option-contracts-1m)
  SPX0  the same for SPXW 0DTE
SIDE of each stream at minute m = the sign of its trailing 5-minute sum (price: 5-minute log return) when that sum's
within-day z-score is >= 0.5 in size, else NEUTRAL.
EPISODE = a run of minutes in which price and EVERY stream in the set share a side. It ENDS at the first minute any of
them (price included) is no longer on that side; the BREAKERS are the ones that left that minute (ties = several).
Measured: episodes per session, duration, who breaks first, and SPY's return over the next 5 / 15 minutes from the
break, in the episode's direction (bp), by first breaker -- including "price broke, flows held" and "flows broke, price
held with ...". Episode start: how far price had already moved over the 5 minutes before (bp, signed).
CHANCE: the same counts with every flow series circularly shifted by a random offset within its own day (keeps each
stream's own stickiness, breaks the link to price and to each other), 50 shifts.
SETS: FULL = PX + ES + STK + SPY0 + SPX0 (footprint sessions); CORE = PX + ES + SPY0 + SPX0 (every session with the tape
and the option lake, from 2026-07-27).

    python explore_sp_alignment.py
"""
from __future__ import annotations

import glob
import json
import os
from collections import Counter

import numpy as np
import polars as pl

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
LAKE = os.path.join(ROOT, "lake", "silver")
FP = os.path.join(ROOT, "_footprint_cache")
M0, M1 = 570, 950                      # 09:30 .. 15:49
W, ZMIN = 5, 0.5
rng = np.random.default_rng(23)


def mod(col):
    return pl.col(col).dt.hour().cast(pl.Int32) * 60 + pl.col(col).dt.minute().cast(pl.Int32)


def series(d):
    """{name: array over minutes M0 .. M1-1} for one session, or None without price / ES / options."""
    n = M1 - M0
    px = os.path.join(LAKE, "ext-1m", f"date={d}", "SPY.parquet")
    es = os.path.join(LAKE, "futures-1s", f"date={d}", "ES.parquet")
    op = os.path.join(LAKE, "option-contracts-1m", f"date={d}", "bars.parquet")
    if not (os.path.exists(px) and os.path.exists(es) and os.path.exists(op)):
        return None
    a = pl.read_parquet(px).filter(pl.col("market_time") == "r").with_columns(m=mod("minute"))
    c = np.full(n + 1, np.nan)
    for m, v in zip(a["m"].to_list(), a["close"].to_list()):
        if M0 - 1 <= m < M1:
            c[m - M0 + 1] = v
    for i in range(1, n + 1):
        if not np.isfinite(c[i]):
            c[i] = c[i - 1]
    if not np.isfinite(c[1:]).all() or not np.isfinite(c[1]):
        return None
    out = {"PX": c[1:]}
    x = pl.read_parquet(es).with_columns(m=pl.col("sec") // 60).filter((pl.col("m") >= M0) & (pl.col("m") < M1))
    e = np.zeros(n)
    for m, dl in x.group_by("m").agg(dl=(pl.col("buy") - pl.col("sell")).sum()).iter_rows():
        e[m - M0] = dl
    out["ES"] = e
    y = (pl.scan_parquet(op).filter(pl.col("underlying_symbol").is_in(["SPY", "SPXW"]) & (pl.col("expiry") == pl.lit(d).str.to_date()))
         .with_columns(mm=mod("minute_et")).filter((pl.col("mm") >= M0) & (pl.col("mm") < M1))
         .with_columns(f=(pl.col("ask_volume").fill_null(0) - pl.col("bid_volume").fill_null(0)) * pl.col("delta_close").fill_null(0) * 100)
         .group_by("underlying_symbol", "mm").agg(pl.col("f").sum()).collect())
    for sym, nm in (("SPY", "SPY0"), ("SPXW", "SPX0")):
        z = y.filter(pl.col("underlying_symbol") == sym)
        if not z.height:
            return None
        v = np.zeros(n)
        for mm, f in z.select("mm", "f").iter_rows():
            v[mm - M0] = f
        out[nm] = v
    fp = os.path.join(FP, f"M1-{d}.json")
    if os.path.exists(fp):
        f = json.load(open(fp)).get("SPY") or {}
        v = np.full(n, np.nan)
        for k, b in f.items():
            m = int(k[11:13]) * 60 + int(k[14:16])
            if M0 <= m < M1:
                try:
                    v[m - M0] = float(b["buy_total"]) - float(b["sell_total"])
                except (KeyError, TypeError, ValueError):
                    pass
        if np.isfinite(v).sum() >= 300:
            out["STK"] = np.nan_to_num(v)
    return out


def side(v, is_price=False):
    """per minute: +1 / -1 / 0 from the trailing W-minute sum (price: W-minute log return), within-day z >= ZMIN."""
    if is_price:
        s = np.full(len(v), np.nan)
        s[W:] = np.log(v[W:] / v[:-W])
    else:
        cs = np.concatenate([[0], np.cumsum(v)])
        s = np.full(len(v), np.nan)
        s[W - 1:] = cs[W:] - cs[:-W]
    sd = np.nanstd(s)
    z = s / sd if sd else s * 0
    out = np.where(np.isfinite(z) & (np.abs(z) >= ZMIN), np.sign(z), 0)
    return out.astype(int)


def episodes(S, names, px):
    """runs where price and every named stream share a nonzero side -> list of dicts."""
    P = S["PX"]
    n = len(P)
    agree = np.ones(n, bool)
    for k in names:
        agree &= (S[k] == P)
    agree &= P != 0
    out, i = [], 0
    while i < n:
        if not agree[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and agree[j + 1] and P[j + 1] == P[i]:
            j += 1
        d = P[i]
        brk = j + 1
        if brk < n:
            breakers = [k for k in ["PX"] + list(names) if S[k][brk] != d]
            still = [k for k in names if S[k][brk] == d]
        else:
            breakers, still = ["(session end)"], []
        pre = np.log(px[i] / px[i - 5]) * d * 1e4 if i >= 5 else np.nan
        f5 = np.log(px[brk + 5] / px[brk]) * d * 1e4 if brk + 5 < n else np.nan
        f15 = np.log(px[brk + 15] / px[brk]) * d * 1e4 if brk + 15 < n else np.nan
        during = np.log(px[j] / px[i]) * d * 1e4
        out.append(dict(start=i, end=j, dur=j - i + 1, dir=int(d), breakers=breakers, still=still, pre=pre,
                        during=during, f5=f5, f15=f15))
        i = j + 1
    return out


def run(tag, names, sessions):
    print(f"\n==================== {tag}: price + {' + '.join(names)}  ({len(sessions)} sessions "
          f"{min(sessions)} .. {max(sessions)})")
    EP, null_n, null_dur = [], [], []
    for d, S, px in sessions.values():
        for e in episodes(S, names, px):
            e["d"] = d
            EP.append(e)
    for _ in range(50):
        cnt, durs = 0, []
        for d, S, px in sessions.values():
            Sh = {"PX": S["PX"]}
            for k in names:
                Sh[k] = np.roll(S[k], rng.integers(30, len(S[k]) - 30))
            ee = episodes(Sh, names, px)
            cnt += len(ee)
            durs += [e["dur"] for e in ee]
        null_n.append(cnt)
        null_dur.append(np.median(durs) if durs else np.nan)
    ns = len(sessions)
    dur = np.array([e["dur"] for e in EP])
    print(f"  episodes {len(EP)} ({len(EP) / ns:.1f} a session) vs chance {np.mean(null_n) / ns:.1f} a session "
          f"({len(EP) / np.mean(null_n):.1f}x)")
    print(f"  duration (minutes): median {np.median(dur):.0f} (chance median {np.nanmean(null_dur):.0f}), mean {dur.mean():.1f}, "
          f"75th pct {np.percentile(dur, 75):.0f}, 90th {np.percentile(dur, 90):.0f}, longest {dur.max()}")
    print(f"  price had ALREADY moved over the 5 minutes before the start: median {np.nanmedian([e['pre'] for e in EP]):+.1f} bp "
          f"in the episode's direction; during the episode {np.median([e['during'] for e in EP]):+.1f} bp")
    print("  WHO BREAKS FIRST (share of episodes; ties count for each):")
    c = Counter(k for e in EP for k in e["breakers"])
    alone = Counter(e["breakers"][0] for e in EP if len(e["breakers"]) == 1)
    for k, v in c.most_common():
        print(f"     {k:<14} {v / len(EP) * 100:4.0f}%  (alone {alone.get(k, 0) / len(EP) * 100:3.0f}%)")
    print("  AFTER THE BREAK, SPY in the episode's direction (bp; n; share positive) by what broke ALONE / together:")
    groups = {}
    for e in EP:
        key = e["breakers"][0] + " alone" if len(e["breakers"]) == 1 else "several at once"
        groups.setdefault(key, []).append(e)
    groups["ALL episodes"] = EP
    for k, g in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        f5 = np.array([e["f5"] for e in g], float)
        f15 = np.array([e["f15"] for e in g], float)
        print(f"     {k:<16} n {len(g):4d} | next 5 min {np.nanmean(f5):+5.1f} bp ({np.nanmean(f5[np.isfinite(f5)] > 0) * 100:3.0f}% +) | "
              f"next 15 min {np.nanmean(f15):+5.1f} bp ({np.nanmean(f15[np.isfinite(f15)] > 0) * 100:3.0f}% +)")
    hold = [e for e in EP if "PX" not in e["breakers"] and e["breakers"] != ["(session end)"]]
    print(f"  PRICE HELD while flows broke: {len(hold)} episodes; of those, which flows stayed with price at the break:")
    st = Counter(tuple(sorted(e["still"])) or ("none",) for e in hold)
    for k, v in st.most_common(8):
        g = [e for e in hold if (tuple(sorted(e["still"])) or ("none",)) == k]
        f15 = np.array([e["f15"] for e in g], float)
        print(f"     still with price: {' + '.join(k):<22} n {v:3d} | next 15 min {np.nanmean(f15):+5.1f} bp "
              f"({np.nanmean(f15[np.isfinite(f15)] > 0) * 100:3.0f}% +)")
    print("  LONGEST episodes (anecdotes):")
    for e in sorted(EP, key=lambda e: -e["dur"])[:8]:
        t0, t1 = M0 + e["start"], M0 + e["end"]
        print(f"     {e['d']} {t0 // 60}:{t0 % 60:02d}-{t1 // 60}:{t1 % 60:02d} {'UP' if e['dir'] > 0 else 'DOWN':<4} {e['dur']:3d} min, "
              f"price {e['during']:+.0f} bp during; broke: {'+'.join(e['breakers'])}; next 15 min {e['f15']:+.0f} bp")
    return EP


def main():
    days = sorted(os.path.basename(p)[5:] for p in glob.glob(os.path.join(LAKE, "futures-1s", "date=*")))
    days = [d for d in days if d >= "2026-07-27"]
    full, core = {}, {}
    for d in days:
        S = series(d)
        if not S:
            continue
        px = S["PX"]
        sd = {k: side(v, k == "PX") for k, v in S.items()}
        core[d] = (d, sd, px)
        if "STK" in sd:
            full[d] = (d, sd, px)
    run("CORE", ["ES", "SPY0", "SPX0"], core)
    if len(full) >= 5:
        run("FULL", ["ES", "STK", "SPY0", "SPX0"], full)
    # how the streams relate pairwise (minute sides, nonzero both)
    print("\n== pairwise: share of minutes on the SAME side when both are nonzero (CORE sessions)")
    names = ["PX", "ES", "SPY0", "SPX0", "STK"]
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            A = np.concatenate([s[a] for _, s, _ in core.values() if a in s and b in s])
            B = np.concatenate([s[b] for _, s, _ in core.values() if a in s and b in s])
            k = (A != 0) & (B != 0)
            if k.sum():
                print(f"     {a:>4} vs {b:<4} {np.mean(A[k] == B[k]) * 100:4.0f}%  (n {k.sum():,})")


if __name__ == "__main__":
    main()
