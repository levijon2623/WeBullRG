"""
explore_opt_signed_tpo.py -- SIGNED TPO with the brackets signed by OPTIONS flow (SPY tape with OPRA codes + SPXW minute
bars), vs plain TPO peaks vs placebo levels, by arrival side (user, 2026-12-09). DISCOVERY: ODD months only.
Even months are NOT built (no cache, no read) -- they are the holdout.

WHY options: the futures tape (explore_signed_tpo.py) has 4 months, all read. The lake's SPY option tape has OPRA condition
codes, aggressor side and SPY's price on every print from 2023-10 (~770 days), so a held-out test is possible.

PRICE    SPY, per second, last underlying_price of the SPY option prints (09:30-16:00 ET).
SIGNING  every flavour in DOLLAR DELTA: side (ask +1 / bid -1, mid and no-side dropped) x contract delta (minute bar
         delta_close, same contract-minute) x size x 100 x price. Put delta < 0, so a put bought at the ask = sell delta.
  SL      SPY single-leg directional: OPRA auto + slan + isoi (multi-leg and stock-tied dropped)
  SWEEP   SPY isoi only (intermarket sweeps)
  SLAN    SPY single-leg auctions only (mostly retail order flow)
  AUTO    SPY plain electronic single-leg only
  ALLPR   SPY every print incl. multi-leg (the naive version)
  SPXW    SPXW minute bars: (ask - bid volume) x delta x 100 x 10 x SPY price, scaled by (1 - multi / volume) per
          contract-minute (the bars don't say which side multi-leg traded; checked on SPY: SPYBAR vs SL)
  SPCOMB  SL + SPXW (its own flavour; the index-flow blend is a different signal, never a substitute)
LEVELS   prior session's profile (prev and day both in the odd month): bins ~2 bp of SPY (tick 0.01), 13 half-hour
         brackets, bracket sign = sign(net) if |net| >= DEAD x gross (default 2%). Same peak / label / absorption / placebo
         rules as explore_signed_tpo.py.
TOUCHES  today 09:45-15:45, R = 2 bins, 15-min THROUGH / REVERSE / STALL, re-armed after each touch.
SCORE    reverse share of decided touches vs placebo, day-block bootstrap; TWO-SIDED (user: note levels that behave
         differently from random in EITHER direction, not just the expected one) with BH q over every cell.

THREE-WAY (exploratory, --three): ES levels (ES 1-s tape) with brackets signed by ES delta, SPY SL and SPXW; AGREE-BUY /
         AGREE-SELL = all three the same sign. Odd months inside 2026-07-27..11-27 only (Aug / Oct stay unread: they are
         holdout days for the options flavours).

RESULT (2026-12-09, DISCOVERY, odd months 2023-11..2026-11: 384 sessions, 292 touch days, 31,592 touches; printouts
  _opt_signed_tpo.txt / _opt_signed_tpo_three.txt). Two-sided, BH over all 168 cells: NO cell at q < 0.10 (best q 0.94).
  M0: delta join 100%; SPXW-style bar signing on SPY vs the exact single-leg tape: bracket signs agree 99.9%, corr 0.997.
  PLAIN TPO peaks vs placebo: +1.2 pts [-0.9, +3.3] (both sides) -- time-at-price = random prices again; stall 2.7 / 2.7%.
  Bracket labels (buyer / seller / mixed / absorption), every flavour: -3.6..+7.8, all intervals but two span 0
  (SWEEP mixed from below +7.8 [+0.0, +14.3]; SPCOMB mixed +3.4 [+0.2, +6.9]) -- nothing survives the correction.
  Sweeps-only signs 90% of brackets and labels half the peaks ABSORPTION: ~0 (+0.1). Retail auctions (SLAN) vs AUTO: ~0 both.
  PER-PRICE delta (BIN-BUY / BIN-SELL): the futures candidate (buying printed at the price -> breaks from below) leans the
  same way here but is small: SL -2.3, SPXW -2.0, SPCOMB -4.8 [-10.5, +1.2], AUTO -0.2 -- not a replication.
  BIN-SELL holds slightly more (SL from below +5.3 [+0.7, +9.9], p .023, q .94).
  THREE-WAY (ES + SPY SL + SPXW, odd months in the futures window: 36 sessions, 21 touch days): all three agree on 6 of 61
  peaks; SPY-SL buyer-time +9.0 (p .009, q .13) on 227 touches -- too thin, no read.
  READ: options-signed TPO levels behave like random prices, in either direction. Even months stay UNREAD (nothing to lock:
  no candidate cleared the discovery bar).

    python -X utf8 explore_opt_signed_tpo.py --build      (odd months -> _opt_tpo_cache/DAY.npz)
    python -X utf8 explore_opt_signed_tpo.py              (report)
    python -X utf8 explore_opt_signed_tpo.py --three      (three-way)
"""
from __future__ import annotations

import datetime as dt
import glob
import os
import sys

import numpy as np
import pandas as pd
import polars as pl

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
CACHE = "_opt_tpo_cache"
RTH0, RTH1 = 9 * 3600 + 30 * 60, 16 * 3600
T0, T1 = 9 * 3600 + 45 * 60, 15 * 3600 + 45 * 60
HOLD_S = 900
DEAD = float(os.environ.get("TPO_DEAD", "0.02"))
FLAV = ["SL", "SWEEP", "SLAN", "AUTO", "ALLPR", "SPXW", "SPCOMB"]
SPY_CODES = {"SL": ["auto", "slan", "isoi"], "SWEEP": ["isoi"], "SLAN": ["slan"], "AUTO": ["auto"], "ALLPR": None}
rng = np.random.default_rng(20261209)


def odd(d):
    return d.month % 2 == 1


def lake_days():
    a = {f.split("date=")[1][:10] for f in glob.glob("lake/silver/trades-core/date=*")}
    b = {f.split("date=")[1][:10] for f in glob.glob("lake/silver/option-contracts-1m/date=*")}
    return sorted(dt.date.fromisoformat(x) for x in a & b)


def et_sec(col):
    t = pl.col(col).dt.convert_time_zone("America/New_York")
    return (t.dt.hour().cast(pl.Int64) * 3600 + t.dt.minute().cast(pl.Int64) * 60 + t.dt.second().cast(pl.Int64))


def build_day(day):
    """per-second arrays for one day -> npz (sec, last, net_F, gross_F for every flavour + SPYBAR)."""
    ds = day.isoformat()
    bars = (pl.read_parquet(f"lake/silver/option-contracts-1m/date={ds}/bars.parquet",
                            columns=["underlying_symbol", "option_type", "strike", "expiry", "minute_utc", "delta_close",
                                     "volume", "ask_volume", "bid_volume", "multi_volume"])
            .filter(pl.col("underlying_symbol").is_in(["SPY", "SPXW"]))
            .with_columns(et_sec("minute_utc").alias("msec")))
    tr = (pl.read_parquet(f"lake/silver/trades-core/date={ds}/trades.parquet",
                          columns=["underlying_symbol", "executed_at", "option_type", "strike", "expiry", "size",
                                   "underlying_price", "upstream_condition_detail", "tags", "canceled"])
          .filter((pl.col("underlying_symbol") == "SPY") & (pl.col("canceled") != "t"))
          .with_columns(et_sec("executed_at").alias("sec"), pl.col("executed_at").dt.truncate("1m").alias("minute_utc"))
          .filter((pl.col("sec") >= RTH0) & (pl.col("sec") < RTH1)))
    if tr.height < 10000:
        return None
    spyb = bars.filter(pl.col("underlying_symbol") == "SPY")
    tr = tr.join(spyb.select("option_type", "strike", "expiry", "minute_utc", "delta_close"),
                 on=["option_type", "strike", "expiry", "minute_utc"], how="left")
    cover = 1 - tr["delta_close"].null_count() / tr.height
    side = (pl.when(pl.col("tags").str.contains("ask_side")).then(1.0)
            .when(pl.col("tags").str.contains("bid_side")).then(-1.0).otherwise(0.0))
    dd = pl.col("delta_close").fill_null(0.0) * pl.col("size") * 100 * pl.col("underlying_price")
    tr = tr.with_columns((side * dd).alias("net"), (side.abs() * dd.abs()).alias("gross"))
    # per-second price
    px = tr.group_by("sec").agg(pl.col("underlying_price").last()).sort("sec")
    sec = px["sec"].to_numpy()
    last = px["underlying_price"].to_numpy().astype(float)
    out = dict(sec=sec, last=last, cover=np.array([cover]))
    idx = lambda s: np.searchsorted(sec, s)
    for f, codes in SPY_CODES.items():
        x = tr if codes is None else tr.filter(pl.col("upstream_condition_detail").is_in(codes))
        g = x.group_by("sec").agg(pl.col("net").sum(), pl.col("gross").sum())
        n, gr = np.zeros(len(sec)), np.zeros(len(sec))
        i = idx(g["sec"].to_numpy())
        np.add.at(n, i, g["net"].to_numpy())
        np.add.at(gr, i, g["gross"].to_numpy())
        out["net_" + f], out["gross_" + f] = n, gr
    # minute-bar flavours: placed at the last price second of their minute
    mpx = tr.group_by((pl.col("sec") // 60 * 60).alias("msec")).agg(pl.col("underlying_price").median().alias("spy"))
    for f, sym, mult in (("SPXW", "SPXW", 10.0), ("SPYBAR", "SPY", 1.0)):
        b = (bars.filter((pl.col("underlying_symbol") == sym) & (pl.col("msec") >= RTH0) & (pl.col("msec") < RTH1)
                         & (pl.col("volume") > 0))
             .join(mpx, on="msec", how="inner")
             .with_columns((1 - pl.col("multi_volume") / pl.col("volume")).clip(0, 1).alias("sl"),
                           (pl.col("delta_close").fill_null(0.0) * 100 * mult * pl.col("spy")).alias("dd"))
             .group_by("msec").agg(((pl.col("ask_volume") - pl.col("bid_volume")) * pl.col("sl") * pl.col("dd")).sum().alias("net"),
                                   ((pl.col("ask_volume") + pl.col("bid_volume")) * pl.col("sl") * pl.col("dd").abs()).sum().alias("gross")))
        n, gr = np.zeros(len(sec)), np.zeros(len(sec))
        i = np.clip(np.searchsorted(sec, b["msec"].to_numpy() + 60) - 1, 0, len(sec) - 1)
        np.add.at(n, i, b["net"].to_numpy())
        np.add.at(gr, i, b["gross"].to_numpy())
        out["net_" + f], out["gross_" + f] = n, gr
    out["net_SPCOMB"] = out["net_SL"] + out["net_SPXW"]
    out["gross_SPCOMB"] = out["gross_SL"] + out["gross_SPXW"]
    return out


def build():
    os.makedirs(CACHE, exist_ok=True)
    days = [d for d in lake_days() if odd(d)]
    print(f"building {len(days)} odd-month days", flush=True)
    for k, d in enumerate(days):
        p = os.path.join(CACHE, d.isoformat() + ".npz")
        if os.path.exists(p):
            continue
        assert odd(d)
        o = build_day(d)
        if o is not None:
            np.savez_compressed(p, **o)
        if k % 20 == 0:
            print(f"  {k}/{len(days)} {d} cover {o['cover'][0] if o else '-'}", flush=True)


def load_cache():
    S = {}
    for p in sorted(glob.glob(os.path.join(CACHE, "*.npz"))):
        d = dt.date.fromisoformat(os.path.basename(p)[:10])
        assert odd(d), d
        z = np.load(p)
        S[d] = {k: z[k] for k in z.files}
        S[d]["last"] = pd.Series(S[d]["last"]).ffill().bfill().to_numpy()   # a few prints carry no underlying_price
    return S


# ---------------------------------------------------------------- profile / levels / touches
def bracket_signs(sec, net, gross):
    sg = np.zeros(13)
    for k in range(13):
        m = (sec >= RTH0 + k * 1800) & (sec < RTH0 + (k + 1) * 1800)
        n, g = net[m].sum(), gross[m].sum()
        sg[k] = np.sign(n) if g > 0 and abs(n) >= DEAD * g else 0.0
    return sg


def peaks(sec, last, B):
    b = np.floor(last / B).astype(np.int64)
    lo = b.min()
    nb = b.max() - lo + 1
    tpo = np.zeros(nb)
    touched = []
    for k in range(13):
        m = (sec >= RTH0 + k * 1800) & (sec < RTH0 + (k + 1) * 1800)
        t = np.unique(b[m] - lo) if m.any() else np.array([], int)
        tpo[t] += 1
        touched.append(t)
    thr = np.quantile(tpo[tpo > 0], 0.8)
    picked = []
    for i in sorted(np.flatnonzero(tpo >= thr), key=lambda i: -tpo[i]):
        if all(abs(i - j) >= 3 for j in picked):
            picked.append(i)
        if len(picked) == 6:
            break
    return b - lo, lo, nb, tpo, touched, picked


def labels(bi, nb, tpo, touched, picked, sec, net, gross):
    sg = bracket_signs(sec, net, gross)
    stpo = np.zeros(nb)
    for k in range(13):
        stpo[touched[k]] += sg[k]
    bd = np.bincount(bi, weights=net, minlength=nb)
    bv = np.bincount(bi, weights=gross, minlength=nb)
    out = []
    for i in picked:
        r = stpo[i] / tpo[i]
        lab = "BUYER-TIME" if r >= 1 / 3 else ("SELLER-TIME" if r <= -1 / 3 else "MIXED")
        dsh = bd[i] / bv[i] if bv[i] > 0 else 0.0
        ab = (lab == "BUYER-TIME" and dsh <= -0.05) or (lab == "SELLER-TIME" and dsh >= 0.05) or \
             (lab == "MIXED" and abs(dsh) >= 0.05)
        out.append(("ABSORPTION" if ab else lab, "BIN-BUY" if dsh >= 0.05 else ("BIN-SELL" if dsh <= -0.05 else "BIN-FLAT")))
    return out, sg


def touches(sec, last, L, z, R):
    out = []
    n = len(last)
    i = int(np.searchsorted(sec, T0))
    while i < n and sec[i] < T1:
        below = np.flatnonzero(last[i:] <= L - z - R)
        above = np.flatnonzero(last[i:] >= L + z + R)
        a = below[0] + i if len(below) else n
        b = above[0] + i if len(above) else n
        if a == n and b == n:
            break
        side = 1 if a < b else -1
        s0 = min(a, b)
        inz = np.flatnonzero(np.abs(last[s0 + 1:] - L) <= z)
        if not len(inz):
            break
        t = s0 + 1 + inz[0]
        if sec[t] >= T1:
            break
        end = int(np.searchsorted(sec, sec[t] + HOLD_S, side="right"))
        seg = last[t:end]
        far = np.flatnonzero(side * (seg - L) >= z + R)
        back = np.flatnonzero(side * (L - seg) >= z + R)
        f = far[0] if len(far) else 10**9
        bk = back[0] if len(back) else 10**9
        res = "STALL" if f == bk == 10**9 else ("THROUGH" if f < bk else "REVERSE")
        out.append((int(sec[t]), side, res))
        i = max(t + 1, (t + min(f, bk)) if res != "STALL" else end)
    return out


def run_levels(S, flav):
    """touch rows for SPY levels; one label column per flavour."""
    rows, signed = [], {f: [] for f in flav}
    days = sorted(S)
    for prev, day in zip(days[:-1], days[1:]):
        if (prev.year, prev.month) != (day.year, day.month) or (day - prev).days > 5:
            continue      # both sessions inside the same odd month
        P, Dd = S[prev], S[day]
        sec, last = P["sec"], P["last"]
        B = 0.01 * max(1, round(2e-4 * np.median(last) / 0.01))
        bi, lo, nb, tpo, touched, picked = peaks(sec, last, B)
        labs = {}
        for f in flav:
            labs[f], sg = labels(bi, nb, tpo, touched, picked, sec, P["net_" + f], P["gross_" + f])
            signed[f].append((sg != 0).mean())
        lv = [dict(price=(lo + i + 0.5) * B, kind="PLAIN", w=1.0, **{f: labs[f][j][0] for f in flav},
                   **{f + "_bin": labs[f][j][1] for f in flav}) for j, i in enumerate(picked)]
        ok = [i for i in range(nb) if all(abs(i - j) >= 3 for j in picked)]
        for _ in range(5 * len(picked)):
            if ok:
                i = ok[rng.integers(0, len(ok))]
                lv.append(dict(price=(lo + i + 0.5) * B, kind="PLACEBO", w=0.2, **{f: "PLACEBO" for f in flav},
                               **{f + "_bin": "PLACEBO" for f in flav}))
        for L in lv:
            for t, side, res in touches(Dd["sec"], Dd["last"], L["price"], B / 2, 2 * B):
                rows.append(dict(day=day, t=t, side=side, res=res, **L))
    return pd.DataFrame(rows), {f: np.mean(v) for f, v in signed.items()}


# ---------------------------------------------------------------- scoring (fast day bootstrap, two-sided)
def day_counts(X, days):
    d = X[X.res != "STALL"]
    r = d.assign(r=(d.res == "REVERSE") * d.w).groupby("day").r.sum().reindex(days, fill_value=0).to_numpy()
    n = d.groupby("day").w.sum().reindex(days, fill_value=0).to_numpy()
    return r, n


def cell(A, P, days, nb=2000):
    ra, na = day_counts(A, days)
    rp, np_ = day_counts(P, days)
    est = ra.sum() / na.sum() - rp.sum() / np_.sum()
    idx = rng.integers(0, len(days), (nb, len(days)))
    with np.errstate(invalid="ignore", divide="ignore"):
        bs = ra[idx].sum(1) / na[idx].sum(1) - rp[idx].sum(1) / np_[idx].sum(1)
    bs = bs[np.isfinite(bs)]
    p = min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))
    return est * 100, np.percentile(bs, 2.5) * 100, np.percentile(bs, 97.5) * 100, p, ra.sum() / na.sum() * 100


def bh(p):
    p = np.asarray(p)
    o = np.argsort(p)
    q = p[o] * len(p) / (np.arange(len(p)) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q)
    out[o] = np.minimum(q, 1)
    return out


def score(D, flav, classes=("BUYER-TIME", "SELLER-TIME", "MIXED", "ABSORPTION"), plain=True):
    days = sorted(D.day.unique())
    rows = []
    for side, sl in ((1, "from BELOW"), (-1, "from ABOVE"), (0, "both")):
        S = D if side == 0 else D[D.side == side]
        P = S[S.kind == "PLACEBO"]
        A = S[S.kind == "PLAIN"]
        if plain:
            e, l, u, p, rv = cell(A, P, days)
            rows.append(dict(flavour="-", level="PLAIN (all peaks)", arrival=sl, n=len(A), reverse=rv, vs_placebo=e, lo=l, hi=u, p=p))
        if plain: rows.append(dict(flavour="-", level="PLACEBO", arrival=sl, n=round(P.w.sum()), reverse=day_counts(P, days)[0].sum()
                         / day_counts(P, days)[1].sum() * 100, vs_placebo=np.nan, lo=np.nan, hi=np.nan, p=np.nan))
        for f in flav:
            for c in classes:
                A = S[(S.kind == "PLAIN") & (S[f] == c)]
                if len(A) < 20:
                    continue
                e, l, u, p, rv = cell(A, P, days)
                rows.append(dict(flavour=f, level=c, arrival=sl, n=len(A), reverse=rv, vs_placebo=e, lo=l, hi=u, p=p))
    return pd.DataFrame(rows)


def with_q(R):
    m = R.p.notna()
    R.loc[m, "q"] = bh(R.loc[m, "p"])
    return R


def main():
    if "--build" in sys.argv:
        build()
        return
    if "--three" in sys.argv:
        three()
        return
    S = load_cache()
    print(f"{len(S)} odd-month sessions {min(S)}..{max(S)}; delta join cover median "
          f"{np.median([v['cover'][0] for v in S.values()]):.3f}; deadband {DEAD}")
    # machinery: SPYBAR (bar approximation) vs SL (exact tape) bracket signs
    agree, corr = [], []
    for v in S.values():
        a = bracket_signs(v["sec"], v["net_SL"], v["gross_SL"])
        b = bracket_signs(v["sec"], v["net_SPYBAR"], v["gross_SPYBAR"])
        m = (a != 0) & (b != 0)
        agree.append((a[m] == b[m]).mean() if m.any() else np.nan)
        x = [v["net_SL"][(v["sec"] >= RTH0 + k * 1800) & (v["sec"] < RTH0 + (k + 1) * 1800)].sum() for k in range(13)]
        y = [v["net_SPYBAR"][(v["sec"] >= RTH0 + k * 1800) & (v["sec"] < RTH0 + (k + 1) * 1800)].sum() for k in range(13)]
        corr.append(np.corrcoef(x, y)[0, 1])
    print(f"M0 bar approximation on SPY: bracket sign agreement (both signed) {np.nanmean(agree):.3f}, "
          f"bracket net corr median {np.nanmedian(corr):.3f}")
    p = os.path.join(CACHE, f"_touches_d{DEAD}.pkl")
    if os.path.exists(p) and "--rebuild" not in sys.argv:
        D, sgn = pd.read_pickle(p)
    else:
        D, sgn = run_levels(S, FLAV)
        pd.to_pickle((D, sgn), p)
    print("share of brackets signed: " + ", ".join(f"{f} {v:.2f}" for f, v in sgn.items()))
    print(f"{D.day.nunique()} touch days, {len(D)} touches (plain {(D.kind == 'PLAIN').sum()}, "
          f"placebo {(D.kind == 'PLACEBO').sum()} x 0.2)")
    for f in FLAV:
        print(f"  {f:7s} peak labels: " + ", ".join(f"{k} {v}" for k, v in
                                                    D[D.kind == 'PLAIN'].drop_duplicates(['day', 'price'])[f].value_counts().items()))
    R = with_q(pd.concat([score(D, FLAV),
                          score(D, [f + "_bin" for f in FLAV], ("BIN-BUY", "BIN-SELL", "BIN-FLAT"), plain=False)]))
    pd.set_option("display.width", 200)
    print(R.round(3).to_string(index=False))
    print("\ncells with q < 0.10 (either direction):")
    print(R[R.q < 0.10].round(3).to_string(index=False))
    # stall share, plain vs placebo (levels that STOP price rather than turn it)
    st = D.groupby("kind").apply(lambda x: np.average(x.res == "STALL", weights=x.w) * 100)
    print("\nstall share %:", st.round(1).to_dict())


# ---------------------------------------------------------------- three-way (ES levels; exploratory)
def three():
    import explore_signed_tpo as est
    S = load_cache()
    E = est.load("ES")
    days = sorted(d for d in E if d in S and odd(d))
    print(f"three-way: {len(days)} sessions with ES tape + options cache (odd months only) {days[0]}..{days[-1]}")
    rows = []
    for prev, day in zip(days[:-1], days[1:]):
        if (prev.year, prev.month) != (day.year, day.month) or (day - prev).days > 5:
            continue
        sec, buy, sell, last = E[prev]
        B = 0.25 * max(1, round(2e-4 * np.median(last) / 0.25))
        bi, lo, nb, tpo, touched, picked = peaks(sec, last, B)
        O = S[prev]
        sgs = {"ES": bracket_signs(sec, buy - sell, buy + sell),
               "SL": bracket_signs(O["sec"], O["net_SL"], O["gross_SL"]),
               "SPXW": bracket_signs(O["sec"], O["net_SPXW"], O["gross_SPXW"])}
        agree = np.where((sgs["ES"] == sgs["SL"]) & (sgs["SL"] == sgs["SPXW"]), sgs["ES"], 0.0)
        labs = {}
        for name, sg in list(sgs.items()) + [("AGREE", agree)]:
            stpo = np.zeros(nb)
            for k in range(13):
                stpo[touched[k]] += sg[k]
            labs[name] = ["BUYER-TIME" if stpo[i] / tpo[i] >= 1 / 3 else
                          ("SELLER-TIME" if stpo[i] / tpo[i] <= -1 / 3 else "MIXED") for i in picked]
        lv = [dict(price=(lo + i + 0.5) * B, kind="PLAIN", w=1.0, **{n: labs[n][j] for n in labs})
              for j, i in enumerate(picked)]
        ok = [i for i in range(nb) if all(abs(i - j) >= 3 for j in picked)]
        for _ in range(5 * len(picked)):
            if ok:
                i = ok[rng.integers(0, len(ok))]
                lv.append(dict(price=(lo + i + 0.5) * B, kind="PLACEBO", w=0.2, **{n: "PLACEBO" for n in labs}))
        s2, _b, _s, l2 = E[day]
        for L in lv:
            for t, side, res in touches(s2, l2, L["price"], B / 2, 2 * B):
                rows.append(dict(day=day, t=t, side=side, res=res, **L))
        rows_agree = (agree != 0).mean()
    D = pd.DataFrame(rows)
    print(f"{D.day.nunique()} touch days, {len(D)} touches")
    for n in ("ES", "SL", "SPXW", "AGREE"):
        print(f"  {n:6s} peak labels: " + ", ".join(f"{k} {v}" for k, v in
                                                   D[D.kind == 'PLAIN'].drop_duplicates(['day', 'price'])[n].value_counts().items()))
    R = with_q(score(D, ["ES", "SL", "SPXW", "AGREE"], classes=("BUYER-TIME", "SELLER-TIME", "MIXED")))
    pd.set_option("display.width", 200)
    print(R.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
