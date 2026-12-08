"""
explore_ema_stack.py -- STEP 1 of the EMA trend-scoring engine (user, 2026-12-08): score the 5/9/21 EMA stack against
what price did NEXT, find where it is right and where it is wrong. EXPLORATORY, ODD calendar months only (the even
months are the holdout for whatever step 2 builds). The user's notes (EMA.txt): the stack separates trend
CONTINUATION from BREAKDOWN; enter on pullback reclaims, not crosses; compression warns; a body close through the 21
plus a failed retest is a breakdown; tangled lines with a flat 21 = chop.

DATA     ES: lake/silver/futures-ohlcv-1m/ES.parquet via explore_sessions.sessions (session 18:00 D-1 .. 16:59 D,
         roll sessions dropped); evaluated RTH 09:30-15:59 and OVERNIGHT 18:00-09:29 separately.
         SPY: historical/SPY.parquet, 08:00-16:00 bars (EMAs warm up pre-market), evaluated RTH 09:30-15:59.
         Missing minutes carry the last close (explore_sessions.fill).
STACK    EMA 5 / 9 / 21 (ewm span, adjust=False) on 1-minute bars and on 3-minute bars (clock-aligned), from the start
         of the loaded window; first 21 bars blank. Evaluated at every bar close.
TRUTH    from that close P, a 1-minute path forward: barrier b = 1 x sigma1 x sqrt(H) (sigma1 = std of 1-min log
         returns over the prior 60 min). CONT = the barrier in the stack's direction is hit first within H minutes,
         BRK = the opposite one first, TIMEOUT = neither, BOTH = both inside one minute (excluded from the share).
         H = 5, 10, 15, 30 min. The score is the CONTINUATION SHARE C / (C + B): a driftless random walk gives 50%.
NULL     every session is also run as a sign-flipped path (each 1-minute bar keeps its size, direction random --
         explore_sessions' random walk with the real volatility clock) with the identical machinery; excess = real
         share - null share, interval by resampling days (2,000).
STATES   direction d = side of EMA5 vs EMA21 (the stack's claim).
  ALL          every bar (momentum / reversion at all)
  FULL         5 > 9 > 21 (or mirrored) | FAN = FULL with all three sloping in d and the 5-21 gap widening
  TANGLED      |21 slope| < 0.3 sigma per 3 bars and all three within 0.5 sigma (chop: says "no trade")
  CROSS        EMA5 crosses EMA21 this bar, d = the cross direction (what the notes say NOT to trade)
  RECLAIM      the notes' continuation entry: a full stack within the last 15 bars, a close inside the 9-21 pocket in
               the last 10, no close beyond the 21, previous close on the wrong side of the 5 and this close back across
  COMPRESS     early warning: 5 crosses back through 9 while the 21 still slopes the old way -> scored in the OLD
               direction (the notes predict continuation BELOW baseline)
  BREAK_BODY   a body >= 60% of the range closing through the 21 against a 9-over-21 trend, d = the new direction
  BREAK_RETEST the notes' breakdown: within 10 bars of a BREAK_BODY, a bar tags the underside of the 9/21 cluster,
               closes back beyond it with a lower high (higher low), no close back across in between
SLICES   (where it is right / wrong) time of day, sigma tercile, VWAP side agreeing with d, the 5-min EMA21 slope
         agreeing with d, SPY prior-day net GEX sign, and the day's RTH shape (|close-open| / range >= 0.5 = trend day;
         an OUTCOME label, descriptive only).

RESULT (odd months, 2026-12-08; ES 969 sessions, SPY 380 days; full printout _ema_stack_odd.txt)
  The stack has ~no skill: continuation shares 47.5-52% everywhere, excess over the sign-flip null within about +-3 pts.
  ES RTH ALL / FULL / FAN ~0 (1m and 3m, every horizon); overnight 3m FULL +1.2..+1.4 (small momentum).
  SPY RTH: the stack is slightly WRONG, ALL -1.5..-2.0 pts (1-min reversion), FULL -2.
  CROSS 5x21 -1..-2.3 (the notes are right not to trade it). RECLAIM (the notes' continuation entry) ~0 on ES 1m,
  -2..-6 on short horizons on 3m / SPY. COMPRESS (early warning) is BACKWARDS: the old trend continues MORE, +2..+3 ES.
  BREAK_BODY -1.8..-2.3 (breaks through the 21 fail more often than chance); the failed-retest rule adds nothing.
  TANGLED timeout 42.9% vs 41.2% overall (barely identifies chop).
  WHERE: trend days +1.6..+4.2 vs range days -1.5..-4.8 (outcome label: the stack works only when the day trends);
  prior-day GEX+ -2..-5 (positive gamma = reversion), GEX- ~0; VWAP side / 5-min EMA21 agreement add nothing on ES and
  hurt on SPY; ES 10:00-11:30 +1.5..+1.9. Best cells ~+2..+5 pts on a 50% race = ~0.05 sigma -> not tradeable alone.
  Step 2 lead: the DAY (trend vs range, gamma sign) decides whether the stack is right -> predict the day, not the minute.

    python -X utf8 explore_ema_stack.py            (-> _ema_stack_cache/rows_odd.pkl + printout)
"""
from __future__ import annotations

import datetime as dt
import os
import sys

import numpy as np
import pandas as pd
import polars as pl

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import explore_sessions as X                                       # noqa: E402

CACHE = os.path.join(ROOT, "_ema_stack_cache")
HS = (5, 10, 15, 30)
TFS = (1, 3)
SIG_WIN = 60
NB = 2000
rng = np.random.default_rng(20261208)


# ---------------------------------------------------------------- data
def spy_days():
    d = pl.read_parquet("historical/SPY.parquet", columns=["minute_et", "open", "high", "low", "close", "volume"])
    d = d.with_columns(m=pl.col("minute_et").dt.hour().cast(pl.Int32) * 60 + pl.col("minute_et").dt.minute().cast(pl.Int32),
                       day=pl.col("minute_et").dt.date()).filter((pl.col("m") >= 480) & (pl.col("m") < 960))
    N = 480
    out = {}
    for (day,), g in d.group_by("day"):
        i = (g["m"] - 480).to_numpy()
        if ((i >= 90) & (i < 480)).sum() < 380:
            continue
        O = np.full(N, np.nan); H = O.copy(); L = O.copy(); C = O.copy(); V = np.zeros(N)
        O[i], H[i], L[i], C[i], V[i] = g["open"], g["high"], g["low"], g["close"], g["volume"].fill_null(0)
        out[day] = (O, H, L, C, V)
    return dict(sorted(out.items()))


def fill(O, H, L, C):
    c = C.copy()
    first = O[np.isfinite(O)][0]
    for k in range(len(c)):
        if not np.isfinite(c[k]):
            c[k] = c[k - 1] if k else first
    o, h, l = O.copy(), H.copy(), L.copy()
    miss = ~np.isfinite(o)
    o[miss] = np.r_[c[0], c[:-1]][miss]
    h[miss] = np.maximum(o, c)[miss]
    l[miss] = np.minimum(o, c)[miss]
    return o, h, l, c


def flip(o, h, l, c):
    """one sign-flipped path (size of every step / gap / excursion kept, direction random)."""
    n = len(c)
    step = np.log(c / o)
    gap = np.log(o / np.r_[o[0], c[:-1]])
    up, dn = np.log(h / np.maximum(o, c)), np.log(np.minimum(o, c) / l)
    s = rng.choice([-1.0, 1.0], size=n)
    g = rng.choice([-1.0, 1.0], size=n)
    lo_ = np.log(o[0]) + np.cumsum(g * gap + s * step) - s * step
    lc = lo_ + s * step
    hi = np.maximum(lo_, lc) + np.where(s > 0, up, dn)
    lw = np.minimum(lo_, lc) - np.where(s > 0, dn, up)
    return np.exp(lo_), np.exp(hi), np.exp(lw), np.exp(lc)


# ---------------------------------------------------------------- machinery
def ema(x, s):
    return pd.Series(x).ewm(span=s, adjust=False).mean().to_numpy().copy()


def rstd(r, w, mn):
    return pd.Series(r).rolling(w, min_periods=mn).std().to_numpy()


def first_hits(h, l, t_idx, P, b, H):
    """per eval point: 1 = up barrier first, -1 = down first, 0 = neither, 2 = both in one minute; and the H-min return."""
    n = len(h)
    pad = H
    hp = np.r_[h, np.full(pad, np.nan)]
    lp = np.r_[l, np.full(pad, np.nan)]
    W_h = np.lib.stride_tricks.sliding_window_view(hp[1:], H)[t_idx]
    W_l = np.lib.stride_tricks.sliding_window_view(lp[1:], H)[t_idx]
    upb, dnb = P * np.exp(b), P * np.exp(-b)
    hu = W_h >= upb[:, None]
    hd = W_l <= dnb[:, None]
    big = H + 5
    fu = np.where(hu.any(1), hu.argmax(1), big)
    fd = np.where(hd.any(1), hd.argmax(1), big)
    res = np.where((fu == big) & (fd == big), 0, np.where(fu < fd, 1, np.where(fd < fu, -1, 2)))
    valid = np.isfinite(W_h).all(1)
    return res, valid


def bars_tf(o, h, l, c, v, tf):
    if tf == 1:
        return o, h, l, c, v
    n = len(c) // tf
    R = lambda x: x[: n * tf].reshape(n, tf)                       # noqa: E731
    return R(o)[:, 0], R(h).max(1), R(l).min(1), R(c)[:, -1], R(v).sum(1)


def run_session(o, h, l, c, v, windows, tf):
    """rows (dict of arrays) for the bars of timeframe tf whose 1-min close index lies in one of the windows
    [(label, lo, hi, vwap_anchor)]; EMAs / events computed once over the whole loaded session."""
    n1 = len(c)
    r1 = np.r_[np.nan, np.diff(np.log(c))]
    sig1 = rstd(r1, SIG_WIN, 20)
    # VWAP from each window's anchor; win label per 1-min index
    tp = (h + l + c) / 3
    vwap = np.full(n1, np.nan)
    wlab = np.full(n1, "", dtype=object)
    for lab, lo, hi, anc in windows:
        vv = np.where(np.arange(n1) >= anc, v, 0.0)
        cvol = np.cumsum(vv)
        vw_ = np.where(cvol > 0, np.cumsum(tp * vv) / np.maximum(cvol, 1e-9), np.nan)
        vwap[lo:hi] = vw_[lo:hi]
        wlab[lo:hi] = lab
    eval_lo, eval_hi = min(w[1] for w in windows), max(w[2] for w in windows)
    # 5-min EMA21 (last completed 5-min bar)
    c5 = c[4::5]
    e5m = ema(c5, 21)
    e5m[:21] = np.nan
    O, Hh, Ll, C, V = bars_tf(o, h, l, c, v, tf)
    nb = len(C)
    e5, e9, e21 = ema(C, 5), ema(C, 9), ema(C, 21)
    for e in (e5, e9, e21):
        e[:21] = np.nan
    rb = np.r_[np.nan, np.diff(np.log(C))]
    sigb = rstd(rb, max(SIG_WIN // tf, 10), 10) * C                # price units, per bar
    j = np.arange(nb)
    t1 = j * tf + tf - 1                                           # the 1-min index of the bar's close
    keep = (t1 >= eval_lo) & (t1 < eval_hi) & np.isfinite(e21) & np.isfinite(sigb) & (sigb > 0)
    keep &= wlab[np.minimum(t1, n1 - 1)] != ""
    keep &= np.isfinite(sig1[np.minimum(t1, n1 - 1)])
    d = np.sign(e5 - e21)
    lag = lambda x, k: np.r_[np.full(k, np.nan), x[:-k]]           # noqa: E731
    s21 = (e21 - lag(e21, 3)) / sigb
    s9 = (e9 - lag(e9, 3)) / sigb
    s5 = (e5 - lag(e5, 3)) / sigb
    gap = (e5 - e21) / sigb
    full = ((e5 > e9) & (e9 > e21)) | ((e5 < e9) & (e9 < e21))
    fan = full & (np.sign(s21) == d) & (np.sign(s9) == d) & (np.sign(s5) == d) & (np.abs(gap) > np.abs(lag(gap, 2)))
    spread = (np.fmax(np.fmax(e5, e9), e21) - np.fmin(np.fmin(e5, e9), e21)) / sigb
    tangled = (np.abs(s21) < 0.3) & (spread < 0.5)
    cross = (np.sign(e5 - e21) != np.sign(lag(e5 - e21, 1))) & np.isfinite(lag(e5 - e21, 1))
    # events, signed: +1 bullish / -1 bearish (the direction they are scored in)
    reclaim = np.zeros(nb); compress = np.zeros(nb); bbody = np.zeros(nb); bretest = np.zeros(nb)
    fullup = (e5 > e9) & (e9 > e21)
    fulldn = (e5 < e9) & (e9 < e21)
    for k in range(22, nb):
        for sgn, fl in ((1, fullup), (-1, fulldn)):
            # RECLAIM
            if sgn * (e9[k] - e21[k]) > 0 and sgn * s21[k] > 0 and fl[max(0, k - 15):k].any():
                win = slice(max(0, k - 10), k)
                inside = (sgn * (C[win] - e21[win]) >= 0) & (sgn * (e9[win] - C[win]) >= 0)
                beyond = (sgn * (C[max(0, k - 10):k + 1] - e21[max(0, k - 10):k + 1]) < 0).any()
                if inside.any() and not beyond and sgn * (C[k - 1] - e5[k - 1]) < 0 and sgn * (C[k] - e5[k]) > 0:
                    reclaim[k] = sgn
            # COMPRESS (old direction sgn)
            if (sgn * (e5[k] - e9[k]) < 0 and sgn * (e5[k - 1] - e9[k - 1]) >= 0 and sgn * (e9[k] - e21[k]) > 0
                    and sgn * s21[k] > 0):
                compress[k] = sgn
            # BREAK_BODY against a sgn trend -> new direction -sgn
            rng_ = Hh[k] - Ll[k]
            if (sgn * (e9[k - 1] - e21[k - 1]) > 0 and sgn * (C[k] - e21[k]) < 0 and sgn * (C[k] - O[k]) < 0
                    and rng_ > 0 and abs(C[k] - O[k]) >= 0.6 * rng_):
                bbody[k] = -sgn
                hi_before = (Hh if sgn > 0 else -Ll)[max(0, k - 5):k + 1].max()
                for m in range(k + 1, min(nb, k + 11)):
                    lvl = min(e9[m], e21[m]) if sgn > 0 else max(e9[m], e21[m])
                    if sgn * (C[m] - max(e9[m], e21[m]) if sgn > 0 else C[m] - min(e9[m], e21[m])) > 0:
                        break                                       # closed back across the cluster: invalidated
                    tag = Hh[m] >= lvl if sgn > 0 else Ll[m] <= lvl
                    back = C[m] < lvl if sgn > 0 else C[m] > lvl
                    lower = (Hh[m] if sgn > 0 else -Ll[m]) < hi_before
                    if tag and back and lower:
                        bretest[m] = -sgn
                        break
    idx = np.where(keep)[0]
    tt = t1[idx]
    P = c[tt]
    out = dict(t=tt, win=wlab[tt], d=d[idx], full=full[idx], fan=fan[idx], tangled=tangled[idx], cross=cross[idx],
               reclaim=reclaim[idx], compress=compress[idx], bbody=bbody[idx], bretest=bretest[idx],
               gap=gap[idx] * d[idx], s21=s21[idx] * d[idx], sig1=sig1[tt],
               vw=np.sign(P - vwap[tt]), htf=np.sign(np.r_[np.nan, np.diff(e5m)][np.clip((tt + 1) // 5 - 1, 0, len(e5m) - 1)]))
    for H in HS:
        b = 1.0 * sig1[tt] * np.sqrt(H)
        ok = tt + H < n1
        res = np.zeros(len(tt), dtype=np.int8)
        val = np.zeros(len(tt), dtype=bool)
        if ok.any():
            r_, v_ = first_hits(h, l, tt[ok], P[ok], b[ok], H)
            res[ok], val[ok] = r_, v_
        out[f"r{H}"] = res
        out[f"v{H}"] = val
    return out


def collect(name, days, eval_windows, months_ok):
    """eval_windows: list of (label, lo, hi, vwap_anchor) in 1-min indices."""
    rows = []
    for day, (O, H, L, C, V) in days.items():
        if not months_ok(day):
            continue
        o, h, l, c = fill(O, H, L, C)
        paths = {"real": (o, h, l, c)}
        paths["null"] = flip(o, h, l, c)
        for kind, (oo, hh, ll, cc) in paths.items():
            for tf in TFS:
                r = run_session(oo, hh, ll, cc, V, eval_windows, tf)
                if len(r["t"]) == 0:
                    continue
                df = pd.DataFrame(r)
                df["day"], df["kind"], df["tf"], df["inst"] = day, kind, tf, name
                rows.append(df)
    return pd.concat(rows, ignore_index=True)


# ---------------------------------------------------------------- reporting
def share_table(D, mask_fn, label, H):
    """continuation share (real vs null) for rows selected by mask_fn, scored in direction col 'sd'."""
    out = {}
    for kind in ("real", "null"):
        X = D[D.kind == kind]
        m = mask_fn(X)
        sd = X.loc[m, "sd"].to_numpy()
        res = X.loc[m, f"r{H}"].to_numpy()
        val = X.loc[m, f"v{H}"].to_numpy()
        res = np.where(val, res, 9)
        cont = (res == sd)
        brk = (res == -sd)
        out[kind] = pd.DataFrame(dict(day=X.loc[m, "day"].to_numpy(), cont=cont, dec=cont | brk,
                                      to=(res == 0), both=(res == 2), n=val))
    R, N = out["real"], out["null"]
    if R.n.sum() < 30:
        return None
    gr = R.groupby("day")[["cont", "dec"]].sum()
    gn = N.groupby("day")[["cont", "dec"]].sum()
    days = gr.index.union(gn.index)
    gr, gn = gr.reindex(days, fill_value=0), gn.reindex(days, fill_value=0)
    real = gr.cont.sum() / max(gr.dec.sum(), 1)
    null = gn.cont.sum() / max(gn.dec.sum(), 1)
    idx = rng.integers(0, len(days), (NB, len(days)))
    rc, rd = gr.cont.to_numpy()[idx].sum(1), gr.dec.to_numpy()[idx].sum(1)
    nc, nd = gn.cont.to_numpy()[idx].sum(1), gn.dec.to_numpy()[idx].sum(1)
    ex = (rc / np.maximum(rd, 1) - nc / np.maximum(nd, 1)) * 100
    lo, hi = np.percentile(ex, [2.5, 97.5])
    return dict(state=label, n=int(R.n.sum()), days=int(R.day.nunique()), cont=round(100 * real, 1),
                null=round(100 * null, 1), excess=round(100 * (real - null), 2), lo=round(lo, 2), hi=round(hi, 2),
                timeout=round(100 * R.to.sum() / max(R.n.sum(), 1), 1))


STATES = [
    ("ALL", lambda X: X.d != 0, "d"),
    ("FULL", lambda X: X.full, "d"),
    ("FAN", lambda X: X.fan, "d"),
    ("TANGLED", lambda X: X.tangled & (X.d != 0), "d"),
    ("CROSS 5x21", lambda X: X.cross & (X.d != 0), "d"),
    ("RECLAIM", lambda X: X.reclaim != 0, "reclaim"),
    ("COMPRESS (old dir)", lambda X: X.compress != 0, "compress"),
    ("BREAK_BODY", lambda X: X.bbody != 0, "bbody"),
    ("BREAK_RETEST", lambda X: X.bretest != 0, "bretest"),
]


def report(D, title):
    print(f"\n{'=' * 110}\n{title}\n{'=' * 110}")
    for tf in TFS:
        for win in sorted(D.win.unique()):
            S = D[(D.tf == tf) & (D.win == win)]
            if S.empty:
                continue
            print(f"\n-- {tf}-minute stack, {win}: continuation share C/(C+B) %, real vs sign-flip null, excess pts [95%], "
                  f"timeout %")
            rows = []
            for lab, fn, col in STATES:
                S2 = S.assign(sd=S[col])
                for H in HS:
                    r = share_table(S2, fn, lab, H)
                    if r:
                        rows.append(dict(H=H, **r))
            T = pd.DataFrame(rows)
            if T.empty:
                continue
            T["cell"] = T.apply(lambda r: f"{r.cont:5.1f}/{r.null:4.1f} {r.excess:+5.1f} [{r.lo:+.1f},{r.hi:+.1f}]", axis=1)
            piv = T.pivot(index="state", columns="H", values="cell").reindex([s[0] for s in STATES])
            nn = T[T.H == 15].set_index("state")[["n", "days", "timeout"]]
            print(piv.join(nn).dropna(how="all").to_string())


def slices(D, title, H=15):
    print(f"\n{'#' * 110}\nWHERE IT IS RIGHT / WRONG -- {title}, H = {H} min (excess pts over the null; real share in ())\n{'#' * 110}")
    D = D.copy()
    D["tod"] = pd.cut(D.t_mod, [0, 600, 690, 840, 961, 2000], labels=["09:30-10:00", "10:00-11:30", "11:30-14:00", "14:00-16:00", "x"])
    D["vol"] = D.groupby(["inst", "tf", "win"]).sig1.transform(lambda s: pd.qcut(s, 3, labels=["low", "mid", "high"]))
    D["vwap_agree"] = np.where(D.vw == D.d, "with VWAP side", "against")
    D["htf_agree"] = np.where(D.htf == D.d, "5m EMA21 agrees", "5m disagrees")
    for tf in TFS:
        for win in sorted(D.win.unique()):
            S = D[(D.tf == tf) & (D.win == win)]
            if S.empty:
                continue
            print(f"\n-- {tf}-minute stack, {win}")
            rows = []
            for lab, fn, col in STATES[:2] + STATES[5:]:
                for sl in ("tod", "vol", "vwap_agree", "htf_agree", "gex", "dayshape"):
                    if sl not in S or S[sl].isna().all():
                        continue
                    for val, g in S.groupby(sl, observed=True):
                        if val == "x":
                            continue
                        r = share_table(g.assign(sd=g[col]), fn, lab, H)
                        if r and r["n"] >= 200:
                            rows.append(dict(state=lab, slice=sl, value=val, txt=f"{r['excess']:+5.1f} ({r['cont']:.1f}) n{r['n']}"))
            T = pd.DataFrame(rows)
            if T.empty:
                continue
            for st, g in T.groupby("state", sort=False):
                print(f"  {st}: " + " | ".join(f"{r.value}: {r.txt}" for r in g.itertuples()))


def main():
    os.makedirs(CACHE, exist_ok=True)
    odd = lambda day: day.month % 2 == 1 and day < dt.date(2026, 12, 7)          # noqa: E731
    gex = pl.read_parquet("historical/GEXSPY.parquet", columns=["date", "net_gex_prior"]).to_pandas()
    gex = dict(zip(gex.date, np.where(gex.net_gex_prior > 0, "GEX+ (prior day)", np.where(gex.net_gex_prior < 0, "GEX-", None))))

    print("loading ES sessions ...", flush=True)
    ES = X.sessions("ES")
    # ES index: 0 = 18:00; RTH 09:30 = 930, 16:00 = 1320
    es = collect("ES", ES, [("RTH", 930, 1320, 930), ("OVERNIGHT", 0, 930, 0)], odd)
    es["t_mod"] = (es.t + 1080) % 1440
    print("loading SPY days ...", flush=True)
    SP = spy_days()
    spy = collect("SPY", SP, [("RTH", 90, 480, 90)], odd)
    spy["t_mod"] = spy.t + 480
    D = pd.concat([es, spy], ignore_index=True)
    D["gex"] = D.day.map(gex)
    # day shape (outcome label, descriptive): RTH |close - open| / range
    shape = {}
    for inst, days, lo, hi in (("ES", ES, 930, 1320), ("SPY", SP, 90, 480)):
        for day, (O, H, L, C, V) in days.items():
            o_, c_ = O[lo:hi], C[lo:hi]
            hh, ll = np.nanmax(H[lo:hi]), np.nanmin(L[lo:hi])
            fo, lc = o_[np.isfinite(o_)][0], c_[np.isfinite(c_)][-1]
            shape[(inst, day)] = "TREND day" if abs(lc - fo) / max(hh - ll, 1e-9) >= 0.5 else "range day"
    D["dayshape"] = [shape.get(k) for k in zip(D.inst, D.day)]
    D.to_pickle(os.path.join(CACHE, "rows_odd.pkl"))
    for inst in ("ES", "SPY"):
        report(D[D.inst == inst], f"{inst} -- ODD months, {D[D.inst == inst].day.nunique()} sessions")
    for inst in ("ES", "SPY"):
        slices(D[(D.inst == inst) & (D.win == "RTH")], f"{inst} RTH")


if __name__ == "__main__":
    main()
