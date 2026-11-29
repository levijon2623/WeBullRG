"""
explore_sessions.py -- ASIA / LONDON / NEW YORK SESSION STRUCTURE on ES (user, 2026-11-28, "International_Price_Study":
ICT / Market Profile lore -- the London Judas swing, Power of Three, midnight open, London VWAP magnet, overnight extremes,
London overextension / inside days). DESCRIPTIVE, DISCOVERY ONLY: ES ODD calendar months. ES even months are the holdout;
NQ and RTY are NOT opened (replication samples for anything pre-registered later).

DATA lake/silver/futures-ohlcv-1m/ES.parquet (Databento, continuous by volume, 2019-01 .. 2026-11). SESSION D = 18:00
ET on D-1 .. 16:59 ET on D. Kept: full RTH (>= 380 minutes 09:30-15:59) and full London (>= 170 of 02:00-04:59), no
contract roll inside the session (31 sessions have one: the continuous price jumps 60-90 bp there).
WINDOWS (ET, as the lore states them): ASIA 19:00-01:59, LONDON 02:00-04:59, NY PRE 05:00-09:29, RTH 09:30-15:59,
OVERNIGHT (ON) 18:00-09:29, 24H 18:00-16:59, MIDNIGHT OPEN = the 00:00 bar's open, LONDON VWAP = volume-weighted typical
price 03:00-08:29, 5-DAY ADR = mean 24H range of the 5 prior kept sessions.

THE RANDOM-WALK BASELINE (every claim): 50 paths per session that keep each real minute's |return| and flip its sign
at random -- the exact volatility clock (quiet Asia, the London open, busy RTH), no direction, no sequence. Every rule
is applied to the real path and to each random path the same way; the baseline is the random paths' rate.

CLAIMS MEASURED (real rate vs the baseline's rate):
  C1  London sets the 24H extreme: P(London high = 24H high OR London low = 24H low); also where each extreme falls.
  C2  Judas swing: London sweeps exactly ONE side of the Asia range (beyond its high or its low, not both) ->
      (a) RTH reaches the UNSWEPT Asia side; (b) RTH closes in the direction away from the swept side.
  C3  Power of Three (same events): the RTH move (09:30 open -> 15:59 close) points to the unswept side.
  C4  Midnight open: 09:30 open BELOW the midnight open ("discount") -> RTH up; ABOVE -> RTH down.
  C5  London VWAP magnet: RTH touches the London VWAP 09:30-10:29 (given it starts away from it).
  C6  "RTH rarely leaves both ONH and ONL intact": P(RTH trades through neither overnight extreme).
  C7  London overextension: ON range by 08:00 >= 70% of the 5-day ADR -> RTH moves AGAINST the overnight direction
      (overnight direction = 08:00 price vs the 18:00 open); also RTH range vs other days.
  C8  London inside day (no sweep of either Asia side) -> RTH sweeps the ONH or ONL by 10:29; and 09:30-10:29 range vs
      other days (in units of the 5-day ADR).

    python explore_sessions.py
"""
from __future__ import annotations

import os

import numpy as np
import polars as pl

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
NP = 50
rng = np.random.default_rng(20261128)
# session minute index: 0 = 18:00 ET of the prior day .. 1379 = 16:59
def idx(hh, mm):
    m = hh * 60 + mm
    return m - 1080 if m >= 1080 else m + 360


ASIA = (idx(19, 0), idx(2, 0))
LON = (idx(2, 0), idx(5, 0))
PRE = (idx(5, 0), idx(9, 30))
RTH = (idx(9, 30), idx(16, 0))
ON = (0, idx(9, 30))
MID = idx(0, 0)
VW = (idx(3, 0), idx(8, 30))
H8 = idx(8, 0)
FIRST = (idx(9, 30), idx(10, 30))
N = 1380


def sessions(prod="ES"):
    x = pl.read_parquet(f"lake/silver/futures-ohlcv-1m/{prod}.parquet").with_columns(
        m=pl.col("ts_et").dt.hour().cast(pl.Int32) * 60 + pl.col("ts_et").dt.minute().cast(pl.Int32),
        d=pl.col("ts_et").dt.date())
    x = x.with_columns(sess=pl.when(pl.col("m") >= 1080).then(pl.col("d") + pl.duration(days=1)).otherwise(pl.col("d")),
                       i=pl.when(pl.col("m") >= 1080).then(pl.col("m") - 1080).otherwise(pl.col("m") + 360))
    x = x.filter(pl.col("i") < N)
    out = {}
    for (s,), g in x.group_by("sess"):
        if g["instrument_id"].n_unique() > 1:
            continue
        i = g["i"].to_numpy()
        rth = ((i >= RTH[0]) & (i < RTH[1])).sum()
        lon = ((i >= LON[0]) & (i < LON[1])).sum()
        if rth < 380 or lon < 170 or i.min() > 5:
            continue
        O = np.full(N, np.nan); H = O.copy(); L = O.copy(); C = O.copy(); V = np.zeros(N)
        O[i], H[i], L[i], C[i], V[i] = g["open"], g["high"], g["low"], g["close"], g["volume"]
        out[s] = (O, H, L, C, V)
    return dict(sorted(out.items()))


def fill(O, H, L, C):
    """carry the last close through missing minutes (a flat minute)."""
    c = C.copy()
    for k in range(N):
        if not np.isfinite(c[k]):
            c[k] = c[k - 1] if k else O[np.isfinite(O)][0]
    o, h, l = O.copy(), H.copy(), L.copy()
    miss = ~np.isfinite(o)
    o[miss] = np.r_[c[0], c[:-1]][miss]; h[miss] = np.maximum(o, c)[miss]; l[miss] = np.minimum(o, c)[miss]
    return o, h, l, c


def random_paths(o, h, l, c, n):
    """sign-flipped paths: per minute the bar's open->close step and its high / low excursions keep their size, the
    whole bar's direction flips at random; a bar's open is the previous close (gaps between bars kept as steps too)."""
    step = np.log(c / o)
    gap = np.log(o / np.r_[o[0], c[:-1]])
    up, dn = np.log(h / np.maximum(o, c)), np.log(np.minimum(o, c) / l)
    s = rng.choice([-1.0, 1.0], size=(n, N))
    g = rng.choice([-1.0, 1.0], size=(n, N))
    lo_ = np.log(o[0]) + np.cumsum(g * gap + s * step, axis=1) - s * step         # log open of each bar
    lc = lo_ + s * step
    hi = np.maximum(lo_, lc) + np.where(s > 0, up, dn)
    lw = np.minimum(lo_, lc) - np.where(s > 0, dn, up)
    return np.exp(lo_), np.exp(hi), np.exp(lw), np.exp(lc)


def metrics(o, h, l, c, v, adr):
    """every claim's quantities on one path (arrays over the session's minutes)."""
    r = {}
    seg = lambda a, w: a[w[0]:w[1]]                                    # noqa: E731
    H24, L24 = h.max(), l.min()
    ah, al = seg(h, ASIA).max(), seg(l, ASIA).min()
    lh, ll = seg(h, LON).max(), seg(l, LON).min()
    rh, rl = seg(h, RTH).max(), seg(l, RTH).min()
    onh, onl = seg(h, ON).max(), seg(l, ON).min()
    ro, rc = o[RTH[0]], c[RTH[1] - 1]
    r["C1"] = bool(lh >= H24 or ll <= L24)
    r["hi_win"] = int(np.argmax(h)); r["lo_win"] = int(np.argmin(l))
    up_sweep, dn_sweep = lh > ah, ll < al
    r["one_sided"] = None
    if up_sweep != dn_sweep:
        side = 1 if up_sweep else -1                                     # the swept side
        r["one_sided"] = side
        r["C2a"] = bool(rl < al) if side > 0 else bool(rh > ah)          # RTH reaches the UNSWEPT Asia side
        r["C2b"] = bool((rc - ro) * side < 0)                            # RTH closes away from the swept side
        r["C3"] = r["C2b"]
    r["inside"] = bool(not up_sweep and not dn_sweep)
    mo = o[MID]
    r["C4"] = None if ro == mo else bool((rc - ro) * (1 if ro < mo else -1) > 0)
    tp = (seg(h, VW) + seg(l, VW) + seg(c, VW)) / 3
    vv = seg(v, VW)
    r["C5"] = None
    if vv.sum() > 0:
        lv = float((tp * vv).sum() / vv.sum())
        if not (seg(l, FIRST)[0] <= lv <= seg(h, FIRST)[0]):             # not already touching it at 09:30
            r["C5"] = bool(seg(l, FIRST).min() <= lv <= seg(h, FIRST).max())
    r["C6"] = bool(rh <= onh and rl >= onl)
    r["C7"] = None
    if adr:
        onr = h[:H8].max() - l[:H8].min()
        r["ext"] = onr / adr >= 0.70
        dirn = np.sign(c[H8 - 1] - o[0])
        r["C7"] = None if dirn == 0 else bool((rc - ro) * dirn < 0)
        r["rth_rng"] = (rh - rl) / adr
        r["first_rng"] = (seg(h, FIRST).max() - seg(l, FIRST).min()) / adr
    r["C8"] = bool(seg(h, FIRST).max() > onh or seg(l, FIRST).min() < onl)
    return r


def main():
    S = sessions("ES")
    keys = [s for s in S if s.month % 2 == 1]                            # DISCOVERY: odd months
    ranges = {s: np.nanmax(S[s][1]) - np.nanmin(S[s][2]) for s in S}
    order = list(S)
    real, null = [], []
    for s in keys:
        k = order.index(s)
        prev = [ranges[order[j]] for j in range(max(0, k - 5), k)]
        adr = float(np.mean(prev)) if len(prev) == 5 else None
        O, H, L, C, V = S[s]
        o, h, l, c = fill(O, H, L, C)
        real.append(metrics(o, h, l, c, V, adr))
        P = random_paths(o, h, l, c, NP)
        null.append([metrics(P[0][j], P[1][j], P[2][j], P[3][j], V, adr) for j in range(NP)])
    print(f"ES DISCOVERY (odd months): {len(real)} sessions {keys[0]} .. {keys[-1]} (of {len(S)} kept; rolls excluded)")
    hm = lambda i: f"{((i + 1080) // 60) % 24:02d}:{(i + 1080) % 60:02d}"   # noqa: E731

    def rate(lst, key, cond=lambda r: True):
        v = [r[key] for r in lst if cond(r) and r.get(key) is not None]
        return (np.mean(v) * 100 if v else np.nan), len(v)

    def line(lab, key, cond=lambda r: True):
        a, n = rate(real, key, cond)
        b = np.nanmean([rate(ps, key, cond)[0] for ps in zip(*null)])
        print(f"  {lab:<74} real {a:5.1f}%  random walk {b:5.1f}%  (n {n})")

    print("\nC1 London (02:00-04:59) sets the 24H high or low")
    line("London high = 24H high OR London low = 24H low", "C1")
    for nm, kk in (("24H HIGH", "hi_win"), ("24H LOW", "lo_win")):
        wins = [("Asia 19-02", ASIA), ("London 02-05", LON), ("NY pre 05-09:30", PRE), ("RTH 09:30-16", RTH), ("18-19 / 16-17", None)]
        def where(lst):
            out = []
            for nm2, w in wins:
                if w is None:
                    out.append(np.mean([(r[kk] < ASIA[0]) or (r[kk] >= RTH[1]) for r in lst]) * 100)
                else:
                    out.append(np.mean([w[0] <= r[kk] < w[1] for r in lst]) * 100)
            return out
        a = where(real); b = np.mean([where(ps) for ps in zip(*null)], axis=0)
        print(f"  where the {nm} is set: " + " | ".join(f"{w[0]} {x:4.1f}% (rw {y:4.1f}%)" for w, x, y in zip(wins, a, b)))
    print("\nC2 / C3 Judas swing: London sweeps ONE side of the Asia range")
    line("one-sided sweep happens", "one_sided", lambda r: True) if False else None
    a = np.mean([r["one_sided"] is not None for r in real]) * 100
    b = np.mean([np.mean([r["one_sided"] is not None for r in ps]) * 100 for ps in zip(*null)])
    print(f"  {'London sweeps exactly one side':<74} real {a:5.1f}%  random walk {b:5.1f}%")
    line("C2a  ... then RTH reaches the UNSWEPT Asia side", "C2a")
    line("C2b/C3  ... RTH (open->close) moves AWAY from the swept side", "C2b")
    for sd, lab in ((1, "high swept (bearish lore)"), (-1, "low swept (bullish lore)")):
        line(f"       {lab}: RTH away from the swept side", "C2b", lambda r, sd=sd: r["one_sided"] == sd)
    print("\nC4 Midnight open (00:00) as premium / discount")
    line("RTH moves toward / through the midnight open's side (open below -> up, above -> down)", "C4")
    print("\nC5 London VWAP (03:00-08:29) as a 09:30-10:29 magnet")
    line("RTH touches the London VWAP by 10:29 (not touching at 09:30)", "C5")
    print("\nC6 overnight extremes")
    line("RTH leaves BOTH the ONH and ONL intact", "C6")
    print("\nC7 London overextension (ON range by 08:00 >= 70% of the 5-day ADR)")
    a = np.mean([bool(r.get("ext")) for r in real if "ext" in r]) * 100
    print(f"  overextended nights: {a:.1f}% of sessions")
    line("overextended -> RTH moves AGAINST the overnight direction", "C7", lambda r: bool(r.get("ext")))
    line("normal nights -> RTH moves against the overnight direction", "C7", lambda r: ("ext" in r and not r["ext"]))
    ex = [r["rth_rng"] for r in real if bool(r.get("ext"))]; nx = [r["rth_rng"] for r in real if "ext" in r and not r["ext"]]
    print(f"  RTH range in ADR units: overextended median {np.median(ex):.2f} vs other nights {np.median(nx):.2f}")
    print("\nC8 London inside day (neither Asia side swept)")
    a = np.mean([r["inside"] for r in real]) * 100
    print(f"  inside London days: {a:.1f}%")
    line("inside -> RTH sweeps the ONH or ONL by 10:29", "C8", lambda r: r["inside"])
    line("other days -> RTH sweeps the ONH or ONL by 10:29", "C8", lambda r: not r["inside"])
    fi = [r["first_rng"] for r in real if r["inside"] and "first_rng" in r]
    fo = [r["first_rng"] for r in real if not r["inside"] and "first_rng" in r]
    print(f"  09:30-10:29 range in ADR units: inside days median {np.median(fi):.3f} vs other days {np.median(fo):.3f}")


if __name__ == "__main__":
    main()
