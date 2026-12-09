"""
explore_signed_tpo.py -- SIGNED TPO levels vs plain TPO levels vs placebo levels, by arrival side (user, 2026-12-09).
EXPLORATORY: the true aggressor tape exists only 2026-07-27..2026-11-27 (~87 sessions per product), so every day is read;
anything found here goes to a forward test, not a holdout.

CONCEPT (user's notes): sign each 30-minute TPO bracket by its net aggressor delta; a price with lots of time AND a clear
sign shows which side built value there; heavy time with the OPPOSITE delta at that price = absorption.
DATA    lake/silver/futures-1s/{ES,NQ,RTY}: per second, aggressor buy / sell volume and last price, front contract,
        regular hours (09:30-16:00). Days before 2026-07-27 are fragments and are skipped.
LEVELS  from the PRIOR session's profile (known before today's open):
        bins of ~2 bp of price (ES 1.5 pts, NQ 5, RTY 0.5); 13 half-hour brackets; bracket sign = sign of its net delta
        (buy - sell) if |net| >= 5% of its volume, else 0.
        per bin: TPO = brackets that traded there; sTPO = sum of those brackets' signs; bin delta = aggressor delta of the
        seconds that printed in the bin.
        PLAIN   the TPO peaks: bins with TPO >= the 80th percentile, greedily the highest first, >= 3 bins apart, max 6.
        SIGNED  the same peaks labelled by time sign: BUYER-TIME sTPO/TPO >= +1/3, SELLER-TIME <= -1/3, MIXED between;
                ABSORPTION = a peak whose own bin delta is clearly (>= 5% of its volume) OPPOSITE its time sign.
        PLACEBO random bins inside the prior range, >= 3 bins from any peak, 5 draws per peak (weighted 1/5).
TOUCHES today 09:45-15:45, per level: price first >= R beyond the zone (zone = level +- half a bin; R = 2 bins), then
        enters the zone = a TOUCH from BELOW or from ABOVE. Within 15 min: THROUGH (R past the far side first), REVERSE
        (R back on the arrival side first), STALL (neither). Re-armed after each touch resolves.
SCORE   reverse share of decided touches and stall rate, per level class x arrival side, against placebo (difference with a
        day-bootstrap interval). The roles the notes imply: buyer-time / absorption-under-selling = support (expect more
        REVERSE when arrived at from ABOVE), seller-time = resistance (expect more REVERSE from BELOW).

RESULT (2026-12-09; 88 sessions per product, 25,107 touches; printout _signed_tpo.txt) -- exploratory, no edge overall.
  PLAIN TPO peaks vs placebo (reverse share of decided touches): ALL +0.5 pts [-1.4, +2.5]; ES +3.5 [+0.2, +7.5], NQ +1.3,
  RTY -3.2 [-5.9, -0.3] -> time-at-price peaks hold about as often as random prices (as every AMT level test here).
  SIGNED labels rarely apply (most peaks are MIXED: 3,102 of 4,461 touches). ES alone fits the notes' roles:
  SELLER-TIME arrived from below 90.9% reverse (n 22) +32.5 vs placebo, BUYER-TIME from above 78.6% (n 29) +21.6 --
  but NQ (+7.1 seller-time from ABOVE, buyer-time -2) and RTY (~0) do not repeat it; pooled +2.6 / +2.8 with CIs over 0.
  ABSORPTION: from below -4.7 [-9.4, -0.1] pooled (breaks through MORE than placebo; RTY -8.8), from above +1.2.
  Arrival side: nothing systematic beyond the ES cells above.
  READ: plain TPO = placebo; the signed version's one striking cell (ES, ~50 touches) does not replicate across products.

    python -X utf8 explore_signed_tpo.py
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
START = dt.date(2026, 7, 27)
TICK = {"ES": 0.25, "NQ": 0.25, "RTY": 0.1}
RTH0, RTH1 = 9 * 3600 + 30 * 60, 16 * 3600
T0, T1 = 9 * 3600 + 45 * 60, 15 * 3600 + 45 * 60
HOLD_S = 900
DEAD = float(os.environ.get('TPO_DEAD', '0.05'))   # bracket-sign deadband (share of volume); 5% signs only ~8% of ES/NQ brackets
rng = np.random.default_rng(20261217)


def load(prod):
    out = {}
    for f in sorted(glob.glob(f"lake/silver/futures-1s/date=*/{prod}.parquet")):
        day = dt.date.fromisoformat(f.split("date=")[1][:10])
        if day < START:
            continue
        d = pl.read_parquet(f, columns=["sec", "buy", "sell", "last"]).filter((pl.col("sec") >= RTH0) & (pl.col("sec") < RTH1))
        if len(d) < 5000:
            continue
        out[day] = (d["sec"].to_numpy(), d["buy"].to_numpy().astype(float), d["sell"].to_numpy().astype(float),
                    d["last"].to_numpy().astype(float))
    return out


def profile(sec, buy, sell, last, B):
    b = np.floor(last / B).astype(np.int64)
    lo, hi = b.min(), b.max()
    nb = hi - lo + 1
    tpo, stpo = np.zeros(nb), np.zeros(nb)
    bd = np.bincount(b - lo, weights=buy - sell, minlength=nb)
    bv = np.bincount(b - lo, weights=buy + sell, minlength=nb)
    for k in range(13):
        m = (sec >= RTH0 + k * 1800) & (sec < RTH0 + (k + 1) * 1800)
        if not m.any():
            continue
        net, vol = (buy[m] - sell[m]).sum(), (buy[m] + sell[m]).sum()
        sg = np.sign(net) if vol > 0 and abs(net) >= DEAD * vol else 0.0
        touched = np.unique(b[m] - lo)
        tpo[touched] += 1
        stpo[touched] += sg
    return lo, tpo, stpo, bd, bv


def levels(lo, tpo, stpo, bd, bv, B):
    nz = tpo[tpo > 0]
    thr = np.quantile(nz, 0.8)
    cand = sorted(np.flatnonzero(tpo >= thr), key=lambda i: -tpo[i])
    picked = []
    for i in cand:
        if all(abs(i - j) >= 3 for j in picked):
            picked.append(i)
        if len(picked) == 6:
            break
    out = []
    for i in picked:
        r = stpo[i] / tpo[i]
        time_lab = "BUYER-TIME" if r >= 1 / 3 else ("SELLER-TIME" if r <= -1 / 3 else "MIXED")
        dsh = bd[i] / bv[i] if bv[i] > 0 else 0.0
        absorb = (time_lab == "BUYER-TIME" and dsh <= -0.05) or (time_lab == "SELLER-TIME" and dsh >= 0.05) or \
                 (time_lab == "MIXED" and abs(dsh) >= 0.05)
        out.append(dict(price=(lo + i + 0.5) * B, kind="PLAIN", time=time_lab, absorb=absorb,
                        bin_delta_sign=np.sign(dsh) if abs(dsh) >= 0.05 else 0.0, w=1.0))
    nb = len(tpo)
    ok = [i for i in range(nb) if all(abs(i - j) >= 3 for j in picked)]
    for _ in range(5 * len(picked)):
        if not ok:
            break
        i = ok[rng.integers(0, len(ok))]
        out.append(dict(price=(lo + i + 0.5) * B, kind="PLACEBO", time="-", absorb=False, bin_delta_sign=0.0, w=0.2))
    return out


def touches(sec, last, L, z, R):
    """[(t_sec, side, result)] side +1 arrived from BELOW, -1 from ABOVE; result THROUGH / REVERSE / STALL."""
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


def build():
    rows = []
    for prod in ("ES", "NQ", "RTY"):
        S = load(prod)
        days = sorted(S)
        print(f"  {prod}: {len(days)} full sessions {days[0]}..{days[-1]}", flush=True)
        for prev, day in zip(days[:-1], days[1:]):
            sec, buy, sell, last = S[prev]
            B = TICK[prod] * max(1, round(2e-4 * np.median(last) / TICK[prod]))
            lv = levels(*profile(sec, buy, sell, last, B), B)
            sec2, _b, _s, last2 = S[day]
            for L in lv:
                for t, side, res in touches(sec2, last2, L["price"], B / 2, 2 * B):
                    rows.append(dict(prod=prod, day=day, t=t, side=side, res=res, **L))
    D = pd.DataFrame(rows)
    D.to_pickle(os.path.join("_ema_stack_cache", f"signed_tpo{'' if DEAD == 0.05 else '_d' + str(DEAD)}.pkl"))
    return D


def rev_share(x):
    d = x[x.res != "STALL"]
    return (np.average(d.res == "REVERSE", weights=d.w) * 100 if len(d) else np.nan,
            np.average(x.res == "STALL", weights=x.w) * 100 if len(x) else np.nan)


def diff_ci(A, P, nb=1000):
    days = sorted(set(A.day) | set(P.day))
    ga = {d: g for d, g in A.groupby("day")}
    gp = {d: g for d, g in P.groupby("day")}
    est = rev_share(A)[0] - rev_share(P)[0]
    bs = []
    for _ in range(nb):
        pick = rng.choice(len(days), len(days))
        a = pd.concat([ga[days[j]] for j in pick if days[j] in ga] or [A.iloc[:0]])
        p = pd.concat([gp[days[j]] for j in pick if days[j] in gp] or [P.iloc[:0]])
        if len(a) and len(p):
            bs.append(rev_share(a)[0] - rev_share(p)[0])
    return est, np.nanpercentile(bs, 2.5), np.nanpercentile(bs, 97.5)


def report(D):
    D = D.copy()
    D["cls"] = np.where(D.kind == "PLACEBO", "PLACEBO",
                        np.where(D.absorb, "ABSORPTION", D.time))
    for prod in ("ES", "NQ", "RTY", "ALL"):
        X = D if prod == "ALL" else D[D["prod"] == prod]
        print(f"\n{'=' * 100}\n{prod}: {X.day.nunique()} days, {len(X)} touches "
              f"(plain {int((X.kind == 'PLAIN').sum())}, placebo {int((X.kind == 'PLACEBO').sum())} x 0.2)\n{'=' * 100}")
        rows = []
        for side, sl in ((1, "from BELOW"), (-1, "from ABOVE"), (0, "both")):
            S = X if side == 0 else X[X.side == side]
            P = S[S.cls == "PLACEBO"]
            for cls in ("PLAIN (all peaks)", "BUYER-TIME", "SELLER-TIME", "MIXED", "ABSORPTION", "PLACEBO"):
                A = S[S.kind == "PLAIN"] if cls.startswith("PLAIN") else S[S.cls == cls]
                if len(A) < 20:
                    continue
                rv, st = rev_share(A)
                e, l, u = diff_ci(A, P, 400) if cls != "PLACEBO" else (np.nan, np.nan, np.nan)
                rows.append(dict(arrival=sl, level=cls, touches=len(A) if cls != "PLACEBO" else round(A.w.sum()),
                                 reverse=rv, stall=st, vs_placebo=e, lo=l, hi=u))
        print(pd.DataFrame(rows).round(1).to_string(index=False))


def main():
    p = os.path.join("_ema_stack_cache", f"signed_tpo{'' if DEAD == 0.05 else '_d' + str(DEAD)}.pkl")
    D = pd.read_pickle(p) if os.path.exists(p) and "--rebuild" not in sys.argv else build()
    report(D)


if __name__ == "__main__":
    main()
