"""
explore_signed_tpo_variants.py -- two variants of explore_signed_tpo.py (user, 2026-12-09). EXPLORATORY (same 88 sessions).

V-A  DEVELOPING PROFILE: at each half-hour boundary from 11:00 to 15:00, build TODAY's profile from the completed brackets
     so far (same bins / bracket signs / peak rule / labels / placebo as explore_signed_tpo), and test its levels only during
     the NEXT half hour (touch from 09:45-style arming inside that window, 15-min outcome). Fresh levels, no overnight gap.
V-B  PER-PRICE DELTA SIGN: the prior session's TPO peaks labelled by the aggressor delta that printed AT that price
     (bin delta >= +5% of its volume = BIN-BUY, <= -5% = BIN-SELL, else BIN-FLAT), instead of by the brackets' signs.
     Read: heavy time + aggressive SELLING at the price = passive buyers absorbing = support (expect REVERSE from ABOVE);
     heavy time + aggressive BUYING = passive sellers = resistance (expect REVERSE from BELOW).
Both: reverse share of decided touches vs placebo by class x arrival side, day-bootstrap intervals; ES / NQ / RTY / pooled.

RESULT (2026-12-09; printouts _signed_tpo_variants.txt (5% deadband) and _signed_tpo_variants_d02.txt (2%)):
  V-A DEVELOPING profile (34,038 touches): pooled ~0 at both deadbands -- plain peaks +0.7 pts vs placebo, buyer / seller /
      absorption -2.9..+5.0 with every interval spanning 0 (2%: +0.1..+2.3).
  V-B PER-PRICE delta sign (26,110 touches): pooled ~0 (BIN-BUY -2.2, BIN-SELL +0.5). One same-sign pattern on all three:
      peaks where aggressive BUYING printed, met from BELOW, break through MORE (ES -13.4, NQ -3.7, RTY -9.4; pooled -7.3
      [-13.3, -0.8]) -- the opposite of "passive sellers = resistance"; ES alone: BIN-SELL peaks hold from both sides
      (+14.4 [+6.6, +27.6], 62 touches), not on NQ / RTY.
  MAIN study re-run at 2% (_signed_tpo_d02.txt): signed classes now populated (buyer 1,074 / seller 645 touches) and still
  ~0 pooled (seller-time +3.2 [-0.7, +6.4], buyer +0.7); the ES role fit shrinks (seller-time from below +14.3, CI to -7).
  READ: no level edge in any version; signed TPO stays a display. Candidate for a forward log only: aggressive buying at a
  price -> broken from below (and absorption from below -4.3..-4.7, same direction).

    python -X utf8 explore_signed_tpo_variants.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import explore_signed_tpo as T                                    # noqa: E402

RTH0 = T.RTH0


def touches_window(sec, last, L, z, R, w0, w1):
    """explore_signed_tpo.touches restricted to touches starting in [w0, w1)."""
    save0, save1 = T.T0, T.T1
    T.T0, T.T1 = w0, w1
    try:
        return T.touches(sec, last, L, z, R)
    finally:
        T.T0, T.T1 = save0, save1


def build():
    rows = []
    for prod in ("ES", "NQ", "RTY"):
        S = T.load(prod)
        days = sorted(S)
        print(f"  {prod}: {len(days)} sessions", flush=True)
        for prev, day in zip(days[:-1], days[1:]):
            sec, buy, sell, last = S[day]
            B = T.TICK[prod] * max(1, round(2e-4 * np.median(last) / T.TICK[prod]))
            # V-A developing profile
            for kb in range(3, 12):                       # boundaries 11:00 .. 15:00
                b = RTH0 + kb * 1800
                m = sec < b
                if m.sum() < 500:
                    continue
                lv = T.levels(*T.profile(sec[m], buy[m], sell[m], last[m], B), B)
                for L in lv:
                    for t, side, res in touches_window(sec, last, L["price"], B / 2, 2 * B, b, min(b + 1800, T.T1)):
                        rows.append(dict(var="A developing", prod=prod, day=day, t=t, side=side, res=res, **L))
            # V-B per-price delta sign on the prior session's peaks
            sp, bp, sl, lp = S[prev]
            Bp = T.TICK[prod] * max(1, round(2e-4 * np.median(lp) / T.TICK[prod]))
            lo, tpo, stpo, bd, bv = T.profile(sp, bp, sl, lp, Bp)
            lv = T.levels(lo, tpo, stpo, bd, bv, Bp)
            for L in lv:
                if L["kind"] == "PLAIN":
                    L = dict(L, time={1.0: "BIN-BUY", -1.0: "BIN-SELL", 0.0: "BIN-FLAT"}[L["bin_delta_sign"]])
                for t, side, res in T.touches(sec, last, L["price"], Bp / 2, 2 * Bp):
                    rows.append(dict(var="B per-price", prod=prod, day=day, t=t, side=side, res=res, **L))
    D = pd.DataFrame(rows)
    D.to_pickle(os.path.join("_ema_stack_cache", f"signed_tpo_variants{'' if T.DEAD == 0.05 else '_d' + str(T.DEAD)}.pkl"))
    return D


def report(D):
    for var in ("A developing", "B per-price"):
        V = D[D["var"] == var].copy()
        V["cls"] = np.where(V.kind == "PLACEBO", "PLACEBO", V.time if var.startswith("B") else
                            np.where(V.absorb, "ABSORPTION", V.time))
        classes = (["PLAIN (all peaks)", "BUYER-TIME", "SELLER-TIME", "MIXED", "ABSORPTION"] if var.startswith("A")
                   else ["PLAIN (all peaks)", "BIN-BUY", "BIN-SELL", "BIN-FLAT"])
        for prod in ("ES", "NQ", "RTY", "ALL"):
            X = V if prod == "ALL" else V[V["prod"] == prod]
            print(f"\n{'=' * 100}\nVARIANT {var} -- {prod}: {X.day.nunique()} days, {len(X)} touches\n{'=' * 100}")
            rows = []
            for side, sl in ((1, "from BELOW"), (-1, "from ABOVE"), (0, "both")):
                S = X if side == 0 else X[X.side == side]
                P = S[S.cls == "PLACEBO"]
                for cls in classes:
                    A = S[S.kind == "PLAIN"] if cls.startswith("PLAIN") else S[S.cls == cls]
                    if len(A) < 20 or len(P) < 20:
                        continue
                    rv, st = T.rev_share(A)
                    e, l, u = T.diff_ci(A, P, 300)
                    rows.append(dict(arrival=sl, level=cls, touches=len(A), reverse=rv, stall=st, vs_placebo=e, lo=l, hi=u))
                if len(P):
                    rv, st = T.rev_share(P)
                    rows.append(dict(arrival=sl, level="PLACEBO", touches=round(P.w.sum()), reverse=rv, stall=st,
                                     vs_placebo=np.nan, lo=np.nan, hi=np.nan))
            print(pd.DataFrame(rows).round(1).to_string(index=False))


def main():
    p = os.path.join("_ema_stack_cache", f"signed_tpo_variants{'' if T.DEAD == 0.05 else '_d' + str(T.DEAD)}.pkl")
    D = pd.read_pickle(p) if os.path.exists(p) and "--rebuild" not in sys.argv else build()
    report(D)


if __name__ == "__main__":
    main()
